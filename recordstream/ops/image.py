"""Generic, modality-agnostic image conversion for RecordStream pipelines.

This is the single home for "turn an arbitrary value into an image": the
:class:`ConvertToImage` op plus the library functions
(:func:`value_to_image` / :func:`record_to_image`) that back it and the GUI
record preview. It lives in recordstream (not in a domain project) because the conversion is
fully generic — a 2-D map, a CHW tensor, a PIL image, a boolean mask all render
the same way regardless of domain — so every project (a signal project's spectrogram
render, any image dataset preview, GUI viewer nodes) reuses ONE implementation.

Domain-specific rendering stays in the consuming package: a signal project's
``RenderOverlaysOp`` draws signal-region rectangles on top of the PIL image this
op produces, and ``RenderSignalPlotOp`` builds IQ time/freq/constellation panels.
Those need signal semantics; this op does not.

PIL is a hard dependency here (used directly for the image rendering). Matplotlib
is imported lazily inside :func:`_apply_colormap` — only non-``"gray"`` colormaps
need it, so the pure-greyscale path stays matplotlib-free.
"""

import math
from dataclasses import replace
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, get_args

import numpy as np
from confluid import configurable
from loggair import get_logger
from PIL import Image, ImageDraw

from recordstream._compat import is_torch_tensor
from recordstream.items import Boxes
from recordstream.items import Image as ImageItem
from recordstream.items import Mask as MaskItem
from recordstream.items import NDArrayItem, Record, is_item, item_data, item_value, with_data
from recordstream.ops.numpy import entries_to_change
from recordstream.transform import Transform

logger = get_logger("recordstream.ops.image")


def normalize_to_uint8(
    arr: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """Min-max normalize ``arr`` to ``uint8`` in ``[0, 255]``.

    ``vmin`` / ``vmax`` pin the scale when given (clamping out-of-range values); otherwise the
    array's finite min / max are used. Non-finite entries are folded to the bounds; a degenerate
    range yields all-zeros. The single quantization source of truth (the 2-D-map / float-array
    paths of :func:`value_to_image` call it directly).
    """
    arr = np.asarray(arr).astype(np.float32)
    finite = arr[np.isfinite(arr)]
    lo = float(vmin) if vmin is not None else (float(finite.min()) if finite.size else 0.0)
    hi = float(vmax) if vmax is not None else (float(finite.max()) if finite.size else 0.0)
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    filled = np.nan_to_num(arr, nan=lo, posinf=hi, neginf=lo)
    norm = (filled - lo) / (hi - lo)
    return np.asarray(np.clip(norm, 0.0, 1.0) * 255.0, dtype=np.uint8)


# Closed set of supported matplotlib colormaps — the SINGLE source of truth for every colormap knob
# across the workspace (``value_to_image`` / ``record_to_image`` / ``ConvertToImage`` and, via
# re-export, a consuming project's renderers) AND for GUI colormap dropdowns (which read ``COLORMAPS``).
# A closed ``Literal`` (never a bare ``str``) makes the choice self-documenting and machine-
# introspectable: visual-editor palettes, navigaitor's form-spec, and MCP tool schemas enumerate the
# options straight from the annotation via ``typing.get_args`` instead of hard-coding a parallel list
# that silently drifts. ``"gray"`` is the greyscale path (special-cased in ``_apply_colormap``); every
# other name resolves through ``matplotlib.colormaps[name]``. Per the workspace "closed Literal"
# mandate, derive the runtime tuple FROM the Literal (``get_args``) — never restate the values.
Colormap = Literal[
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "gray",
    "hot",
    "cool",
    "jet",
    "turbo",
    "twilight",
    "hsv",
]
COLORMAPS: Tuple[Colormap, ...] = get_args(Colormap)


def _apply_colormap(spec_u8: np.ndarray, colormap: Colormap) -> Image.Image:
    """Turn a ``(H, W)`` uint8 magnitude map into an RGB PIL image.

    ``colormap="gray"`` reproduces the greyscale-to-RGB path (matplotlib-free).
    Any other name is resolved through ``matplotlib.colormaps[name]`` (lazily
    imported) so standard cmaps (``"hot"``, ``"viridis"``, ``"magma"``,
    ``"plasma"``, ``"inferno"``, ``"turbo"``, …) are supported.
    """
    if colormap == "gray":
        return Image.fromarray(spec_u8, mode="L").convert("RGB")
    import matplotlib

    cmap = matplotlib.colormaps[colormap]
    rgba = cmap(spec_u8.astype(np.float32) / 255.0)
    rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _text_to_image(text: str, width: int = 512, height: int = 160) -> np.ndarray:
    """Render a short string to an ``(H, W, 3)`` uint8 image (non-image fallback)."""
    img = Image.new("RGB", (width, height), color=(30, 30, 30))
    draw = ImageDraw.Draw(img)
    max_chars = max(1, width // 7)
    lines = [text[i : i + max_chars] for i in range(0, min(len(text), max_chars * 8), max_chars)]
    draw.multiline_text((6, 6), "\n".join(lines) or "<empty>", fill=(220, 220, 220))
    return np.array(img)


def image_frame(value: Any) -> Optional[Tuple[int, int]]:
    """The ``(H, W)`` raster of an image-bearing value, or ``None`` when it is not one.

    The reference frame a :class:`~recordstream.Boxes`' boxes are stated in is a raster, so
    "what raster is this?" is asked wherever boxes and pixels have to agree — the coupled
    image+boxes resize reads it to derive its scale factors, the ops that CREATE a target read
    it to record the frame on the item, and any consumer comparing the two reads it to notice a
    desync. It was written out per call site before it was extracted.

    It reads the DECLARED layout and does not guess: an :class:`~recordstream.Image` item is
    trusted for its ``layout``, a PIL image for its ``size`` (which is ``(W, H)`` — the one
    transposed convention here), and a bare array is read as ``HWC``, the layout ``Image``
    documents and the one every pre-tensor path in this package produces. It deliberately does
    NOT sniff a channel axis: this package already carries three separate, deliberately
    divergent channels-first heuristics, and a fourth guessing one HERE would silently mislabel
    the frame that box coordinates are validated against.
    """
    payload = item_data(value) if is_item(value) else value
    if hasattr(payload, "size") and hasattr(payload, "convert"):  # PIL: size is (W, H)
        width, height = payload.size
        return int(height), int(width)
    shape = getattr(payload, "shape", None)
    if shape is None or len(shape) not in (2, 3):
        return None
    if isinstance(value, ImageItem) and getattr(value, "layout", "HWC") == "CHW" and len(shape) == 3:
        return int(shape[1]), int(shape[2])
    return int(shape[0]), int(shape[1])


def _render_rgb(
    value: Any, colormap: Colormap, vmin: Optional[float] = None, vmax: Optional[float] = None
) -> np.ndarray:
    """Render an arbitrary value to an ``(H, W, 3)`` uint8 RGB image WITHOUT resizing.

    The core of :func:`value_to_image` factored out so callers that need their
    own resize policy (e.g. :class:`ConvertToImage`'s exact ``width``/``height``)
    don't pay a double resize. Handles PIL images, torch tensors, numpy arrays
    (2-D maps → ``colormap``; 3-D → image with channel coercion; bool → 0/255);
    anything else falls back to a text rendering of its ``repr``.
    """
    data: Any = value

    if hasattr(data, "convert"):  # PIL.Image.Image
        data = np.array(data.convert("RGB"))
    elif is_torch_tensor(data):
        data = data.detach().cpu().numpy()

    if not isinstance(data, np.ndarray):
        return _text_to_image(repr(data))

    arr = np.squeeze(np.asarray(data))

    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255

    if arr.ndim == 2:
        return np.array(_apply_colormap(normalize_to_uint8(arr, vmin, vmax), colormap))
    if arr.ndim == 3:
        # Normalize channel position to trailing (HWC).
        if arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        channels = arr.shape[2]
        if channels == 3:
            pass
        elif channels == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif channels >= 4:
            arr = arr[..., :3]
        else:  # 2 channels (or other) — replicate the first
            arr = np.repeat(arr[..., :1], 3, axis=2)
        return arr if arr.dtype == np.uint8 else normalize_to_uint8(arr, vmin, vmax)
    return _text_to_image(f"input ndim={arr.ndim}, shape={arr.shape}")


def _bound_longest_side(rgb: np.ndarray, max_size: int) -> np.ndarray:
    """Downscale an ``(H, W, 3)`` image so its longest side is ≤ ``max_size`` (aspect preserved)."""
    height_px, width_px = rgb.shape[:2]
    longest = max(height_px, width_px)
    if max_size <= 0 or longest <= max_size:
        return rgb.astype(np.uint8)
    scale = max_size / longest
    resized = Image.fromarray(rgb).resize(
        (max(1, int(width_px * scale)), max(1, int(height_px * scale))),
        Image.Resampling.BILINEAR,
    )
    return np.array(resized).astype(np.uint8)


def value_to_image(value: Any, colormap: Colormap = "viridis", max_size: int = 512) -> np.ndarray:
    """Render an arbitrary value (any record entry) to an ``(H, W, 3)`` uint8 RGB image.

    A generic, modality-agnostic preview usable from any RecordStream pipeline (and
    by a GUI record extractor, which renders the selected field). Handles:

    * ``PIL.Image`` — converted to RGB;
    * ``torch.Tensor`` — detached to numpy (CHW collapsed to HWC below);
    * ``np.ndarray`` — 2-D maps go through ``colormap`` (one of the supported
      colormaps — see ``Colormap``; ``"gray"`` for greyscale); 3-D arrays are
      treated as images (a leading channel axis is transposed to trailing,
      1/2/4-channel coerced to 3); boolean masks become 0/255; floating arrays
      are min-max normalized.

    Anything else (e.g. a bbox list) falls back to a text rendering of its
    ``repr`` so the caller still shows *something* rather than erroring.
    ``max_size`` bounds the longest side.

    Args:
        value: The value to render (image / tensor / ndarray / mask, else a text repr of its ``repr``).
        colormap: Colormap applied to 2-D maps — one of the supported names (see ``Colormap``; ``"gray"`` = greyscale).
        max_size: Maximum length in pixels of the longest image side; larger renders are downscaled.
    """
    return _bound_longest_side(_render_rgb(value, colormap), max_size)


def record_to_image(record: Record, colormap: Colormap = "viridis", max_size: int = 512) -> np.ndarray:
    """Render a record's first array-bearing value to an ``(H, W, 3)`` uint8 RGB image for display.

    Thin wrapper over :func:`value_to_image` (which does the modality-agnostic rendering)
    applied to the payload of the record's first array-bearing (2-D / 3-D) value. Use
    :func:`value_to_image` directly to render an arbitrary value.

    Args:
        record: The record to preview; its first array-bearing (2-D / 3-D) value is rendered.
        colormap: Colormap applied to 2-D maps — one of the supported names (see ``Colormap``; ``"gray"`` = greyscale).
        max_size: Maximum length in pixels of the longest image side; larger renders are downscaled.
    """
    for value in record.values():
        arr = _coerce_to_ndarray(item_data(value))
        if arr is not None and arr.ndim in (2, 3):
            return value_to_image(item_data(value), colormap=colormap, max_size=max_size)
    raise ValueError(f"record_to_image: no array-bearing value in record (keys: {list(record)})")


# --------------------------------------------------------------------------- #
# Array introspection helpers — channel selection + histogram.
#
# These back GUI "Array / Tensor Histogram" viewer nodes (and are usable
# from any pipeline / notebook): a generic, modality-agnostic way to look at the
# RAW numeric values of an array/tensor — pick a channel, render it, and bin its
# values. Pure functions (NOT @configurable ops): they measure/derive, they don't
# transform a record, so they're library helpers like value_to_image — not canvas
# nodes. They live here (not in the GUI node) so the computation is reusable
# and unit-tested, per the workspace "rendering/analysis lives in recordstream" mandate.
# --------------------------------------------------------------------------- #


def _coerce_to_ndarray(value: Any) -> Optional[np.ndarray]:
    """Best-effort view of an arbitrary value as a numeric ``np.ndarray`` for analysis.

    PIL image → RGB array, ``torch.Tensor`` → detached numpy, complex array →
    magnitude (``abs``), list/scalar → ``np.asarray``. Returns ``None`` when the
    value cannot sensibly be viewed as a numeric array (string/bytes/None, or an
    object-dtype array such as a list of ragged things).
    """
    data: Any = value
    if data is None or isinstance(data, (str, bytes)):
        return None
    if hasattr(data, "convert"):  # PIL.Image.Image
        data = np.array(data.convert("RGB"))
    elif is_torch_tensor(data):
        data = data.detach().cpu().numpy()
    try:
        arr = np.asarray(data)
    except Exception:  # pragma: no cover - defensive: exotic objects np can't view
        return None
    if arr.dtype == object:
        return None
    if np.iscomplexobj(arr):
        arr = np.abs(arr)
    return arr


def _squeeze_to_3d(arr: np.ndarray) -> np.ndarray:
    """Squeeze size-1 axes, then drop leading axes until at most 3-D (a ``[B,C,H,W]`` → first item)."""
    arr = np.squeeze(arr)
    while arr.ndim > 3:
        arr = arr[0]
    return arr


def _channel_axis(shape: Tuple[int, ...]) -> int:
    """Index of the channel axis of a 3-D shape: the SMALLEST axis (channels-are-fewest convention).

    Deliberately distinct from the other two channel heuristics in this workspace, each scoped to a
    narrower job: :func:`_render_rgb`'s ``{1,3,4}``-membership test is RGB-render-specific (it only
    recognises 1/3/4-channel *images*), and a GUI extractor's float-only mask rule is
    mask-specific (float-only). For a general N-channel feature map (e.g. an 8-channel tensor) the
    smallest-axis rule is the most defensible default; documented here so the three never look like an
    accidental disagreement.
    """
    return int(np.argmin(shape))


def select_channel(value: Any, channel: int = -1) -> np.ndarray:
    """Reduce an arbitrary array/tensor to a single 2-D ``float32`` map for the given channel.

    The view used both for rendering one channel and for the per-pixel hover readout:

    * a 2-D array passes through; a 1-D array becomes a ``(1, N)`` strip; a scalar a ``(1, 1)`` cell;
    * a 3-D array selects ``channel`` along its channel axis (the smallest axis — see
      :func:`_channel_axis`); ``channel < 0`` collapses that axis by **mean** (an "all channels" view);
    * higher-rank arrays drop leading axes to 3-D first; complex data is magnitude (``abs``).

    Out-of-range ``channel`` is clamped into ``[0, channels-1]``. A non-numeric value yields a ``(1, 1)``
    zero map (so callers always get a real 2-D array).

    Args:
        value: The array / tensor / PIL image / scalar to view.
        channel: Channel index to select; ``-1`` (default) means "all" → mean across the channel axis.
    """
    arr = _coerce_to_ndarray(value)
    if arr is None:
        return np.zeros((1, 1), dtype=np.float32)
    arr = _squeeze_to_3d(np.asarray(arr, dtype=np.float32))
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim == 2:
        return arr
    # 3-D: the channel axis is the smallest axis.
    caxis = _channel_axis(arr.shape)
    n_channels = arr.shape[caxis]
    if channel is None or channel < 0:
        return np.asarray(arr.mean(axis=caxis), dtype=np.float32)
    idx = min(max(int(channel), 0), n_channels - 1)
    return np.asarray(np.take(arr, idx, axis=caxis), dtype=np.float32)


def channel_count(value: Any) -> int:
    """Number of channels of an array/tensor: 1 for ≤2-D data, the smallest-axis size for 3-D, 0 for non-arrays."""
    arr = _coerce_to_ndarray(value)
    if arr is None:
        return 0
    sq = _squeeze_to_3d(np.asarray(arr))
    return int(sq.shape[_channel_axis(sq.shape)]) if sq.ndim == 3 else 1


def array_histogram(value: Any, bins: int = 256, channel: int = -1) -> Dict[str, Any]:
    """Bin the values of an array/tensor into a histogram + summary statistics.

    Counts and statistics are taken over **finite** values only (``NaN`` / ``±inf`` are dropped, so
    the result is always JSON-safe — no non-finite floats leak into ``min``/``max``/``bin_edges``).
    When ``channel >= 0`` the histogram is of that single channel's plane; ``channel < 0`` histograms
    **every** element across all channels.

    Returns a dict with ``counts`` (length ``bins``), ``bin_edges`` (length ``bins+1``), ``min`` /
    ``max`` / ``mean`` / ``std`` (``None`` when there are no finite values), ``count`` (number of
    finite values) and ``channels`` (detected channel count). A degenerate all-equal array bins into
    the first bin over a unit-wide range.

    Args:
        value: The array / tensor / PIL image / scalar to histogram.
        bins: Number of histogram bins (clamped to at least 1).
        channel: Channel to histogram; ``-1`` (default) histograms all elements across channels.
    """
    bins = max(1, int(bins))
    arr = _coerce_to_ndarray(value)
    channels = channel_count(value)
    if arr is None:
        flat = np.empty((0,), dtype=np.float32)
    elif channel is not None and channel >= 0:
        flat = select_channel(value, channel).astype(np.float32).ravel()
    else:
        flat = np.asarray(arr, dtype=np.float32).ravel()
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        edges = np.linspace(0.0, 1.0, bins + 1)
        return {
            "counts": [0] * bins,
            "bin_edges": edges.tolist(),
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "count": 0,
            "channels": channels,
        }
    lo = float(finite.min())
    hi = float(finite.max())
    # A flat array (all values equal) has a zero-width range — pin a deterministic unit range so the
    # single populated bin is predictable (np.histogram would otherwise auto-pad to lo±0.5).
    hi_edge = hi if hi > lo else lo + 1.0
    # Pass EXPLICIT bin edges (np.linspace), NOT `bins=<int>, range=(lo, hi)`. numpy 2.2.x's uniform
    # fast path block-accumulates with `np.bincount(...)` for arrays larger than its 65536-element
    # block, and on the workspace build that miscomputes the bincount length so `n += bincount(...)`
    # dies with "operands could not be broadcast together with shapes (256,) (257,) (256,)" — i.e. it
    # fails on any real image/spectrogram (>65536 px) while passing on the small arrays unit tests use.
    # The explicit-edges path (searchsorted) sidesteps that bug and is otherwise identical: the last
    # bin is closed, so values == hi are still counted (sum(counts) == finite.size).
    edges = np.linspace(lo, hi_edge, bins + 1)
    counts, edges = np.histogram(finite, bins=edges)
    return {
        "counts": counts.astype(int).tolist(),
        "bin_edges": edges.astype(float).tolist(),
        "min": lo,
        "max": hi,
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "count": int(finite.size),
        "channels": channels,
    }


def confusion_matrix_payload(
    matrix: Any,
    class_names: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Structure a confusion matrix + class names into a JSON-safe payload for a GUI viewer.

    Backs GUI *Confusion Matrix* viewer nodes.
    The MATH that lives here is the three normalizations (the viewer toggles between them WITHOUT a
    re-run — the JS only colours + labels + hovers): ``true`` (each row / actual-class sums to 1),
    ``pred`` (each column / predicted-class sums to 1) and ``all`` (the whole matrix sums to 1). Every
    float is finite-checked (``NaN``/``±inf`` → ``None``, never a misleading substitute) so the payload
    survives ComfyUI's ``json.dumps`` websocket encoding — mirroring :func:`array_histogram`. A row /
    column whose count-sum is ``0`` normalises to ``None`` (undefined, not ``0``).

    Args:
        matrix: A square ``N×N`` confusion matrix (integer counts) as an array / tensor / nested list.
        class_names: Optional length-``N`` class labels; defaults to ``["0", "1", …, "N-1"]``.

    Returns a dict with ``counts`` (``N×N`` ints), ``normalized`` (``{"true","pred","all"}``, each
    ``N×N`` floats or ``None``), ``class_names`` (length ``N``), ``n_classes``, and ``total``. A
    non-square / empty / non-2-D input yields ``{"n_classes": 0, ...}`` + a ``message``.
    """
    arr = _coerce_to_ndarray(matrix)
    if arr is None or arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        shape = None if arr is None else tuple(int(d) for d in arr.shape)
        return {
            "counts": [],
            "normalized": {"true": [], "pred": [], "all": []},
            "class_names": [],
            "n_classes": 0,
            "total": 0,
            "message": f"not a square 2-D confusion matrix (shape {shape})",
        }

    counts = np.asarray(arr).astype(np.int64)
    n = int(counts.shape[0])
    total = int(counts.sum())
    row_sums = counts.sum(axis=1)  # per true class
    col_sums = counts.sum(axis=0)  # per predicted class

    def _normed(divisor: np.ndarray) -> list:
        # Element-wise count / divisor; a 0 divisor (empty row/col/matrix) -> None (undefined).
        out: list = []
        for i in range(n):
            row: list = []
            for j in range(n):
                d = float(divisor[i, j])
                row.append(_sanitize_finite(counts[i, j] / d) if d != 0.0 else None)
            out.append(row)
        return out

    names = [str(c) for c in class_names] if class_names is not None else [str(i) for i in range(n)]
    # Pad / trim to exactly N so the viewer always has one label per row/column.
    names = (names + [str(i) for i in range(len(names), n)])[:n]

    return {
        "counts": [[int(c) for c in row] for row in counts.tolist()],
        "normalized": {
            "true": _normed(np.broadcast_to(row_sums.reshape(n, 1), (n, n))),
            "pred": _normed(np.broadcast_to(col_sums.reshape(1, n), (n, n))),
            "all": _normed(np.full((n, n), float(total))),
        },
        "class_names": names,
        "n_classes": n,
        "total": total,
    }


def _is_square_2d(value: Any) -> bool:
    """True when ``value`` views as a square ``N×N`` (``N>=1``) numeric array — confusion-matrix shape."""
    arr = _coerce_to_ndarray(value)
    return arr is not None and arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] >= 1


def confusion_matrices_payload(metrics: Any, class_names: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
    """Extract EVERY confusion matrix from a metrics result and build a render payload for each.

    The generic counterpart to :func:`confusion_matrix_payload`: a model evaluator emits its FULL
    metric results (``name -> value``; scalars, vectors, AND `N×N` matrices) with NO knowledge of which
    is a confusion matrix — this scans them and renders all CONFUSION-MATRIX-SHAPED entries (square 2-D,
    ``_is_square_2d``, by SHAPE not name), returning one :func:`confusion_matrix_payload` per match
    (each tagged with its metric ``name``) in dict order, or ``[]`` when none. A bare square-2D
    ``metrics`` (not a dict) is treated as a single matrix named ``"confusion_matrix"``. This is what
    lets a GUI *Confusion Matrix* viewer render ALL matrices from one all-metrics output (there
    can be several). ``class_names`` labels every matrix the same way (they share the class set).

    Args:
        metrics: An evaluator's metric results — a ``dict`` of ``name -> value`` (the usual form), or a
            single ``N×N`` matrix.
        class_names: Optional length-``N`` class labels applied to each matrix; defaults to indices.
    """
    items = list(metrics.items()) if isinstance(metrics, dict) else [("confusion_matrix", metrics)]
    out: List[Dict[str, Any]] = []
    for name, value in items:
        if _is_square_2d(value):
            payload = confusion_matrix_payload(value, class_names=class_names)
            payload["name"] = str(name)
            out.append(payload)
    return out


def _sanitize_finite(x: float) -> Optional[float]:
    """A finite float rounded for compactness, or ``None`` for ``NaN``/``±inf`` (JSON-safe)."""
    v = float(x)
    return round(v, 6) if np.isfinite(v) else None


# --------------------------------------------------------------------------- #
# Text → image rendering — draw text onto an image (or a fresh canvas).
# --------------------------------------------------------------------------- #

# Closed 9-grid set of text anchor positions (a closed Literal per the workspace mandate, so the
# choice is a dropdown in GUIs / navigaitor enumerated from one source of truth).
TextPosition = Literal[
    "top-left",
    "top",
    "top-right",
    "center-left",
    "center",
    "center-right",
    "bottom-left",
    "bottom",
    "bottom-right",
]
TEXT_POSITIONS: Tuple[TextPosition, ...] = get_args(TextPosition)


def _text_anchor_xy(position: str, block_w: int, block_h: int, img_w: int, img_h: int, margin: int) -> Tuple[int, int]:
    """Top-left ``(x, y)`` for a ``block_w × block_h`` text block per the 9-grid ``position`` + margin."""
    if "left" in position:
        x: float = margin
    elif "right" in position:
        x = img_w - block_w - margin
    else:  # "top" / "bottom" / "center" (no left/right) → horizontally centered
        x = (img_w - block_w) / 2
    if position.startswith("top"):
        y: float = margin
    elif position.startswith("bottom"):
        y = img_h - block_h - margin
    else:  # "center-*" / left / right (no top/bottom) → vertically centered
        y = (img_h - block_h) / 2
    return int(round(x)), int(round(y))


def _wrap_text(draw: "ImageDraw.ImageDraw", text: str, font: Any, max_width: int) -> str:
    """Greedy word-wrap so each line fits ``max_width`` px (explicit newlines preserved)."""
    out: list = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            trial = f"{line} {word}".strip()
            if line and draw.textlength(trial, font=font) > max_width:
                out.append(line)
                line = word
            else:
                line = trial
        out.append(line)
    return "\n".join(out)


def draw_text(
    text: str,
    image: Optional[Any] = None,
    *,
    width: int = 512,
    height: int = 256,
    font_size: int = 24,
    color: str = "white",
    background: str = "black",
    position: TextPosition = "top-left",
    margin: int = 8,
    wrap: bool = True,
) -> np.ndarray:
    """Render ``text`` onto ``image`` (or a fresh ``background`` canvas) → an ``(H, W, 3)`` uint8 RGB array.

    The single, modality-agnostic "draw text on an image" renderer (a GUI *Draw Text to Image*
    node is thin glue over it). When ``image`` is ``None`` a blank ``(height, width)`` canvas of color
    ``background`` is created; otherwise the value is coerced to an RGB image (via :func:`_render_rgb`,
    so PIL / ndarray / tensor / 2-D maps all work) and drawn on a copy. The text is word-wrapped to the
    image width (``wrap``; explicit newlines kept) and anchored per the 9-grid ``position`` with a
    ``margin`` inset. Uses PIL's sized default bitmap font.

    Args:
        text: The text to draw (multi-line allowed).
        image: Background image (PIL / ndarray / tensor / 2-D map); ``None`` makes a blank canvas.
        width: Blank-canvas width in pixels (used only when ``image`` is ``None``).
        height: Blank-canvas height in pixels (used only when ``image`` is ``None``).
        font_size: Font size in points.
        color: Text color — any PIL color name or hex (``"white"`` / ``"#ffcc00"`` / ...).
        background: Canvas color when ``image`` is ``None`` — any PIL color name or hex.
        position: Anchor of the text block — one of the 9-grid ``TextPosition`` values.
        margin: Inset in pixels from the edges for non-centered anchors.
        wrap: Word-wrap long lines to fit the image width.
    """
    from PIL import ImageFont

    if image is None:
        img = Image.new("RGB", (max(1, int(width)), max(1, int(height))), color=background)
    else:
        img = Image.fromarray(_render_rgb(image, "gray"))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=int(font_size))
    except TypeError:  # Pillow < 10.1 has no sized default font — fall back to the fixed bitmap font
        font = ImageFont.load_default()
    rendered = _wrap_text(draw, text, font, max(1, img.width - 2 * margin)) if wrap else text
    # multiline_textbbox is relative to the anchor; subtract its offset so the block's top-left lands at (x, y).
    bbox = draw.multiline_textbbox((0, 0), rendered, font=font)
    block_w, block_h = int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
    x, y = _text_anchor_xy(position, block_w, block_h, img.width, img.height, margin)
    draw.multiline_text((x - bbox[0], y - bbox[1]), rendered, fill=color, font=font)
    return np.array(img)


@configurable(category="op", group="image")
class ReadImage:
    """Read the file a record NAMES into an ``Image`` item — ``{file}`` in, ``{file, image}`` out.

    The decoding half of a file-list pipeline: a plain files source delivers paths and this
    op turns each into pixels (RGB, HWC uint8), leaving the path in place as provenance. A
    file the imaging library cannot open — or a record without the field at all — passes
    through UNCHANGED with a debug log: the record keeps its row (a viewer shows it as
    unreadable) and one stray text file never costs the run around it.

    Args:
        field: Record entry holding the file path. Defaults to ``"file"``.
        output: Entry the decoded image lands under. Defaults to ``"image"``.
    """

    def __init__(self, field: str = "file", output: str = "image") -> None:
        self.field = field
        self.output = output

    @property
    def produces(self) -> Dict[str, str]:
        """``{output: "Image"}`` — the entry this op writes, so an editor offers it as an output to wire (``image``
        into a graph root's ``input``). A property: it follows :attr:`output`. The read of :attr:`field` is NOT
        declared — a files source writes that path without declaring it, and a declared read would refuse every
        chain that starts at one."""
        return {self.output: "Image"}

    def __call__(self, record: Record) -> Record:
        path = record.get(self.field)
        if path is None:
            return record
        try:
            with Image.open(str(path)) as opened:  # PIL's Image — the item is ImageItem
                array = np.asarray(opened.convert("RGB"))
        except Exception:
            logger.debug(f"ReadImage: cannot read {path!r} as an image; passing the record through")
            return record
        return {**record, self.output: ImageItem(array)}


#: Source coordinate layouts :class:`ConvertToBoxes` reads. The TARGET never varies — the
#: ``Boxes`` item is absolute-pixel half-open xyxy BY CONTRACT, which is what keeps every
#: consumer (viewers, geometry ops, sinks) interoperable.
BoxFormat = Literal["xyxy", "xywh", "cxcywh"]


@configurable(category="op", group="image")
class ConvertToBoxes:
    """Any common box shape into THE canonical ``Boxes`` item — the boxes counterpart of
    :class:`ConvertToImage` / :class:`ConvertToMask`.

    Reads the entry under ``field`` (or the first box-ish entry when blank): a detection
    dict (``bbox``/``boxes`` rows with ``category``/``label(s)`` and optional scores — the
    HuggingFace ``objects`` layout, seen through a ``Label`` wrapper), a bare ``[N, 4]``
    array, or an existing ``Boxes`` whose rows were stated in another layout. Rows convert
    from ``format`` (``xywh`` = COCO corner+size, ``cxcywh`` = center+size, ``xyxy`` = the
    identity), scaled up by the image size first when ``normalized``. The result lands under
    ``output`` as ``Boxes(xyxy, labels, scores, canvas=(H, W), classes)`` — the ONE format
    the record model speaks; a consumer wanting another layout (a trainer's normalized
    cxcywh) converts at its own sink/collate, never by storing non-canonical rows here.

    Args:
        field: Record entry holding the raw boxes; blank = the first box-ish entry.
        output: Entry the canonical ``Boxes`` lands under (the contract's target by default).
        format: The SOURCE row layout. The target is always absolute-pixel xyxy.
        normalized: Rows are in [0, 1] of the image size — scaled up before converting.
        classes: Class-NAME vocabulary the integer labels index into; stamped onto the item
            so annotation surfaces and viewers can name the boxes.
    """

    def __init__(
        self,
        field: str = "",
        output: str = "target",
        format: BoxFormat = "xyxy",
        normalized: bool = False,
        classes: Optional[List[str]] = None,
    ) -> None:
        if format not in get_args(BoxFormat):
            raise ValueError(f"ConvertToBoxes format must be one of {get_args(BoxFormat)}, got {format!r}")
        self.field = field
        self.output = output
        self.format: BoxFormat = format
        self.normalized = bool(normalized)
        self.classes = list(classes or [])

    @staticmethod
    def _unwrap(value: Any) -> Any:
        return getattr(value, "value", value)

    @classmethod
    def _boxish(cls, value: Any) -> bool:
        raw = cls._unwrap(value)
        if isinstance(raw, dict):
            return "bbox" in raw or "boxes" in raw
        if hasattr(raw, "boxes"):
            return True
        arr = np.asarray(raw, dtype=object)
        if arr.dtype == object:
            try:
                arr = np.asarray(raw, dtype=float)
            except (TypeError, ValueError):
                return False
        return arr.ndim == 2 and arr.shape[-1] == 4

    def __call__(self, record: Record) -> Record:
        key = self.field
        if key:
            if key not in record or not self._boxish(record[key]):
                raise ValueError(
                    f"ConvertToBoxes: entry {key!r} holds no boxes "
                    f"(a bbox/boxes container, an [N, 4] array, or a Boxes item)"
                )
        else:
            key = next((k for k, v in record.items() if self._boxish(v)), "")
            if not key:
                raise ValueError(
                    "ConvertToBoxes: no box-ish entry in the record "
                    f"(entries: {sorted(record)}) — name one with 'field'"
                )
        raw = self._unwrap(record[key])
        labels = scores = None
        item_classes = list(self.classes)
        if isinstance(raw, dict):
            rows = raw.get("bbox", raw.get("boxes"))
            labels = raw.get("category", raw.get("categories", raw.get("label", raw.get("labels"))))
            scores = raw.get("score", raw.get("scores"))
        elif hasattr(raw, "boxes"):
            rows = raw.boxes
            labels = getattr(raw, "labels", None)
            scores = getattr(raw, "scores", None)
            item_classes = item_classes or list(getattr(raw, "classes", None) or [])
        else:
            rows = raw
        arr = np.asarray(rows, dtype=float).reshape(-1, 4)
        height, width = _record_image_hw(record)
        if self.normalized:
            arr = arr * np.array([width, height, width, height], dtype=float)
        if self.format == "xywh":
            arr = np.stack([arr[:, 0], arr[:, 1], arr[:, 0] + arr[:, 2], arr[:, 1] + arr[:, 3]], axis=1)
        elif self.format == "cxcywh":
            half_w, half_h = arr[:, 2] / 2.0, arr[:, 3] / 2.0
            arr = np.stack([arr[:, 0] - half_w, arr[:, 1] - half_h, arr[:, 0] + half_w, arr[:, 1] + half_h], axis=1)
        return {
            **record,
            self.output: Boxes(
                boxes=arr.tolist(),
                labels=None if labels is None else list(labels),
                scores=None if scores is None else list(scores),
                canvas=(height, width),
                classes=item_classes or None,
            ),
        }


#: Container shapes :class:`ConvertFromBoxes` writes — the HF ``objects`` dict, or bare rows.
BoxContainer = Literal["objects", "array"]


@configurable(category="op", group="image")
class ConvertFromBoxes:
    """The INVERSE of :class:`ConvertToBoxes`: canonical ``Boxes`` back into a source's layout.

    What a SINK round trip needs — annotations reviewed in the one canonical format go back
    out in the shape the dataset speaks (an HF ``objects`` dict in COCO rows, a bare array,
    normalized YOLO rows). ``format``/``normalized`` mean the same as on the forward op but
    describe the OUTPUT here; ``container`` picks the wrapper: ``objects`` = a dict with
    ``bbox`` + ``category`` (+ ``score`` when the item carries scores), ``array`` = rows only.

    Args:
        field: Record entry holding the canonical ``Boxes`` (the contract's target).
        output: Entry the converted value lands under (the source's own key).
        format: The OUTPUT row layout.
        normalized: Write rows in [0, 1] of the item's canvas (else the record's image size).
        container: The wrapper around the rows.
    """

    def __init__(
        self,
        field: str = "target",
        output: str = "class",
        format: BoxFormat = "xyxy",
        normalized: bool = False,
        container: BoxContainer = "objects",
    ) -> None:
        if format not in get_args(BoxFormat):
            raise ValueError(f"ConvertFromBoxes format must be one of {get_args(BoxFormat)}, got {format!r}")
        if container not in get_args(BoxContainer):
            raise ValueError(f"ConvertFromBoxes container must be one of {get_args(BoxContainer)}, got {container!r}")
        self.field = field
        self.output = output
        self.format: BoxFormat = format
        self.normalized = bool(normalized)
        self.container: BoxContainer = container

    def __call__(self, record: Record) -> Record:
        item = record.get(self.field)
        if item is None or not hasattr(item, "boxes"):
            raise ValueError(
                f"ConvertFromBoxes: entry {self.field!r} holds no Boxes item "
                f"(entries: {sorted(record)}) — point 'field' at the canonical boxes"
            )
        arr = np.asarray(item.boxes, dtype=float).reshape(-1, 4)
        if self.format == "xywh":
            arr = np.stack([arr[:, 0], arr[:, 1], arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1]], axis=1)
        elif self.format == "cxcywh":
            width, height = arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1]
            arr = np.stack([arr[:, 0] + width / 2.0, arr[:, 1] + height / 2.0, width, height], axis=1)
        if self.normalized:
            frame = getattr(item, "canvas", None) or _record_image_hw(record)
            arr = arr / np.array([frame[1], frame[0], frame[1], frame[0]], dtype=float)
        rows = [[float(v) for v in row] for row in arr]
        if self.container == "array":
            return {**record, self.output: rows}
        objects: Dict[str, Any] = {"bbox": rows}
        if getattr(item, "labels", None) is not None:
            objects["category"] = [int(v) if float(v).is_integer() else v for v in np.asarray(item.labels).tolist()]
        if getattr(item, "scores", None) is not None:
            objects["score"] = [float(v) for v in np.asarray(item.scores).tolist()]
        return {**record, self.output: objects}


def box_iou(a: Any, b: Any) -> np.ndarray:
    """Pairwise IoU of two xyxy row sets — ``[len(a), len(b)]``. Pure arithmetic, no items."""
    rows_a = np.asarray(a, dtype=float).reshape(-1, 4)
    rows_b = np.asarray(b, dtype=float).reshape(-1, 4)
    x0 = np.maximum(rows_a[:, None, 0], rows_b[None, :, 0])
    y0 = np.maximum(rows_a[:, None, 1], rows_b[None, :, 1])
    x1 = np.minimum(rows_a[:, None, 2], rows_b[None, :, 2])
    y1 = np.minimum(rows_a[:, None, 3], rows_b[None, :, 3])
    intersection = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (rows_a[:, 2] - rows_a[:, 0]) * (rows_a[:, 3] - rows_a[:, 1])
    area_b = (rows_b[:, 2] - rows_b[:, 0]) * (rows_b[:, 3] - rows_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(union > 0, intersection / union, 0.0))


def match_boxes(
    truth: Any,
    truth_labels: Any,
    predicted: Any,
    predicted_labels: Any,
    iou_threshold: float,
    class_aware: bool = True,
) -> Dict[str, Any]:
    """GREEDY best-first matching of predictions to truth — the review pass's verdicts.

    Pairs form in descending-IoU order, each side used at most once, only at/above
    ``iou_threshold`` (and only within the same label when ``class_aware`` — a drone box
    must not excuse a missed bird). Returns ``{"matched": [(truth_i, pred_i, iou)], "fn":
    [unmatched truth indices], "fp": [unmatched prediction indices]}``.
    """
    truth_rows = np.asarray(truth, dtype=float).reshape(-1, 4)
    predicted_rows = np.asarray(predicted, dtype=float).reshape(-1, 4)
    if not len(truth_rows) or not len(predicted_rows):
        return {"matched": [], "fn": list(range(len(truth_rows))), "fp": list(range(len(predicted_rows)))}
    iou = box_iou(truth_rows, predicted_rows)
    if class_aware:
        labels_t = list(truth_labels or [])
        labels_p = list(predicted_labels or [])
        for ti in range(len(truth_rows)):
            for pi in range(len(predicted_rows)):
                lt = labels_t[ti] if ti < len(labels_t) else None
                lp = labels_p[pi] if pi < len(labels_p) else None
                if lt != lp:
                    iou[ti, pi] = 0.0
    matched: List[Any] = []
    used_t: set = set()
    used_p: set = set()
    order = np.dstack(np.unravel_index(np.argsort(-iou, axis=None), iou.shape))[0]
    for ti, pi in order:
        score = float(iou[ti, pi])
        if score < iou_threshold:
            break
        if ti in used_t or pi in used_p:
            continue
        matched.append((int(ti), int(pi), score))
        used_t.add(int(ti))
        used_p.add(int(pi))
    return {
        "matched": matched,
        "fn": [i for i in range(len(truth_rows)) if i not in used_t],
        "fp": [i for i in range(len(predicted_rows)) if i not in used_p],
    }


def size_bucket(box: Any, thresholds: "Tuple[float, float]" = (1024.0, 9216.0)) -> str:
    """COCO's size vocabulary for one xyxy box: area < 32² = small, < 96² = medium, else large."""
    x0, y0, x1, y1 = (float(v) for v in box)
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area < float(thresholds[0]):
        return "small"
    if area < float(thresholds[1]):
        return "medium"
    return "large"


def _record_image_hw(record: Record) -> "Tuple[int, int]":
    """The record's image (H, W) — the boxes' reference frame and the normalized scale."""
    for value in record.values():
        arr = np.asarray(value) if not hasattr(value, "shape") else value
        shape = tuple(getattr(arr, "shape", ()))
        if len(shape) >= 2 and not hasattr(value, "boxes"):
            if len(shape) == 3 and shape[0] in (1, 3) and shape[-1] not in (1, 3):
                return int(shape[1]), int(shape[2])
            return int(shape[0]), int(shape[1])
    return (0, 0)


@configurable(category="op", group="image")
class Normalize(Transform):
    """Per-channel standardization — ``(x / max_value - mean) / std`` on every image.

    The normalization NODE a drawn pipeline needs between an image conversion and a model:
    the same math as the albumentations transform of the same name (``(x - mean·max) /
    (std·max)``), which drops into a YAML ``ops:`` list but has no canvas node. Defaults are
    the ImageNet statistics every pretrained backbone in this workspace was trained under.
    Output is the SAME item type in float32 — a uint8 ``Image`` comes out a float ``Image``.

    Args:
        mean: Per-channel mean over ``[0, 1]``-scaled pixels (ImageNet default).
        std: Per-channel std over ``[0, 1]``-scaled pixels (ImageNet default).
        max_value: The input's full-scale value (255 for uint8 images).
        field: Apply only to this record key (still type-gated); blank = every handled value.
    """

    handles = (ImageItem,)

    def __init__(
        self,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        max_value: float = 255.0,
        field: str = "",
    ) -> None:
        super().__init__(field=field or None)
        self.mean = tuple(float(v) for v in mean)
        self.std = tuple(float(v) for v in std)
        self.max_value = float(max_value)

    def get_params(self, record: Record) -> Dict[str, Any]:
        return {"mean": self.mean, "std": self.std, "max_value": self.max_value}


@Normalize.kernel(ImageItem)
def _normalize_image(value: Any, params: Dict[str, Any]) -> Any:
    array = np.asarray(value, dtype=np.float32)
    mean = np.asarray(params["mean"], dtype=np.float32) * params["max_value"]
    std = np.asarray(params["std"], dtype=np.float32) * params["max_value"]
    if array.ndim == 2 and mean.size > 1:
        raise ValueError(
            "Normalize: a 2-D map has no channel axis for the per-channel mean — convert it "
            "first (ConvertToImage) or pass single-element mean/std"
        )
    return with_data(value, (array - mean) / std)


#: The channel layouts :class:`ConvertMode` produces — PIL's names for them.
ImageMode = Literal["RGB", "RGBA", "L"]
IMAGE_MODES: Tuple[str, ...] = get_args(ImageMode)


@configurable(category="op", group="image")
class ConvertMode(Transform):
    """Force one channel layout — RGBA → RGB, grayscale → RGB, RGB → L — and change nothing else.

    A mixed-mode dataset (RGB, RGBA and grayscale rows side by side) reaches a model with ragged
    channel counts unless something forces one layout; this is that op. The conversion is PIL's,
    and PIL holds ``uint8`` pixels only, so a non-``uint8`` image is REFUSED rather than passed
    through untouched: run ``ConvertMode`` before :class:`~recordstream.ops.numpy.Scale` /
    :class:`~recordstream.ops.numpy.ToType`, which make floats.

    Args:
        mode: The channel layout to produce (PIL's name for it).
        field: The one entry to convert; blank = every Image, never a Mask.
    """

    handles = (ImageItem,)

    def __init__(self, mode: ImageMode = "RGB", field: str = "") -> None:
        super().__init__()
        self.mode = mode
        self.field = field

    def __call__(self, record: Record) -> Record:
        out = dict(record)
        for key in entries_to_change("ConvertMode", record, self.field):
            out[key] = self._convert(key, record[key])
        return out

    def _convert(self, key: str, value: Any) -> Any:
        if hasattr(value, "convert") and not isinstance(value, np.ndarray):  # a PIL image
            return value.convert(self.mode)
        if isinstance(value, ImageItem) and getattr(value, "layout", "HWC") == "CHW":
            raise ValueError(
                f"ConvertMode: {key!r} is declared CHW — PIL reads channels-last pixels; "
                "run ConvertMode before ToTensor"
            )
        array = item_data(value)
        if not isinstance(array, np.ndarray):
            raise ValueError(f"ConvertMode: {key!r} holds a {type(value).__name__}, not an image")
        if array.dtype != np.uint8:
            raise ValueError(
                f"ConvertMode: {key!r} is {array.dtype} — PIL modes hold uint8 pixels; "
                "run ConvertMode before Scale or ToType"
            )
        # A trailing singleton channel axis defeats `fromarray` — squeeze it to the 2-D form.
        plane = array[..., 0] if (array.ndim == 3 and array.shape[2] == 1) else array
        converted = np.array(Image.fromarray(plane).convert(self.mode))
        return converted if value is array else with_data(value, converted)


@configurable(category="op", group="image")
class ConvertToImage(Transform):
    """An array-bearing field → an ``Image`` item.

    Reads an array-bearing field from the record and writes a fresh
    :class:`~recordstream.Image` item (HWC ``uint8`` RGB) under ``output`` (it is the
    pipeline's working image). Any other field passes through untouched.

    Rendering is byte-identical to the legacy op — it reuses the SAME
    :func:`value_to_image` core (:func:`_render_rgb` → optional flip → resize): a 2-D map is
    colormapped, a 3-D array treated as an image, a boolean mask becomes 0/255, floats are
    min-max normalized. Sizing matches the legacy op:

    Each of ``width`` / ``height`` is ``None`` (keep the source's size on that axis), ``0`` (follow the
    other axis, keeping the aspect ratio) or a size in pixels:

    * both > 0 → resize to exactly that raster;
    * one > 0 and the other ``None`` → that axis set, the other kept (a 512 × 3000 raster with ``width=1024``
      is 1024 × 3000);
    * one > 0 and the other ``0`` → that axis set, the other follows it (512 × 3000 with ``width=1024`` is
      1024 × 6000);
    * both ``0`` (the default) → bound the longest side by ``max_size``, preserving aspect;
    * both ``None`` → no resize at all, the rendered pixels as they are (``max_size`` is not read);
    * ``None`` with ``0`` is refused: one axis kept and the other asked to follow it has nothing to follow.

    Unlike the legacy op it does NOT publish ``image_width_px`` / ``image_height_px`` — the
    ``Image`` item's array SHAPE carries the pixel dimensions, so a downstream consumer
    (e.g. a back-projection) reads them straight off the payload; there is no shared
    metadata dict to publish into in the record model.

    Args:
        colormap: Colormap applied to 2-D maps — a supported ``Colormap`` name (``"gray"`` = greyscale).
        width: Output width in pixels; ``None`` keeps the source's width, ``0`` follows ``height`` (aspect kept).
        height: Output height in pixels; ``None`` keeps the source's height, ``0`` follows ``width`` (aspect kept).
        max_size: When ``width`` and ``height`` are both ``0``, bound the longest side to this many pixels.
        flip_vertical: Mirror the image top-to-bottom (e.g. spectrogram row 0 = f_min → display f_max at the top).
        field: Name of the source field to render; blank (default) picks the first array-bearing item in the record.
        output: Name of the key the ``Image`` item is written to (added if new).
        vmin: The value that becomes black; ``None`` (default) = the array's own finite minimum.
        vmax: The value that becomes white; ``None`` (default) = the array's own finite maximum. Given
            together, they pin the grey scale across records (a surface a step before already put
            on a chosen scale, ``0..1``, is not stretched again); values outside are clamped.
    """

    handles = (NDArrayItem,)
    consumes = (NDArrayItem,)
    produces = (ImageItem,)

    def __init__(
        self,
        colormap: Colormap = "gray",
        width: Optional[int] = 0,
        height: Optional[int] = 0,
        max_size: int = 512,
        flip_vertical: bool = False,
        field: str = "",
        output: str = "image",
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> None:
        super().__init__()
        if (width is None) != (height is None) and (width == 0 or height == 0):
            raise ValueError(
                f"ConvertToImage: width={width!r}, height={height!r} — one side is kept (None) and the other asked "
                f"to follow it (0), which has nothing to follow; give the 0 side a size or set it to None too."
            )
        if vmin is not None and vmax is not None and float(vmax) <= float(vmin):
            raise ValueError(f"ConvertToImage: vmax must be above vmin; got vmin={vmin!r}, vmax={vmax!r}")
        self.colormap: Colormap = colormap
        self.vmin = None if vmin is None else float(vmin)
        self.vmax = None if vmax is None else float(vmax)
        self.width = None if width is None else int(width)
        self.height = None if height is None else int(height)
        self.max_size = int(max_size)
        self.flip_vertical = bool(flip_vertical)
        self.field = field
        self.output = output
        # Private, so it stays out of the config surface (it is not a knob) — see
        # `_warn_if_it_desyncs_boxes`, which reports the configuration once, not per record.
        self._warned_about_boxes = False

    def _find_source(self, record: Record) -> Any:
        """Resolve the payload to render (``self.field`` or the first array-bearing item)."""
        if self.field:
            if self.field not in record:
                raise ValueError(f"ConvertToImage: field {self.field!r} not in record (keys: {list(record)})")
            return item_data(record[self.field])
        for _key, item in record.items():
            arr = _coerce_to_ndarray(item_data(item))
            if arr is not None and arr.ndim in (2, 3):
                return item_data(item)
        raise ValueError(f"ConvertToImage: no array-bearing field in record (keys: {list(record)})")

    def _warn_if_it_desyncs_boxes(self, record: Record, before: Tuple[int, int], after: Tuple[int, int]) -> None:
        """Warn ONCE when this op resized the pixels of a record whose boxes describe them.

        This op resizes the IMAGE and nothing else, which is correct for what it is — but a
        record carrying a :class:`~recordstream.Boxes` states its boxes in a raster, and moving
        the pixels out from under them leaves the two disagreeing with no error of its own: every
        shape stays valid and only the coordinates become wrong. Downstream that surfaces as a
        model quietly training against misplaced targets, which is the expensive way to find out.

        It is a WARNING and not an error because this op cannot know what the boxes describe — a
        record may legitimately carry boxes belonging to a different key than the field being
        rendered — so the condition is likely, not certain. It fires once per op instance: the
        message is about the CONFIGURATION, so a second copy per record only buries it.
        """
        if self._warned_about_boxes or before == after:
            return
        keys = [key for key, value in record.items() if isinstance(value, Boxes)]
        if not keys:
            return
        self._warned_about_boxes = True
        logger.warning(
            f"ConvertToImage resized {before} -> {after} (H, W) on a record whose {keys} "
            f"carries detection boxes — this op moves PIXELS ONLY, so those boxes now describe "
            f"a raster that no longer exists. Use recordstream.ops.target.ResizeDetection, which "
            f"moves the image and its boxes in one coupled step. (Warned once per op.)"
        )

    def _sized(self, rgb: np.ndarray) -> np.ndarray:
        """``rgb`` at the size ``width`` / ``height`` ask for (see the class docstring for the table)."""
        height_px, width_px = rgb.shape[:2]
        width, height = self.width, self.height
        if width is None and height is None:
            return rgb
        if not ((width or 0) > 0 or (height or 0) > 0):
            return _bound_longest_side(rgb, self.max_size)
        if width is not None and width > 0 and height is None:
            target = (width, height_px)
        elif height is not None and height > 0 and width is None:
            target = (width_px, height)
        elif width is not None and width > 0 and height is not None and height > 0:
            target = (width, height)
        elif width is not None and width > 0:  # height 0: follows the width
            target = (width, max(1, int(round(height_px * width / width_px))))
        else:  # width 0: follows the height
            assert height is not None
            target = (max(1, int(round(width_px * height / height_px))), height)
        return np.array(Image.fromarray(rgb).resize(target, resample=Image.Resampling.BILINEAR))

    def __call__(self, record: Record) -> Record:
        rgb = _render_rgb(self._find_source(record), self.colormap, self.vmin, self.vmax)
        if self.flip_vertical:
            rgb = rgb[::-1, :, :]
        out_arr = self._sized(rgb)
        self._warn_if_it_desyncs_boxes(record, rgb.shape[:2], out_arr.shape[:2])
        return {**record, self.output: ImageItem(out_arr, layout="HWC")}


@configurable(category="op", group="image")
class ConvertToMask(Transform):
    """A mask-bearing field → a :class:`~recordstream.Mask` item of per-pixel class ids.

    The segmentation counterpart of :class:`ConvertToImage`, and the same shape of op: it reads
    ONE field and writes a differently-typed item under ``output``, leaving every other key
    untouched. A segmentation dataset ships its target as a greyscale/paletted PNG whose pixel
    values ARE the class ids (the Oxford-IIIT Pet trimap, Cityscapes label ids, a VOC
    segmentation map); this turns that payload into the ``int64`` ``[H, W]`` array every
    per-pixel loss expects.

    **It converts and nothing else** — deliberately, because recordstream already owns the rest:

    * **remapping** the ids (1-based trimap → 0-based class ids, a Cityscapes id → trainId
      table) is :class:`~recordstream.ops.formula.FormulaOp` over this op's ``output``
      (``formula: a - 1``) or :class:`~recordstream.ops.target.EncodeTarget`;
    * **resizing / augmenting** it *together with the image* is a bare albumentations transform
      dropped into the same ops list — the engine's op-family dispatch hands it the ``image``
      and ``mask`` keys in ONE call, so a single joint draw moves both and the ``Mask`` type
      survives the round trip. That is why ``output`` defaults to ``"mask"``: it is
      albumentations' own key vocabulary, so the very next op in the chain finds it.

    ``int64`` is not a knob: a class-id mask is integer by definition, and it is the dtype
    ``torch.nn.CrossEntropyLoss`` requires (it rejects int32 with *"expected target dtype to be
    Long or Byte, but got Int"*). A library that casts on the way past — albumentations returns
    int32 — is corrected at the model boundary by ``batch_tensor(..., dtype=...)``, where the
    caller names the contract.

    Args:
        field: Name of the source field to read; blank (default) picks the first array/PIL-bearing item.
        output: Name of the key the ``Mask`` item is written to (added if new); defaults to ``mask``.
    """

    handles = (NDArrayItem,)
    consumes = (NDArrayItem,)
    produces = (MaskItem,)

    def __init__(self, field: str = "", output: str = "mask") -> None:
        # Partial / zero-arg: store config only. A missing/unusable field is reported at call time.
        super().__init__()
        self.field = field
        self.output = output

    def _find_source(self, record: Record) -> Any:
        """Resolve the payload to convert (``self.field``, else the first array/PIL-bearing item).

        The "array or PIL" rule is :class:`~recordstream.ops.torch.ToTensor`'s, not a third
        spelling: a mask arrives either already decoded (an ndarray) or as the PIL image a
        source handed over, and both are equally normal.

        Unwrapping goes through :func:`~recordstream.item_value` rather than
        :func:`~recordstream.item_data`, and the difference is load-bearing here: a source that
        does not know a column is a mask hands it over as a :class:`~recordstream.Label` (this
        is what ``HuggingFaceSource`` does for every metadata column), whose payload slot is
        ``value``, not ``data`` — ``item_data`` would return the ``Label`` itself and the PIL
        image inside it would never be found.
        """
        if self.field:
            if self.field not in record:
                raise ValueError(f"ConvertToMask: field {self.field!r} not in record (keys: {list(record)})")
            return item_value(record[self.field])
        for _key, item in record.items():
            data = item_value(item)
            if isinstance(data, np.ndarray) or is_torch_tensor(data) or hasattr(data, "convert"):
                return data
        raise ValueError(f"ConvertToMask: no array/PIL-bearing field in record (keys: {list(record)})")

    def __call__(self, record: Record) -> Record:
        value = self._find_source(record)
        if hasattr(value, "convert"):  # a PIL image — an L / P mode plane is already the id map
            value = np.asarray(value)
        elif is_torch_tensor(value):
            value = value.detach().cpu().numpy()
        arr = np.asarray(value)
        # Squeeze SINGLETON axes only, so a mask stored as [H, W, 1] or [1, H, W] lands as
        # [H, W]. An RGB-encoded mask is deliberately NOT collapsed: picking one of three
        # channels (or looking up a palette) is a decision this op must not make silently.
        if arr.ndim > 2:
            arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise ValueError(
                f"ConvertToMask: expected a 2-D [H, W] class-id map, got shape {tuple(np.shape(value))}. "
                "An RGB-encoded mask needs a channel/palette decode first (e.g. select_channel)."
            )
        return {**record, self.output: MaskItem(arr.astype(np.int64))}


@configurable(category="op", group="image")
class PadImage(Transform):
    """Pad a picture to a fixed size with one value — rows added at the bottom, columns at the right.

    A picture made of a capture shorter than the picture's time span is padded where the capture ENDS: the added rows
    are a constant (``0``: black), so a detector sees exactly where the recording stops, and nothing the picture holds
    is stretched or moved. Its boxes (``Boxes``, absolute pixels from the top-left corner) and their outlines stay
    where they were; only their ``canvas`` — the raster they are stated in — becomes the new size, which a writer
    normalizes them by. A picture already larger than the size is REFUSED, never cut: cutting is a crop's job.

    Run it AFTER the step that makes the boxes, so they are projected onto the picture's own rows.

    Args:
        height: The picture's height after the pad, in pixels; 0 keeps the height.
        width: The picture's width after the pad, in pixels; 0 keeps the width.
        value: The value of every added pixel, in the picture's own scale (0 is black for uint8 and [0, 1] pictures).
        input_key: Record key of the picture (an ``Image`` or an array, HWC or 2-D).
        target_key: Record key of its ``Boxes``; a record without one is padded alone.
    """

    handles = (ImageItem,)

    def __init__(
        self,
        height: int = 0,
        width: int = 0,
        value: float = 0.0,
        input_key: str = "image",
        target_key: str = "target",
    ) -> None:
        super().__init__()
        if int(height) < 0 or int(width) < 0:
            raise ValueError(
                f"PadImage: height and width are sizes in pixels (0 keeps an axis); got {height} x {width}"
            )
        self.height = int(height)
        self.width = int(width)
        self.value = float(value)
        self.input_key = str(input_key)
        self.target_key = str(target_key)

    def __call__(self, record: Record) -> Record:
        if self.input_key not in record:
            raise ValueError(f"PadImage: no {self.input_key!r} in the record (keys: {list(record)})")
        item = record[self.input_key]
        if isinstance(item, ImageItem) and getattr(item, "layout", "HWC") == "CHW":
            raise ValueError("PadImage: a CHW picture — pad it before it is tensorized (HWC or 2-D)")
        pixels = np.asarray(item_data(item))
        rows, columns = int(pixels.shape[0]), int(pixels.shape[1])
        height = self.height or rows
        width = self.width or columns
        if rows > height or columns > width:
            raise ValueError(
                f"PadImage: the picture at {self.input_key!r} is {rows} x {columns} (height x width), larger than the "
                f"{height} x {width} it is padded to — a pad never cuts"
            )
        out = dict(record)
        if (rows, columns) != (height, width):
            padded = np.full((height, width) + pixels.shape[2:], self.value, dtype=pixels.dtype)
            padded[:rows, :columns] = pixels
            out[self.input_key] = with_data(item, padded) if isinstance(item, NDArrayItem) else padded
        target = record.get(self.target_key)
        if isinstance(target, Boxes):
            out[self.target_key] = replace(target, canvas=(height, width))
        return out


#: How :class:`StitchImages` lays its panels out.
StitchLayout = Literal["row", "column", "grid"]
STITCH_LAYOUTS: Tuple[str, ...] = get_args(StitchLayout)


def _panel_rgb(value: Any, key: str) -> np.ndarray:
    """An ``Image`` item's pixels as ``(H, W, 3)`` uint8 RGB — never rescaled (a grey panel stays its own grey)."""
    if not isinstance(value, ImageItem):
        raise ValueError(f"StitchImages: field {key!r} is {type(value).__name__}, not an Image")
    pixels = np.asarray(value)
    if getattr(value, "layout", "HWC") == "CHW" and pixels.ndim == 3:
        pixels = np.transpose(pixels, (1, 2, 0))
    if pixels.dtype != np.uint8:
        pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    if pixels.shape[2] == 1:
        pixels = np.repeat(pixels, 3, axis=2)
    return np.ascontiguousarray(pixels[..., :3])


@configurable(category="op", group="image")
class StitchImages(Transform):
    """Several ``Image`` entries of a record → ONE ``Image``: in a row, a column or a grid.

    Each panel keeps its own pixels — never resampled. The panels are laid out in ``fields`` order, a row as tall as its
    tallest panel and a column as wide as its widest, a smaller panel in its cell's top-left corner on ``background``,
    ``gap`` pixels between cells.
    ``grid`` is rows of ⌈√n⌉ cells filled row by row. With ``titles``, each panel gets a strip above it holding its
    name. A field the record lacks is left out; a record holding none of them passes through without ``output``.

    Args:
        fields: The record keys of the pictures, in the order they are laid out; required to run.
        layout: ``row`` (side by side), ``column`` (top to bottom) or ``grid`` (rows of ⌈√n⌉ cells).
        titles: One name per field, drawn in a strip above its panel; ``None`` (default) draws no strips.
        gap: Pixels of background between two panels.
        background: The colour of the gaps and of what a smaller panel leaves of its cell (a PIL colour name).
        title_color: The colour of the titles' lettering (a PIL colour name).
        font_size: The titles' size in points.
        output: Record key the stitched ``Image`` is written to (added if new).
    """

    handles = (ImageItem,)
    consumes = (ImageItem,)
    produces = (ImageItem,)

    def __init__(
        self,
        fields: Optional[List[str]] = None,
        layout: StitchLayout = "row",
        titles: Optional[List[str]] = None,
        gap: int = 4,
        background: str = "black",
        title_color: str = "white",
        font_size: int = 14,
        output: str = "image",
    ) -> None:
        super().__init__()
        self.fields = None if fields is None else [str(field) for field in fields]
        self.layout: StitchLayout = layout
        self.titles = None if titles is None else [str(title) for title in titles]
        self.gap = int(gap)
        self.background = background
        self.title_color = title_color
        self.font_size = int(font_size)
        self.output = output

    def _check(self) -> List[str]:
        """The fields to lay out — every setting refused here, when the op first runs (built as ``Cls()``)."""
        if not self.fields:
            raise ValueError("StitchImages: fields is empty — name the record entries holding the pictures")
        if self.gap < 0:
            raise ValueError(f"StitchImages: gap must be 0 or more; got {self.gap}")
        if self.titles is not None and len(self.titles) != len(self.fields):
            raise ValueError(
                f"StitchImages: {len(self.titles)} title(s) for {len(self.fields)} field(s) — give one per field"
            )
        return self.fields

    def _titled(self, pixels: np.ndarray, title: str) -> np.ndarray:
        """``pixels`` under a strip holding ``title``, as wide as the panel."""
        strip = draw_text(
            title,
            width=pixels.shape[1],
            height=self.font_size + 6,
            font_size=self.font_size,
            color=self.title_color,
            background=self.background,
            margin=3,
            wrap=False,
        )
        return np.concatenate([strip, pixels], axis=0)

    def __call__(self, record: Record) -> Record:
        fields = self._check()
        panels: List[np.ndarray] = []
        for position, key in enumerate(fields):
            if key not in record:
                continue
            pixels = _panel_rgb(record[key], key)
            panels.append(self._titled(pixels, self.titles[position]) if self.titles is not None else pixels)
        if not panels:
            return record
        columns = {"row": len(panels), "column": 1}.get(self.layout) or math.ceil(math.sqrt(len(panels)))
        rows = math.ceil(len(panels) / columns)
        # A row is as tall as its tallest panel, a column as wide as its widest.
        heights = [max(panel.shape[0] for panel in panels[row * columns : (row + 1) * columns]) for row in range(rows)]
        widths = [max(panel.shape[1] for panel in panels[column::columns]) for column in range(columns)]
        tops = [sum(heights[:row]) + row * self.gap for row in range(rows)]
        lefts = [sum(widths[:column]) + column * self.gap for column in range(columns)]
        canvas = np.empty((sum(heights) + (rows - 1) * self.gap, sum(widths) + (columns - 1) * self.gap, 3), np.uint8)
        canvas[...] = Image.new("RGB", (1, 1), self.background).getpixel((0, 0))
        for number, panel in enumerate(panels):
            top, left = tops[number // columns], lefts[number % columns]
            canvas[top : top + panel.shape[0], left : left + panel.shape[1]] = panel
        return {**record, self.output: ImageItem(canvas, layout="HWC")}


@configurable(category="op", group="image")
class CutBoxes:
    """One record per box, holding the picture the box lies on cut to the box: a box's own picture.

    The parts of a set of boxes as :mod:`recordstream.parts` makes them — what ``Boxes``' own part graph
    (``graphs/box.yaml``) runs. The records are :class:`~recordstream.ops.structure.BoxesToRecords`' — each named
    ``<the picture's id>@<boxes>.<place>``, holding its one-row box and the two ids — and each is given the pixels its
    box covers. Which picture a set lies on, and where, is :func:`~recordstream.describe.describe_record`'s one rule
    (a stated ``canvas`` on the first picture of that size, else on the default picture, stretched over it); a box
    covers the cells its place falls in, half-open, as :meth:`~recordstream.payloads.Raster.outlined` draws it —
    every pixel it touches. The picture is the one renderer's raster of it (``describe.raster_of``: a colour picture
    as ``(H, W, 3)``, a plane of values as it is), cut and kept as an ``Image``; the record's box is then stated on its
    cut picture (its place in the picture's pixels moved by the cut, ``canvas`` the cut's size), so it lies where it
    is drawn.

    A box whose cells all lie outside the picture, or whose place is no number, keeps its record without a picture;
    a set lying on no picture gives records without one. An EXPANDING op: a record without boxes gives no record,
    and the record must carry its id.

    Args:
        boxes: The record entry holding the boxes (a ``Boxes``).
        picture: The entry holding the record's default picture — where a set of boxes stating no picture's size
            lies.
        output: The entry a box's record holds its cut picture under.
        frame: The name of the frame the cut picture is in. When set, the mapping from the picture as stored is
            written into the box's record's ``frames`` entry (``recordstream.frames``). Blank (default) writes none.
    """

    EXPANDS = True

    def __init__(self, boxes: str = "target", picture: str = "image", output: str = "image", frame: str = "") -> None:
        self.boxes = boxes
        self.picture = picture
        self.output = output
        self.frame = frame

    def __call__(self, record: Record) -> List[Record]:
        from recordstream.describe import describe_record, raster_of
        from recordstream.frames import add_step
        from recordstream.ops.structure import BoxesToRecords
        from recordstream.views import _overlay

        if self.boxes not in record:
            raise ValueError(f"CutBoxes: record has no field {self.boxes!r} (fields: {sorted(record)})")
        found = record[self.boxes]
        if not isinstance(found, Boxes):
            raise ValueError(f"CutBoxes: {self.boxes!r} holds a {type(found).__name__}, not a Boxes")
        made = BoxesToRecords(boxes=self.boxes)(record)
        where = describe_record(record, picture=self.picture)[self.boxes]
        pixels = raster_of(record[where.frame]) if where.frame is not None else None
        if not made or pixels is None:
            return made
        size = (int(pixels.shape[0]), int(pixels.shape[1]))
        stated = where.canvas or size
        placed = _overlay(self.boxes, found, stated, size).placed()
        cut: List[Record] = []
        for child, box in zip(made, placed):
            if np.isfinite(box).all():
                # the cells the box covers, as Raster.outlined reads them: the first its leading edge falls in, up to
                # the last before its trailing edge — every pixel it touches, a box narrower than a pixel the one
                left, top = math.floor(min(box[0], box[2])), math.floor(min(box[1], box[3]))
                right = max(left + 1, math.ceil(max(box[0], box[2])))
                bottom = max(top + 1, math.ceil(max(box[1], box[3])))
                x0, y0, x1, y1 = max(left, 0), max(top, 0), min(right, size[1]), min(bottom, size[0])
                if x1 > x0 and y1 > y0:
                    # the box is stated on its own cut picture: placed in the picture's pixels, moved by the cut
                    moved = np.array([[box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0]], dtype=np.float64)
                    child = {
                        **child,
                        self.output: ImageItem(np.ascontiguousarray(pixels[y0:y1, x0:x1])),
                        "box": replace(child["box"], boxes=moved, canvas=(y1 - y0, x1 - x0)),
                    }
                    if self.frame:
                        child = add_step(child, self.frame, (1.0, 1.0, float(-x0), float(-y0)))
            cut.append(child)
        return cut


__all__ = [
    "Colormap",
    "COLORMAPS",
    "StitchImages",
    "StitchLayout",
    "STITCH_LAYOUTS",
    "ConvertMode",
    "ImageMode",
    "IMAGE_MODES",
    "ConvertToImage",
    "ConvertToMask",
    "CutBoxes",
    "PadImage",
    "normalize_to_uint8",
    "value_to_image",
    "record_to_image",
    "select_channel",
    "channel_count",
    "array_histogram",
    "confusion_matrix_payload",
    "confusion_matrices_payload",
    "draw_text",
    "TextPosition",
    "TEXT_POSITIONS",
]
