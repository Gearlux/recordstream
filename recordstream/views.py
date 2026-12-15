"""Drawing views — a record's entry as a payload a viewer draws.

A drawing view reads a record and answers with a payload (:mod:`recordstream.payloads`): what is drawn, before it is
coloured. (A *view source* — a split, a range, a filter — is another thing: it shows part of a dataset.)

:class:`ImageView` draws a record's picture as a :class:`~recordstream.payloads.Raster`: the pixels or values of
one entry, their axes in the stored picture's pixels, their range, and every set of boxes lying on that picture
(:func:`recordstream.describe.describe_record` says which). One ``render`` serves every size: the whole picture, or
one bounded to a thumbnail's or a preview's longest side.

The pixels are the one renderer's. ``render(record).rgb(colormap)`` is byte for byte
``value_to_image(value, colormap=colormap, max_size=0)``, with three differences, each on purpose:

* an ``Image`` declaring ``CHW`` is read planes first, whatever its shape suggests;
* a plane larger than ``size`` is made smaller BEFORE it is coloured — values are averaged as values, and the
  range stays the whole picture's — where the renderer colours first;
* a value with no raster (text, a vector, complex numbers) is refused, where the renderer draws its ``repr``.

Which view draws a record, and which plot graphs it has, is :func:`views_of`'s one order: the graph's own view, the
record's picture, the view of the dataset a version reads, the drawing its item types declare
(:data:`DRAWING_ATTRIBUTE`, :data:`PLOTS_ATTRIBUTE`), the first view :func:`views_for` offers.
"""

import io
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape

import numpy as np
from confluid import configurable
from loggair import get_logger
from PIL import Image as PILImage

from recordstream._compat import is_torch_tensor
from recordstream.describe import DEFAULT_PICTURE, Field, default_picture, describe_record, offered, raster_of
from recordstream.exceptions import RecordstreamError
from recordstream.frames import IDENTITY, FrameMap
from recordstream.items import Boxes, Mask, Record, is_class_id, is_item
from recordstream.ops.image import Colormap
from recordstream.parts import _beside, _defining
from recordstream.payloads import Axis, Overlay, Raster, RasterKind, label_key

logger = get_logger(__name__)

#: A set of boxes' per-box lists, named for ONE box (``Boxes`` names its lists in the plural).
_ONE_BOX = {"labels": "label", "scores": "score"}
#: The fields of a set of boxes that say something of the whole set, or are the geometry itself: never a column.
_NOT_A_COLUMN = ("boxes", "canvas", "extras", "classes")


#: The name of the layer that is the drawing itself, and its kind, in a drawing's :func:`layers`.
PICTURE_LAYER = "picture"
PICTURE_KIND = "base"

#: A part of a picture: ``(x0, y0, x1, y1)`` in the stored picture's pixels, x rightward, y downward.
Extent = Tuple[float, float, float, float]
#: How large a raster may be: its longest side (a number), or exactly ``(width, height)`` cells.
Size = Union[int, Tuple[int, int]]


class ViewError(RecordstreamError, ValueError):
    """A drawing view was asked for something it cannot draw; the message names the entry and why."""


def _numpy(held: Any) -> np.ndarray:  # a list, an array or a tensor
    return held.detach().cpu().numpy() if is_torch_tensor(held) else np.asarray(held)


def _per_box(held: Any, count: int) -> Optional[List[Any]]:  # a field or an extra of a set of boxes
    """``held`` as one value per box — ``None`` for something of the whole set (text, a pair, a mapping) and for a
    list of another length than the boxes."""
    if held is None or isinstance(held, (str, bytes, tuple, Mapping)):
        return None
    if isinstance(held, list):
        column = [cell.item() if getattr(cell, "ndim", None) == 0 else cell for cell in held]
    else:
        try:
            array = _numpy(held)
        except Exception:  # noqa: BLE001 - not a list of values: not a column
            return None
        if array.ndim == 0:
            return None
        column = array.tolist() if array.ndim == 1 else list(array)
    return column if len(column) == count else None


def _named(label: Any, classes: List[Any]) -> Any:  # a class id, a class name, or whatever the set holds
    """A class id as its name where ``classes`` reaches it; anything else as it is."""
    return classes[int(label)] if is_class_id(label) and 0 <= int(label) < len(classes) else label


def _columns(boxes: Boxes, count: int) -> Dict[str, List[Any]]:
    """What each of ``count`` boxes carries: every field and every extra holding one value per box."""
    columns: Dict[str, List[Any]] = {}
    for held in dataclass_fields(boxes):
        column = None if held.name in _NOT_A_COLUMN else _per_box(getattr(boxes, held.name), count)
        if column is not None:
            columns[_ONE_BOX.get(held.name, held.name)] = column
    extras = boxes.extras if isinstance(boxes.extras, Mapping) else {}
    for key, extra in extras.items():
        column = _per_box(extra, count)
        if column is not None and str(key) not in columns:
            columns[str(key)] = column
    if "label" in columns and boxes.classes:
        columns["label"] = [_named(label, list(boxes.classes)) for label in columns["label"]]
    return columns


def _overlay(name: str, boxes: Boxes, canvas: Tuple[int, int], size: Tuple[int, int]) -> Overlay:
    """The set ``boxes`` (entry ``name``, stated in ``canvas``) lying on a picture of ``size``, both ``(H, W)``."""
    stated = np.asarray(_numpy(boxes.boxes), dtype=np.float64).reshape(-1, 4)
    into: FrameMap = IDENTITY if canvas == size else (size[1] / canvas[1], size[0] / canvas[0], 0.0, 0.0)
    classes = list(boxes.classes) if boxes.classes else None
    return Overlay(
        name=name, boxes=stated, canvas=canvas, into=into, columns=_columns(boxes, len(stated)), classes=classes
    )


def _extremes(plane: np.ndarray) -> Tuple[float, float]:
    """The lowest and highest finite value of ``plane`` — ``(0.0, 0.0)`` for one holding none."""
    finite = plane
    if plane.dtype.kind == "f":
        known = np.isfinite(plane)
        if not known.all():  # the usual plane is finite throughout: it is read where it lies, never copied
            finite = plane[known]
    return (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)


def _whole(size: Any) -> bool:  # whatever a caller handed in as a size
    return isinstance(size, (int, np.integer)) and not isinstance(size, bool)


def _checked_size(size: Any) -> Optional[Size]:  # whatever a caller handed in as a size
    """``size`` as the longest side or ``(width, height)`` — refused in words when it is neither."""
    if size is None:
        return None
    if _whole(size):
        if size < 1:
            raise ViewError(f"size must be 1 or more, got {size}")
        return int(size)
    if isinstance(size, (tuple, list)) and len(size) == 2 and all(_whole(side) and side >= 1 for side in size):
        return int(size[0]), int(size[1])
    raise ViewError(f"size is the longest side (a number) or (width, height), each 1 or more — got {size!r}")


def _checked_extent(extent: Any, stored: Tuple[int, int]) -> Extent:  # whatever a caller handed in as an extent
    """``extent`` as four numbers inside a picture of ``stored`` (H, W) — refused in words otherwise."""
    said = tuple(extent) if isinstance(extent, (tuple, list)) else extent
    try:
        x0, y0, x1, y1 = (float(edge) for edge in extent)
    except (TypeError, ValueError):
        raise ViewError(f"an extent is (x0, y0, x1, y1) in the picture's pixels, got {said!r}") from None
    if not all(np.isfinite(edge) for edge in (x0, y0, x1, y1)):
        raise ViewError(f"an extent is (x0, y0, x1, y1) in the picture's pixels, got {said!r}")
    if x1 <= x0 or y1 <= y0:
        raise ViewError(f"the extent {said!r} has no area — x1 lies right of x0 and y1 below y0")
    height, width = stored
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise ViewError(
            f"the extent {said!r} reaches outside the picture, which is {width} wide and {height} high — ask for "
            f"the part inside (0, 0, {width}, {height})"
        )
    return x0, y0, x1, y1


def _cells_of(extent: Extent, size: Optional[Size]) -> Tuple[int, int]:
    """How many cells, ``(width, height)``, the part ``extent`` is drawn in: exactly ``size`` when it is a pair;
    else the part's own pixels, its longest side brought down to ``size`` when it is longer — never enlarged."""
    if isinstance(size, tuple):
        return size
    x0, y0, x1, y1 = extent
    wide, high = x1 - x0, y1 - y0
    own = (max(1, round(wide)), max(1, round(high)))
    if size is None or max(own) <= size:
        return own
    if wide >= high:
        return size, max(1, int(high * size / wide))
    return max(1, int(wide * size / high)), size


def _mask_overlay(name: str, mask: Mask, stored: Tuple[int, int], extent: Extent, grid: Tuple[int, int]) -> Overlay:
    """The mask ``mask`` (entry ``name``) lying on a picture of ``stored`` (H, W), as the cells under a raster of
    ``grid`` (H, W) cells covering ``extent``: each raster cell takes the mask cell under its CENTRE — nearest
    neighbour, never a mix of two class ids. Its rows are the classes the WHOLE mask holds, with their share."""
    ids = np.asarray(mask).astype(np.int64, copy=False)
    rows, cols = ids.shape
    x0, y0, x1, y1 = extent
    xs = x0 + (np.arange(grid[1]) + 0.5) * (x1 - x0) / grid[1]
    ys = y0 + (np.arange(grid[0]) + 0.5) * (y1 - y0) / grid[0]
    col = np.clip(np.floor(xs / stored[1] * cols).astype(np.int64), 0, cols - 1)
    row = np.clip(np.floor(ys / stored[0] * rows).astype(np.int64), 0, rows - 1)
    classes = None if mask.classes is None else list(mask.classes)
    held = np.bincount(ids[ids >= 0].ravel())
    values = [int(value) for value in np.flatnonzero(held)]
    columns: Dict[str, List[Any]] = {
        "value": values,
        "label": [value if classes is None else _named(value, classes) for value in values],
        "share": [float(held[value]) / float(ids.size) for value in values],
    }
    canvas = (int(rows), int(cols))
    into: FrameMap = IDENTITY if canvas == stored else (stored[1] / cols, stored[0] / rows, 0.0, 0.0)
    return Overlay(
        name=name,
        boxes=np.zeros((0, 4), dtype=np.float64),
        canvas=canvas,
        into=into,
        columns=columns,
        kind="mask",
        cells=ids[row[:, None], col[None, :]],
        classes=classes,
    )


def _bounded(data: np.ndarray, size: int, ends: Optional[Tuple[float, float]]) -> np.ndarray:
    """``data`` with its longest side at most ``size``, its shape kept — never enlarged. Values (``ends``: their
    range) are made smaller as values, a cell that is not finite read as the nearest end; pictures as pictures."""
    height, width = data.shape[:2]
    longest = max(height, width)
    if longest <= size:
        return data
    scale = size / longest
    target = (max(1, int(width * scale)), max(1, int(height * scale)))
    if ends is not None and data.dtype == np.float32:
        low, high = ends
        folded = np.nan_to_num(data, nan=low, posinf=high, neginf=low)
        return np.asarray(PILImage.fromarray(folded).resize(target, PILImage.Resampling.BILINEAR), dtype=np.float32)
    return np.asarray(PILImage.fromarray(data).resize(target, PILImage.Resampling.BILINEAR), dtype=np.uint8)


def _said(value: Any) -> str:  # any record value
    """``value`` in a refusal: its type, and an array's shape and element type."""
    shape, dtype = getattr(value, "shape", None), getattr(value, "dtype", None)
    if shape is None or dtype is None:
        return type(value).__name__
    return f"{type(value).__name__}, shape {tuple(shape)}, {str(dtype).rpartition('.')[2]}"


@dataclass
class HeldPicture:
    """One record's picture, read once so that many parts of it can be drawn: what :meth:`ImageView.held` answers.

    :meth:`render` answers exactly what :meth:`ImageView.render` answers for the same record, size and extent —
    ``ImageView.render`` IS this, held and dropped in one call. Held, what a part of the WHOLE picture costs is paid
    once: the plane's range is read when the picture is held, and the picture is put in the resize's own form on the
    first part asked and kept (four bytes a pixel for a colour picture or a plane of values; a grey picture's form
    shares its memory). Hold it while the record's arrays stay as they are — a part drawn after they changed may
    show them as they were.
    """

    record: Record
    name: str  # the entry drawn
    data: np.ndarray  # its raster as the view draws it: values as float32, a picture as it is
    kind: RasterKind
    ends: Optional[Tuple[float, float]]  # a plane's range; a picture in colour has none
    fields: Dict[str, Field]  # describe_record's answer: where each set of boxes and mask lies
    _resampled: Optional[PILImage.Image] = dataclass_field(default=None, init=False, repr=False)

    def render(self, *, size: Optional[Size] = None, extent: Optional[Extent] = None) -> Raster:
        """The picture, or a part of it — as :meth:`ImageView.render` documents ``size`` and ``extent``."""
        size = _checked_size(size)
        stored = (int(self.data.shape[0]), int(self.data.shape[1]))
        values = self.ends if self.kind == "values" else None
        part: Extent = (0.0, 0.0, float(stored[1]), float(stored[0]))
        if extent is not None:
            part = _checked_extent(extent, stored)
        data = self.data
        if extent is not None or isinstance(size, tuple):  # a part, or an exact number of cells: a tile
            data = self._part(part, _cells_of(part, size))
        elif size is not None:
            data = _bounded(data, size, values)
        grid = (int(data.shape[0]), int(data.shape[1]))
        overlays: List[Overlay] = []
        for key, value in self.record.items():
            if self.fields[key].frame != self.name:
                continue
            if isinstance(value, Boxes):
                overlays.append(_overlay(key, value, self.fields[key].canvas or stored, stored))
            elif isinstance(value, Mask):
                overlays.append(_mask_overlay(key, value, stored, part, grid))
        return Raster(
            data=data,
            kind=self.kind,
            x=Axis(label="x", unit="px", start=part[0], step=(part[2] - part[0]) / grid[1]),
            y=Axis(label="y", unit="px", start=part[1], step=(part[3] - part[1]) / grid[0]),
            low=None if self.ends is None else self.ends[0],
            high=None if self.ends is None else self.ends[1],
            overlays=overlays,
        )

    def _part(self, extent: Extent, cells: Tuple[int, int]) -> np.ndarray:
        """The part ``extent`` in ``cells`` (width, height): the WHOLE picture resampled over that part, in one
        resize, so the cells at a part's edge read the pixels beyond it and neighbouring parts meet without a seam.
        Values are resampled as values, a cell that is not finite read as the nearest end. A part on whole pixels
        asked at its own size is cut out as it is."""
        x0, y0, x1, y1 = extent
        on_pixels = all(float(edge).is_integer() for edge in extent)
        if on_pixels and cells == (int(x1 - x0), int(y1 - y0)):
            return self.data[int(y0) : int(y1), int(x0) : int(x1)]
        if self._resampled is None:  # the first part asked: the picture in the resize's own form, kept
            source = self.data
            if self.kind == "values" and self.ends is not None and not np.isfinite(source).all():
                low, high = self.ends
                source = np.nan_to_num(source, nan=low, posinf=high, neginf=low)
            self._resampled = PILImage.fromarray(np.ascontiguousarray(source))
        made = self._resampled.resize(cells, PILImage.Resampling.BILINEAR, box=extent)
        return np.asarray(made, dtype=self.data.dtype)


#: The discovery category a drawing view is registered under (``@configurable(category=VIEW_CATEGORY)``).
VIEW_CATEGORY = "view"


class View:
    """A drawing view: one entry of a record in, a payload out.

    A view says which entries it draws (:meth:`draws`, asked of an entry's :class:`~recordstream.describe.Field`)
    and draws one (:meth:`render`). Its settings are its constructor parameters, so a form and a config read them as
    any class's. Register one with ``@configurable(category="view")`` and :func:`views_for` offers it for every
    entry it draws — in this package and in any package that ships its own.

    Args:
        entry: The record entry to draw.
        colormap: The colormap a plane of values it draws is coloured in: what draws its payload asks
            ``render(record).rgb(view.colormap)``. A picture in colour is its own pixels.
    """

    #: What a graph's drawing wires a view as: into a contract's ``View`` slot (``optional: {view: View}``).
    sockets: ClassVar[Dict[str, str]] = {"object": "View"}

    def __init__(self, entry: str = "", colormap: Colormap = "viridis") -> None:
        self.entry = entry
        self.colormap = colormap

    @classmethod
    def draws(cls, field: Field) -> bool:
        """Whether this view draws an entry described by ``field``."""
        return False

    def render(self, record: Record, *, size: Optional[Size] = None) -> Raster:
        """The entry of ``record`` as a payload.

        Args:
            record: The record; a view leaves it as it is.
            size: The longest side the payload may have, in cells, or exactly ``(width, height)`` cells; ``None``
                keeps every cell.
        """
        raise NotImplementedError(
            f"{type(self).__name__} draws nothing itself — a drawing view implements render(record, size=)"
        )


@configurable(category=VIEW_CATEGORY)
class ImageView(View):
    """A record's picture as a :class:`~recordstream.payloads.Raster`, with the boxes lying on it.

    Args:
        entry: The record entry to draw; blank (default) draws the record's default picture.
        picture: The entry holding the record's default picture — the one drawn when ``entry`` is blank, and
            where a set of boxes stating no picture's size lies. A record without it takes its first ``Image``.
        colormap: The colormap a picture of one plane is coloured in.
    """

    def __init__(self, entry: str = "", picture: str = DEFAULT_PICTURE, colormap: Colormap = "viridis") -> None:
        super().__init__(entry=entry, colormap=colormap)
        self.picture = picture

    @classmethod
    def draws(cls, field: Field) -> bool:
        """Every entry that has a raster: an array of numbers with two dimensions, or three holding its planes."""
        return field.raster is not None

    def render(self, record: Record, *, size: Optional[Size] = None, extent: Optional[Extent] = None) -> Raster:
        """The picture of ``record``, or a part of it: its raster before it is coloured, and its overlays.

        A caller drawing many parts of one picture (a viewer's tiles) holds it instead — :meth:`held` — and asks each
        part of the held picture: the same answer, without reading the whole picture again for every part.

        Args:
            record: The record; it is left as it is, and the raster may share its memory.
            size: A number: the longest side the raster may have, in cells — a larger picture (or part) is made
                smaller, its shape kept; a smaller one is never enlarged. A pair ``(width, height)``: exactly that
                many cells, whatever the picture's size (a tile). ``None`` keeps every pixel.
            extent: The part to draw, ``(x0, y0, x1, y1)`` in the stored picture's pixels, x rightward, y
                downward; ``None`` draws the whole picture. A part reaching outside the picture is refused.
        """
        return self.held(record).render(size=size, extent=extent)

    def held(self, record: Record) -> HeldPicture:
        """The picture of ``record`` read once, to draw it — or many parts of it — with :meth:`HeldPicture.render`.

        The entry's raster and its plane's range are read here; nothing is resized until a part is asked.

        Args:
            record: The record; it is left as it is, and the held picture may share its memory.
        """
        entries = ", ".join(str(key) for key in record)
        name = self.entry or default_picture(record, self.picture)
        if name is None:
            raise ViewError(
                f"the record holds no picture: no entry {self.picture!r} with a raster and no Image — it has: {entries}"
            )
        if name not in record:
            raise ViewError(f"the record has no entry {name!r} — it has: {entries}")
        array = raster_of(record[name])
        if array is None:
            raise ViewError(
                f"the entry {name!r} ({_said(record[name])}) has no raster — a picture is drawn of an array of "
                "numbers with two dimensions, or three holding its planes"
            )
        kind: RasterKind = "picture"
        ends: Optional[Tuple[float, float]] = None
        data = array
        if array.ndim == 2:
            if array.dtype != np.uint8:  # measured numbers: kept as numbers
                kind, data = "values", array.astype(np.float32, copy=False)
            own = _extremes(data)
            stated = (getattr(record[name], "low", None), getattr(record[name], "high", None))
            ends = (
                own[0] if stated[0] is None else float(stated[0]),
                own[1] if stated[1] is None else float(stated[1]),
            )
        fields = describe_record(record, picture=self.picture)
        return HeldPicture(record=record, name=name, data=data, kind=kind, ends=ends, fields=fields)


@dataclass(frozen=True)
class Drawn:
    """A record drawn by a drawing view, as a PNG: what :func:`drawn_png` answers.

    Attributes:
        png: The PNG — coloured in the view's colormap, its masks tinted and its boxes outlined.
        raster: The payload it was coloured from: its axes, its range and EVERY overlay lying on it (those left off
            the PNG too, so a reader lists them as layers to switch back on).
    """

    png: bytes
    raster: Raster


def rendered(view: View, record: Record, size: Tuple[int, int]) -> Raster:
    """``record`` rendered by ``view`` for a reader that draws it ``size`` — ``(width, height)`` cells — the one rule
    every reader shares: a drawing whose two axes share a unit keeps its shape inside ``size`` (rendered again at its
    longest side); one in two units (hertz across, seconds down) has no shape of its own and fills ``size``.

    Args:
        view: The drawing view, built with its settings.
        record: The record; it is left as it is.
        size: The ``(width, height)`` the drawing may take, in cells.
    """
    raster = view.render(record, size=size)
    if raster.x.unit == raster.y.unit:
        raster = view.render(record, size=max(size))
    return raster


def drawn_png(
    view: View,
    record: Record,
    *,
    size: Tuple[int, int],
    shown: Optional[Callable[[Overlay], bool]] = None,
    picture: bool = True,
) -> Drawn:
    """``record`` drawn by ``view`` at ``size`` — ``(width, height)`` cells — as a PNG, in the steps every reader
    takes: ``render``, ``rgb(view.colormap)``, ``tinted``, ``outlined``. A drawing whose two axes share a unit keeps
    its shape inside ``size`` (drawn again at its longest side); one in two units (hertz across, seconds down) has no
    shape of its own and fills it.

    Args:
        view: The drawing view, built with its settings.
        record: The record; it is left as it is.
        size: The ``(width, height)`` the drawing may take, in cells.
        shown: Which overlays (sets of boxes, masks) are drawn on the PNG — asked of each; ``None`` draws every one.
            Each box is drawn in its type's colour among ALL the record's sets (``Raster.box_colours``), so a set
            left out changes no other's colours.
        picture: Whether the drawing itself lies under them; ``False`` draws the overlays shown on black, a picture
            of the same size — what lies on a spectrogram, without the spectrogram. A drawing with no overlay lying
            on it is always drawn with its picture (it is the one layer, and :func:`layers` lists no tick to switch
            it back).
    """
    from dataclasses import replace

    raster = rendered(view, record, size)
    drawn = replace(raster, overlays=[one for one in raster.overlays if shown is None or shown(one)])
    if not picture and raster.overlays:
        black = np.zeros((*raster.data.shape[:2], 3), dtype=np.uint8)
        drawn = replace(drawn, data=black, kind="picture", low=None, high=None)
    out = io.BytesIO()
    coloured = drawn.tinted(drawn.rgb(view.colormap))
    # in the whole drawing's colours: a layer left out changes no other's
    PILImage.fromarray(drawn.outlined(coloured, raster.box_colours())).save(out, format="PNG", compress_level=1)
    return Drawn(png=out.getvalue(), raster=raster)


#: The least a frame of a schematic is drawn wide or high, in drawing units: a hair, never nothing.
MIN_FRAME_PX: float = 2.0

_SI_PREFIXES = ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"))
_GREY = "#888888"
#: How wide a character of a schematic's text is taken to be, a share of its font size: a little wider than a
#: sans-serif digit, so a text laid out by it never needs more room than it is given.
_CHAR_EM = 0.6


def _text_width(text: str, font: float) -> float:
    """How wide ``text`` is taken to be at ``font`` (:data:`_CHAR_EM` a character)."""
    return len(text) * _CHAR_EM * font


def _label_lefts(
    centres: Sequence[float], widths: Sequence[float], low: float, high: float, space: float
) -> List[float]:
    """Where each label of a row begins: centred where asked, else moved just far enough that none comes nearer the
    next than ``space`` and all lie between ``low`` and ``high``."""
    lefts: List[float] = []
    edge = low
    for centre, width in zip(centres, widths):
        lefts.append(max(centre - width / 2, edge))
        edge = lefts[-1] + width + space
    edge = high
    for at in reversed(range(len(lefts))):
        lefts[at] = min(lefts[at], edge - widths[at])
        edge = lefts[at] - space
    return lefts


def span_text(value: float, unit: str) -> str:
    """A length as text: at most three significant digits, no trailing zeros.

    Any unit but ``px`` and none takes an SI prefix (``2.5 MHz``, ``3 ms``); ``px`` never does (``640 px``), and a
    value with no unit has no prefix and no space (``0.333``).
    """
    rounded = float(f"{value:.3g}")
    if unit == "":
        return f"{rounded:g}"
    if unit == "px" or rounded == 0:
        return f"{rounded:g} {unit}"
    factor, prefix = next(((f, p) for f, p in _SI_PREFIXES if abs(rounded) >= f), _SI_PREFIXES[-1])
    return f"{float(f'{rounded / factor:.3g}'):g} {prefix}{unit}"


def _box_places(raster: Raster) -> List[Any]:
    """Each set of boxes of ``raster`` as ``(name, placed, labels)``, ``placed`` in the raster's axes."""
    sets = []
    for overlay in raster.overlays:
        if overlay.kind != "boxes":
            continue
        placed = np.asarray(overlay.placed(), dtype=np.float64).reshape(-1, 4)
        column = overlay.columns.get("label")
        labels = [label_key(one) for one in column] if column is not None and len(column) == len(placed) else None
        sets.append((overlay.name, placed, labels or [None] * len(placed)))
    return sets


def same_frame_and_boxes(one: Raster, other: Raster) -> bool:
    """Whether two rasters have the same frame and the same boxes in it, whatever their values.

    True when both span the same extent and every set of boxes is placed alike (``np.allclose``).
    """
    if not np.allclose(one.extent(), other.extent()):
        return False
    sets, others = _box_places(one), _box_places(other)
    return len(sets) == len(others) and all(
        a[1].shape == b[1].shape and np.allclose(a[1], b[1]) for a, b in zip(sets, others)
    )


def _frame_sizes(
    rasters: Sequence[Raster], room: Tuple[float, float], gaps: float
) -> List[Tuple[float, float, float, float]]:
    """``(width, height, x scale, y scale)`` of each frame, in drawing units.

    Where every raster shares one x unit and one y unit, the frames share one scale per axis, chosen so the row fits
    ``room`` less ``gaps``; one scale serves both axes where they are the same unit. Rasters in other units each
    take a share of the room and a scale of their own.
    """
    spans = [(one.extent()[2] - one.extent()[0], one.extent()[3] - one.extent()[1]) for one in rasters]
    spans = [(x if x > 0 else 1.0, y if y > 0 else 1.0) for x, y in spans]
    units = {(one.x.unit, one.y.unit) for one in rasters}

    def fit(width: float, height: float, span: Tuple[float, float], square: bool) -> Tuple[float, float]:
        scales = (width / span[0], height / span[1])
        return (min(scales), min(scales)) if square else scales

    if len(units) == 1:
        x_unit, y_unit = next(iter(units))
        sx, sy = fit(
            max(room[0] - gaps, 1.0), room[1], (sum(x for x, _ in spans), max(y for _, y in spans)), x_unit == y_unit
        )
        scales = [(sx, sy)] * len(rasters)
    else:
        each = max(room[0] - gaps, 1.0) / len(rasters)
        scales = [fit(each, room[1], span, one.x.unit == one.y.unit) for one, span in zip(rasters, spans)]
    return [(max(x * sx, MIN_FRAME_PX), max(y * sy, MIN_FRAME_PX), sx, sy) for (x, y), (sx, sy) in zip(spans, scales)]


def schematic_svg(before: Raster, after: Sequence[Raster], *, more: int = 0, size: Tuple[int, int] = (360, 200)) -> str:
    """A schematic of rasters as one SVG document: the frames and boxes of ``before`` and of what came ``after`` it,
    to one scale. Nothing of the values is drawn.

    Frames are laid left to right (``before``, an arrow, then each of ``after``), top-aligned, each as large as its
    raster's :meth:`Raster.extent`. Where every raster shares one x unit and one y unit the frames share one scale per
    axis — one for both where the axes are the same unit, so a frame keeps its shape; rasters in other units each
    take a scale of their own, and the drawing says ``other units`` under the arrow. A frame is never drawn thinner or
    shorter than :data:`MIN_FRAME_PX`. Each set of boxes is drawn where :meth:`Overlay.placed` puts it, in its
    :meth:`Raster.box_colours` colour at 0.3 opacity; a mask is not drawn. Under each frame its spans on two lines,
    across first. A span's text is centred under its frame where it fits; where frames are too narrow for them, the
    texts move apart just enough, and none leaves the drawing. With ``more``, ``and {more} more`` follows the last
    frame and the last text under it.

    Args:
        before: The raster before the step.
        after: The rasters after it.
        more: How many records further on are not drawn.
        size: The ``(width, height)`` of the drawing.
    """
    pad, line_h, arrow_w, gap, space, font = 4.0, 11.0, 36.0, 8.0, 4.0, 10.0
    rasters = [before, *after]
    said_more = f"and {more} more"
    tail = gap + _text_width(said_more, font) if more else 0.0
    gaps = (arrow_w if after else 0.0) + gap * max(len(after) - 1, 0) + tail
    room = (size[0] - 2 * pad, size[1] - 3 * pad - 2 * line_h)  # two lines of spans under the frames
    sizes = _frame_sizes(rasters, room, gaps)
    shared = len({(one.x.unit, one.y.unit) for one in rasters}) == 1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}" '
        f'viewBox="0 0 {size[0]} {size[1]}" font-family="sans-serif" font-size="{font:g}">'
    ]
    spans: List[Tuple[str, str]] = []
    centres: List[float] = []
    left = pad
    for place, (one, (width, height, sx, sy)) in enumerate(zip(rasters, sizes)):
        if place == 1:
            middle, top = left + arrow_w / 2, pad + sizes[0][1] / 2
            parts.append(
                f'<line x1="{left + 4:.5f}" y1="{top:.5f}" x2="{left + arrow_w - 8:.5f}" y2="{top:.5f}" '
                f'stroke="{_GREY}" stroke-width="1.5"/>'
                f'<polygon points="{left + arrow_w - 8:.5f},{top - 4:.5f} {left + arrow_w - 2:.5f},{top:.5f} '
                f'{left + arrow_w - 8:.5f},{top + 4:.5f}" fill="{_GREY}"/>'
            )
            if not shared:  # two lines, so it is no wider than the arrow
                parts.append(
                    f'<text text-anchor="middle" fill="{_GREY}" font-size="8">'
                    f'<tspan x="{middle:.5f}" y="{top + 13:.5f}">other</tspan>'
                    f'<tspan x="{middle:.5f}" y="{top + 22:.5f}">units</tspan></text>'
                )
            left += arrow_w
        elif place > 1:
            left += gap
        parts.append(
            f'<rect class="frame" x="{left:.5f}" y="{pad:.5f}" width="{width:.5f}" height="{height:.5f}" '
            f'fill="none" stroke="{_GREY}" stroke-width="1"/>'
        )
        colours = one.box_colours([other for other in rasters if other is not one])
        for name, placed, labels in _box_places(one):
            for row, label in zip(placed, labels):
                if not np.all(np.isfinite(row)):
                    continue
                xs = np.sort(np.asarray(one.x.cell(row[[0, 2]]))) * abs(one.x.step) * sx
                ys = np.sort(np.asarray(one.y.cell(row[[1, 3]]))) * abs(one.y.step) * sy
                red, green, blue = colours[name][label]
                parts.append(
                    f'<rect class="box" x="{left + xs[0]:.5f}" y="{pad + ys[0]:.5f}" '
                    f'width="{xs[1] - xs[0]:.5f}" height="{ys[1] - ys[0]:.5f}" '
                    f'fill="rgb({red},{green},{blue})" fill-opacity="0.3" stroke="rgb({red},{green},{blue})" '
                    'stroke-width="0.5"/>'
                )
        x_low, y_low, x_high, y_high = one.extent()
        spans.append((span_text(x_high - x_low, one.x.unit), span_text(y_high - y_low, one.y.unit)))
        centres.append(left + width / 2)
        left += width
    widths = [_text_width(max(lines, key=len), font) for lines in spans]
    lefts = _label_lefts(centres, widths, pad, size[0] - pad - tail, space)
    first = pad + max(s[1] for s in sizes) + line_h  # the baseline of the first line
    for (across, down), start, width in zip(spans, lefts, widths):
        centre = start + width / 2
        parts.append(
            f'<text text-anchor="middle" fill="{_GREY}">'
            f'<tspan x="{centre:.5f}" y="{first:.5f}">{escape(across)}</tspan>'
            f'<tspan x="{centre:.5f}" y="{first + line_h:.5f}">{escape(down)}</tspan></text>'
        )
    if more:
        after_all = max(left, lefts[-1] + widths[-1]) + gap
        parts.append(
            f'<text x="{after_all:.5f}" y="{max(pad + sizes[0][1] / 2, pad + font):.5f}" text-anchor="start" '
            f'fill="{_GREY}">{said_more}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def views_for(fields: Mapping[str, Field]) -> Dict[str, List[type]]:
    """The drawing views each entry allows: ``{entry: [view class, …]}``, entries no view draws left out.

    The views are the classes registered under the ``view`` category so far — this package's and those of every
    package already imported — each asked :meth:`View.draws` of the entry's field, in the order of their names.

    Args:
        fields: A record's or a dataset's fields (:func:`~recordstream.describe.describe_record`,
            ``describe(source).fields``).

    Example::

        views_for(describe(stream).fields)          # {'image': [ImageView]}
    """
    return offered(
        VIEW_CATEGORY,
        "draws",
        fields,
        lambda name: ViewError(
            f"{name} is registered as a view and has no draws(field) — a drawing view says which entries it draws"
        ),
    )


def describe_views(fields: Mapping[str, Field]) -> Dict[str, List[Dict[str, Any]]]:
    """The views each entry allows, as a program offers them: ``{entry: [{name, class_path, doc, settings}]}`` —
    :func:`views_for`'s classes, each with its class path, its docstring's first line and its settings: the JSON-schema
    properties of its constructor (type, default, description, choices as ``enum``), ``entry`` left out — the answer is
    keyed by it. How a program lays the settings out (a popup's list, a form) is its own.

    Example::

        describe_views(describe_record(record))["image"][0]["settings"]["colormap"]["default"]   # 'viridis'
    """
    import warnings

    from confluid import qualname, sanitize_schema, to_pydantic

    described: Dict[type, Dict[str, Any]] = {}
    out: Dict[str, List[Dict[str, Any]]] = {}
    for entry, views in views_for(fields).items():
        for view in views:
            if view not in described:
                with warnings.catch_warnings():  # a default pydantic cannot serialise is a lost default, not a view
                    warnings.filterwarnings("ignore", module=r"pydantic\.json_schema")
                    schema = sanitize_schema(to_pydantic(view).model_json_schema())
                settings = {name: one for name, one in schema.get("properties", {}).items() if name != "entry"}
                described[view] = {
                    "name": view.__name__,
                    "class_path": qualname(view),
                    "doc": (view.__doc__ or "").strip().split("\n", 1)[0],
                    "settings": settings,
                }
            out.setdefault(entry, []).append(described[view])
    return out


def _plot_reads(graph: Path) -> Optional[str]:
    """The item type the plot graph ``graph`` reads, off its contract as written: the one input type of its one
    ``GraphContract`` (``takes: {record: {input: Signal}}``, or ``inputs: {input: Signal}`` → ``Signal``);
    ``None`` for a graph that reads more, holds no such
    contract, or cannot be read — in the log. Nothing is built."""
    import confluid

    from recordstream.ops.contract import GraphContract
    from recordstream.sides import ContractError, read_taken
    from recordstream.uri import target_class

    try:
        document = confluid.load(str(graph), until="document")
    except Exception as exc:  # noqa: BLE001 - a graph that cannot be read draws nothing; the log says why
        logger.debug(f"plots_for: {graph} cannot be read: {type(exc).__name__}: {exc}")
        return None
    values = document.values() if isinstance(document, Mapping) else [document]
    contracts = [one for one in values if isinstance(one, confluid.Fluid) and target_class(one) is GraphContract]
    inputs = contracts[0].kwargs.get("inputs") if len(contracts) == 1 else None
    if len(contracts) == 1 and contracts[0].kwargs.get("takes") is not None:
        try:
            inputs = read_taken(contracts[0].kwargs["takes"], str(graph)).inputs
        except ContractError as exc:
            logger.debug(f"plots_for: {exc}")
            return None
    if not isinstance(inputs, Mapping) or len(inputs) != 1:
        logger.debug(f"plots_for: {graph} reads no one entry by one contract, so it plots none")
        return None
    return str(next(iter(inputs.values())))


def _is_kind(name: str, kind: str) -> bool:
    """Whether the type named ``name`` is the item type named ``kind`` or a subclass of it."""
    from recordstream.items import _ITEM_TYPES

    own, wanted = _ITEM_TYPES.get(name), _ITEM_TYPES.get(kind)
    if own is None or wanted is None:
        return name == kind
    return issubclass(own, wanted)


def plots_for(fields: Mapping[str, Field], graphs: Mapping[str, Union[str, Path]]) -> Dict[str, List[str]]:
    """The plot graphs each entry allows: ``{entry: [graph name, …]}``, entries no graph plots left out.

    A plot graph draws an entry whose type is its contract's one input type, or a subclass of it — read off the
    contract as written (§3: the contract says what a graph reads; a host only feeds it), the graph never built. Which
    graphs a host offers is the host's (a workspace type's files, an editor's plugins); this answers only which of them
    draw which entry, in the order given.

    Args:
        fields: A record's or a dataset's fields (:func:`~recordstream.describe.describe_record`).
        graphs: The plot graphs to choose from, ``{name: file}``.

    Example::

        plots_for(describe_record(record), {"psd": "signal/psd.yaml"})   # {'iq': ['psd']}
    """
    reads = {name: _plot_reads(Path(file)) for name, file in graphs.items()}
    allowed: Dict[str, List[str]] = {}
    for entry, field in fields.items():
        drawn = [name for name, kind in reads.items() if kind is not None and _is_kind(field.type, kind)]
        if drawn:
            allowed[entry] = drawn
    return allowed


def _first_offered(fields: Mapping[str, Field]) -> Optional[View]:
    """The first view :func:`views_for` offers for the first entry a view draws, built naming that entry — ``None``
    when no view draws any."""
    for entry, views in views_for(fields).items():
        built: View = views[0](entry=entry)
        return built
    return None


def default_view(record: Record) -> Optional[View]:
    """The view ``record`` is drawn by when no one names one, built: an :class:`ImageView` of its default picture
    when it holds one (:func:`~recordstream.describe.default_picture`), else the first view :func:`views_for` offers
    for its first entry a view draws, naming that entry — ``None`` when no view draws any of it.

    The views offered are those registered so far: importing every package's views first is the caller's.
    """
    if default_picture(record) is not None:
        return ImageView()
    return _first_offered(describe_record(record))


#: The class attribute of an item type naming the view that draws it where nothing else says: a :class:`View`'s
#: class path (``"mydomain.views.WaveView"``), built naming the entry that holds the item.
DRAWING_ATTRIBUTE = "drawing"
#: The class attribute of an item type naming its plot graphs, in order (``("plots/level.yaml", …)``): each a path
#: read beside the module of the class that sets the attribute, as a part graph is
#: (:func:`~recordstream.parts.part_graph`), or an absolute one.
PLOTS_ATTRIBUTE = "plots"


@dataclass(frozen=True)
class Plot:
    """A plot graph of a record: one its item types declare (:data:`PLOTS_ATTRIBUTE`) that reads one of its entries.

    Attributes:
        name: The graph file's stem (``level``): the name a program lists and switches the plot by.
        file: The graph's file, resolved.
        entry: The record entry it reads (:func:`plots_for`).
    """

    name: str
    file: Path
    entry: str


@dataclass(frozen=True)
class Views:
    """What draws a record, and its plots: what :func:`views_of` answers.

    Attributes:
        drawing: The first view, built; ``None`` where nothing draws the record.
        plots: Its plots, in entry order, each type's in its declared order.
    """

    drawing: Optional[View]
    plots: List[Plot]


def _draws(view: View, fields: Mapping[str, Field]) -> bool:
    """Whether ``view`` draws the record described by ``fields``: its class's ``draws`` asked of the entry it names —
    of any entry, for a view naming none."""
    asked = [fields[view.entry]] if view.entry in fields else [] if view.entry else list(fields.values())
    return any(type(view).draws(field) for field in asked)


def _declared(value: Any, attribute: str) -> Tuple[Optional[type], Any]:  # any record value
    """What the item type of ``value`` — or the nearest parent type that sets it — declares under ``attribute``, and
    the class that sets it; ``(None, None)`` for a value that is no item, or a type declaring nothing."""
    owner = _defining(type(value), attribute) if is_item(value) else None
    return (owner, vars(owner)[attribute]) if owner is not None else (None, None)


def _declared_drawing(record: Record) -> Optional[View]:
    """The drawing the type of the record's first entry declaring one names (:data:`DRAWING_ATTRIBUTE`), built naming
    that entry — ``None`` where no entry's type declares one. A drawing that cannot be imported, or is no
    :class:`View`, is refused in words naming the type and the path."""
    from confluid.registry import resolve_class

    for entry, value in record.items():
        _, named = _declared(value, DRAWING_ATTRIBUTE)
        if not named:
            continue
        said = f"{type(value).__name__} declares its drawing ({DRAWING_ATTRIBUTE}) as {named!r}"
        if not isinstance(named, str):
            raise ViewError(f'{said}, which is not a class path — name the View as text ("package.module.SomeView")')
        try:
            found = resolve_class(named)
        except Exception as exc:  # noqa: BLE001 - a module that fails as it is imported: refused naming the type
            raise ViewError(f"{said}, which cannot be imported: {type(exc).__name__}: {exc}") from exc
        if found is None:
            raise ViewError(f"{said}, which cannot be imported — it names a View's class path")
        if not (isinstance(found, type) and issubclass(found, View)):
            raise ViewError(f"{said}, which is no View — a drawing is a View's class path")
        built: View = found(entry=entry)
        return built
    return None


def _plot_files(value: Any) -> List[Path]:  # any record value
    """The plot graphs the item type of ``value`` declares (:data:`PLOTS_ATTRIBUTE`), in order, each resolved beside
    the module of the class that sets the attribute — refused in words naming it where one does not exist."""
    owner, named = _declared(value, PLOTS_ATTRIBUTE)
    if owner is None or not named:
        return []
    kind = type(value).__name__
    if not isinstance(named, (tuple, list)) or not all(isinstance(one, str) for one in named):
        raise ViewError(f"{kind} declares its plots ({PLOTS_ATTRIBUTE}) as {named!r} — a tuple of graph paths")
    files: List[Path] = []
    for one in named:
        file = _beside(owner, one)
        if file is None:
            raise ViewError(
                f"{kind} declares the plot {one!r} ({PLOTS_ATTRIBUTE}) beside its module {owner.__module__!r}, which "
                "has no file — name the graph by an absolute path"
            )
        if not file.is_file():
            raise ViewError(f"{kind} declares the plot {one!r} ({PLOTS_ATTRIBUTE}), and {file} does not exist")
        files.append(file.resolve())
    return files


def views_of(
    record: Record,
    own: Optional[View] = None,
    inherited: Optional[View] = None,
    *,
    picture: str = DEFAULT_PICTURE,
    offered: bool = True,
) -> Views:
    """The record's views: its drawing, then its plots, in order — the one answer every program asks.

    The drawing is the first of:

    1. ``own``, when it draws the record (its class's ``draws`` asked of the entry it names, of any entry for a view
       naming none);
    2. an :class:`ImageView` of the record's default picture (:func:`~recordstream.describe.default_picture` under
       ``picture``), when it holds one — in the colormap of the first of ``own`` and ``inherited`` that draws the
       record, else its own default;
    3. ``inherited``, when it draws the record (a version is drawn as its dataset is);
    4. the drawing the type of the first entry, in record order, declares — or a parent type
       (:data:`DRAWING_ATTRIBUTE`) — built naming that entry;
    5. the first view :func:`views_for` offers, naming the first entry it draws.

    The plots are the plot graphs each entry's item type declares (:data:`PLOTS_ATTRIBUTE`), in entry order and each
    type's in its own, kept where :func:`plots_for` says the graph reads that entry — a graph that cannot be read, or
    reads more than one entry, is left out (the log says why).

    The views offered are those registered so far: importing every package's views first is the caller's — or, with
    ``offered`` false, step 5 is left out, so a record the first four do not draw has no drawing.

    Args:
        record: The record; it is left as it is.
        own: The view the dataset's graph states (its contract's ``view``).
        inherited: The view of the dataset a version reads, for a version's record.
        picture: The entry a record's default picture is expected under.
        offered: Whether step 5, the first view :func:`views_for` offers, may answer.

    Raises:
        ViewError: A type declares a drawing that is no class path, cannot be imported or is no ``View``, or a plot
            file that does not exist.

    Example::

        views_of({"wave": wave}).drawing                          # WaveView(entry="wave"): what Wave declares
        [plot.name for plot in views_of({"wave": wave}).plots]    # ['level', 'spread']
    """
    fields = describe_record(record, picture=picture)
    return Views(drawing=_drawing(record, fields, own, inherited, picture, offered), plots=_plots(record, fields))


def _drawing(
    record: Record,
    fields: Mapping[str, Field],
    own: Optional[View],
    inherited: Optional[View],
    picture: str,
    offered: bool,
) -> Optional[View]:
    """The drawing :func:`views_of` answers, in its order."""
    if own is not None and _draws(own, fields):
        return own
    # Past step 1 ``own`` draws nothing of the record; a view that draws nothing states no colormap for it either.
    dataset = inherited if inherited is not None and _draws(inherited, fields) else None
    shown = default_picture(record, picture)
    if shown is not None:
        if dataset is None:
            return ImageView(entry=shown, picture=picture)
        return ImageView(entry=shown, picture=picture, colormap=dataset.colormap)
    if dataset is not None:
        return dataset
    declared = _declared_drawing(record)
    if declared is not None or not offered:
        return declared
    return _first_offered(fields)


def _plots(record: Record, fields: Mapping[str, Field]) -> List[Plot]:
    """The plots :func:`views_of` answers: each graph read once, whichever entries declare it."""
    declared = {entry: files for entry, files in ((key, _plot_files(value)) for key, value in record.items()) if files}
    if not declared:
        return []
    graphs = {str(file): file for files in declared.values() for file in files}
    reads = plots_for({entry: fields[entry] for entry in declared}, graphs)
    return [
        Plot(name=file.stem, file=file, entry=entry)
        for entry, files in declared.items()
        for file in files
        if str(file) in reads.get(entry, [])
    ]


def layer_shown(overlay: Overlay, switched: Mapping[str, bool]) -> bool:
    """Whether a layer of a drawing is drawn: as the person switched it (``switched``, by the overlay's name), else a
    set of boxes and not a mask — a mask covers the picture, so it is drawn once asked for."""
    return bool(switched.get(overlay.name, overlay.kind == "boxes"))


def layers(raster: Raster, switched: Optional[Mapping[str, bool]] = None) -> List[Dict[str, Any]]:
    """The layers of a drawing, as a page lists them: ``[{name, kind, shown, colours}]``. First the drawing itself
    (:data:`PICTURE_LAYER`, of kind :data:`PICTURE_KIND`, no colours), then each overlay of ``raster`` in its order,
    named by its record entry, with whether it is drawn (:func:`layer_shown`) and the colours its types are drawn in
    (:meth:`~recordstream.payloads.Raster.legend`). ``switched`` is what a person switched on or off, by layer name.
    A drawing with nothing lying on it has no layers: ``[]``.

    Raises:
        ViewError: ``switched`` is not a mapping of names to truth values.
    """
    if switched is None:
        switched = {}
    if not isinstance(switched, Mapping) or not all(
        isinstance(name, str) and isinstance(shown, bool) for name, shown in switched.items()
    ):
        raise ViewError(f"the layers switched are {{layer: true or false}}, not {switched!r}")
    if not raster.overlays:
        return []
    legend = raster.legend()
    return [
        {"name": PICTURE_LAYER, "kind": PICTURE_KIND, "shown": switched.get(PICTURE_LAYER, True), "colours": []},
        *(
            {
                "name": one.name,
                "kind": one.kind,
                "shown": layer_shown(one, switched),
                "colours": legend.get(one.name, []),
            }
            for one in raster.overlays
        ),
    ]


__all__ = [
    "DRAWING_ATTRIBUTE",
    "MIN_FRAME_PX",
    "PICTURE_KIND",
    "PICTURE_LAYER",
    "PLOTS_ATTRIBUTE",
    "VIEW_CATEGORY",
    "Drawn",
    "HeldPicture",
    "ImageView",
    "Plot",
    "View",
    "ViewError",
    "Views",
    "default_view",
    "describe_views",
    "drawn_png",
    "layer_shown",
    "layers",
    "plots_for",
    "rendered",
    "same_frame_and_boxes",
    "schematic_svg",
    "span_text",
    "views_for",
    "views_of",
]
