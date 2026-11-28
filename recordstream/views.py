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
"""

from dataclasses import fields as dataclass_fields
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from confluid import configurable
from confluid.registry import get_registry
from PIL import Image as PILImage

from recordstream._compat import is_torch_tensor
from recordstream.describe import DEFAULT_PICTURE, Field, default_picture, describe_record, raster_of
from recordstream.exceptions import RecordstreamError
from recordstream.frames import IDENTITY, FrameMap
from recordstream.items import Boxes, Record, is_class_id
from recordstream.payloads import Axis, Overlay, Raster, RasterKind

#: A set of boxes' per-box lists, named for ONE box (``Boxes`` names its lists in the plural).
_ONE_BOX = {"labels": "label", "scores": "score"}
#: The fields of a set of boxes that say something of the whole set, or are the geometry itself: never a column.
_NOT_A_COLUMN = ("boxes", "canvas", "extras", "classes")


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
    return Overlay(name=name, boxes=stated, canvas=canvas, into=into, columns=_columns(boxes, len(stated)))


def _extremes(plane: np.ndarray) -> Tuple[float, float]:
    """The lowest and highest finite value of ``plane`` — ``(0.0, 0.0)`` for one holding none."""
    finite = plane[np.isfinite(plane)] if plane.dtype.kind == "f" else plane
    return (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)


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
    """

    def __init__(self, entry: str = "") -> None:
        self.entry = entry

    @classmethod
    def draws(cls, field: Field) -> bool:
        """Whether this view draws an entry described by ``field``."""
        return False

    def render(self, record: Record, *, size: Optional[int] = None) -> Raster:
        """The entry of ``record`` as a payload.

        Args:
            record: The record; a view leaves it as it is.
            size: The longest side the payload may have, in cells; ``None`` keeps every cell.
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
    """

    def __init__(self, entry: str = "", picture: str = DEFAULT_PICTURE) -> None:
        super().__init__(entry=entry)
        self.picture = picture

    @classmethod
    def draws(cls, field: Field) -> bool:
        """Every entry that has a raster: an array of numbers with two dimensions, or three holding its planes."""
        return field.raster is not None

    def render(self, record: Record, *, size: Optional[int] = None) -> Raster:
        """The picture of ``record``: its raster before it is coloured, and its overlays.

        Args:
            record: The record; it is left as it is, and the raster may share its memory.
            size: The longest side the raster may have, in cells: a larger picture is made smaller, its shape
                kept; a smaller one is never enlarged. ``None`` keeps every pixel.
        """
        if size is not None and size < 1:
            raise ViewError(f"size must be 1 or more, got {size}")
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
        stored = (int(array.shape[0]), int(array.shape[1]))
        kind: RasterKind = "picture"
        ends: Optional[Tuple[float, float]] = None  # a plane's range; a picture in colour has none
        data = array
        if array.ndim == 2:
            if array.dtype != np.uint8:  # measured numbers: kept as numbers
                kind, data = "values", array.astype(np.float32, copy=False)
            ends = _extremes(data)
        if size is not None:
            data = _bounded(data, size, ends if kind == "values" else None)
        fields = describe_record(record, picture=self.picture)
        overlays = [
            _overlay(key, value, fields[key].canvas or stored, stored)
            for key, value in record.items()
            if isinstance(value, Boxes) and fields[key].frame == name
        ]
        return Raster(
            data=data,
            kind=kind,
            x=Axis(label="x", unit="px", start=0.0, step=stored[1] / data.shape[1]),
            y=Axis(label="y", unit="px", start=0.0, step=stored[0] / data.shape[0]),
            low=None if ends is None else ends[0],
            high=None if ends is None else ends[1],
            overlays=overlays,
        )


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
    registry = get_registry()
    views: List[type] = []
    for name in sorted(registry.list_classes(category=VIEW_CATEGORY)):
        view = registry.get_class(name)
        if not isinstance(view, type) or not callable(getattr(view, "draws", None)):
            raise ViewError(
                f"{getattr(view, '__name__', name)} is registered as a view and has no draws(field) — a drawing view "
                "says which entries it draws"
            )
        views.append(view)
    allowed: Dict[str, List[type]] = {}
    for entry, field in fields.items():
        drawing = [view for view in views if getattr(view, "draws")(field)]
        if drawing:
            allowed[entry] = drawing
    return allowed


__all__ = ["VIEW_CATEGORY", "ImageView", "View", "ViewError", "views_for"]
