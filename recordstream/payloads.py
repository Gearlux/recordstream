"""Payloads — what a drawing view answers with, before anything is coloured.

A view does not hand back pixels in a colormap. It hands back WHAT is drawn: the raster as it was photographed or
measured, the axes its cells lie on, the range its values span and the boxes lying on it. Colouring is a second
step (:meth:`Raster.rgb`), so another colormap or another range draws the same payload again without going back
to the record; tinting its masks (:meth:`Raster.tinted`) and outlining its boxes (:meth:`Raster.outlined`) over the
colours are a third and a fourth, for a reader that only looks at the picture:

* :class:`Axis` — where a raster's cells lie along one direction;
* :class:`Overlay` — what lies on a raster: a set of boxes, each box with its columns, or a mask of class ids;
* :class:`Raster` — the pixels or values, their two axes, their range and their overlays.

What is no picture is one of three more, each saying what it is so that nothing reading it has to guess from its
shape — two arrays may be a line, or points, or a line with its axes swapped:

* :class:`Series` — one or more lines over one axis (a spectrum, a histogram);
* :class:`Scatter` — points, each with an id (a point per box, per record);
* :class:`Table` — rows under named columns, or a matrix with a label per row and per column.

Each is checked where it is built (:class:`PayloadError`), and :func:`payload_json` writes it as one plain-JSON form
that names its kind, read back by :func:`payload_from_json`.

The colours are the one renderer's: :func:`recordstream.ops.image.normalize_to_uint8` quantizes and the colormap
table of :mod:`recordstream.ops.image` colours, so a payload coloured here and a value drawn by ``value_to_image``
agree byte for byte.
"""

import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union, overload

import numpy as np

from recordstream.exceptions import RecordstreamError
from recordstream.frames import IDENTITY, FrameMap, map_boxes

# The colormap table is the renderer's own: a second one here could colour a payload unlike a preview.
from recordstream.ops.image import Colormap, _apply_colormap, normalize_to_uint8

#: What a raster holds: a ``picture`` (bytes or yes/no cells, or several planes of colour) or ``values`` (one plane of
#: measured numbers, kept as numbers so a viewer can state and re-range them).
RasterKind = Literal["picture", "values"]

#: The colour a box WITHOUT a label is outlined in (:meth:`Raster.outlined`), by its set's place among the raster's
#: sets of boxes: red, green, blue, yellow, then round again. A labelled box takes its label's colour.
BOX_COLOURS: Tuple[Tuple[int, int, int], ...] = ((255, 64, 64), (64, 255, 64), (64, 160, 255), (255, 208, 0))

#: The colours a box labelled by a NAME is outlined in (:meth:`Raster.box_colours`): eighteen told apart at a glance
#: and seen on a dark picture (red, green, yellow, blue, orange, purple, cyan, magenta, lime, pink, teal, lavender,
#: brown, beige, mint, olive, apricot, white), each name's by a hash of its text, so a type keeps its colour from
#: record to record.
LABEL_COLOURS: Tuple[Tuple[int, int, int], ...] = (
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (67, 99, 216),
    (245, 130, 49),
    (145, 30, 180),
    (66, 212, 244),
    (240, 50, 230),
    (191, 239, 69),
    (250, 190, 212),
    (70, 153, 144),
    (220, 190, 255),
    (154, 99, 36),
    (255, 250, 200),
    (170, 255, 195),
    (128, 128, 0),
    (255, 216, 177),
    (255, 255, 255),
)

#: The colour a mask's class is tinted in (:meth:`Raster.tinted`), by its id: ten colours told apart at a glance
#: (blue, orange, green, red, purple, brown, pink, grey, olive, cyan), then round again.
MASK_COLOURS: Tuple[Tuple[int, int, int], ...] = (
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
)


@dataclass(frozen=True)
class Axis:
    """One axis of a raster: cell ``i`` covers ``[start + i * step, start + (i + 1) * step)``.

    A negative ``step`` is an axis whose values fall along its cells — a waterfall's frequency, highest in the top row.

    Attributes:
        label: What the axis measures (``x``, ``time``).
        unit: The unit of ``start`` and ``step`` (``px``, ``s``).
        start: The position of the first cell's leading edge.
        step: The extent of one cell.
    """

    label: str = ""
    unit: str = ""
    start: float = 0.0
    step: float = 1.0

    @overload
    def cell(self, position: float) -> float: ...

    @overload
    def cell(self, position: np.ndarray) -> np.ndarray: ...

    def cell(self, position: "float | np.ndarray") -> "float | np.ndarray":
        """Where ``position`` (in the axis's unit) falls among the cells, as a cell count from the first cell's edge."""
        cells = (np.asarray(position, dtype=np.float64) - self.start) / self.step
        return float(cells) if cells.ndim == 0 else cells


#: What an overlay holds: a set of ``boxes``, or a ``mask`` of class ids.
OverlayKind = Literal["boxes", "mask"]


@dataclass(eq=False)
class Overlay:
    """What lies on a raster: a set of boxes, or a mask of class ids.

    Attributes:
        name: The record entry holding the set or the mask.
        boxes: A set's boxes as it states them: ``[N, 4]`` rows of ``[x0, y0, x1, y1]``, x rightward, y downward.
            A mask has none.
        canvas: The ``(H, W)`` raster the boxes are stated in; a mask's own size.
        into: The mapping from that canvas into the raster's axes (``recordstream.frames``): the identity for
            an overlay stated in the raster's own pixels.
        columns: One value per ROW under a name for one row. A set of boxes: per box ``label`` (a class name
            where the set's classes reach it), ``score`` and each of its per-box extras. A mask: per class the
            WHOLE mask holds, ``value`` (the id), ``label`` (its name where the mask names it) and ``share`` (of
            the mask's cells).
        kind: ``boxes`` or ``mask`` (:data:`OverlayKind`).
        cells: A mask's class id per cell of the RASTER it lies on — the raster's own grid, taken from the mask
            by nearest neighbour, never mixed; a negative id is background. ``None`` for a set of boxes.
        classes: The class names a mask gives its ids (``classes[id]``); ``None`` for one that names none. A set of
            boxes names its labels in ``columns``; its ``classes``, when it has them, give a named label its class's
            colour (:meth:`Raster.box_colours`).
    """

    name: str
    boxes: np.ndarray
    canvas: Tuple[int, int]
    into: FrameMap = IDENTITY
    # per-row values of any kind: a name, a number, a vector
    columns: Dict[str, List[Any]] = field(default_factory=dict)
    kind: OverlayKind = "boxes"
    cells: Optional[np.ndarray] = None
    classes: Optional[List[Any]] = None  # class names are text for most masks, any hashable for some

    def placed(self) -> np.ndarray:
        """The boxes in the raster's axes — where a drawing puts them; none for a mask."""
        return map_boxes(self.boxes, self.into)

    def rows(self) -> List[Dict[str, Any]]:  # one mapping per row: every column's value, a box's geometry first
        """A row per box — ``box`` as the set states it, then every column — or, for a mask, a row per class it
        holds."""
        if self.kind == "mask":
            count = len(next(iter(self.columns.values()), []))
            return [{name: column[index] for name, column in self.columns.items()} for index in range(count)]
        stated = np.asarray(self.boxes, dtype=np.float64).reshape(-1, 4).tolist()
        return [
            {"box": box, **{name: column[index] for name, column in self.columns.items()}}
            for index, box in enumerate(stated)
        ]


@dataclass(eq=False)
class Raster:
    """A raster before it is coloured.

    Attributes:
        data: ``(H, W, 3)`` uint8 for a picture in colour; ``(H, W)`` uint8 for a picture of one plane; ``(H, W)``
            float32 for values. Row 0 is the top row.
        kind: ``picture`` or ``values`` (:data:`RasterKind`).
        x: The axis along the columns.
        y: The axis along the rows, growing downward.
        low: The low end of the range the values are read over: the item's stated one (``Image.low``), else the lowest
            finite value of the WHOLE plane the raster was drawn from — also when ``data`` is a smaller copy of it.
            ``None`` for a picture in colour.
        high: The high end, as ``low`` (``Image.high``, else the highest finite value).
        overlays: What lies on the raster: sets of boxes and masks, in the record's order.
    """

    data: np.ndarray
    kind: RasterKind = "picture"
    x: Axis = Axis(label="x", unit="px")
    y: Axis = Axis(label="y", unit="px")
    low: Optional[float] = None
    high: Optional[float] = None
    overlays: List[Overlay] = field(default_factory=list)

    def rgb(
        self, colormap: Colormap = "viridis", low: Optional[float] = None, high: Optional[float] = None
    ) -> np.ndarray:
        """The raster as ``(H, W, 3)`` uint8.

        A picture in colour is its own pixels. One plane is coloured through ``colormap`` between two levels:
        ``low`` and ``high`` when given, else the raster's own (its whole range) — so another range colours the
        same data again.

        Args:
            colormap: The colormap one plane is drawn in.
            low: The value drawn in the colormap's first colour; ``None`` reads the raster's ``low``.
            high: The value drawn in its last colour; ``None`` reads the raster's ``high``.
        """
        if self.data.ndim == 3:
            return self.data
        bottom = self.low if low is None else float(low)
        top = self.high if high is None else float(high)
        return np.array(_apply_colormap(normalize_to_uint8(self.data, bottom, top), colormap))

    def extent(self) -> Tuple[float, float, float, float]:
        """What the raster spans in its axes' units: ``(x_low, y_low, x_high, y_high)``.

        Each axis runs from ``start`` to ``start + step * cells``, ordered low to high — an axis that falls spans from
        its low end too."""
        height, width = self.data.shape[:2]
        x_ends = sorted((self.x.start, self.x.start + self.x.step * width))
        y_ends = sorted((self.y.start, self.y.start + self.y.step * height))
        return (x_ends[0], y_ends[0], x_ends[1], y_ends[1])

    def box_colours(self, beside: Sequence["Raster"] = ()) -> Dict[str, Dict[Any, Tuple[int, int, int]]]:
        """The colour :meth:`outlined` draws each box in, by its set's name and its label — ONE COLOUR PER TYPE: every
        label a set's boxes hold (:func:`label_key`, in the order first held), a box without one under ``None``.

        - A class id (a whole number, not negative) is the colour its mask class is tinted in (``MASK_COLOURS[id]``),
          and so is a name the set's ``classes`` hold (its place there).
        - Any other name takes a colour of :data:`LABEL_COLOURS` by a hash of its text (CRC-32), the same in every
          record; of two names of this raster's sets that hash alike, the later by name takes the next colour free.
        - A box without a label is its set's colour, by the set's place among the raster's sets
          (:data:`BOX_COLOURS`).

        A label two sets hold is the same colour in both. A mask has none (:meth:`mask_colours`).

        Args:
            beside: Other rasters drawn together with this one: their names count in the hash collisions, so a name
                is the same colour in every one of them. Empty, only this raster's names count."""
        sets = [overlay for overlay in self.overlays if overlay.kind == "boxes"]
        held = {overlay.name: _labels_held(overlay) for overlay in sets}
        names = {
            key
            for one in (self, *beside)
            for overlay in one.overlays
            if overlay.kind == "boxes"
            for key in _labels_held(overlay)
            if isinstance(key, str) and key not in (overlay.classes or [])
        }
        named = _name_colours(names)
        colours: Dict[str, Dict[Any, Tuple[int, int, int]]] = {}
        for place, overlay in enumerate(sets):
            classes = list(overlay.classes or [])
            colours[overlay.name] = {
                key: (
                    BOX_COLOURS[place % len(BOX_COLOURS)]
                    if key is None
                    else (
                        MASK_COLOURS[key % len(MASK_COLOURS)]
                        if isinstance(key, int)
                        else MASK_COLOURS[classes.index(key) % len(MASK_COLOURS)] if key in classes else named[key]
                    )
                )
                for key in held[overlay.name]
            }
        return colours

    def mask_colours(self) -> Dict[str, Dict[int, Tuple[int, int, int]]]:
        """The colour :meth:`tinted` gives each class of each mask, by the mask's name and the class's id: every class
        the WHOLE mask holds (its rows' ``value``; a mask without rows, the classes its cells hold), whatever part of
        it the raster shows. A negative id is background and has none; a set of boxes has none."""
        colours: Dict[str, Dict[int, Tuple[int, int, int]]] = {}
        for overlay in self.overlays:
            if overlay.kind != "mask":
                continue
            values = overlay.columns.get("value")
            if values is None:
                cells = np.asarray(overlay.cells if overlay.cells is not None else [], dtype=np.int64)
                values = np.unique(cells).tolist()
            ids = sorted({int(value) for value in values if int(value) >= 0})
            colours[overlay.name] = {value: MASK_COLOURS[value % len(MASK_COLOURS)] for value in ids}
        return colours

    def legend(self) -> Dict[str, List[Dict[str, Any]]]:
        """What each colour on this raster stands for, as a page lists it beside its layers — by the set's or the
        mask's name, one row per colour, in plain JSON: a set of boxes ``{label, colour}`` per label its boxes hold
        (``label`` ``None`` for its boxes without one; :meth:`box_colours`), a mask ``{value, label, colour}`` per
        class (``label`` its name where the mask names it; :meth:`mask_colours`). ``colour`` is ``#rrggbb``."""
        boxes = self.box_colours()
        masks = self.mask_colours()
        said: Dict[str, List[Dict[str, Any]]] = {}
        for overlay in self.overlays:
            if overlay.kind == "boxes":
                said[overlay.name] = [
                    {"label": label, "colour": colour_hex(colour)} for label, colour in boxes[overlay.name].items()
                ]
            else:
                classes = list(overlay.classes or [])
                said[overlay.name] = [
                    {
                        "value": value,
                        "label": label_key(classes[value]) if value < len(classes) else value,
                        "colour": colour_hex(colour),
                    }
                    for value, colour in masks.get(overlay.name, {}).items()
                ]
        return said

    def tinted(self, rgb: np.ndarray) -> np.ndarray:
        """``rgb`` — this raster coloured (:meth:`rgb`) — with every mask's cells tinted, as a new array.

        A cell of class ``id`` becomes half its colour and half the class's (``MASK_COLOURS[id]``, round again past
        the last), a half rounded up: ``(colour + class colour + 1) // 2`` per channel. A negative id is background
        and keeps its colour. The masks are tinted in the record's order, each over the one before; the cells are
        the mask's own on the raster's grid (``Overlay.cells``). Boxes are not drawn here (:meth:`outlined` draws
        them, after).

        Args:
            rgb: The raster coloured, ``(H, W, 3)`` uint8 — never drawn on.
        """
        shape = (*self.data.shape[:2], 3)
        if rgb.shape != shape:
            raise PayloadError(f"colours of shape {rgb.shape} — this raster is coloured {shape}")
        drawn = np.array(rgb, dtype=np.uint16, copy=True)  # two uint8 values and one add room in 16 bits
        palette = np.array(MASK_COLOURS, dtype=np.uint16)
        for overlay in self.overlays:
            if overlay.kind != "mask" or overlay.cells is None:
                continue
            ids = np.asarray(overlay.cells, dtype=np.int64)
            where = ids >= 0
            drawn[where] = (drawn[where] + palette[ids[where] % len(MASK_COLOURS)] + 1) // 2
        return drawn.astype(np.uint8)

    def outlined(
        self, rgb: np.ndarray, colours: Optional[Mapping[str, Mapping[Any, Tuple[int, int, int]]]] = None
    ) -> np.ndarray:
        """``rgb`` — this raster coloured (:meth:`rgb`) — with every set of boxes outlined over it, as a new array.

        A box is outlined one cell wide on the cells its place falls in (``placed()`` through the raster's axes):
        half-open, so a box covering pixels 4 to 19 at two pixels a cell is outlined on cells 2 to 9, and one smaller
        than a cell on the one cell it lies in. On an axis that falls, the cells run from its higher edge's. A box
        reaching out of the raster (a part of the picture) is cut at its edge: only the sides inside the raster are
        drawn. Each box is drawn in its label's colour (:meth:`box_colours`), the sets in the record's order; a mask
        is not drawn, nor a box whose place is not a number.

        Args:
            rgb: The raster coloured, ``(H, W, 3)`` uint8 — never drawn on.
            colours: The colours to draw in, as :meth:`box_colours` answers them — those of the raster these sets were
                taken from, so a set left out changes no other's colours; ``None`` is this raster's own. A label they
                do not hold is drawn in this raster's own colour for it.
        """
        shape = (*self.data.shape[:2], 3)
        if rgb.shape != shape:
            raise PayloadError(f"colours of shape {rgb.shape} — this raster is coloured {shape}")
        drawn = np.array(rgb, copy=True)
        height, width = shape[:2]
        own = self.box_colours()
        given = colours or {}
        for overlay in self.overlays:
            if overlay.kind != "boxes":
                continue
            placed = overlay.placed()
            labels = _labels_of(overlay, len(placed))
            known = np.isfinite(placed).all(axis=1)
            placed = placed[known]
            keys = [key for key, kept in zip(labels, known) if kept]
            # the cells each box covers, both ends included: the first its leading edge falls in, the last before
            # its trailing edge — on an axis that falls, the box's highest value is its leading edge
            across = self.x.cell(placed[:, [0, 2]])
            down = self.y.cell(placed[:, [1, 3]])
            left = np.floor(across.min(axis=1)).astype(np.int64)
            top = np.floor(down.min(axis=1)).astype(np.int64)
            right = np.maximum(left, np.ceil(across.max(axis=1)).astype(np.int64) - 1)
            bottom = np.maximum(top, np.ceil(down.max(axis=1)).astype(np.int64) - 1)
            for x0, y0, x1, y1, key in zip(left, top, right, bottom, keys):
                if x1 < 0 or y1 < 0 or x0 >= width or y0 >= height:
                    continue  # not on the raster
                columns = slice(max(x0, 0), min(x1, width - 1) + 1)
                rows = slice(max(y0, 0), min(y1, height - 1) + 1)
                colour = given.get(overlay.name, {}).get(key) or own[overlay.name][key]
                if y0 >= 0:
                    drawn[y0, columns] = colour
                if y1 < height:
                    drawn[y1, columns] = colour
                if x0 >= 0:
                    drawn[rows, x0] = colour
                if x1 < width:
                    drawn[rows, x1] = colour
        return drawn


def colour_hex(colour: Tuple[int, int, int]) -> str:
    """A colour as a page writes it: ``#rrggbb``."""
    return "#" + "".join(f"{int(channel):02x}" for channel in colour)


def label_key(label: Any) -> Any:  # None, an int or a str
    """A box's label as :meth:`Raster.box_colours` keys it: ``None`` for none, a class id (a whole number, not
    negative, a ``numpy`` one too) as an ``int``, anything else as its text."""
    if label is None:
        return None
    if isinstance(label, np.generic):
        label = label.item()
    if isinstance(label, bool):
        return str(label)
    if isinstance(label, int) and label >= 0:
        return label
    if isinstance(label, float) and label.is_integer() and label >= 0:
        return int(label)
    return str(label)


def _labels_of(overlay: "Overlay", count: int) -> List[Any]:
    """The label of each of a set's ``count`` boxes (:func:`label_key`); ``None`` for every box of a set without a
    ``label`` column of one value a box."""
    column = overlay.columns.get("label")
    if column is None or len(column) != count:
        return [None] * count
    return [label_key(label) for label in column]


def _labels_held(overlay: "Overlay") -> List[Any]:
    """Every label a set's boxes hold (:func:`label_key`), each once, in the order first held."""
    count = len(np.asarray(overlay.boxes).reshape(-1, 4))
    return list(dict.fromkeys(_labels_of(overlay, count)))


def _name_colours(names: Any) -> Dict[str, Tuple[int, int, int]]:  # a collection of str
    """A colour of :data:`LABEL_COLOURS` for each name: its hash's (CRC-32 of its UTF-8 text) — unless a name before
    it (by name) hashes alike, when it takes the next colour none of ``names`` holds (round again once all are held).
    A name keeps its own colour wherever no name sharing its hash is beside it."""
    size = len(LABEL_COLOURS)
    wanted = {name: zlib.crc32(name.encode("utf-8")) % size for name in sorted(names)}
    held: Dict[int, int] = {}  # how many names each colour is given to
    slots: Dict[str, int] = {}
    for name, slot in wanted.items():  # a colour to the first name wanting it
        if slot not in held:
            held[slot] = 1
            slots[name] = slot
    for name, slot in wanted.items():  # the others: the next colour held the least
        if name in slots:
            continue
        fewest = min(held.get(at, 0) for at in range(size))
        slots[name] = next(at for at in ((slot + step) % size for step in range(size)) if held.get(at, 0) == fewest)
        held[slots[name]] = held.get(slots[name], 0) + 1
    return {name: LABEL_COLOURS[slot] for name, slot in slots.items()}


class PayloadError(RecordstreamError, ValueError):
    """A payload that cannot be what it says — lines of different lengths, an id used twice, columns that do not
    line up — or a JSON form that is no payload."""


def _row(values: Any, what: str) -> np.ndarray:  # a list or an array
    """``values`` as one row of numbers; anything else is refused by ``what`` it was meant to be."""
    row = np.asarray(values)
    if row.ndim != 1 or (row.size and row.dtype.kind not in "iufb"):
        said = f"shape {row.shape}" if row.ndim != 1 else f"shape {row.shape} of {row.dtype}"
        raise PayloadError(f"{what} is one row of numbers, got {said}")
    return row


@dataclass(eq=False)
class Series:
    """One or more lines over one axis.

    Attributes:
        x: Each sample's position along the axis, in the order given — rising, falling or neither. A list is held
            as an array.
        lines: ``{name: values}``: one value per position for each line, in the order given.
        x_label: What the axis measures (``frequency``).
        x_unit: The unit of ``x`` (``Hz``).
        y_label: What the lines measure.
        y_unit: The unit of the lines' values.
        step: For values that COUNT what fell into bins: the extent of ``x`` each value covers, ``x`` being each
            bin's leading edge. ``None`` for samples taken at positions.
    """

    x: Any  # a list or an array; an array once built
    lines: Dict[str, Any]  # each a list or an array; an array once built
    x_label: str = ""
    x_unit: str = ""
    y_label: str = ""
    y_unit: str = ""
    step: Optional[float] = None

    def __post_init__(self) -> None:
        self.x = _row(self.x, "x")
        if not self.lines:
            raise PayloadError("a Series holds one or more lines — it was given none")
        held: Dict[str, np.ndarray] = {}
        for name, values in self.lines.items():
            line = _row(values, f"the line {str(name)!r}")
            if len(line) != len(self.x):
                raise PayloadError(f"the line {str(name)!r} has {len(line)} values for {len(self.x)} positions")
            held[str(name)] = line
        self.lines = held


@dataclass(eq=False)
class Scatter:
    """Points, each with an id.

    Attributes:
        ids: One id per point, each used once — a record's id, a box's — so a point leads back to what it stands for.
        x: Each point's first coordinate. A list is held as an array.
        y: Each point's second coordinate.
        z: Each point's third coordinate; ``None`` for points in a plane.
        value: One value per point that a drawing colours by — a number, or a class by its name; ``None`` for none.
        x_label: What ``x`` measures; ``x_unit`` its unit. ``y_…`` and ``z_…`` alike.
        value_label: What ``value`` is (``class``, ``score``).
        value_classes: The classes of ``value`` in the order a drawing gives them their colours (any other after them,
            in the order the points name it); empty: in the order the points name them. The points are drawn in their
            own order, the last on top, so points put in another order keep their colours.
        lines: Lines drawn over the points, ``{name: (x, y)}`` in the axes' units (a model's answer over the points it
            was learned from); a ``y`` that is not finite breaks its line.
        bands: Stretches of ``x`` marked behind the points, each ``(low, high, label)`` (where nothing was measured).
    """

    ids: List[str]
    x: Any  # a list or an array; an array once built
    y: Any  # a list or an array; an array once built
    z: Optional[Any] = None  # a list or an array; an array once built
    value: Optional[List[Any]] = None  # a number or a class name per point
    x_label: str = ""
    x_unit: str = ""
    y_label: str = ""
    y_unit: str = ""
    z_label: str = ""
    z_unit: str = ""
    value_label: str = ""
    value_classes: List[str] = field(default_factory=list)
    lines: Dict[str, Any] = field(default_factory=dict)  # (x, y) each, lists or arrays; arrays once built
    bands: List[Tuple[float, float, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ids = [str(point) for point in self.ids]
        self.x, self.y = _row(self.x, "x"), _row(self.y, "y")
        count = len(self.ids)
        if len(self.x) != count or len(self.y) != count:
            raise PayloadError(f"a point has an id, an x and a y — got {count} ids, {len(self.x)} x, {len(self.y)} y")
        if self.z is not None:
            self.z = _row(self.z, "z")
            if len(self.z) != count:
                raise PayloadError(f"{len(self.z)} z for {count} points")
        self.value_classes = [str(one) for one in self.value_classes]
        if self.value is not None:
            self.value = [cell.item() if getattr(cell, "ndim", None) == 0 else cell for cell in self.value]
            if len(self.value) != count:
                raise PayloadError(f"{len(self.value)} values for {count} points")
        seen: set = set()
        for point in self.ids:
            if point in seen:
                raise PayloadError(f"the id {point!r} names more than one point")
            seen.add(point)
        held: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for name, (x, y) in self.lines.items():
            held[str(name)] = (_row(x, f"the x of the line {name!r}"), _row(y, f"the y of the line {name!r}"))
            if len(held[str(name)][0]) != len(held[str(name)][1]):
                raise PayloadError(f"the line {name!r} has {len(x)} x and {len(y)} y")
        self.lines = held
        self.bands = [(float(low), float(high), str(label)) for low, high, label in self.bands]
        for low, high, label in self.bands:
            if not low < high:
                raise PayloadError(f"the band {label!r} runs from {low:g} to {high:g}: its low end comes first")


@dataclass(eq=False)
class Table:
    """Rows under named columns — or a matrix with a label per row and per column. One or the other.

    Attributes:
        columns: ``{name: values}``: one value per row under each name, every column of one length. Empty for a
            matrix.
        matrix: ``(R, C)`` numbers; ``None`` for a table of columns. A list of rows is held as an array.
        row_labels: What each row of the matrix is.
        column_labels: What each column of the matrix is.
        row_title: What the rows are (``true``); ``column_title`` what the columns are (``predicted``).
    """

    columns: Dict[str, List[Any]] = field(default_factory=dict)  # per-row values of any kind: a name, a number
    matrix: Optional[Any] = None  # a list of rows or an array; an array once built
    row_labels: List[Any] = field(default_factory=list)  # a class name, a dataset's name: any plain value
    column_labels: List[Any] = field(default_factory=list)  # as row_labels
    row_title: str = ""
    column_title: str = ""

    def __post_init__(self) -> None:
        if self.columns and self.matrix is not None:
            raise PayloadError("a Table holds named columns or a matrix, not both")
        if self.matrix is None:
            if not self.columns:
                raise PayloadError("a Table holds named columns or a matrix — it was given neither")
            self.columns = {str(name): list(values) for name, values in self.columns.items()}
            first = next(iter(self.columns))
            for name, values in self.columns.items():
                if len(values) != len(self.columns[first]):
                    raise PayloadError(
                        f"the column {name!r} has {len(values)} values and {first!r} has {len(self.columns[first])}"
                    )
            return
        matrix = np.asarray(self.matrix)
        if matrix.ndim != 2 or (matrix.size and matrix.dtype.kind not in "iufb"):
            raise PayloadError(f"a matrix is rows of numbers, got shape {matrix.shape} of {matrix.dtype}")
        self.matrix, self.row_labels, self.column_labels = matrix, list(self.row_labels), list(self.column_labels)
        if matrix.shape != (len(self.row_labels), len(self.column_labels)):
            raise PayloadError(
                f"the matrix has {matrix.shape[0]} rows and {len(self.row_labels)} row labels, "
                f"{matrix.shape[1]} columns and {len(self.column_labels)} column labels"
            )

    def rows(self) -> List[Dict[str, Any]]:  # one mapping per row: every column's value
        """A row per place — of a matrix: its label under the rows' title, then its value under each column's label."""
        if self.matrix is None:
            count = len(next(iter(self.columns.values())))
            return [{name: column[index] for name, column in self.columns.items()} for index in range(count)]
        cells = self.matrix.tolist()
        return [
            {self.row_title: label, **{str(name): cell for name, cell in zip(self.column_labels, cells[index])}}
            for index, label in enumerate(self.row_labels)
        ]


#: What is no picture: the payloads :func:`payload_json` writes.
Payload = Union[Series, Scatter, Table]

_KINDS = "series, scatter or table"


def as_json(value: Any) -> Any:  # an array, a numpy number, or what a column holds
    """``value`` as JSON holds it: an array as lists, a numpy number as a Python one, a number that is not finite
    as ``None`` — a gap, since JSON has no word for it."""
    if isinstance(value, np.ndarray):
        return as_json(value.tolist())
    if isinstance(value, np.generic):
        return as_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (list, tuple)):
        return [as_json(cell) for cell in value]
    if isinstance(value, Mapping):
        return {str(key): as_json(cell) for key, cell in value.items()}
    return value


def _along(values: np.ndarray, label: str, unit: str) -> Dict[str, Any]:
    return {"label": label, "unit": unit, "values": as_json(values)}


def payload_json(payload: Payload) -> Dict[str, Any]:  # the form's values are lists, numbers, text and null
    """``payload`` as plain JSON that says what it is under ``payload``: ``series``, ``scatter`` or ``table``.

    A page, a tool or another program reads that word and never the shape. Lines and columns are lists, so their
    order survives a reader that sorts keys; a number that is not finite is ``null``.

    Example::

        payload_json(Series(x=[0, 1], lines={"level": [3.0, 4.0]}, x_label="time", x_unit="s"))
        # {'payload': 'series', 'x': {'label': 'time', 'unit': 's', 'values': [0, 1]}, 'y': {'label': '', 'unit': ''},
        #  'lines': [{'name': 'level', 'values': [3.0, 4.0]}]}
    """
    if isinstance(payload, Series):
        form: Dict[str, Any] = {
            "payload": "series",
            "x": _along(payload.x, payload.x_label, payload.x_unit),
            "y": {"label": payload.y_label, "unit": payload.y_unit},
            "lines": [{"name": name, "values": as_json(line)} for name, line in payload.lines.items()],
        }
        if payload.step is not None:
            form["x"]["step"] = float(payload.step)
        return form
    if isinstance(payload, Scatter):
        form = {
            "payload": "scatter",
            "ids": list(payload.ids),
            "x": _along(payload.x, payload.x_label, payload.x_unit),
            "y": _along(payload.y, payload.y_label, payload.y_unit),
        }
        if payload.z is not None:
            form["z"] = _along(payload.z, payload.z_label, payload.z_unit)
        if payload.value is not None:
            form["value"] = {"label": payload.value_label, "values": as_json(payload.value)}
            if payload.value_classes:
                form["value"]["classes"] = list(payload.value_classes)
        if payload.lines:
            form["lines"] = [{"name": name, "x": as_json(x), "y": as_json(y)} for name, (x, y) in payload.lines.items()]
        if payload.bands:
            form["bands"] = [{"low": low, "high": high, "label": label} for low, high, label in payload.bands]
        return form
    if isinstance(payload, Table):
        if payload.matrix is None:
            columns = [{"name": name, "values": as_json(values)} for name, values in payload.columns.items()]
            return {"payload": "table", "columns": columns}
        return {
            "payload": "table",
            "matrix": {
                "values": as_json(payload.matrix),
                "rows": {"title": payload.row_title, "labels": as_json(payload.row_labels)},
                "columns": {"title": payload.column_title, "labels": as_json(payload.column_labels)},
            },
        }
    if isinstance(payload, Raster):
        raise PayloadError(
            "a Raster is sent as a picture (Raster.rgb), with its axes and overlays beside it — not as JSON"
        )
    raise PayloadError(f"a {type(payload).__name__} is no payload — the JSON form is of a {_KINDS}")


def _numbers(values: Any) -> np.ndarray:  # a form's list of numbers and nulls
    return np.array([np.nan if cell is None else cell for cell in values]) if None in values else np.asarray(values)


def payload_from_json(form: Mapping[str, Any]) -> Payload:  # a form as payload_json writes it
    """The payload a JSON form states — what :func:`payload_json` wrote, read back. A ``null`` among numbers is NaN."""
    kind = form.get("payload")
    if kind == "series":
        x, y = form["x"], form.get("y", {})
        return Series(
            x=_numbers(x["values"]),
            lines={line["name"]: _numbers(line["values"]) for line in form["lines"]},
            x_label=x.get("label", ""),
            x_unit=x.get("unit", ""),
            y_label=y.get("label", ""),
            y_unit=y.get("unit", ""),
            step=x.get("step"),
        )
    if kind == "scatter":
        x, y, z, value = form["x"], form["y"], form.get("z"), form.get("value")
        return Scatter(
            ids=list(form["ids"]),
            x=_numbers(x["values"]),
            y=_numbers(y["values"]),
            z=None if z is None else _numbers(z["values"]),
            value=None if value is None else list(value["values"]),
            x_label=x.get("label", ""),
            x_unit=x.get("unit", ""),
            y_label=y.get("label", ""),
            y_unit=y.get("unit", ""),
            z_label="" if z is None else z.get("label", ""),
            z_unit="" if z is None else z.get("unit", ""),
            value_label="" if value is None else value.get("label", ""),
            value_classes=[] if value is None else list(value.get("classes") or []),
            lines={line["name"]: (_numbers(line["x"]), _numbers(line["y"])) for line in form.get("lines") or []},
            bands=[(band["low"], band["high"], band.get("label", "")) for band in form.get("bands") or []],
        )
    if kind == "table":
        if "matrix" not in form:
            return Table(columns={column["name"]: list(column["values"]) for column in form["columns"]})
        matrix = form["matrix"]
        return Table(
            matrix=np.array([_numbers(row) for row in matrix["values"]]),
            row_labels=list(matrix["rows"]["labels"]),
            column_labels=list(matrix["columns"]["labels"]),
            row_title=matrix["rows"].get("title", ""),
            column_title=matrix["columns"].get("title", ""),
        )
    raise PayloadError(f"{kind!r} is no payload — a form says {_KINDS}")


__all__ = [
    "BOX_COLOURS",
    "LABEL_COLOURS",
    "MASK_COLOURS",
    "Axis",
    "Overlay",
    "OverlayKind",
    "Payload",
    "PayloadError",
    "Raster",
    "colour_hex",
    "label_key",
    "RasterKind",
    "Scatter",
    "Series",
    "Table",
    "as_json",
    "payload_from_json",
    "payload_json",
]
