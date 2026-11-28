"""Payloads — what a drawing view answers with, before anything is coloured.

A view does not hand back pixels in a colormap. It hands back WHAT is drawn: the raster as it was photographed or
measured, the axes its cells lie on, the range its values span and the boxes lying on it. Colouring is a second
step (:meth:`Raster.rgb`), so another colormap or another range draws the same payload again without going back
to the record:

* :class:`Axis` — where a raster's cells lie along one direction;
* :class:`Overlay` — a set of boxes lying on a raster, each box with its columns;
* :class:`Raster` — the pixels or values, their two axes, their range and their overlays.

The colours are the one renderer's: :func:`recordstream.ops.image.normalize_to_uint8` quantizes and the colormap
table of :mod:`recordstream.ops.image` colours, so a payload coloured here and a value drawn by ``value_to_image``
agree byte for byte.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, overload

import numpy as np

from recordstream.frames import IDENTITY, FrameMap, map_boxes

# The colormap table is the renderer's own: a second one here could colour a payload unlike a preview.
from recordstream.ops.image import Colormap, _apply_colormap, normalize_to_uint8

#: What a raster holds: a ``picture`` (bytes or yes/no cells, or several planes of colour) or ``values`` (one plane of
#: measured numbers, kept as numbers so a viewer can state and re-range them).
RasterKind = Literal["picture", "values"]


@dataclass(frozen=True)
class Axis:
    """One axis of a raster: cell ``i`` covers ``[start + i * step, start + (i + 1) * step)``.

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


@dataclass(eq=False)
class Overlay:
    """A set of boxes lying on a raster.

    Attributes:
        name: The record entry holding the set.
        boxes: The boxes as the set states them: ``[N, 4]`` rows of ``[x0, y0, x1, y1]``, x rightward, y downward.
        canvas: The ``(H, W)`` raster the boxes are stated in.
        into: The mapping from that canvas into the raster's axes (``recordstream.frames``): the identity for a
            set stated in the raster's own pixels.
        columns: What each box carries, one value per box under a name for ONE box: ``label`` (a class name
            where the set's classes reach it), ``score``, and each of the set's per-box extras.
    """

    name: str
    boxes: np.ndarray
    canvas: Tuple[int, int]
    into: FrameMap = IDENTITY
    # per-box values of any kind: a name, a number, a vector
    columns: Dict[str, List[Any]] = field(default_factory=dict)

    def placed(self) -> np.ndarray:
        """The boxes in the raster's axes — where a drawing puts them."""
        return map_boxes(self.boxes, self.into)

    def rows(self) -> List[Dict[str, Any]]:  # one mapping per box: its geometry and every column's value
        """A row per box: ``box`` as the set states it, then every column."""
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
        low: The lowest finite value of the WHOLE plane the raster was drawn from — also when ``data`` is a
            smaller copy of it. ``None`` for a picture in colour.
        high: The highest finite value, as ``low``.
        overlays: The sets of boxes lying on the raster.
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


__all__ = ["Axis", "Overlay", "Raster", "RasterKind"]
