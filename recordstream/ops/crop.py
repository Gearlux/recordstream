"""``RandomCropDetection`` — a fixed-size piece of a picture, cut together with its boxes and mask outlines.

A detector whose training loop resizes every picture itself (RF-DETR) can only be handed pictures of one shape once a
seg model's masks are batched: its batch pads the pictures to one size but joins the masks as they come, so two
pictures of different shapes in a batch stop the run (``Sizes of tensors must match except in dimension 0``). A
picture of a whole capture — 504 columns of band, as many rows as the capture has time — is any height from 100 to
7 000 rows. This step cuts every picture to ONE size BEFORE the loop sees it, in the picture's own pixels: a piece
``height`` x ``width`` at a random place (training), the middle one (validation, the same every epoch) or the one
that keeps the most boxes (``densest`` — a dataset of smaller pictures, one piece a picture); a picture shorter
or narrower than the piece is padded with its median, never stretched (the tiled pictures' rule). Its boxes
move with the piece and are clipped to it, a box left smaller than ``min_size_px`` either way dropped with its label;
its mask outlines (``Boxes.extras[POLYGONS]``, :data:`recordstream.items.POLYGONS`) are clipped exactly to the piece.

``recordstream.sources.piece.PieceSource`` makes the same cut at every place of a picture: each picture in
side-by-side pieces, one record each, for a validation that scores every pixel of every picture once instead of its
middle piece. It is a SOURCE, not a step: a step that makes several records from one turns a stream iterable-only, and
a data loader reads a validation set by index.

"""

import dataclasses
import random
from typing import Any, List, Literal, Optional, Sequence, Tuple

import numpy as np
from confluid import configurable

from recordstream._compat import is_torch_tensor
from recordstream.items import POLYGONS, Boxes, Image, NDArrayItem, Record, item_data, with_data
from recordstream.transform import Transform

#: Where the piece is cut: anywhere (training), the middle (validation — the same piece every epoch), or where it
#: keeps the most boxes (the same piece every call).
Placement = Literal["random", "centre", "densest"]

Ring = List[List[float]]

__all__ = ["Placement", "RandomCropDetection"]


def _clip_ring(ring: Sequence[Sequence[float]], width: float, height: float) -> Ring:
    """``ring`` clipped to the rectangle ``[0, width] x [0, height]`` (Sutherland–Hodgman: exact for a convex window,
    so a concave outline keeps its shape inside the piece)."""
    points: List[Tuple[float, float]] = [(float(x), float(y)) for x, y in ring]
    edges = (
        (lambda p: p[0] >= 0.0, lambda a, b: _cross_x(a, b, 0.0)),
        (lambda p: p[0] <= width, lambda a, b: _cross_x(a, b, width)),
        (lambda p: p[1] >= 0.0, lambda a, b: _cross_y(a, b, 0.0)),
        (lambda p: p[1] <= height, lambda a, b: _cross_y(a, b, height)),
    )
    for inside, cross in edges:
        if not points:
            break
        kept: List[Tuple[float, float]] = []
        previous = points[-1]
        for current in points:
            if inside(current):
                if not inside(previous):
                    kept.append(cross(previous, current))
                kept.append(current)
            elif inside(previous):
                kept.append(cross(previous, current))
            previous = current
        points = kept
    return [[x, y] for x, y in points]


def _cross_x(a: Tuple[float, float], b: Tuple[float, float], x: float) -> Tuple[float, float]:
    t = (x - a[0]) / (b[0] - a[0])
    return x, a[1] + t * (b[1] - a[1])


def _cross_y(a: Tuple[float, float], b: Tuple[float, float], y: float) -> Tuple[float, float]:
    t = (y - a[1]) / (b[1] - a[1])
    return a[0] + t * (b[0] - a[0]), y


def _area(ring: Ring) -> float:
    xs, ys = np.asarray(ring, dtype=float).T
    return float(abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1))) / 2)


@configurable(category="op", group="detection", role="augment")
class RandomCropDetection(Transform):
    """Cut a picture to a ``height`` x ``width`` piece with its boxes and mask outlines (module docstring).

    ``random`` draws the piece's place from Python's ``random`` module, which a data loader seeds per worker and per
    epoch — each epoch cuts new pieces; ``random.seed`` makes a run repeat.

    Args:
        height: The piece's height in pixels (time rows of a waterfall); required at use (``0`` = unset).
        width: The piece's width in pixels (frequency columns); required at use (``0`` = unset).
        placement: ``random`` — anywhere the piece fits, ends included; ``centre`` — the middle piece, every call;
            ``densest`` — the piece that keeps the most boxes (a box counts when the cut leaves it ``min_size_px``
            both ways), every call the same one. Pieces keeping as many are told apart by the box area they keep,
            then by how near the picture's middle they start. A picture without boxes gets the middle piece.
        min_size_px: A box the cut leaves narrower or lower than this many pixels is dropped with its label.
        input_key: Record key carrying the picture (default ``"image"``).
        target_key: Record key carrying the ``Boxes``; a record without it has its picture cut alone.
    """

    consumes = (Boxes,)
    produces = (Boxes,)

    def __init__(
        self,
        height: int = 0,
        width: int = 0,
        placement: Placement = "random",
        min_size_px: float = 3.0,
        input_key: str = "image",
        target_key: str = "target",
    ) -> None:
        super().__init__()
        # Store only (zero-arg construction); the size is checked at use — the placement by confluid, when built.
        self.height = int(height)
        self.width = int(width)
        self.placement: Placement = placement
        self.min_size_px = float(min_size_px)
        self.input_key = str(input_key)
        self.target_key = str(target_key)

    def _start(self, size: int, piece: int) -> int:
        """Where the piece starts along an axis of ``size`` pixels (0 when the picture is no larger)."""
        room = size - piece
        if room <= 0:
            return 0
        return random.randint(0, room) if self.placement == "random" else room // 2

    def _starts(self, low: np.ndarray, high: np.ndarray, size: int, piece: int) -> np.ndarray:
        """The places along an axis of ``size`` pixels a densest piece can start at, for boxes spanning
        ``low``..``high`` there. The boxes a piece keeps, and the area it keeps of them, change only where a piece
        edge meets a box edge (or comes ``min_size_px`` inside it) — so the best piece starts at one of those places,
        the axis's two ends or its middle."""
        room = size - piece
        if room <= 0:
            return np.zeros(1, dtype=int)
        edges = np.concatenate([low + self.min_size_px - piece, high - piece, low, high - self.min_size_px])
        starts = np.concatenate([np.floor(edges), np.ceil(edges), [0, room // 2, room]])
        return np.unique(starts.clip(0, room).astype(int))

    @staticmethod
    def _inside(low: np.ndarray, high: np.ndarray, starts: np.ndarray, piece: int) -> np.ndarray:
        """``[start, box]``: how many pixels of each box a piece starting at ``start`` keeps along the axis — the
        clip :meth:`_cut_boxes` makes."""
        kept: np.ndarray = (high - starts[:, None]).clip(0.0, piece) - (low - starts[:, None]).clip(0.0, piece)
        return kept

    def _densest(self, target: Boxes, rows: int, columns: int) -> Tuple[int, int]:
        """``(top, left)`` of the piece that keeps the most of ``target``'s boxes (class docstring)."""
        boxes = self._xyxy(target)
        tops = self._starts(boxes[:, 1], boxes[:, 3], rows, self.height)
        lefts = self._starts(boxes[:, 0], boxes[:, 2], columns, self.width)
        high = self._inside(boxes[:, 1], boxes[:, 3], tops, self.height)
        wide = self._inside(boxes[:, 0], boxes[:, 2], lefts, self.width)
        high_kept, wide_kept = high >= self.min_size_px, wide >= self.min_size_px
        # [top, left]: a box is kept when both axes keep it, so the count and the kept area are products over boxes
        count = high_kept.astype(float) @ wide_kept.astype(float).T
        area = (high * high_kept) @ (wide * wide_kept).T
        off_middle = (
            np.abs(tops - max(rows - self.height, 0) / 2)[:, None]
            + np.abs(lefts - max(columns - self.width, 0) / 2)[None, :]
        )
        # most boxes, then most box area, then nearest the middle; what is left equal, the first top then left
        best = np.lexsort((off_middle.ravel(), -area.ravel(), -count.ravel()))[0]
        top, left = np.unravel_index(best, count.shape)
        return int(tops[top]), int(lefts[left])

    @staticmethod
    def _xyxy(target: Boxes) -> np.ndarray:
        """``target``'s boxes as an ``[n, 4]`` float array."""
        boxes = np.asarray(target.boxes.detach().cpu() if is_torch_tensor(target.boxes) else target.boxes, dtype=float)
        return boxes.reshape(-1, 4)

    def _cut(self, pixels: np.ndarray, top: int, left: int) -> np.ndarray:
        """The piece of ``pixels`` at ``(top, left)``, padded with the picture's median where it falls short."""
        piece = pixels[top : top + self.height, left : left + self.width]
        if piece.shape[0] == self.height and piece.shape[1] == self.width:
            return np.ascontiguousarray(piece)
        fill = np.median(pixels.reshape(pixels.shape[0], pixels.shape[1], -1), axis=(0, 1)).astype(pixels.dtype)
        out = np.empty((self.height, self.width) + pixels.shape[2:], dtype=pixels.dtype)
        out[...] = fill.reshape(pixels.shape[2:]) if pixels.ndim == 3 else fill[0]
        out[: piece.shape[0], : piece.shape[1]] = piece
        return out

    def _cut_boxes(self, target: Boxes, top: int, left: int) -> Boxes:
        boxes = self._xyxy(target) - np.array([left, top, left, top], dtype=float)
        boxes[:, 0::2] = boxes[:, 0::2].clip(0.0, self.width)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0.0, self.height)
        keep = ((boxes[:, 2] - boxes[:, 0]) >= self.min_size_px) & ((boxes[:, 3] - boxes[:, 1]) >= self.min_size_px)
        count = len(boxes)
        extras = dict(target.extras or {})
        for key, value in list(extras.items()):
            if key == POLYGONS and value is not None:
                extras[key] = [self._cut_rings(rings, top, left) for rings, k in zip(value, keep) if k]
            elif isinstance(value, (list, tuple, np.ndarray)) and len(value) == count:
                extras[key] = [v for v, k in zip(value, keep) if k]  # a per-box column follows its boxes
        return dataclasses.replace(
            target,
            boxes=self._like(target.boxes, boxes[keep]),
            labels=self._like(target.labels, np.asarray(self._numpy(target.labels)).reshape(-1)[keep]),
            canvas=(self.height, self.width),
            extras=extras,
        )

    def _cut_rings(self, rings: Optional[Sequence[Ring]], top: int, left: int) -> List[Ring]:
        """An instance's outlines in the piece's pixels; one cut away entirely is dropped, so an instance whose
        outlines all lie outside keeps none — its box is then its mask."""
        kept: List[Ring] = []
        for ring in rings or ():
            moved = [[float(x) - left, float(y) - top] for x, y in ring]
            clipped = _clip_ring(moved, float(self.width), float(self.height))
            if len(clipped) >= 3 and _area(clipped) > 0.0:  # a ring clipped to a sliver of an edge is no outline
                kept.append(clipped)
        return kept

    @staticmethod
    def _numpy(value: Any) -> Any:
        return value.detach().cpu().numpy() if is_torch_tensor(value) else value

    @staticmethod
    def _like(original: Any, values: np.ndarray) -> Any:
        """``values`` as the framework ``original`` was (torch stays torch, numpy numpy), its dtype kept."""
        if is_torch_tensor(original):
            import torch

            return torch.as_tensor(values, dtype=original.dtype)
        return np.asarray(values, dtype=np.asarray(original).dtype)

    def _picture(self, record: Record) -> Tuple[Any, np.ndarray]:
        """The record's picture item and its pixels, refused when the piece size is unset or the picture is missing
        or already tensorized."""
        if self.height < 1 or self.width < 1:
            raise ValueError(f"RandomCropDetection: height and width must be set (got {self.height} x {self.width})")
        if self.input_key not in record:
            raise ValueError(f"RandomCropDetection: no {self.input_key!r} in the record (keys: {list(record)})")
        item = record[self.input_key]
        pixels = np.asarray(item_data(item))
        if isinstance(item, Image) and item.layout == "CHW":
            raise ValueError("RandomCropDetection: a CHW picture — cut it before it is tensorized (HWC or 2-D)")
        return item, pixels

    def cut_at(self, record: Record, top: int, left: int) -> Record:
        """``record`` with its picture cut to the piece whose top-left pixel is ``(top, left)`` and its boxes and
        outlines cut with it — the one cut this step and :class:`PieceSource` make."""
        item, pixels = self._picture(record)
        out = dict(record)
        piece = self._cut(pixels, top, left)
        out[self.input_key] = with_data(item, piece) if isinstance(item, NDArrayItem) else piece
        target = record.get(self.target_key)
        if isinstance(target, Boxes):
            out[self.target_key] = self._cut_boxes(target, top, left)
        return out

    def __call__(self, record: Record) -> Record:
        _, pixels = self._picture(record)
        rows, columns = pixels.shape[:2]
        target = record.get(self.target_key)
        if self.placement == "densest" and isinstance(target, Boxes):
            top, left = self._densest(target, rows, columns)
        else:
            top, left = self._start(rows, self.height), self._start(columns, self.width)
        return self.cut_at(record, top, left)
