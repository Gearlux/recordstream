"""``PieceSource`` — every piece of every picture of a source, side by side, each cut with its boxes."""

from typing import Any, Iterator, List, Optional, Tuple

from confluid import configurable

from recordstream.items import Record
from recordstream.ops.crop import RandomCropDetection

__all__ = ["PieceSource"]


@configurable(category="source")
class PieceSource:
    """Every piece of every picture of ``source``, side by side: one record per ``height`` x ``width`` piece.

    A picture is cut along its rows and its columns at whole multiples of the piece — never overlapping, so each pixel
    lies in exactly one piece — and a piece reaching past the picture's edge is padded with the picture's median.
    Each piece is :meth:`RandomCropDetection.cut` at its place: its boxes moved, clipped, a box left under
    ``min_size_px`` dropped, its outlines clipped. A box across a piece edge is so cut into each piece it crosses.

    Indexable (a validation set a data loader reads by index): piece ``i`` is a place in the list of every picture's
    pieces, in picture order, each picture's rows top to bottom and its columns left to right. The list is made on
    first use by reading every picture once; construction touches nothing. A picture is read again for its pieces,
    once for a run of its pieces asked in order (the last picture read is kept). Each record gets a ``piece`` entry:
    ``{"picture", "top", "left"}`` — the picture's index in ``source`` and the piece's top-left pixel.

    Args:
        source: An indexable source of pictures (``__len__`` and ``__getitem__``), each record holding its picture
            at ``input_key`` and its ``Boxes`` at ``target_key``.
        height: The piece's height in pixels; required at use (``0`` = unset).
        width: The piece's width in pixels; required at use (``0`` = unset).
        min_size_px: A box the cut leaves narrower or lower than this many pixels is dropped with its label.
        input_key: Record key carrying the picture (default ``"image"``).
        target_key: Record key carrying the ``Boxes``; a record without it has its picture cut alone.
    """

    def __init__(
        self,
        source: Any = None,
        height: int = 0,
        width: int = 0,
        min_size_px: float = 3.0,
        input_key: str = "image",
        target_key: str = "target",
    ) -> None:
        # Store only (zero-arg construction): the pictures are counted on first use.
        self.source = source
        self.height = int(height)
        self.width = int(width)
        self.min_size_px = float(min_size_px)
        self.input_key = str(input_key)
        self.target_key = str(target_key)
        self._places: Optional[List[Tuple[int, int, int]]] = None
        self._last: Optional[Tuple[int, Record]] = None

    def _cutter(self) -> RandomCropDetection:
        return RandomCropDetection(
            height=self.height,
            width=self.width,
            min_size_px=self.min_size_px,
        )

    def _picture(self, record: Record) -> Any:
        if self.input_key not in record:
            raise ValueError(f"PieceSource: no {self.input_key!r} in the record (keys: {list(record)})")
        return record[self.input_key]

    @property
    def places(self) -> List[Tuple[int, int, int]]:
        """``(picture, top, left)`` of every piece, in order — made on first use by reading every picture once."""
        if self._places is None:
            if self.height < 1 or self.width < 1:
                raise ValueError(f"PieceSource: height and width must be set (got {self.height} x {self.width})")
            source = self.source
            if source is None or not hasattr(source, "__len__") or not hasattr(source, "__getitem__"):
                raise TypeError(f"PieceSource: source must be indexable (__len__ and __getitem__), got {source!r}")
            cutter = self._cutter()
            places: List[Tuple[int, int, int]] = []
            for picture in range(len(source)):
                rows, columns = cutter.pixels_of(self._picture(source[picture])).shape[:2]
                places += [
                    (picture, top, left)
                    for top in range(0, rows, self.height)
                    for left in range(0, columns, self.width)
                ]
            self._places = places
        return self._places

    @property
    def class_names(self) -> List[str]:
        """The source's class names — a consumer reads the vocabulary without walking a record."""
        return list(self.source.class_names)

    def whole_ids(self) -> List[str]:
        """For every piece, the id of the picture it was cut from (:func:`~recordstream.record_id.whole_ids`)."""
        from recordstream.record_id import whole_ids

        own = whole_ids(self.source)
        return [own[picture] for picture, _, _ in self.places]

    def __len__(self) -> int:
        return len(self.places)

    def __getitem__(self, index: int) -> Record:
        places = self.places
        if not 0 <= index < len(places):
            raise IndexError(f"PieceSource: piece {index} of {len(places)}")
        picture, top, left = places[index]
        if self._last is None or self._last[0] != picture:
            self._last = (picture, self.source[picture])
        whole = self._last[1]
        out = dict(whole)
        piece, target = self._cutter().cut(self._picture(whole), whole.get(self.target_key), top, left)
        out[self.input_key] = piece
        if self.target_key in whole:
            out[self.target_key] = target
        out["piece"] = {"picture": picture, "top": top, "left": left}
        return out

    def __iter__(self) -> Iterator[Record]:
        for index in range(len(self)):
            yield self[index]
