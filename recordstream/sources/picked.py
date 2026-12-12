"""``PickedSource`` — the records of a source named by their ids, in the source's order or the list's."""

from typing import Any, Collection, Iterator, List, Optional

from confluid import configurable

from recordstream.items import Record
from recordstream.sources.base import _guard_live_source, _pass_through


@configurable(category="source")
class PickedSource:
    """The records of ``source`` named by ``ids`` (their record ids), in the source's order — in the list's own with
    ``as_listed``.

    A part of a dataset chosen by name — the records an app's filter kept, a slice — read as a dataset of its own: its
    records, their ids and a walk of some of their entries all come from the source through ``indices``, as through
    every view of a source. The source's ids are listed once (:func:`~recordstream.record_id.record_ids`); no record
    is read to find one. An id named twice is one record.

    The wrapped source must implement ``__len__`` and ``__getitem__``.

    Args:
        source: The underlying indexable source (defaults to ``None``; validated lazily on first use).
        ids: The ids of the records kept; an id the source holds no record of is refused when the records are first
            asked for.
        as_listed: Read the records in the order ``ids`` names them, not in the source's.
    """

    def __init__(self, source: Any = None, ids: Optional[List[str]] = None, as_listed: bool = False) -> None:
        self.source = source
        self.ids = ids
        self.as_listed = as_listed
        self._indices: Optional[List[int]] = None

    @property
    def indices(self) -> List[int]:
        """The source's places of the records named, ascending or ``as_listed`` — worked out on first use and kept."""
        if self._indices is None:
            from recordstream.record_id import NoSuchRecord, record_ids

            source = self.source
            _guard_live_source(source, "PickedSource.source")
            if source is None or not hasattr(source, "__len__") or not hasattr(source, "__getitem__"):
                raise TypeError(
                    f"PickedSource requires a source supporting __len__ and __getitem__; got {type(source).__name__}"
                )
            listed = record_ids(source)
            places = {record_id: place for place, record_id in enumerate(listed)}
            named = list(dict.fromkeys(str(record_id) for record_id in (self.ids or [])))
            missing = [record_id for record_id in named if record_id not in places]
            if missing:
                more = f" (and {len(missing) - 1} more)" if len(missing) > 1 else ""
                like = f"its ids are like {listed[0]!r}" if listed else "it holds no records"
                raise NoSuchRecord(f"PickedSource: the source holds no record {missing[0]!r}{more} — {like}")
            found = [places[record_id] for record_id in named]
            self._indices = found if self.as_listed else sorted(found)
        return self._indices

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """Yield the records named carrying only ``keys`` — through the SOURCE's own walk (:class:`~recordstream.
        projection.SupportsProjection`), so a pick never makes a key-restricted walk dearer than the source's."""
        from recordstream.projection import project_indices

        yield from project_indices(self.source, keys, self.indices)

    def __iter__(self) -> Iterator[Record]:
        for index in self.indices:
            yield _pass_through(self.source[index])

    def __getitem__(self, index: int) -> Any:
        return _pass_through(self.source[self.indices[index]])

    def __len__(self) -> int:
        return len(self.indices)
