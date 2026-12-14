"""``DistinctSource`` — the records of a source, each thing once: the first record of every value of some entries."""

from typing import Any, Dict, Hashable, List, Optional, Tuple

from confluid import configurable
from loggair import get_logger

from recordstream.items import item_value
from recordstream.sources.base import KeptSource

logger = get_logger(__name__)


@configurable(category="source", role="chain")
class DistinctSource(KeptSource):
    """The records of ``source`` without the repeated ones: of the records whose ``by`` entries hold the same values,
    only the first.

    Two datasets read end to end may hold the same thing twice — a version made of a part of the other, the same
    capture exported in two sets — and what is counted or fitted over them would weigh it double. ``by`` names the
    entries that say which thing a record is (a capture's file and the start of the cut); every one of them must
    agree for two records to be the same, whatever else they carry. A record without one of the entries holds nothing
    there, which agrees only with another record without it; an entry no record carries is refused, so a typo never
    makes one record of a dataset. With ``by`` empty every record is kept, none read to decide.

    Only ``by`` is read to decide — through the source's projection — and the decision is taken once, on first use;
    the kept records are then read from ``source`` on demand, in its order.

    Args:
        source: The indexable source to keep records from (``__len__`` and ``__getitem__``).
        by: The record entries that together say which thing a record is (``file``, ``start_s``).
    """

    def __init__(self, source: Any = None, by: Optional[List[str]] = None) -> None:
        # Lazy / zero-arg: store config only; the source is walked on first use (`indices`).
        self.source = source
        self.by = [str(entry) for entry in by] if by else []
        self._indices: Optional[List[int]] = None

    @property
    def indices(self) -> List[int]:
        """The indices of ``source`` kept, in its order — decided on first access and cached."""
        if self._indices is None:
            source = self._source()
            self._indices = self._decide(source) if self.by else list(range(len(source)))
        return self._indices

    def _decide(self, source: Any) -> List[int]:
        from recordstream.projection import project

        first: Dict[Tuple[Hashable, ...], int] = {}
        unheld = set(self.by)
        for index, record in enumerate(project(source, tuple(self.by))):
            unheld.difference_update(record)
            values = tuple((entry in record, item_value(record.get(entry))) for entry in self.by)
            for entry, (_held, value) in zip(self.by, values):
                if not isinstance(value, Hashable):
                    raise TypeError(
                        f"DistinctSource: record {index}'s {entry!r} is {type(value).__name__} — a value compared must "
                        "be hashable (a string, a number)"
                    )
            first.setdefault(values, index)
        if unheld and len(source):
            raise ValueError(f"DistinctSource: no record carries {', '.join(map(repr, sorted(unheld)))}")
        kept = list(first.values())
        logger.debug(f"DistinctSource: {len(kept)} of {len(source)} record(s) kept, the first of each {self.by}")
        return kept


__all__ = ["DistinctSource"]
