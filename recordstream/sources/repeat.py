"""``RepeatSource`` — every record of an indexable source, ``times`` times over."""

from typing import Any, Collection, Iterator, List, Optional

from confluid import configurable

from recordstream.items import Record
from recordstream.sources.base import _guard_live_source, _pass_through

#: The entry a record read again carries: which time it is, counted from 1 (the first time's records carry none).
COPY = "copy"


@configurable(category="source")
class RepeatSource:
    """The records of ``source``, the whole of it read ``times`` times, one time after the other.

    What an augmented dataset is written from: a stream whose ops draw at random makes another record of each
    copy, so a dataset of 100 records read 3 times is written as 300. The first time's records keep their ids; a
    record of time ``k`` (counted from 0) is named ``<id>~<k>``, so a sink that names what it writes by the record's
    id writes every copy. With ``times: 1`` the source is read as it is.

    A record read again also SAYS which copy it is: the entry ``copy`` (:data:`COPY`), ``k`` for time ``k``, none the
    first time. An op that draws its values from the record itself — a seed and the record's file — reads it, so
    each copy is drawn on its own and the same copy the same way every run.

    Nothing is copied: a record is read from ``source`` each time it is asked for.

    YAML::

        copies: !class:recordstream.sources.repeat.RepeatSource
          source: !ref:parent
          times: 3

    Args:
        source: The indexable source to repeat (``__len__`` and ``__getitem__``; validated lazily on first use).
        times: How many times the source is read; at least 1 (checked at use).
    """

    def __init__(self, source: Any = None, times: int = 1) -> None:
        # Lazy / zero-arg: store config only; the source is measured on first use (`indices`).
        self.source = source
        self.times = times
        self._indices: Optional[List[int]] = None

    @property
    def indices(self) -> List[int]:
        """The source's places, the whole run of them ``times`` times — computed on first use."""
        if self._indices is None:
            source = self.source
            _guard_live_source(source, "RepeatSource.source")
            if source is None or not hasattr(source, "__len__") or not hasattr(source, "__getitem__"):
                raise TypeError(
                    "RepeatSource requires a source supporting __len__ and __getitem__; " f"got {type(source).__name__}"
                )
            if isinstance(self.times, bool) or not isinstance(self.times, int) or self.times < 1:
                raise ValueError(f"RepeatSource: times must be a whole number of at least 1, got {self.times!r}")
            self._indices = list(range(len(source))) * self.times
        return self._indices

    def record_ids(self) -> List[str]:
        """Every record's id: the source's own the first time, ``<id>~<k>`` for time ``k``."""
        from recordstream.record_id import record_ids

        own = record_ids(self.source)
        count = len(own)
        return [own[place] if at < count else f"{own[place]}~{at // count}" for at, place in enumerate(self.indices)]

    def whole_ids(self) -> List[str]:
        """For every record, the id of the record it was cut from: the same one each time it is read."""
        from recordstream.record_id import whole_ids

        own = whole_ids(self.source)
        return [own[place] for place in self.indices]

    @property
    def record_ids_are_keys(self) -> bool:
        """Whether the ids are the source's own names for its records, not their places."""
        from recordstream.record_id import has_record_keys

        return has_record_keys(self.source)

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """Yield each record carrying only ``keys``, through the source's own walk, once per time."""
        from recordstream.projection import project_indices

        count = len(self.indices) // self.times
        for time in range(self.times):
            for record in project_indices(self.source, keys, self.indices[:count]):
                yield self._copy(record, time) if COPY in keys else record

    @staticmethod
    def _copy(record: Any, time: int) -> Any:
        """``record`` as time ``time`` hands it on: itself the first time, then with its :data:`COPY` entry."""
        return {**record, COPY: time} if time and isinstance(record, dict) else _pass_through(record)

    def __iter__(self) -> Iterator[Record]:
        count = len(self.indices) // self.times
        for at, index in enumerate(self.indices):
            yield self._copy(self.source[index], at // count if count else 0)

    def __getitem__(self, index: int) -> Any:
        count = len(self.indices) // self.times
        at = range(len(self.indices))[index]
        return self._copy(self.source[self.indices[at]], at // count if count else 0)

    def __len__(self) -> int:
        return len(self.indices)
