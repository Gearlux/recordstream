"""``FilterSource`` — the records of a source whose entry holds one of some values, or that carry the entry at all."""

from typing import Any, Dict, Hashable, List, Optional, Set, Union

from confluid import configurable
from loggair import get_logger

from recordstream.sources.base import KeptSource, entry_values, listed

logger = get_logger(__name__)


@configurable(category="source", role="chain")
class FilterSource(KeptSource):
    """The records of ``source`` whose ``key`` holds one of ``values`` — or, with ``drop_missing``, that carry ``key``.

    A dataset limited to some of its classes is the dataset with a filter over it: the records whose ``class`` is
    ``cat`` or ``dog``. ``drop_missing`` keeps the records that carry an entry at all (the records a person
    annotated: the ones with a ``regions`` entry). With ``values`` empty and nothing dropped the filter is off — every
    record, none read to decide. A value no record holds is refused, naming the values the records hold, so a typo
    is never an empty dataset. A record without the entry holds none of the values. A set of boxes, or a
    multi-label, holds a class when one of its labels is it, named as :class:`~recordstream.summaries.ClassCounts`
    names it (:func:`~recordstream.summaries.classes_held`): the pictures holding a ``controller`` box are the
    dataset with ``key: boxes, values: controller`` over it.

    Only ``key`` is read to decide — through the source's projection, so a source whose cheap twin knows the entry
    (an archive's index names each record's class) reads no record whole — and the decision is taken once, on first
    use; the kept records are then read from ``source`` on demand, in its order.

    Args:
        source: The indexable source to keep records from (``__len__`` and ``__getitem__``).
        key: The record entry decided on (``class``: a record's label).
        values: The values kept: a name or a number, or a list of them. ``None`` or empty keeps every record that
            ``drop_missing`` keeps.
        drop_missing: Keep only the records that carry ``key``.
    """

    def __init__(
        self,
        source: Any = None,
        key: str = "",
        values: Optional[Union[str, int, List[Union[str, int]]]] = None,
        drop_missing: bool = False,
    ) -> None:
        # Lazy / zero-arg: store config only; the source is walked on first use (`indices`).
        self.source = source
        self.key = key
        self.values = values
        self.drop_missing = drop_missing
        self._indices: Optional[List[int]] = None

    def _wanted(self) -> Optional[Set[Hashable]]:
        """The values kept as a set — ``None`` when no value is asked for."""
        named = listed(self.values)
        return set(named) if named else None

    @property
    def indices(self) -> List[int]:
        """The indices of ``source`` kept, in its order — decided on first access and cached."""
        if self._indices is None:
            source = self._source()
            wanted = self._wanted()
            if wanted is None and not self.drop_missing:
                self._indices = list(range(len(source)))
                return self._indices
            if not self.key:
                raise ValueError("FilterSource: 'key' is required to keep records by an entry (e.g. key: class)")
            self._indices = self._decide(source, wanted)
        return self._indices

    def _decide(self, source: Any, wanted: Optional[Set[Hashable]]) -> List[int]:
        from recordstream.projection import project

        kept: List[int] = []
        held: Dict[Hashable, None] = {}
        for index, record in enumerate(project(source, (self.key,))):
            values = entry_values(record, self.key, index, "FilterSource")
            if values is None:
                continue
            if wanted is None:
                kept.append(index)
                continue
            for value in values:
                if not isinstance(value, Hashable):
                    raise TypeError(
                        f"FilterSource: record {index}'s {self.key!r} is {type(value).__name__} {value!r} — a value "
                        "compared must be hashable (a string, a number)"
                    )
                held[value] = None
            if wanted.intersection(values):
                kept.append(index)
        if wanted is not None:
            unheld = [value for value in listed(self.values) if value not in held]
            if unheld:
                names = ", ".join(repr(value) for value in sorted(held, key=repr))
                raise ValueError(
                    f"FilterSource: no record's {self.key!r} holds {', '.join(map(repr, unheld))} — they hold "
                    f"{names or 'nothing'}"
                )
        logger.debug(f"FilterSource: {len(kept)} of {len(source)} record(s) kept by {self.key!r}")
        return kept


__all__ = ["FilterSource"]
