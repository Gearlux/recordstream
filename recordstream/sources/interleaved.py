"""``InterleavedSource`` — every record of a source, its classes taking turns, a few records at a time."""

from collections import deque
from typing import Any, Deque, Dict, Hashable, List, Optional, Set, Tuple

from confluid import configurable
from loggair import get_logger

from recordstream.items import is_class_id
from recordstream.sources.base import ReorderedSource, entry_values

logger = get_logger(__name__)


def _class_order(value: Hashable) -> Tuple[int, Any, str]:
    """Where a class comes in the turns: class ids ascending, then every other value (a class name) by its text."""
    if is_class_id(value):
        return (0, value, "")
    return (1, 0, str(value))


@configurable(category="source", role="chain")
class InterleavedSource(ReorderedSource):
    """Every record of ``source``, its classes taking turns: ``per_class`` records of the first class, then as many of
    the second, and so on, round after round until every record is listed.

    What a dataset is annotated through when its first annotations should cover every class: the first rows are a few
    records of each class, not hundreds of the first one. ``per_class: 2`` over seven records whose ``class`` is
    ``cat dog cat bird cat dog cat`` lists them ``3 0 2 1 5 4 6``: bird 3, cat 0 and 2, dog 1 and 5, then cat 4 and 6.

    - The classes take turns in order: class ids ascending (read by :func:`~recordstream.items.is_class_id`, so a
      numpy or torch id is the same class as the plain number), then class names alphabetically.
    - A record holding several classes (a set of boxes, a multi-label, read as
      :func:`~recordstream.summaries.classes_held` reads them) is listed once, at the first turn that reaches it; a
      later turn takes its class's next record instead.
    - A record holding no class — no ``key`` entry, ``None``, an empty set of boxes — comes after every class's
      records, in the source's order.

    Every record is listed once and none is dropped; a record keeps its source's id, so whatever is kept by record
    id — an annotation made on a row, a tag — is the source record's own. Only ``key`` is read to decide, through the
    source's projection, once, on first use; the order is then kept, and the records are read from ``source`` on
    demand.

    YAML::

        by_class: !class:recordstream.sources.interleaved.InterleavedSource
          source: !ref:animals
          key: class
          per_class: 3

    Args:
        source: The indexable source to list the records of (``__len__`` and ``__getitem__``).
        key: The record entry holding a record's class (``class``: a record's label; ``boxes``: a picture's boxes).
        per_class: How many records of one class are listed before the next class's turn; at least 1.
    """

    def __init__(self, source: Any = None, key: str = "class", per_class: int = 3) -> None:
        # Lazy / zero-arg: store config only; the source is walked on first use (`indices`).
        self.source = source
        self.key = key
        self.per_class = per_class
        self._indices: Optional[List[int]] = None

    @property
    def indices(self) -> List[int]:
        """The source's places in the order the classes take turns — decided on first access and kept."""
        if self._indices is None:
            per_class = self.per_class
            if isinstance(per_class, bool) or not isinstance(per_class, int) or per_class < 1:
                raise ValueError(
                    f"InterleavedSource: per_class must be a whole number of at least 1, got {per_class!r}"
                )
            if not self.key:
                raise ValueError("InterleavedSource: 'key' is required — the entry holding a record's class")
            self._indices = self._decide(self._source(), per_class)
        return self._indices

    def _decide(self, source: Any, per_class: int) -> List[int]:
        from recordstream.projection import project

        held: Dict[Hashable, Deque[int]] = {}
        unclassed: List[int] = []
        for index, record in enumerate(project(source, (self.key,))):
            values = [
                value for value in entry_values(record, self.key, index, "InterleavedSource") or [] if value is not None
            ]
            if not values:
                unclassed.append(index)
                continue
            for value in values:
                if is_class_id(value):
                    value = int(value)  # a numpy or torch id is the same class as the plain int
                elif not isinstance(value, Hashable):
                    raise TypeError(
                        f"InterleavedSource: record {index}'s {self.key!r} is {type(value).__name__} {value!r} — a "
                        "class must be hashable (a string, a number)"
                    )
                held.setdefault(value, deque()).append(index)
        if not held:
            raise ValueError(
                f"InterleavedSource: no record's {self.key!r} holds a class — check the key (every record would keep "
                "its place)"
            )
        order = sorted(held, key=_class_order)
        listed: Set[int] = set()
        kept: List[int] = []
        while any(held[name] for name in order):
            for name in order:
                taken = 0
                waiting = held[name]
                while taken < per_class and waiting:
                    place = waiting.popleft()
                    if place not in listed:
                        listed.add(place)
                        kept.append(place)
                        taken += 1
        kept.extend(unclassed)
        logger.debug(
            f"InterleavedSource: {len(kept)} record(s), {len(order)} class(es) by {self.key!r}, {per_class} at a time"
        )
        return kept


__all__ = ["InterleavedSource"]
