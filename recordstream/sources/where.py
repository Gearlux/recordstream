"""``WhereSource`` — the records of a source that meet conditions on their entries, combined by all, any and not."""

from fnmatch import fnmatchcase
from typing import Any, Collection, Dict, Hashable, Iterator, List, Mapping, Optional, Set, Tuple

from confluid import configurable
from loggair import get_logger

from recordstream.items import Boxes, MultiLabel, Record, item_value
from recordstream.sources.base import _guard_live_source, _pass_through
from recordstream.sources.filter import _Kept, _listed

logger = get_logger(__name__)

#: The tests a condition makes of its entry: ``is`` one of some values, ``matches`` one of some patterns.
TESTS = ("is", "matches")
#: The ways conditions are combined: ``all`` / ``any`` of a list, ``not`` of one.
GROUPS = ("all", "any", "not")

# A condition checked: ("all" | "any", [conditions], path), ("not", condition, path), or
# ("is" | "matches", entry, values, path).
_Condition = Tuple[Any, ...]


@configurable(category="source")
class WhereSource:
    """The records of ``source`` that meet the conditions ``where`` sets on their entries.

    A condition is one test of one entry — ``{entry: class, is: [WLAN, BTE]}``, the records whose ``class`` holds
    one of the values; ``{entry: file, matches: ["*/WLAN_Long/*"]}``, those whose ``file``, as text, matches one of the
    patterns (shell-style, the whole text, case by case) — or conditions combined: ``{all: [...]}``, ``{any: [...]}``,
    ``{not: ...}``, nested as deep as needed. A record without the entry meets no test of it, so ``not`` of a test
    keeps it. A set of boxes, or a multi-label, holds a class when one of its labels is it (as
    :class:`~recordstream.sources.filter.FilterSource` keeps it), and matches a pattern when one of its classes does.

    Only the entries the conditions name are read to decide — through the source's projection, so a source whose
    cheap twin knows them (a listing that names each record's file and class) reads no record whole — and the
    decision is taken once, on first use; the kept records are then read from ``source`` on demand, in its order, each
    keeping its id. No condition keeps every record, none read. What is written wrong is refused where it is written
    (``where.all[1].not: …``), and so is what would leave an empty dataset by mistake: a value no record's entry holds
    (naming the values held), a pattern no record's entry matches (naming one that is there), and conditions that
    together keep no record.

    :class:`~recordstream.sources.filter.FilterSource` is the one-entry case, ``{entry, is}``, and stays as it is.

    Args:
        source: The indexable source to keep records from (``__len__`` and ``__getitem__``).
        where: The conditions a record must meet: a condition, or ``all`` / ``any`` / ``not`` of conditions (see
            above). ``None`` or empty keeps every record.
    """

    def __init__(self, source: Any = None, where: Optional[Mapping[str, Any]] = None) -> None:
        # Lazy / zero-arg: store config only; the conditions are checked and the source walked on first use.
        self.source = source
        self.where = where
        self._indices: Optional[List[int]] = None

    def _source(self) -> Any:
        source = self.source
        _guard_live_source(source, "WhereSource.source")
        if source is None or not hasattr(source, "__len__") or not hasattr(source, "__getitem__"):
            raise TypeError(
                "WhereSource.source must be an indexable source (__len__ and __getitem__); "
                f"got {type(source).__name__}"
            )
        return source

    @property
    def indices(self) -> List[int]:
        """The indices of ``source`` kept, in its order — decided on first access and cached."""
        if self._indices is None:
            source = self._source()
            if not self.where:
                self._indices = list(range(len(source)))
            else:
                self._indices = _decide(source, _checked(self.where, "where"))
        return self._indices

    def check(self) -> None:
        """Refuse ``where`` where it is written wrong, in the words the first use would — no record read.

        Raises:
            ValueError: a condition written wrong, named by where it is (``where.all[1].not: …``)."""
        if self.where:
            _checked(self.where, "where")

    @property
    def produces(self) -> Any:
        """The entries of ``source``'s records, in its own spelling: a selection keeps records, never changes one."""
        return getattr(self.source, "produces", ())

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """The kept records carrying only ``keys``, through ``source``'s own projection."""
        from recordstream.projection import project_indices

        yield from project_indices(self.source, keys, self.indices)

    def for_projection(self) -> _Kept:
        """The source's cheap twin, holding the kept records — what a stream with ops walks in this source's place."""
        from recordstream.projection import cheap_twin

        return _Kept(cheap_twin(self._source()), self.indices)

    def __iter__(self) -> Iterator[Record]:
        for index in self.indices:
            yield _pass_through(self.source[index])

    def __getitem__(self, index: int) -> Any:
        return _pass_through(self.source[self.indices[index]])

    def __len__(self) -> int:
        return len(self.indices)


def _checked(node: Any, path: str) -> _Condition:
    """``node`` as a condition checked, refused in words naming ``path`` where it is written wrong."""
    words = "a condition is {entry, is|matches}, {all}, {any} or {not}"
    if not isinstance(node, Mapping):
        raise ValueError(f"WhereSource: {path}: {words} — not {node!r}")
    groups = [key for key in GROUPS if key in node]
    if len(node) == 1 and groups:
        group = groups[0]
        inner = node[group]
        if group == "not":
            return ("not", _checked(inner, f"{path}.not"), path)
        if not isinstance(inner, (list, tuple)):
            raise ValueError(f"WhereSource: {path}.{group}: a list of conditions, not {inner!r}")
        if not inner:
            raise ValueError(f"WhereSource: {path}.{group}: at least one condition")
        return (group, [_checked(one, f"{path}.{group}[{place}]") for place, one in enumerate(inner)], path)
    if "entry" not in node and not any(test in node for test in TESTS):
        raise ValueError(f"WhereSource: {path}: {words} — not {dict(node)!r}")
    entry = str(node.get("entry") or "").strip()
    if not entry:
        raise ValueError(f"WhereSource: {path}: name the entry the condition is on")
    tests = [test for test in TESTS if test in node]
    unknown = sorted(str(key) for key in node if key != "entry" and key not in TESTS)
    if len(tests) != 1 or unknown:
        raise ValueError(
            f"WhereSource: {path}: one of is, matches — a condition on {entry!r} says which test it makes, and nothing "
            f"else{f' (not {unknown})' if unknown else ''}"
        )
    values = list(_listed(node[tests[0]]))
    if not values:
        raise ValueError(f"WhereSource: {path}: at least one value for {entry!r} {tests[0]}")
    if tests[0] == "matches":
        values = [str(one) for one in values]
    return (tests[0], entry, values, path)


def _leaves(condition: _Condition) -> Iterator[_Condition]:
    """The tests of ``condition``, in the order they are written."""
    kind = condition[0]
    if kind in ("all", "any"):
        for one in condition[1]:
            yield from _leaves(one)
    elif kind == "not":
        yield from _leaves(condition[1])
    else:
        yield condition


def _held(record: Record, entry: str, index: int) -> Optional[List[Any]]:
    """What ``record``'s ``entry`` holds, as the tests compare it: a set's classes, else the one value — ``None`` for a
    record without the entry."""
    from recordstream.summaries import classes_held

    if entry not in record:
        return None
    value = record[entry]
    if isinstance(value, (Boxes, MultiLabel)):
        classes = classes_held(value)
        if classes is None:
            raise ValueError(
                f"WhereSource: record {index}'s {entry!r} carry no labels — a set of boxes is kept by the classes of "
                "its boxes"
            )
        return list(classes)
    return [item_value(value)]


def _met(condition: _Condition, tested: Dict[int, bool]) -> bool:
    """Whether a record meets ``condition``, its tests' answers ``tested`` (by the test's ``id``)."""
    kind = condition[0]
    if kind == "all":
        return all(_met(one, tested) for one in condition[1])
    if kind == "any":
        return any(_met(one, tested) for one in condition[1])
    if kind == "not":
        return not _met(condition[1], tested)
    return tested[id(condition)]


def _decide(source: Any, where: _Condition) -> List[int]:
    """The indices of ``source`` meeting ``where``: one walk of the entries its tests name."""
    from recordstream.projection import project

    leaves = list(_leaves(where))
    entries = list(dict.fromkeys(leaf[1] for leaf in leaves))
    held: Dict[str, Dict[Hashable, None]] = {entry: {} for entry in entries}
    first: Dict[str, str] = {}
    matched: Dict[int, Set[str]] = {id(leaf): set() for leaf in leaves if leaf[0] == "matches"}
    wanted = {id(leaf): _hashable(leaf) for leaf in leaves if leaf[0] == "is"}
    kept: List[int] = []
    count = 0
    for index, record in enumerate(project(source, entries)):
        count += 1
        values = {entry: _held(record, entry, index) for entry in entries}
        for entry, found in values.items():
            for value in found or []:
                if isinstance(value, Hashable):
                    held[entry][value] = None
                first.setdefault(entry, str(value))
        tested: Dict[int, bool] = {}
        for leaf in leaves:
            kind, entry, written, path = leaf
            found = values[entry]
            if found is None:
                tested[id(leaf)] = False
            elif kind == "is":
                tested[id(leaf)] = any(_compared(value, entry, index) in wanted[id(leaf)] for value in found)
            else:
                hits = {pattern for pattern in written for value in found if fnmatchcase(str(value), pattern)}
                matched[id(leaf)] |= hits
                tested[id(leaf)] = bool(hits)
        if _met(where, tested):
            kept.append(index)
    for leaf in leaves:
        kind, entry, written, path = leaf
        if kind == "is":
            unheld = [value for value in written if value not in held[entry]]
            if unheld:
                names = ", ".join(repr(value) for value in sorted(held[entry], key=repr))
                raise ValueError(
                    f"WhereSource: {path}: no record's {entry!r} holds {', '.join(map(repr, unheld))} — they hold "
                    f"{names or 'nothing'}"
                )
        else:
            unmatched = [pattern for pattern in written if pattern not in matched[id(leaf)]]
            if unmatched:
                there = f"one is {first[entry]!r}" if entry in first else "no record carries it"
                raise ValueError(
                    f"WhereSource: {path}: no record's {entry!r} matches {', '.join(map(repr, unmatched))} — {there}"
                )
    if count and not kept:
        raise ValueError(f"WhereSource: the conditions of where together keep none of the {count} records")
    logger.debug(f"WhereSource: {len(kept)} of {count} record(s) kept")
    return kept


def _hashable(leaf: _Condition) -> Dict[Hashable, None]:
    """An ``is`` test's values, to look up in."""
    kind, entry, values, path = leaf
    for value in values:
        if not isinstance(value, Hashable):
            raise ValueError(f"WhereSource: {path}: a value of {entry!r} is a name or a number, not {value!r}")
    return dict.fromkeys(values)


def _compared(value: Any, entry: str, index: int) -> Hashable:
    """A record's value as an ``is`` test looks it up: refused when it cannot be."""
    if not isinstance(value, Hashable):
        raise TypeError(
            f"WhereSource: record {index}'s {entry!r} is {type(value).__name__} {value!r} — a value compared must be "
            "hashable (a string, a number)"
        )
    return value


__all__ = ["WhereSource"]
