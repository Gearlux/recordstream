"""``WhereSource`` — the records of a source that meet conditions on their entries, combined by all, any and not."""

from fnmatch import fnmatchcase
from typing import Any, Dict, Hashable, Iterator, List, Mapping, Optional, Set, Tuple

from confluid import configurable
from loggair import get_logger

from recordstream.items import Record
from recordstream.record_id import RECORD_ID
from recordstream.sources.base import KeptSource, entry_values, listed

logger = get_logger(__name__)

#: The tests a condition makes of its entry: ``is`` one of some values, ``matches`` one of some patterns, ``present``
#: whether a record carries it.
TESTS = ("is", "matches", "present")
#: The ways conditions are combined: ``all`` / ``any`` of a list, ``not`` of one.
GROUPS = ("all", "any", "not")

# A condition checked: ("all" | "any", [conditions], path), ("not", condition, path), or
# ("is" | "matches", entry, {value: None}, path), or ("present", entry, bool, path).
_Condition = Tuple[Any, ...]


@configurable(category="source", role="chain")
class WhereSource(KeptSource):
    """The records of ``source`` that meet the conditions ``where`` sets on their entries.

    A condition is one test of one entry — ``{entry: class, is: [WLAN, BTE]}``, the records whose ``class`` holds
    one of the values; ``{entry: file, matches: ["*/WLAN_Long/*"]}``, those whose ``file``, as text, matches one of the
    patterns (shell-style, the whole text, case by case); ``{entry: boxes, present: true}``, those that carry the entry
    at all, an empty set of boxes included (``false``: those that do not) — or conditions combined: ``{all: [...]}``,
    ``{any: [...]}``, ``{not: ...}``, nested as deep as needed. A record without the entry meets no ``is`` and no
    ``matches`` of it, so ``not`` of one keeps it. A set of boxes, or a multi-label, holds a class when one of its
    labels is it (as :class:`~recordstream.sources.filter.FilterSource` keeps it), and matches a pattern when one of
    its classes does.

    Only the entries the conditions name are read to decide — through the source's projection, so a source whose
    cheap twin knows them (a listing that names each record's file and class) reads no record whole — and the
    decision is taken once, on first use; the kept records are then read from ``source`` on demand, in its order, each
    keeping its id. No condition keeps every record, none read. What is written wrong is refused where it is written
    (``where.all[1].not: …``), and so is what would leave an empty dataset by mistake: a value no record's entry holds
    (naming the values held), a pattern no record's entry matches (naming one that is there), ``present`` of an entry
    no record carries, and conditions that together keep no record.

    :class:`~recordstream.sources.filter.FilterSource` is the one-entry case, ``{entry, is}``, and stays as it is.
    :class:`~recordstream.ops.keep_where.KeepWhere` asks the same conditions of the records a pipeline makes.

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

    @property
    def indices(self) -> List[int]:
        """The indices of ``source`` kept, in its order — decided on first access and cached."""
        if self._indices is None:
            source = self._source()
            if not self.where:
                self._indices = list(range(len(source)))
            else:
                self._indices = _decide(source, checked(self.where, "WhereSource"))
        return self._indices

    def check(self) -> None:
        """Refuse ``where`` where it is written wrong, in the words the first use would — no record read.

        Raises:
            ValueError: a condition written wrong, named by where it is (``where.all[1].not: …``)."""
        if self.where:
            checked(self.where, "WhereSource")


def checked(node: Any, owner: str, path: str = "where") -> _Condition:
    """``node`` as a condition checked, refused in words naming ``owner`` and the ``path`` of what is written wrong."""
    words = "a condition is {entry, is|matches|present}, {all}, {any} or {not}"
    if not isinstance(node, Mapping):
        raise ValueError(f"{owner}: {path}: {words} — not {node!r}")
    groups = [key for key in GROUPS if key in node]
    if len(node) == 1 and groups:
        group = groups[0]
        inner = node[group]
        if group == "not":
            return ("not", checked(inner, owner, f"{path}.not"), path)
        if not isinstance(inner, (list, tuple)):
            raise ValueError(f"{owner}: {path}.{group}: a list of conditions, not {inner!r}")
        if not inner:
            raise ValueError(f"{owner}: {path}.{group}: at least one condition")
        return (group, [checked(one, owner, f"{path}.{group}[{place}]") for place, one in enumerate(inner)], path)
    if "entry" not in node and not any(test in node for test in TESTS):
        raise ValueError(f"{owner}: {path}: {words} — not {dict(node)!r}")
    entry = str(node.get("entry") or "").strip()
    if not entry:
        raise ValueError(f"{owner}: {path}: name the entry the condition is on")
    tests = [test for test in TESTS if test in node]
    unknown = sorted(str(key) for key in node if key != "entry" and key not in TESTS)
    if len(tests) != 1 or unknown:
        raise ValueError(
            f"{owner}: {path}: one of {', '.join(TESTS)} — a condition on {entry!r} says which test it makes, and "
            f"nothing else{f' (not {unknown})' if unknown else ''}"
        )
    test, written = tests[0], node[tests[0]]
    if test == "present":
        if not isinstance(written, bool):
            raise ValueError(f"{owner}: {path}: present of {entry!r} is true or false, not {written!r}")
        return (test, entry, written, path)
    values = [str(one) for one in listed(written)] if test == "matches" else listed(written)
    if not values:
        raise ValueError(f"{owner}: {path}: at least one value for {entry!r} {test}")
    for value in values:
        if not isinstance(value, Hashable):
            raise ValueError(f"{owner}: {path}: a value of {entry!r} is a name or a number, not {value!r}")
    return (test, entry, dict.fromkeys(values), path)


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


def entries_asked(condition: _Condition) -> List[str]:
    """The entries the tests of a condition :func:`checked` are on, each once."""
    return list(dict.fromkeys(leaf[1] for leaf in _leaves(condition)))


def _met(condition: _Condition, tested: Dict[int, Any]) -> bool:
    """Whether a record meets ``condition``, its tests' answers ``tested`` (:func:`_tested`)."""
    kind = condition[0]
    if kind == "all":
        return all(_met(one, tested) for one in condition[1])
    if kind == "any":
        return any(_met(one, tested) for one in condition[1])
    if kind == "not":
        return not _met(condition[1], tested)
    return bool(tested[id(condition)])


def _values(leaves: List[_Condition], record: Record, named: Any, owner: str) -> Dict[str, Optional[List[Any]]]:
    """What ``record`` holds under each entry the tests compare — none for one asked only whether it is there."""
    return {
        entry: entry_values(record, entry, named, owner)
        for entry in dict.fromkeys(leaf[1] for leaf in leaves if leaf[0] != "present")
    }


def _tested(
    leaves: List[_Condition], record: Record, values: Mapping[str, Optional[List[Any]]], named: Any, owner: str
) -> Dict[int, Any]:
    """What of ``record`` meets each test, by the test's ``id``: the patterns that match, or whether it is met."""
    tested: Dict[int, Any] = {}
    for leaf in leaves:
        kind, entry, written, _ = leaf
        if kind == "present":
            tested[id(leaf)] = (entry in record) == written
        elif kind == "is":
            tested[id(leaf)] = any(_compared(value, entry, named, owner) in written for value in values[entry] or ())
        else:
            texts = [str(value) for value in values[entry] or ()]
            tested[id(leaf)] = {pattern for pattern in written for text in texts if fnmatchcase(text, pattern)}
    return tested


def meets(record: Record, condition: _Condition, owner: str) -> bool:
    """Whether one ``record``, whole, meets a condition :func:`checked`. ``owner`` names the asker in a refusal."""
    leaves = list(_leaves(condition))
    named = record.get(RECORD_ID, "(no id)")
    return _met(condition, _tested(leaves, record, _values(leaves, record, named, owner), named, owner))


def _decide(source: Any, where: _Condition) -> List[int]:
    """The indices of ``source`` meeting ``where``: one walk of the entries its tests name."""
    from recordstream.projection import project

    leaves = list(_leaves(where))
    entries = entries_asked(where)
    carried: Set[str] = set()
    held: Dict[str, Dict[Hashable, None]] = {entry: {} for entry in entries}
    first: Dict[str, str] = {}
    matched: Dict[int, Set[str]] = {id(leaf): set() for leaf in leaves if leaf[0] == "matches"}
    kept: List[int] = []
    count = 0
    for index, record in enumerate(project(source, entries)):
        count += 1
        carried.update(entry for entry in entries if entry in record)
        values = _values(leaves, record, index, "WhereSource")
        for entry, found in values.items():
            for value in found or []:
                if isinstance(value, Hashable):
                    held[entry][value] = None
                first.setdefault(entry, str(value))
        tested = _tested(leaves, record, values, index, "WhereSource")
        for leaf_id, patterns in matched.items():
            patterns |= tested[leaf_id]
        if _met(where, tested):
            kept.append(index)
    for leaf in leaves:
        kind, entry, written, path = leaf
        if kind == "present":
            if count and entry not in carried:
                raise ValueError(f"WhereSource: {path}: no record carries {entry!r}")
        elif kind == "is":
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


def _compared(value: Any, entry: str, named: Any, owner: str) -> Hashable:
    """A record's value as an ``is`` test looks it up: refused when it cannot be."""
    if not isinstance(value, Hashable):
        raise TypeError(
            f"{owner}: record {named}'s {entry!r} is {type(value).__name__} {value!r} — a value compared must be "
            "hashable (a string, a number)"
        )
    return value


__all__ = ["WhereSource"]
