"""Which record entry each input of an op reads — the ONE rule for a run and for every check made without one.

:func:`match_inputs` finds the entries: by name, then — a required item or number — by type. An
:class:`~recordstream.algorithm.Algorithm` asks it about a record's values when it runs and about the types alone when
a chain is checked or drawn (:func:`fits_type`). It stands apart from ``recordstream.ops`` because the ops themselves
are written as algorithms.
"""

from typing import Callable, Dict, NamedTuple, Optional, Sequence

from recordstream.items import NDArrayItem, get_item_type, item_type_names

#: Declared-type sentinel meaning "the entry must be PRESENT, any type" — for a boundary
#: past a conversion that emits plain values (e.g. a live tensor, which no item wraps).
ANY_TYPE = "*"

#: The type name of a number where an input is matched with the entries before it (:func:`match_inputs`); a
#: declaration says ``*`` for it, a number being no registered item type.
NUMBER = "number"


class Wanted(NamedTuple):
    """One input of an op, as :func:`match_inputs` finds its entry."""

    name: str
    #: What an entry may be found by beside its name: an item type's name, :data:`NUMBER`, or blank — by name only.
    kind: str
    required: bool
    #: The entry the op's ``keys`` names for it; blank when none does.
    entry: str
    #: The type its declaration names (``ANY_TYPE`` for one that is no item type).
    declared: str


class EntryMatch(NamedTuple):
    """Which entries an op reads out of those there are, and what it writes."""

    #: ``{input: entry}`` of the inputs found.
    reads: Dict[str, str]
    #: ``{entry: declared type}`` of the required inputs nothing there can feed, under the name each asks for.
    missing: Dict[str, str]
    #: The same of the required inputs only a run can decide: an entry whose type nothing says comes before any that
    #: fits.
    undecided: Dict[str, str] = {}
    #: ``{entry: type name}`` the op writes.
    writes: Dict[str, str] = {}


def match_inputs(
    inputs: Sequence[Wanted],
    entries: Sequence[str],
    fits: Callable[[Wanted, str, bool], Optional[bool]],
) -> EntryMatch:
    """Find the record entry each input reads: by its name, then by its type.

    First every input takes the entry ``keys`` names for it, else the one of its own name. Then each required input
    still without one takes, in the order the inputs are written, the first entry of its type that no other input
    took. An input with a default is never found by its type: the record not carrying it IS its other answer. So is
    an input of a type that says nothing about what is meant (a text, a list).

    Args:
        inputs: The op's inputs, in the order they are written.
        entries: The record's entries, in record order.
        fits: Whether an entry can feed an input: ``fits(input, entry, by its own name)`` — ``None`` when nothing says
            what the entry holds.

    Example::

        # def compute(self, a: float, scale: float) over {"level": 2.0, "scale": 3.0}
        match_inputs(inputs, ["level", "scale"], fits).reads      # {"scale": "scale", "a": "level"}
    """
    reads: Dict[str, str] = {}
    for one in inputs:
        entry = one.entry or one.name
        if entry not in entries:
            continue
        # An entry that is there under the input's name but of another type leaves only an input that may look
        # further; any other keeps it, and the op says what is wrong with it.
        if one.entry or not (one.required and one.kind) or fits(one, entry, True) is not False:
            reads[one.name] = entry
    missing: Dict[str, str] = {}
    undecided: Dict[str, str] = {}
    for one in inputs:
        if one.name in reads or not one.required:
            continue
        found: Optional[bool] = False
        if one.kind and not one.entry:
            for entry in entries:
                if entry in reads.values():
                    continue
                found = fits(one, entry, False)
                if found is not False:
                    break
        if found is None:
            undecided[one.name] = one.declared
        elif found:
            reads[one.name] = entry
        else:
            missing[one.entry or one.name] = one.declared
    return EntryMatch(reads, missing, undecided)


def _type_named(name: str) -> type:
    """The item type of a name; the base every array item shares is asked for by its own, registered or not."""
    return NDArrayItem if name == NDArrayItem.__name__ else get_item_type(name)


#: The type names that say an entry is no item and no number.
_NEITHER = frozenset({"str", "string", "bool", "boolean", "List[str]"})
_NUMBERS = frozenset({NUMBER, "int", "integer", "float"})


def fits_type(given: str, wanted: str) -> Optional[bool]:
    """Whether an entry of the type named ``given`` can feed an input found by ``wanted`` (an item type's name or
    :data:`NUMBER`) — ``None`` when the names do not say."""
    if not wanted:
        return True
    registered = item_type_names()
    if given in registered:
        if wanted == NUMBER:
            return False
        if issubclass(_type_named(given), _type_named(wanted)):
            return True
        # declared as a wider type than asked for: the value itself may still be of the narrower one
        return None if issubclass(_type_named(wanted), _type_named(given)) else False
    if given in _NUMBERS:
        return wanted == NUMBER
    return False if given in _NEITHER else None


__all__ = ["ANY_TYPE", "NUMBER", "EntryMatch", "Wanted", "fits_type", "match_inputs"]
