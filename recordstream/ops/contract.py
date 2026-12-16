"""Record interface contracts — a pass-through op asserting what a record carries.

A pipeline's interface is a statement about the RECORDS crossing a point in the chain:
"whatever reaches here carries an ``Image`` under ``image`` and a ``Label`` under
``class``". :class:`RecordContract` makes that statement executable and VISIBLE — a
consuming workspace or visual editor places one at the boundary it cares about, and a
violating record fails loudly at that boundary instead of surfacing later as an empty
result.

One class serves both boundary roles, decided by POSITION (ops apply in list order):
the first op in a chain states what the host must feed (input contract), the last op
states what the pipeline guarantees to deliver (output contract). ``name`` labels the
boundary in errors ("classification input" vs "classification output"); there is
deliberately no ``role`` knob — position already IS the role.
"""

import copy
import numbers
from typing import Any, ClassVar, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union, get_args

import numpy as np
from confluid import Fluid, NoBroadcast, configurable, flow, output

from recordstream.exceptions import RecordstreamError
from recordstream.items import Record, get_item_type, item_type_names
from recordstream.matching import ANY_TYPE, EntryMatch
from recordstream.sides import GIVEN_DATASET, ContractError, Given, Taken, axis_words, read_given, read_taken
from recordstream.uri import target_class


class ChainContractError(RecordstreamError, ValueError):
    """An op chain cannot hold together — checked by :func:`check_chain` BEFORE it runs.

    The failure this exists to prevent is a SILENT one: an op that reads a record entry an
    earlier op was supposed to write just returns the record unchanged, so a mis-wired chain
    produces an empty result rather than an error, and the reader has nothing to go on.
    """


def _describe(record: Record) -> str:
    """The record's entries as ``key[TypeName]`` — what IS present, for the error message."""
    return ", ".join(f"{key}[{type(value).__name__}]" for key, value in record.items()) or "<empty record>"


#: A record entry's type that is no item: a plain value, by the word a contract writes. A whole number is a ``float``
#: too, and a ``bool`` is no number; numpy's scalars count as the Python value they hold.
PLAIN_TYPES: Dict[str, Tuple[type, ...]] = {
    "str": (str,),
    "bool": (bool, np.bool_),
    "int": (numbers.Integral,),
    "float": (numbers.Real,),
}


def _is_a(value: Any, type_name: str) -> bool:
    """Whether ``value`` is of the declared type — a plain word or a registered item type's name."""
    plain = PLAIN_TYPES.get(type_name)
    if plain is None:
        return isinstance(value, get_item_type(type_name))
    if type_name in ("int", "float") and isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, plain)


@configurable(category="op", group="contract")
class RecordContract:
    """Pass-through op asserting each record carries the declared entries with the declared item types.

    Place it at a pipeline BOUNDARY: first in the ops list to state what the host must
    feed, last to state what the pipeline delivers. Every record is checked (a dict
    lookup plus an ``isinstance`` per declared entry); a violation raises
    :class:`ContractError` naming the boundary, the record ordinal, the offending entry,
    and the entries the record does carry. The record itself is returned UNCHANGED.

    Args:
        fields: Entry key -> registered item type name (e.g. ``{"image": "Image"}``) or a plain type (``str``, ``int``,
            ``float``, ``bool``); ``"*"`` = present, any type.
        name: Boundary label used in error messages (e.g. "classification input").
    """

    def __init__(self, fields: Optional[Dict[str, str]] = None, name: str = "") -> None:
        self.fields = fields or {}
        self.name = name
        self._count = 0  # runtime record counter for error messages — NOT config (per-instance)
        self._stand_ins_pass = False  # set on the copy `for_projection` hands out, never config

    def for_projection(self) -> "RecordContract":
        """The contract a key-restricted walk runs: the same check, a stand-in or ``ABSENT`` let through.

        The op side of :class:`recordstream.projection.SupportsCheapProjection`. A cheap answer
        puts the stand-in where a value would need the expensive read (an archive's samples), and
        this contract refused it as the wrong type, so the cheap chain raised on every record and
        the walk read each one in full — measured 2026-11-18: a filter on a window's file name
        over a 3544-window archive source extracted chunk after chunk for minutes. The stand-in
        is never an answer (:func:`~recordstream.formats.answers`), so passing it here cannot
        make a filter wrong: a question about that entry still reads the record. A MISSING entry
        and a value of the wrong type are refused as before.
        """
        cheap = RecordContract(dict(self.fields), self.name)
        cheap._stand_ins_pass = True
        return cheap

    def __call__(self, record: Record) -> Record:
        from recordstream.formats import Absent, StandIn

        label = self.name or "record contract"
        for key, type_name in self.fields.items():
            if key not in record:
                self._fail(f"{label}: record #{self._count} has no entry {key!r} (expected {type_name})", record)
            if type_name == ANY_TYPE:
                continue
            if type_name not in PLAIN_TYPES:
                try:
                    get_item_type(type_name)
                except KeyError as error:
                    self._fail(f"{label}: entry {key!r} declares {error.args[0]}", record)
            value = record[key]
            if self._stand_ins_pass and isinstance(value, (StandIn, Absent)):
                continue
            if not _is_a(value, type_name):
                self._fail(
                    f"{label}: record #{self._count} entry {key!r} is a {type(value).__name__}, expected {type_name}",
                    record,
                )
        self._count += 1
        return record

    def _fail(self, message: str, record: Record) -> None:
        self._count += 1  # a failed record still advances the ordinal
        raise ContractError(f"{message}; present: {_describe(record)}") from None


@configurable
class WiredEntries:
    """The step a graph root puts BEFORE its :class:`RecordContract` when a record entry is WIRED.

    Each wired entry is read from the key the wire names (``{"input": "image"}``: the root's ``input`` is the
    source's ``image``) and handed on under the root's name; the other entries ride along. A wired entry missing
    or of the wrong type is refused naming both keys. :meth:`GraphContract.stream` builds it; nobody places it.

    ``@configurable`` WITHOUT a category: a host SAVES the stream a root hands on (a workspace file dumps the
    stream it lists), so the step must round-trip through confluid like every other op — measured 2026-10-05
    with a plain class: ``dump: … has no reconstructible document spelling`` on save, then ``Failed to construct
    … missing 3 required positional arguments`` when the file was opened again. No category keeps it out of
    every palette, and the :class:`RecordContract` card every pane carries gains no field.

    Args:
        entries: Root entry -> the record key it is read from (``{"input": "image"}``). Empty moves nothing.
        fields: Root entry -> registered item type name, for the refusal of a wired entry of the wrong type.
        name: The graph, as a refusal names it (``"classification source"``).
        optional: The root entries a record may lack (written ``Optional[…]`` in the contract): one without it passes.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "op"

    def __init__(
        self,
        entries: Optional[Dict[str, str]] = None,
        fields: Optional[Dict[str, str]] = None,
        name: str = "",
        optional: Optional[List[str]] = None,
    ) -> None:
        self.entries = dict(entries or {})  # {root entry: the record key it is read from}
        self.fields = dict(fields or {})
        self.name = name
        self.optional = list(optional or [])
        self._count = 0  # runtime record counter for error messages, as RecordContract keeps one

    def __call__(self, record: Record) -> Record:
        label = self.name or "graph contract"
        for entry, read in self.entries.items():
            type_name = self.fields.get(entry, ANY_TYPE)
            if read not in record and entry in self.optional:
                continue  # an entry the host can do without: a record lacking it passes, unrenamed
            if read not in record:
                self._fail(
                    f"{label}: record #{self._count} has no entry {read!r} "
                    f"(wired into {entry!r}, expected {type_name})",
                    record,
                )
            if type_name in PLAIN_TYPES or type_name in item_type_names():
                value = record[read]
                if not _is_a(value, type_name):
                    self._fail(
                        f"{label}: record #{self._count} entry {read!r} (wired into {entry!r}) is a "
                        f"{type(value).__name__}, expected {type_name}",
                        record,
                    )
        for entry in self.optional:  # an optional entry nothing is wired into: checked when a record carries it
            type_name = self.fields.get(entry, ANY_TYPE)
            if entry in self.entries or entry not in record or type_name == ANY_TYPE:
                continue
            known = type_name in PLAIN_TYPES or type_name in item_type_names()
            if known and not _is_a(record[entry], type_name):
                self._fail(
                    f"{label}: record #{self._count} entry {entry!r} is a {type(record[entry]).__name__}, expected "
                    f"{type_name}",
                    record,
                )
        self._count += 1
        # All at once, so two entries may swap keys; a wired entry replaces one already spelled like the root's name.
        moved = {read: entry for entry, read in self.entries.items() if read != entry and read in record}
        replaced = set(moved.values())
        renamed: Record = {}
        for key, value in record.items():
            if key in moved:
                renamed[moved[key]] = value
            elif key not in replaced:
                renamed[key] = value
        return renamed

    def _fail(self, message: str, record: Record) -> None:
        self._count += 1  # a failed record still advances the ordinal
        raise ContractError(f"{message}; present: {_describe(record)}") from None


@configurable(category="value", constant=True, group="contract")
class ClassNamesOutput:
    """The class vocabulary a pipeline DELIVERS — a graph output a consuming workspace reads.

    :class:`RecordContract` states what each RECORD carries; this states something about the
    DATASET, so it cannot be a per-record op. A consuming workspace needs the ordered class list
    to show a label as a NAME rather than an integer.

    It holds ONE thing, the list in :attr:`names`, and derives nothing. The graph author picks how
    the list gets there — this class decides nothing on their behalf:

    1. **type them** — ``names: [cat, dog]``;
    2. **take them from a source that knows its own** — wire the source's ``class_names`` output
       into ``names`` (a HuggingFace source reads its ``ClassLabel`` names from the metadata);
    3. **take them from a walker** — wire a :class:`ClassNamesScan`'s ``class_names`` output into
       ``names``, for a source that declares none.

    A wire becomes a LITERAL in the saved document: a document cannot reference one object's
    attribute from another (``!ref:scan.class_names`` is refused on load), so a visual editor
    evaluates the wire when it saves and writes the list into ``names``. There is deliberately
    no second input holding the producer: a second input is a second way to be wrong.

    Nothing here scans a dataset. A walk is seconds per thousand records and would run on every
    graph open, so it is a node the author PLACES (route 3), never a fallback this one takes.

    ``constant=True`` so a visual editor hoists it to its own top-level key rather than inlining
    it, which is what makes it readable back out of the exported document.

    Args:
        names: The classes in class-id order — typed in, or wired from a ``class_names`` output.

    Example:
        >>> ClassNamesOutput(names=["cat", "dog"]).class_names
        ['cat', 'dog']
        >>> ClassNamesOutput().class_names          # nothing given: empty, never a guess
        []
    """

    #: The socket type of each output a graph's drawing gives it.
    sockets: ClassVar[Dict[str, str]] = {"class_names": "List[str]"}

    def __init__(self, names: Optional[List[str]] = None) -> None:
        self.names = list(names or [])

    @property
    @output
    def class_names(self) -> List[str]:
        """The declared vocabulary, in class-id order — ``[]`` when nothing was given."""
        return [str(entry) for entry in self.names]

    @property
    def num_classes(self) -> int:
        """How many classes this output delivers (``0`` while nothing has been given)."""
        return len(self.class_names)

    def __call__(self) -> None:
        """No-arg call: a value producer, not a record op — it reads no record."""
        return None


@configurable(category="value", group="contract")
class ClassNamesScan:
    """Derive a class vocabulary by WALKING (scanning) a source's label column.

    Named ``…Scan`` rather than ``…FromSource`` deliberately: a class whose name ends in
    ``Source`` is read by the visual editor's node builder as a record SOURCE, and this one
    produces a vocabulary, not records.

    It is the node an author places when a source declares no vocabulary of its own — a folder reader,
    a CSV, anything the dataset format does not describe. It is deliberately a separate class
    from :class:`ClassNamesOutput`: a walk costs seconds per thousand records, so it happens
    because someone put this on the canvas, never as a silent fallback inside something else.

    The walk is key-restricted through :mod:`recordstream.projection`, so a projection-aware
    source is asked only for the label column.

    Values are reported sorted-unique and stringified — the same ordering
    :meth:`~recordstream.LabelMap.fit` uses, so a vocabulary derived here and one fitted there
    agree. A column of encoded ids therefore yields ``['0', '1', '2']``: a walk over encoded
    labels can only honestly report the ids it saw, and that is what a dataset's own metadata
    says too (MNIST's names really are ``'0'``…``'9'``).

    Args:
        source: The source to walk. ``None`` = nothing to walk, and an empty vocabulary.
        key: The record key holding the label.

    Example:
        >>> from recordstream import Label
        >>> ClassNamesScan(source=[{"class": Label(value="dog")}, {"class": Label(value="cat")}]).class_names
        ['cat', 'dog']
    """

    #: The socket type of each output a graph's drawing gives it.
    sockets: ClassVar[Dict[str, str]] = {"class_names": "List[str]"}

    def __init__(self, source: Optional[Any] = None, key: str = "class") -> None:
        self.source = source
        self.key = key

    @property
    @output
    def class_names(self) -> List[str]:
        """The sorted-unique vocabulary found in the source's label column."""
        if self.source is None:
            return []
        from recordstream.projection import iter_key

        seen = {str(value) for value in iter_key(self.source, self.key) if value is not None}
        return sorted(seen)

    @property
    def num_classes(self) -> int:
        """How many distinct classes the walk found."""
        return len(self.class_names)

    def __call__(self) -> None:
        """No-arg call: a value producer, not a record op."""
        return None


# =======================================================================================
# The GRAPH-level contract: what one graph takes from its host and must deliver back
# =======================================================================================

#: The slot kinds a graph contract may declare, in the words a visual editor types its sockets
#: with. A registered item type name (``Image``, ``Label``, ``Boxes``, …) is a legal kind too:
#: the item registry is the open half, this set is the closed half.
#: ``View`` is a drawing view (:class:`recordstream.views.View`): the view a graph's records are drawn by.
GraphSlotKind = Literal["Stream", "Source", "Sink", "Op", "Record", "View", "List[str]", "str", "int", "float", "bool"]
GRAPH_SLOT_KINDS: Tuple[str, ...] = get_args(GraphSlotKind)


def _slot_kind_known(kind: str) -> bool:
    return kind in GRAPH_SLOT_KINDS or kind in item_type_names()


def _is_stream(value: Any) -> bool:
    """A ``Stream`` by shape — it has ``ops`` and a ``source`` — so a consumer's own subclass qualifies."""
    return hasattr(value, "ops") and hasattr(value, "source") and not isinstance(value, (list, tuple, dict))


#: The slot of a graph's class vocabulary, as a contract's ``gives`` names it.
CLASS_VOCABULARY_SLOT = "classes"

#: What a document spells literally — a scalar or a mapping (a list is handled on its own). Anything else given is an
#: OBJECT the graph built, which may declare a vocabulary of its own (``class_names``).
_PLAIN_VALUES = (str, bytes, int, float, bool, dict)


def _is_object(value: Any) -> bool:
    return value is not None and not isinstance(value, _PLAIN_VALUES + (list, tuple))


def _declared_class_names(value: Any) -> List[str]:
    """The vocabulary an object DECLARES — its ``class_names`` attribute, or a zero-arg method — ``[]`` when none.

    A producer's declaration is read, never derived: a source with no ``class_names`` (a folder of
    files) answers ``[]`` and the contract refuses it by name rather than walking its records.
    """
    declared = getattr(value, "class_names", None)
    if callable(declared):
        declared = declared()
    if not isinstance(declared, (list, tuple)):
        return []
    return [str(name) for name in declared]


@configurable(category="contract", group="graph", constant=True)
class GraphContract:
    """What ONE graph takes from the app that runs it and what it gives back — declared as DATA, in two blocks.

    ``takes`` is what a person picks or does in the app: a dataset, a model, methods, parameters, the box drawn on the
    open record. ``gives`` is what the app shows or keeps (:mod:`recordstream.sides` reads both). The blocks point at
    the graph's objects by NAME (``from: stream``); :func:`contract_of` finds a document's contract and looks the names
    up. One class states it for every graph, so an editor draws every graph's boundary the same way, and a host refuses
    a graph that gives less than it says in the words the editor uses: :meth:`check` is the ONE verification both call.

    What the blocks say is read back as maps, whatever block it was written in: :attr:`inputs`, :attr:`outputs`,
    :attr:`optional`, :attr:`records` and :attr:`optional_records`. Every output is REQUIRED; a slot the host can do
    without is written ``Optional[…]`` and stands under ``optional``: never missing, checked when it is given.

    **A record entry may be read from another key.** A source spells its entries its own way (``image``, ``class``)
    while the host reads the contract's (``input``, ``target``): ``input: {type: Image, from: image}``. :meth:`stream`
    hands the records on with those entries under the contract's names (:class:`WiredEntries`, a step before the
    :class:`RecordContract`); an entry that says no key is read under its own name.

    **The class vocabulary is ``classes``** (:data:`CLASS_VOCABULARY_SLOT`): a typed list (``classes: [cat, dog]``) or
    the name of an object that declares its own ``class_names`` (a HuggingFace source, a :class:`ClassNamesOutput`, a
    :class:`ClassNamesScan`), which :attr:`class_names` reads.

    Args:
        name: The graph this contract is for, as a refusal names it (``"classification source"``).
        takes: What the app hands the graph: ``dataset``, ``model``, ``methods``, ``parameters``, ``selection``, …
        gives: What the app gets back: ``dataset``, or ``record`` / ``plot`` / ``label`` / ``boxes``; ``sink``, ….
    """

    # Neither block takes a bare key of the document: a top-level `takes:` is no block of its contract.
    def __init__(
        self,
        name: str = "",
        takes: NoBroadcast[Any] = None,  # a block of names; read_taken refuses anything else, in words
        gives: NoBroadcast[Any] = None,
    ) -> None:
        self.name = name
        self.takes = takes
        self.gives = gives
        # read off the blocks: no setting, so never dumped and never handed a value by the document
        self._taken = read_taken(takes, self.label)
        self._given = read_given(gives, self.label)
        typed = {slot: list(one.typed) for slot, one in self._given.slots.items() if one.typed is not None}
        self._delivered: Dict[str, Any] = {**self._given.record.read_from, **typed}

    @property
    def label(self) -> str:
        return self.name or "graph contract"

    @property
    def taken(self) -> Taken:
        """The ``takes`` block as it was read."""
        return self._taken

    @property
    def given(self) -> Given:
        """The ``gives`` block as it was read."""
        return self._given

    @property
    def inputs(self) -> Dict[str, str]:
        """``{slot: kind}`` of what the host hands in when it runs the graph: the records, dropped files."""
        return self._taken.inputs

    @property
    def outputs(self) -> Dict[str, str]:
        """``{slot: kind}`` the graph must give: its dataset as ``stream``, its sink, its class names, its view."""
        dataset = {GIVEN_DATASET: "Stream"} if self._given.dataset is not None else {}
        return {**dataset, **{slot: one.kind for slot, one in self._given.slots.items() if not one.optional}}

    @property
    def optional(self) -> Dict[str, str]:
        """``{slot: kind}`` the graph may give, because the host has its own answer when it does not."""
        found = {slot: one.kind for slot, one in self._given.slots.items() if one.optional}
        return {**found, **self._given.boxes.optional}

    @property
    def records(self) -> Dict[str, str]:
        """``{entry: item type}`` every record given carries (:class:`RecordContract`)."""
        return self._given.records

    @property
    def optional_records(self) -> Dict[str, str]:
        """``{entry: item type}`` a record given may carry: its type is checked when it does."""
        return dict(self._given.record.optional)

    @property
    def delivered(self) -> Dict[str, Any]:
        """``{slot: value}`` of what the graph gives once its names are looked up (:meth:`bound`), the names typed in
        place (``classes: [cat, dog]``), and ``{entry: key}`` of a record entry read from another key."""
        return self._delivered

    def _named_objects(self) -> Dict[str, str]:
        """``{slot: the name of the object it is read from}``, as ``gives`` writes them."""
        found = {GIVEN_DATASET: self.given.dataset} if self.given.dataset else {}
        return {**found, **{slot: one.read_from for slot, one in self.given.slots.items() if one.read_from}}

    def bound(self, document: Any) -> "GraphContract":  # the built document: a mapping, or its one root object
        """This contract with the names its blocks write looked up in ``document``: a copy, the document's own object
        left as it is.

        Raises:
            ContractError: a name that is no object of the document.
        """
        named = self._named_objects()
        itself: bool = document is self
        if itself and all(slot in self.delivered for slot in named):
            return self  # one handed on without its graph was looked up before
        held: Mapping[Any, Any] = document if isinstance(document, Mapping) else {}
        there = ", ".join(str(key) for key in held if held[key] is not self) or "nothing"
        found = copy.copy(self)
        found._delivered = dict(self.delivered)
        for slot, name in named.items():
            if name not in held:
                raise ContractError(
                    f"{self.label}: gives {slot} is read from {name!r}, which is nothing at the top of the graph "
                    f"(it holds: {there})"
                )
            found._delivered[slot] = _built(held[name])
        for dataset in self.taken.datasets.values():
            if dataset.to and dataset.to.split(".", 1)[0] not in held:
                raise ContractError(
                    f"{self.label}: the taken dataset is put in {dataset.to!r}, which is nothing at the top of the "
                    f"graph (it holds: {there})"
                )
        return found

    def with_stream(self, stream: Any) -> "GraphContract":  # a Stream
        """This contract delivering ``stream`` in place of the graph's own — how a host feeds a graph that takes
        records: the graph's ops over the host's source. A copy; everything else is as it was.

        Raises:
            ContractError: the graph delivers no stream.
        """
        slot = next((slot for slot, kind in self.outputs.items() if kind == "Stream"), None)
        if slot is None:
            raise ContractError(f"{self.label}: this graph delivers no stream (it delivers: {', '.join(self.outputs)})")
        found = copy.copy(self)
        found._delivered = {**self.delivered, slot: stream}
        return found

    def missing(self) -> List[str]:
        """The outputs nothing was wired into, in declaration order — what an editor marks and a host refuses.
        An :attr:`optional` slot is never missing: the host has its own answer for it."""
        return [slot for slot in self.outputs if self.delivered.get(slot) is None]

    def check_declaration(self) -> None:
        """Refuse a DECLARATION that cannot work — what a visual editor checks before it draws anything: a type that
        nothing registers, a record entry named like a slot of the graph, an axis of the selection that is none. (A
        block's own shape was checked when it was read.)"""
        given = self.given
        datasets = [entry for dataset in self.taken.datasets.values() for entry in dataset.record.types.items()]
        sides = [("takes", self.taken.record.types.items()), ("takes", datasets)]
        sides += [("gives", given.record.types.items()), ("gives", given.boxes.types.items())]
        for side, entries in sides:
            for entry, kind in entries:
                if kind != ANY_TYPE and kind not in PLAIN_TYPES and kind not in item_type_names():
                    raise ContractError(
                        f"{self.label}: {side} {entry!r} of type {kind!r}, which is neither a plain type "
                        f"({', '.join(PLAIN_TYPES)}), Any, nor a registered item type"
                    )
        for slot, kind in self.taken.values.items():
            if not _slot_kind_known(kind):
                raise ContractError(
                    f"{self.label}: takes {slot!r} of type {kind!r}, which is neither a graph slot type "
                    f"({', '.join(GRAPH_SLOT_KINDS)}) nor a registered item type"
                )
        for entry in given.record.types:
            if entry in self.outputs or entry in self.optional:
                raise ContractError(
                    f"{self.label}: {entry!r} is declared both as an output and as a record entry — give them "
                    "different names"
                )
        words = axis_words()
        named: Dict[str, str] = {}
        for word in self.taken.selection.axes if self.taken.selection is not None else ():
            if word not in words:
                raise ContractError(
                    f"{self.label}: takes a selection over {word!r} — an axis of a box is one of: {', '.join(words)}"
                )
            if words[word] in named:
                raise ContractError(
                    f"{self.label}: {named[words[word]]} and {word} are the same axis of the selection — name it once"
                )
            named[words[word]] = word

    def check(self) -> None:
        """Refuse a graph that does not deliver what it declares — :class:`ContractError`, in the reader's words.

        Checked in this order, so the first message a reader sees is the one to act on: the
        DECLARATION, an output nothing was wired into, then each delivered value against its kind — a ``Stream`` must be
        one and must have a source; a ``List[str]`` must be a non-empty list of names, or an object
        that declares a non-empty ``class_names``; a ``View`` must be a drawing view.
        """
        self.check_declaration()
        missing = self.missing()
        unread = self._named_objects().get(missing[0]) if missing else None
        if unread is not None:
            raise ContractError(
                f"{self.label}: gives {missing[0]} is read from {unread!r}, which was not looked up — take the "
                "contract with contract_of(document)"
            )
        if missing:
            raise ContractError(
                f"{self.label}: {missing[0]!r} is not delivered — wire it in the graph "
                f"(this graph delivers: {', '.join(self.outputs)})"
            )
        wired = {**self.outputs, **{slot: kind for slot, kind in self.optional.items() if slot in self.delivered}}
        for slot, kind in wired.items():
            value = self.delivered[slot]
            if kind == "Stream":
                if not _is_stream(value):
                    raise ContractError(
                        f"{self.label}: {slot!r} is a {type(value).__name__}, not a Stream — put a Stream between them"
                    )
                if value.source is None:
                    raise ContractError(
                        f"{self.label}: the Stream delivered as {slot!r} has no source — connect a Source to it"
                    )
            elif kind == "View":
                from recordstream.views import View  # views read describe and payloads; keep this module light

                if not isinstance(value, View):
                    raise ContractError(
                        f"{self.label}: {slot!r} is a {type(value).__name__}, not a View — wire a drawing view into "
                        "it (a class registered under the category 'view')"
                    )
            elif kind == "List[str]":
                if isinstance(value, (list, tuple)):
                    if not value:
                        raise ContractError(
                            f"{self.label}: {slot!r} resolved to [] — wire a class_names output (a HuggingFace source "
                            "has one) or a Value list into it"
                        )
                elif not _is_object(value):
                    raise ContractError(f"{self.label}: {slot!r} is a {type(value).__name__}, not a list of names")
                elif not _declared_class_names(value):
                    raise ContractError(
                        f"{self.label}: {slot!r} is delivered by a {type(value).__name__}, which declares no class "
                        "names — wire a source that does (a HuggingFace source has one) or type the names as a list"
                    )

    def records_contract(self) -> Optional[RecordContract]:
        """The per-record contract as the op that enforces it, or ``None`` when none is declared."""
        return RecordContract(fields=dict(self.records), name=self.name) if self.records else None

    def wired_entries(self) -> Dict[str, str]:
        """``{record entry: the key it is read from}`` for every record entry that names one
        (``input: {type: Image, from: image}``), an optional one too. Any other is read under its own name."""
        return dict(self._given.record.read_from)

    def stream(self) -> Any:
        """The delivered stream, with :attr:`records` enforced as its LAST op — a new Stream, the
        delivered one untouched (it is the document's object; the host must not rewrite the graph).

        A wired record entry (:meth:`wired_entries`) is read from its key by one step just before that
        last op, so the records leave under the root's names; the same step checks an :attr:`optional_records`
        entry's type when a record carries it, and lets a record without it pass. With no wire and no optional type
        to check there is no such step.
        """
        slot = next((s for s, kind in self.outputs.items() if kind == "Stream"), None)
        if slot is None:
            raise ContractError(f"{self.label}: this graph delivers no stream (it delivers: {', '.join(self.outputs)})")
        self.check()
        from recordstream.core.stream import Stream  # the engine imports this module's ops; keep the edge one-way

        delivered = self.delivered[slot]
        contract = self.records_contract()
        ops = list(delivered.ops or [])
        wired = self.wired_entries()
        typed_optional = [entry for entry, kind in self.optional_records.items() if kind != ANY_TYPE]
        if wired or typed_optional:  # a step only when it has something to do: a wire, or an optional type to check
            fields = {**self.records, **self.optional_records}
            ops.append(WiredEntries(entries=wired, fields=fields, name=self.name, optional=list(self.optional_records)))
        if contract is not None:
            ops.append(contract)
        # The graph's vocabulary travels WITH the records; a graph that delivers none leaves the
        # Stream's own (a label-encoding Stream carries one) as it was.
        class_names = self.class_names or getattr(delivered, "class_names", None)
        return Stream(source=delivered.source, ops=ops, class_names=class_names)

    @property
    def class_names(self) -> List[str]:
        """The vocabulary delivered as :data:`CLASS_VOCABULARY_SLOT`, as strings in its delivered order.

        A typed list is read as given; a wired producer answers with what it declares
        (:func:`_declared_class_names`); a graph that delivers no vocabulary answers ``[]``.
        """
        value = self.delivered.get(CLASS_VOCABULARY_SLOT)
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return [str(name) for name in value]
        return _declared_class_names(value)


def _built(value: Any) -> Any:  # a built value, or the confluid marker a document still holds
    return flow(value) if isinstance(value, Fluid) else value


def contract_in(document: Any, graph: str = "the graph") -> Optional[GraphContract]:
    """The one :class:`GraphContract` of a built graph ``document``, found by its class whatever its key, with the
    names it writes looked up (:meth:`GraphContract.bound`) — ``None`` for a graph that has none.

    Args:
        document: What loading the graph's file answered: its top-level objects by key, or the contract itself.
        graph: The graph, as a refusal names it.

    Raises:
        ContractError: the graph has several, the contract says nothing, or it names something the graph does not hold.
    """
    values = list(document.values()) if isinstance(document, Mapping) else [document]
    found = [value for value in values if isinstance(value, GraphContract)]
    if not found:
        found = [_built(value) for value in values if isinstance(value, Fluid) and target_class(value) is GraphContract]
    if len(found) > 1:
        raise ContractError(f"{graph}: the graph has {len(found)} contracts — it says what it takes and gives in one")
    if found and found[0].takes is None and found[0].gives is None:
        raise ContractError(
            f"{graph}: its GraphContract says neither what the graph takes nor what it gives — write the blocks "
            "takes: and gives: under it"
        )
    return found[0].bound(document) if found else None


def contract_of(document: Any, graph: str = "the graph") -> GraphContract:
    """:func:`contract_in` for a graph that must have one.

    Raises:
        ContractError: as :func:`contract_in`, and for a graph with no contract.
    """
    found = contract_in(document, graph)
    if found is None:
        raise ContractError(f"{graph}: the graph has no GraphContract — it does not say what it takes and gives")
    return found


# =======================================================================================
# The PER-OP interface declaration, and the whole-chain check over it
# =======================================================================================


def _declared(op: Any, name: str, empty: Any) -> Any:
    """One declaration read off an op, tolerating an op that declares nothing."""
    return getattr(op, name, empty) or empty


def _node_name(op: Any) -> str:
    return type(op).__name__


def flag_producers(ops: Sequence[Any]) -> Dict[str, int]:
    """``{flag: index of the op that raises it}`` over a chain.

    The map is what makes a gate's reason ANSWERABLE — the report says which node decided a
    branch, and a visual editor rendering ``requires`` as a fork knows which node's output
    socket the wire leaves from. :func:`check_chain` refuses a chain where two ops declare one
    flag, so this map is total over every flag any op declares.
    """
    producers: Dict[str, int] = {}
    for index, op in enumerate(ops):
        for flag in _declared(op, "flags", ()):
            producers.setdefault(str(flag), index)
    return producers


def match_entries(op: Any, available: Mapping[str, str]) -> EntryMatch:
    """What ``op`` reads out of the ``available`` entries (``{entry: type name}``, in record order) and writes.

    An op that finds its inputs itself (an ``Algorithm``, a ``Subgraph`` of some) answers with a ``match_entries``
    method of its own; any other reads exactly the entries its ``consumes`` names.
    """
    own = getattr(op, "match_entries", None)
    if callable(own):
        answer: EntryMatch = own(available)
        return answer
    consumes = {str(key): str(kind) for key, kind in _named(op, "consumes").items()}
    return EntryMatch(
        {key: key for key in consumes if key in available},
        {key: kind for key, kind in consumes.items() if key not in available},
        writes={str(key): str(kind) for key, kind in _named(op, "produces").items()},
    )


def makes_type(op: Any, kind: str) -> bool:
    """Whether ``op``, declaring only TYPES of what it writes, makes one that an input found by ``kind`` (an item
    type's name) would read: the entry is there, under a name its declaration does not say."""
    produces = _declared(op, "produces", ())
    if isinstance(produces, Mapping) or kind not in item_type_names():
        return False
    wanted = get_item_type(kind)
    return any(isinstance(made, type) and issubclass(made, wanted) for made in produces or ())


def _named(op: Any, name: str) -> Mapping[Any, Any]:
    """An op's declaration by entry name; empty for one that declares only types, or nothing."""
    declared = _declared(op, name, {})
    return declared if isinstance(declared, Mapping) else dict.fromkeys(declared, ANY_TYPE)


#: How :func:`check_chain` names the producer of a flag raised BEFORE the chain (its ``raised`` argument).
_BEFORE_THE_CHAIN = "a node before this chain"


def check_chain(
    ops: Sequence[Any],
    *,
    provided: Union[Mapping[str, str], Iterable[str]] = (),
    raised: Iterable[str] = (),
    where: str = "",
) -> None:
    """Check that a chain holds together, BEFORE it is run over a record.

    An op may declare its interface as class attributes — ``consumes`` / ``produces``
    (``{record key: registered item type}``, the same vocabulary :class:`RecordContract` uses,
    with :data:`ANY_TYPE` for "present, any type"), ``reports`` (its key in an analysis report;
    ``""`` marks a transform rather than an analysis) and ``flags`` (the boolean findings it
    raises) — plus the instance parameter ``requires``, naming the one flag that gates it.

    Four things are refused, each of which would otherwise surface as an empty result:

    * a ``consumes`` key no earlier op ``produces`` and ``provided`` does not carry — for an ``Algorithm``, whose
      inputs are also found by their type, only when no entry there can be of that type either
      (:func:`match_entries`);
    * a ``requires`` naming a flag no op declares (and ``raised`` does not carry), or one declared
      only LATER in the chain;
    * two ops declaring the same flag, or an op declaring one ``raised`` already carries —
      ambiguous, so which node decided a branch would have no answer;
    * two ops reporting under the same name — the later finding would overwrite the earlier.

    Declaring is OPT-IN: an op with none of these attributes is checked for nothing, so a chain
    written before the mechanism existed passes unchanged. That also means a declaring op must
    not depend on an UNdeclared op's output — the fix is to declare on the producer, which the
    refusal says.

    Args:
        ops: The chain, in execution order.
        provided: Record keys already present when the chain starts (a graph's input contract), each with its type's
            name when that is known: ``{"signal": "Signal"}``. From names alone an input that may be found by its
            type is not refused: the run decides.
        raised: Flags already raised when the chain starts — by the nodes ahead of it, when the chain
            is the inside of a subgraph. A ``requires`` may name one; an op in the chain declaring one
            again is refused as a second declaration. Default: none.
        where: Location prefix for the message — a file, a graph name — so a refusal is located.
    """
    prefix = f"{where}: " if where else ""
    available: Dict[str, str] = (
        {str(key): str(kind) for key, kind in provided.items()}
        if isinstance(provided, Mapping)
        else {str(key): ANY_TYPE for key in provided}
    )
    reporters: Dict[str, str] = {}
    raised_by: Dict[str, str] = {str(flag): _BEFORE_THE_CHAIN for flag in raised}
    # Who writes what, over the WHOLE chain — so an unmet need can say whether the key is
    # simply absent or merely produced too late, which are different mistakes.
    written: Dict[str, List[int]] = {}
    for place, op in enumerate(ops):
        for key in _declared(op, "produces", {}):
            written.setdefault(str(key), []).append(place)

    for place, op in enumerate(ops):
        name = _node_name(op)
        match = match_entries(op, available)
        for key, kind in match.missing.items():
            later = next((_node_name(ops[other]) for other in written.get(key, ()) if other > place), None)
            there = ", ".join(sorted(available)) or "nothing"
            if key in available:
                raise ChainContractError(
                    f"{prefix}{name} needs an entry of type {kind}: {key!r} is of type {available[key]}, and nothing "
                    f"else before it is of that type — the chain has {there} at that point"
                )
            where_from = (
                f"{later} produces it, but LATER in the chain — move it before {name}"
                if later
                else f"the chain has {there} at that point (an op that DOES write it must declare it in `produces`)"
            )
            raise ChainContractError(
                f"{prefix}{name} needs the record entry {key!r}, which nothing before it produces — {where_from}"
            )
        requires = str(getattr(op, "requires", "") or "")
        if requires and requires not in raised_by:
            known = ", ".join(sorted(raised_by)) or "none"
            raise ChainContractError(
                f"{prefix}{name} is gated on the flag {requires!r}, which no node before it "
                f"raises — the flags available at that point are: {known}"
            )
        for flag in _declared(op, "flags", ()):
            flag = str(flag)
            if flag in raised_by:
                raise ChainContractError(
                    f"{prefix}the flag {flag!r} is declared by both {raised_by[flag]} and {name} — "
                    "a gate naming it could not say which node decided it, so declare it once"
                )
            raised_by[flag] = name
        reports = str(_declared(op, "reports", ""))
        if reports:
            if reports in reporters:
                raise ChainContractError(
                    f"{prefix}both {reporters[reports]} and {name} report under {reports!r} — the "
                    "second finding would overwrite the first, so give each node its own name"
                )
            reporters[reports] = name
        available.update(match.writes)
