"""The confluid document is the only truth: a canvas MODEL derived from it, written back by
patching the line a marker came from.

The editor never keeps a second document. :class:`Graph` reads
a YAML text, derives a :class:`Model` — nodes with typed sockets, wires, located problems —
from ``confluid.load(path, until="document", texts=…)`` — the file, as the texts it holds spell
it (markers kept, ``!ref`` kept, every marker stamped ``file:line:col``) — and every edit
(``set_param``, ``add_step``, ``add_node``, ``remove_step``, ``rename_node``, ``add_wire``, ``remove_wires``)
patches the TEXT through ``recordstream.flow.yamltext``, re-derives, and is refused before anything is written when the
document no longer loads or :meth:`Graph.check` gains a problem. Measured against the
alternative: a re-dump of a shipped pane loses its 148 comment lines and bakes
``$DATA_ROOT`` in; a patch changes one line.

Three things the model is built from, and nothing else:

* **the declarations** — ``recordstream.algorithm_spec`` for an ``Algorithm`` (what its
  ``compute`` takes and gives are the node's entry sockets, typed by the item class), an op's own
  ``consumes`` / ``produces`` / ``flags`` / ``reports`` for anything else, a source's ``produces`` for
  its record-entry outputs, ``confluid.input_specs`` / ``output_specs`` / ``to_pydantic`` for
  constructor parameters and ``@output`` properties, ``GraphContract.inputs`` / ``outputs`` /
  ``records`` for a graph's boundary;
* **the item registry** — ``recordstream.items`` names every socket type an entry can have, and
  ``issubclass`` between two registered items is the one subtyping rule a wire may lean on;
* **the document's own shape** — a nested marker is a node wired into its parent's slot, a list
  member is ``slot[i]``, a ``!ref:`` is a wire, a root's ``delivered: {input: image}`` is a wire from
  the card writing ``image`` into the stream it delivers, a ``flow:`` step's ``from:`` /
  ``merge_from:`` / ``bind:`` / ``requires`` are record, bind and gate wires.

Node names follow ``recordstream.flow.Tracer``: a flow step by its key, a list member by
``path[i]`` (``stream.ops[1]``), a nested marker by its document path (``processor.stream``),
the contract root by its key, and the host's side as ONE synthetic node ``<host>`` — for a graph
WITHOUT a contract, whatever its steps read that nothing produces; for a ROOTED graph, what its
contract's ``inputs`` declare (``files · List[str]``; an item-typed input is an entry of the record
the host hands in), and nothing more: an entry nothing produces is then refused by recordstream's own
chain check (``Tracer.check`` → ``check_chain``) in its own words. Where the host PUTS an input when it
runs the graph — the parameter of that name on exactly one card of the delivered stream's source chain
(a ``FilesSource``'s ``files``) — is a derived ``host`` wire: drawn, never written, never removed.

A types-only declaration (a ``Transform``'s tuple of classes) gives no entry sockets: nothing
can be checked by name there, the node carries a note saying so, and the run shows the truth.

A SUBGRAPH (``recordstream.flow.subgraph.Subgraph``, a ``flow:`` used as one op, written inline or
``steps: {include: <file>.steps.yaml}``) is ONE node of kind ``subgraph`` on its level — ``record`` in,
``record`` and ``op`` out, the entry sockets the engine DERIVES from its inner ops, ``result`` its only
parameter (``steps`` is never a form field: a form edit of it flattened the whole block, measured) —
and a nested :class:`Model` in ``model.inside[<node>]``, derived by the same builder, so each inner node
carries its own ``file:line:col``. Inner nodes are named the way the engine's tracer descends:
``prep/grey``, ``stream.ops[1]/grey``, ``prep/inner/x``; each inside also holds two ``boundary`` nodes,
``prep/<in>`` (the record the subgraph receives, and every entry its inside reads from it) and
``prep/<out>`` (the record of its result step). The subgraph marker is BUILT while deriving — the chain
check needs the op, and without it one subgraph step switched the whole flow's check off (measured) —
and every edit takes a qualified name and changes the steps mapping of the node's own LEVEL (the top
``flow:``, or a subgraph's ``steps:``, inline or in its included file); a step name is scoped to that
mapping, so renaming an outer ``grey`` never touches an inner ``from: grey``.
"""

import copy
import errno
import functools
import inspect
import json
import os
import re
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

import confluid
import yaml
from confluid import (
    ConfigFileNotFoundError,
    format_yaml_loc,
    input_specs,
    marks,
    output_specs,
    parse_param_docs,
    resolve_config_path,
)
from confluid.fluid import Fluid, Reference, Target
from confluid.keys import is_include_key
from confluid.scopes import discover_boolean_scopes

from recordstream.algorithm import algorithm_spec, contract_type, item_class, takes_anything
from recordstream.core.families import in_op_family
from recordstream.flow.classes import resolve_target as _resolve
from recordstream.flow.graph import FlowGraph
from recordstream.flow.settings import (  # the node walk's rules, one copy
    _TOP_LEVEL_NOT_NODES,
    GATE_PARAM,
    LOCKED,
    SETTINGS_ONLY,
    Declared,
    GraphMode,
    SettingField,
    SettingNode,
    SettingsError,
    _declared_sockets,
    _holds_fluid,
    _not_a_node,
    _signature,
    _unwrap,
    _wired_by_annotation,
    composed,
    declared_settings,
    graph_mode,
    graph_name,
    include_settings,
    included_settings,
    is_settings_file,
    read_settings,
    set_setting,
)
from recordstream.flow.settings import settings_path as settings_path_of
from recordstream.flow.side_cards import (
    LABEL,
    METRICS,
    MODEL,
    SELECTION,
    Line,
    entry_edits,
    given_lines,
    taken_lines,
    unwire_edits,
    wire_edits,
)
from recordstream.flow.steps import RESERVED_STEP_KEYS, SUBGRAPH_SEPARATOR, _declaration
from recordstream.flow.trace import Tracer
from recordstream.flow.yamltext import (
    _REF_KEY,
    Edit,
    YamlText,
    dedent,
    indent_lines,
    is_subgraph_marker,
    spell,
    spell_mapping,
)
from recordstream.items import NDArrayItem, item_type_names, item_types
from recordstream.matching import fits_type
from recordstream.ops.contract import (
    GRAPH_SLOT_KINDS,
    ChainContractError,
    ContractError,
    GraphContract,
    makes_type,
    match_entries,
)
from recordstream.sides import Given, Taken

if TYPE_CHECKING:
    from recordstream.flow.subgraph import Steps, Subgraph


# ================================================================================================
# the vocabulary
# ================================================================================================

#: A socket type: a registered item class name (``Image``, ``Spectrogram``), one of the graph slot
#: kinds (``Record``, ``Stream``, ``Source``, ``Op``, ``Sink``, ``List[str]``), a JSON-schema scalar
#: for a parameter (``number``, ``integer``, ``string``, ``boolean``, ``object``), or the ``*`` wildcard.
SocketType = str

#: ``subgraph`` is a ``recordstream.flow.subgraph.Subgraph`` drawn as one node (its inside is
#: ``Model.inside[name]``); ``boundary`` is the ``<in>`` / ``<out>`` node of an inside.
NodeKind = Literal[
    "source",
    "op",
    "algorithm",
    "engine",
    "sink",
    "runnable",
    "value",
    "contract",
    "host",
    "alias",
    "subgraph",
    "boundary",
    "values",
]
#: The kinds a class may declare as its ``node_kind``: the others are the drawing's own cards.
CLASS_KINDS: Tuple[NodeKind, ...] = (
    "source",
    "op",
    "algorithm",
    "engine",
    "sink",
    "runnable",
    "value",
    "contract",
    "subgraph",
)
#: ``values`` is a top-level mapping of plain values (``standardize: {only: [], workers: auto}``) drawn as one card, an
#: output per key, wired to every parameter that reads a key of it (``only: !ref:standardize.only``).
#: ``host`` is the one wire no text spells: where the host puts what it hands a rooted graph
#: (:meth:`_Builder.host_wires`).
#: ``text`` is a ``${<card>.<key>}`` written inside a value, from the ``values`` card that key is of
#: (:func:`_interpolation_wires`) — the text tab changes it, never a wire edit.
#: ``then`` joins two consecutive runnables of a SEQUENCE (:class:`RunnableList`): the one on the left runs first —
#: the list's order, drawn as a chain like a Stream's ``record`` wires (:meth:`_Builder.then_chain`).
#: ``named`` is a top-level card that confluid HANDS a same-named parameter no line of its taker spells
#: (``sets: [!class:…]`` beside a ``FileSelection`` reaches its ``sets``) — read from confluid's settled reading, never
#: written (:func:`_handed_by_name`).
#: ``feed`` carries a STREAM's records where no op wire does (:class:`StreamBox`): from its source into its first op,
#: and from its last op into the sink the runnable holding it writes to — the stream's own shape, derived, never saved
#: (:meth:`_Builder.feed_chain`).
WireKind = Literal[
    "record", "entry", "gate", "bind", "ref", "delivered", "list", "host", "text", "then", "named", "feed"
]

#: Which of a contract's two cards a node is (:attr:`Node.side`).
Side = Literal["", "takes", "gives"]

RECORD: SocketType = "Record"
#: A socket naming a source slot: ``source``, or an item of ``sources``.
_SOURCE_SLOT = re.compile(r"^(source|sources\[\d+\])$")
STREAM: SocketType = "Stream"
SOURCE: SocketType = "Source"
OP: SocketType = "Op"
SINK: SocketType = "Sink"
#: The type of a sequence member's ``after`` input and ``then`` output: the order its runnables run in, never a value.
RUN: SocketType = "Run"
LIST_STR: SocketType = "List[str]"
OBJECT: SocketType = "object"
ANY: SocketType = "*"

#: The synthetic node standing for what the host provides: a contract-less graph's unproduced reads, a rooted graph's
#: declared ``inputs``. Never a node of the document — no parameters, never renamed, removed or written.
HOST = "<host>"
#: What joins a subgraph's name and an inner node's (``prep/grey``) — the engine's own separator, so the
#: canvas, the sidecar and the tracer's descent spell a node inside a subgraph the same way.
SEPARATOR = SUBGRAPH_SEPARATOR
#: The two boundary nodes of a subgraph's inside: what it receives and what it returns (``prep/<in>``).
BOUNDARY_IN = "<in>"
BOUNDARY_OUT = "<out>"
#: The class every subgraph step the editor WRITES names (Convert to subgraph, Insert template / steps file).
SUBGRAPH_CLASS = "recordstream.flow.subgraph.Subgraph"
#: A pipeline file used as one step (``recordstream.flow.pipeline.PipelineFile``): a subgraph whose steps are another
#: file's ``flow:`` — drawn inside it, read-only.
PIPELINE_CLASS = "recordstream.flow.pipeline.PipelineFile"
#: The suffix of a steps file — a bare steps mapping, what ``steps: {include: …}`` reads and a template is.
STEPS_SUFFIX = ".steps.yaml"

#: Python scalars → the JSON-schema words a parameter socket speaks.
_SCALARS: Dict[type, SocketType] = {float: "number", int: "integer", str: "string", bool: "boolean"}
#: A graph slot kind → socket type: the scalar kinds are respelled, every other kind spells itself.
_SLOT_KINDS: Dict[str, SocketType] = {
    kind: _SCALARS.get({"str": str, "int": int, "float": float, "bool": bool}.get(kind, type), kind)
    for kind in GRAPH_SLOT_KINDS
}
#: The subtypes outside the item registry: a Stream IS a Source (it yields records), an integer IS a number.
_SUBTYPES: Dict[SocketType, Tuple[SocketType, ...]] = {STREAM: (SOURCE,), "integer": ("number",)}
#: Constructor slots that are WIRED rather than typed, by NAME — recordstream's engine grammar
#: (``Stream.source`` / ``.ops``, ``JointStream.streams``, ``ConcatSource.sources``,
#: ``DatasetProcessor.stream`` / ``.sink``, ``Pipeline.transforms``, ``RandomApply.op``). Their
#: annotations are ``Any``-shaped on purpose (a source is anything iterable), so the name is the
#: only honest signal. ``(socket type, is a list)``.
_NAMED_SLOTS: Dict[str, Tuple[SocketType, bool]] = {
    "source": (SOURCE, False),
    "sources": (SOURCE, True),
    "stream": (STREAM, False),
    "streams": (STREAM, True),
    "sink": (SINK, False),
    "op": (OP, False),
    "ops": (OP, True),
    "transforms": (OP, True),
}
#: The OP LISTS: the named list slots whose members are ops (a Stream's ``ops``, a Pipeline's ``transforms``). Adding a
#: class to a graph whose level is such a list inserts a MEMBER, and a member can be removed (the user's answer "yes",
#: 2026-09-29); a member is named by its position, ``stream.ops[1]``.
OP_LISTS: Tuple[str, ...] = tuple(sorted(name for name, (kind, many) in _NAMED_SLOTS.items() if kind == OP and many))
#: The RUNNABLE LISTS: a runnable's list parameter, by NAME, whose items are runnables run in list order — a
#: ``Sequence``'s ``steps``. Its annotation is ``List[Any]`` (an item may be a deferred marker), so, as for the engine
#: slots, the name is the only honest signal. It makes an EMPTY list, or one not written at all, a sequence with no
#: member yet — a box the first runnable is added to — instead of an ``object`` field; a written list is a sequence
#: only when every item is a runnable written in place (:meth:`_Builder.add_sequences`).
RUNNABLE_LISTS: Tuple[str, ...] = ("steps",)
#: A confluid category that names a node kind outright; a class whose category names none declares ``node_kind``, and
#: a class that declares neither is classified by its shape (:func:`guesses` says so).
_CATEGORY_KINDS: Dict[str, NodeKind] = {
    "op": "op",
    "source": "source",
    "engine": "engine",
    "sink": "sink",
    "value": "value",
    "contract": "contract",
    "runnable": "runnable",
    "summary": "value",
    "view": "value",
}
#: The output a bare reference to a node means, per kind: its object.
_PRIMARY_OUTPUT: Dict[str, str] = {
    "source": "stream",
    "engine": "stream",
    "op": "op",
    "algorithm": "op",
    "subgraph": "op",
    "sink": "sink",
    "value": "object",
    "runnable": "runnable",
}


# ================================================================================================
# the model
# ================================================================================================


@dataclass(frozen=True)
class Socket:
    """One input or output of a node.

    Args:
        name: The socket's name — a slot, a declared entry, an outcome, ``record``.
        type: Its :data:`SocketType`.
        required: An input nothing may leave unwired.
        doc: One line from the declaration.
        entry: For an entry socket, the record key it reads or writes (after ``keys``); blank otherwise.
        section: On a contract's two cards (:mod:`recordstream.flow.side_cards`), the title it stands under
            (``dataset · train, val``); blank otherwise.
        optional: On those cards, whether the app, or a record, can do without it.
    """

    name: str
    type: SocketType
    required: bool = False
    doc: str = ""
    entry: str = ""
    section: str = ""
    optional: bool = False


@dataclass(frozen=True)
class Row:
    """A line of a contract's card that no wire ends at: a parameter a person sets in the app (``takes``), what a
    training keeps and reports (``gives``).

    Args:
        name: The parameter, the file, the metric.
        section: The title it stands under (``method · outliers``, ``parameters``, ``metrics``).
        node: The card whose parameter it is; blank for a value at the top of the graph and for what is none.
        param: That card's parameter — its value, type and choices are read there — or the top-level value's key;
            blank for a line that names no value (a metric, a model that is an object of the graph).
        value: The value of a top-level key; ``None`` otherwise.
        schema: The JSON-schema fragment of that value, as a ``values`` card's field has one; empty otherwise.
    """

    name: str
    section: str
    node: str = ""
    param: str = ""
    value: Any = None  # any YAML scalar or container
    schema: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Param:
    """One constructor parameter of a node, as the document sets it.

    Args:
        name: The parameter.
        type: The JSON-schema scalar word (``number`` …) or ``List[str]`` / ``object``.
        value: What the document spells, or the constructor's default when it spells nothing.
        default: The constructor's default (``None`` for a required parameter).
        doc: The ``Args:`` line.
        schema: The JSON-schema fragment ``confluid.to_pydantic`` gives this parameter (enum, bounds, …).
        spelled: Whether the document spells the parameter (an unspelled one is INSERTED by ``set_param``).
        required: A parameter with no default, or declared ``Mandatory``.
        ref: The top-level key the document reads the value from (``stop: !ref:limit`` → ``limit``, ``value`` that
            key's plain value); blank for a value spelled in place. Such a field is never set from the form.
        by_name: The top-level key confluid hands this parameter BY ITS NAME when its card spells nothing for it
            (``pattern: [...]`` beside a ``FileSelection`` reaches its ``pattern``; :func:`_handed_by_name`) —
            ``value`` is then that key's plain value. Blank otherwise. Such a field is never set from the form either.
        by_name_cards: When the key holds cards rather than a plain value (``sets: [!class:…]``), the cards it hands
            over, each drawn as a ``named`` wire into this parameter; ``value`` stays the default.
        by_name_spelled: When the key reads other keys (``sets: [!ref:folder]``, a scope's spelling), the key as the
            text spells it, ``[!ref:folder]``; ``value`` is what those keys hold. Blank otherwise.
    """

    name: str
    type: SocketType
    value: Any  # the document's value: any YAML scalar or container
    default: Any  # the constructor's default: any Python value
    doc: str = ""
    schema: Dict[str, Any] = field(default_factory=dict)
    spelled: bool = False
    required: bool = False
    ref: str = ""
    by_name: str = ""
    by_name_cards: Tuple[str, ...] = ()
    by_name_spelled: str = ""


@dataclass
class Node:
    """One node of the drawing.

    Args:
        name: Its name (see the module docstring for the scheme).
        class_path: The dotted class path (``recordstream.ops.numpy.Threshold``); blank for a synthetic node.
        kind: Its :data:`NodeKind`.
        params: The constructor parameters, by name.
        inputs: Input sockets, in drawing order (``record`` first for an op).
        outputs: Output sockets.
        loc: ``file:line:col`` of the marker; blank for a synthetic node.
        source_file: The file the marker came from — an ``include:`` brings another file's nodes.
        note: A remark the drawing shows (a types-only declaration, an alias).
        alias_of: For an ``alias`` node, the node it is the same object as.
        opens: The parameter naming a config this node's class starts (``config`` of a workflow step that runs
            another config: :func:`config_parameter`); blank for any other class. The page offers to open that config.
        rows: The lines of a contract's card no wire ends at (:class:`Row`); empty for any other node.
        side: ``takes`` for the host card of a contract written as two blocks, ``gives`` for the contract's own card;
            blank for any other node.
    """

    name: str
    class_path: str
    kind: NodeKind
    params: Dict[str, Param] = field(default_factory=dict)
    inputs: List[Socket] = field(default_factory=list)
    outputs: List[Socket] = field(default_factory=list)
    loc: str = ""
    source_file: str = ""
    note: str = ""
    alias_of: str = ""
    opens: str = ""
    rows: List[Row] = field(default_factory=list)
    side: Side = ""

    def input(self, name: str) -> Optional[Socket]:
        return next((socket for socket in self.inputs if socket.name == name), None)

    def output(self, name: str) -> Optional[Socket]:
        return next((socket for socket in self.outputs if socket.name == name), None)


@dataclass(frozen=True)
class Wire:
    """One wire: ``source.source_socket`` → ``target.target_socket``, of ``kind``, carrying ``type``."""

    source: str
    source_socket: str
    target: str
    target_socket: str
    kind: WireKind
    type: SocketType


@dataclass(frozen=True)
class Problem:
    """Something the document gets wrong; ``message`` already carries the ``loc`` text."""

    message: str
    loc: str


@dataclass(frozen=True)
class Scoped:
    """The document read under scopes (:meth:`Graph.under`).

    Args:
        model: Its drawing, each value a scope delivers to a card shown on that card.
        problems: Every problem of that reading (:func:`check`'s).
        changes: What differs from the drawing without a scope, ``{node: {new, params}}``. A node is ``new`` when
            that drawing has none of its name, or has another thing there — another class, kind or place in the text:
            the scope's block wrote it, so an edit by its name would not reach what is drawn. Of any other node,
            ``params`` names each parameter whose value, reference or spelling differs, with the value it has without
            the scope (``{param: {"was": value}}``; ``{}`` for a parameter that drawing does not have).
        removed: The nodes of the drawing without a scope that this one leaves out.
        values: The top-level plain values the scopes set that no card draws (``max_files: 20``), by key.

    Read with a workflow step's settings (``passed``), every parameter they set is in ``changes`` with ``step: True``,
    whether or not its value differs — an edit of it would not reach a run that is handed the step's — and ``was`` is
    what it reads without the step, under the same scopes. A node the settings write is ``{new: True, step: True}``.
    """

    model: "Model"
    problems: List[Problem]
    changes: Dict[str, Dict[str, Any]]
    removed: List[str]
    values: Dict[str, Any]


@dataclass(frozen=True)
class RunnableList:
    """A SEQUENCE: a runnable's list slot whose every item is a runnable written in place, run in list order — a
    ``Sequence``'s ``steps``. The canvas draws the holder as a box around its members, chained by ``then`` wires; a
    member is named by its position (``runnable.steps[2]``), and is added, removed and moved as an op list's member is.

    Args:
        holder: The node holding the list (``runnable``).
        slot: The list's parameter (``steps``).
        members: Its members in list order (``runnable.steps[0]``, …).
    """

    holder: str
    slot: str
    members: Tuple[str, ...]

    @property
    def name(self) -> str:
        """The list as a request names it: ``runnable.steps``."""
        return f"{self.holder}.{self.slot}"


@dataclass(frozen=True)
class StreamBox:
    """A STREAM drawn as one box: its source, its ops in list order and the sink its records go to, left to right — the
    way the records flow. A Stream whose ops are all written in place (and that holds at least an op or a source written
    in place) is one; when a runnable holds it in a slot and holds ONE sink beside it (a ``DatasetProcessor``'s
    ``stream`` and ``sink``), the box is the runnable's and the sink ends the chain. ``feed`` wires join the source to
    the first op and the last op to the sink; the ops are named, added, removed and moved as any op list's members.

    Args:
        holder: The node the box is titled by and placed at: the runnable holding the stream, else the stream.
        stream: The Stream node (``runnable.stream``).
        slot: Its op list's parameter (``ops``).
        members: The ops in list order (``runnable.stream.ops[0]``, …).
        source: The source written in the stream's ``source`` slot; ``None`` when it is not written in place.
        sink: The sink written in the holder's sink slot; ``None`` when the holder is the stream or holds none.
    """

    holder: str
    stream: str
    slot: str
    members: Tuple[str, ...]
    source: Optional[str] = None
    sink: Optional[str] = None

    @property
    def name(self) -> str:
        """The op list as a request names it: ``runnable.stream.ops``."""
        return f"{self.stream}.{self.slot}"


@dataclass
class Model:
    """The drawing: nodes, wires, and what the document gets wrong.

    Args:
        nodes: In document order (the synthetic ``<host>`` last).
        wires: In derivation order.
        problems: Located problems found while deriving (a wire whose types do not meet, a class
            that cannot be resolved, a constructor that refuses the document's values, …).
        outputs: The flow's output step(s), when the document has a ``flow:`` — for an inside, its result step.
        inside: Per ``subgraph`` node of THIS level, the model of its inside (recursive); every node there
            carries its qualified name (``prep/grey``). A problem found inside is listed there AND here, so
            the top model's problems are every problem of the document.
        sequences: The :class:`RunnableList` of THIS level, an inner one before the one that holds it (each is listed
            once its members are built).
        streams: The :class:`StreamBox` of THIS level, in document order.
        read_only: The file THIS level's steps are read from when they are another file's, drawn and never changed
            from here — a ``PipelineFile`` step's inside (and every level inside it); ``""`` for the document's own.
    """

    nodes: List[Node] = field(default_factory=list)
    wires: List[Wire] = field(default_factory=list)
    problems: List[Problem] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    inside: Dict[str, "Model"] = field(default_factory=dict)
    sequences: List[RunnableList] = field(default_factory=list)
    streams: List[StreamBox] = field(default_factory=list)
    read_only: str = ""

    def node(self, name: str) -> Node:
        """The node named ``name`` on this level or inside any subgraph (a qualified name); a miss names the
        nodes there are, on every level."""
        holder = self.holder(name)
        if holder is None:
            raise KeyError(f"no node {name!r} (the nodes are: {self.all_names()})")
        return next(node for node in holder.nodes if node.name == name)

    def names(self) -> List[str]:
        """The names of THIS level's nodes."""
        return [node.name for node in self.nodes]

    def all_names(self) -> List[str]:
        """Every node's name on every level: each node, then — for a subgraph — its inside, depth first."""
        out: List[str] = []
        for node in self.nodes:
            out.append(node.name)
            if node.name in self.inside:
                out.extend(self.inside[node.name].all_names())
        return out

    def levels(self) -> List["Model"]:
        """This model and every inside, depth first — each one a level the canvas draws on its own."""
        out: List[Model] = [self]
        for inner in self.inside.values():
            out.extend(inner.levels())
        return out

    def holder(self, name: str) -> Optional["Model"]:
        """The level whose nodes include ``name`` (``None`` when no level does)."""
        return next((level for level in self.levels() if any(node.name == name for node in level.nodes)), None)

    def sequence(self, name: str) -> Optional[RunnableList]:
        """The sequence ``name`` (``runnable.steps``) on any level, else ``None``."""
        return next((each for level in self.levels() for each in level.sequences if each.name == name), None)

    def inside_of(self, name: str) -> "Model":
        """The inside of the subgraph node ``name`` (on any level); a ``KeyError`` when it is not one."""
        for level in self.levels():
            if name in level.inside:
                return level.inside[name]
        raise KeyError(f"no subgraph {name!r} (the subgraphs are: {[n for m in self.levels() for n in m.inside]})")


# ================================================================================================
# types: annotations, declarations and the meet rule
# ================================================================================================


def _item_name(cls: type) -> Optional[str]:
    """The registered item name of a class — its own, or the nearest registered base."""
    registered = item_types()
    if not (isinstance(cls, type) and issubclass(cls, registered)):
        return None
    return next(klass.__name__ for klass in cls.__mro__ if klass in registered)


def class_kind(cls: type) -> NodeKind:
    """The node kind of a class: what it declares (:func:`_declared_kind`), its shape otherwise. The one rule: a
    catalogue that lists classes by kind asks it too, so a class is listed as the kind it is drawn as."""
    return _declared_kind(cls) or _guessed_kind(cls)


def _declared_kind(cls: type) -> Optional[NodeKind]:
    """The kind a class DECLARES: its ``node_kind``, else the kind its confluid category or role names; ``None`` when
    it declares none. ``node_kind`` comes first: a category also puts a class in an editor's palette, so a class kept
    out of palettes declares its kind there, and so does a class whose category (``op``) does not say it — a
    ``Subgraph``, an ``Algorithm``."""
    declared = getattr(cls, "node_kind", None)
    if isinstance(declared, str) and declared in CLASS_KINDS:
        return cast(NodeKind, declared)
    try:
        category, role = marks(cls).category, marks(cls).role
    except Exception:
        category, role = None, None
    if category in _CATEGORY_KINDS:
        return _CATEGORY_KINDS[category]
    if role == "dataset":
        return "source"
    return None


def _guessed_kind(cls: type) -> NodeKind:
    """The kind of a class that declares none, from its shape: a ``run()`` without arguments, a call with a record — a
    library's transform too, which the engine calls its library's way (``core.families``) —, iteration."""
    run = getattr(cls, "run", None)
    if callable(run) and _takes_no_arguments(run):
        return "runnable"
    if in_op_family(cls):
        return "op"
    call = getattr(cls, "__call__", None)
    if call is not None and call is not type.__call__ and _takes_one_argument(call):
        return "op"
    if hasattr(cls, "__iter__"):
        return "source"
    return "value"


def _positional(func: Any) -> List[inspect.Parameter]:  # any callable attribute: a function, a slot wrapper, a method
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        return []
    return [p for p in parameters if p.name != "self" and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]


def _takes_no_arguments(func: Any) -> bool:  # see _positional
    return all(p.default is not inspect.Parameter.empty for p in _positional(func))


def _takes_one_argument(func: Any) -> bool:  # see _positional
    return len(_positional(func)) >= 1


def _socket_of_class(cls: type) -> SocketType:
    """The socket a whole object of ``cls`` travels on: what its primary output carries."""
    kind = class_kind(cls)
    return {"engine": STREAM, "source": SOURCE, "op": OP, "algorithm": OP, "subgraph": OP, "sink": SINK}.get(
        kind, OBJECT
    )


#: The scalar a value node's class may BE, in the order they are tried — ``bool`` before ``int``: a bool IS an int.
_BUILT_SCALARS: Tuple[Tuple[type, SocketType], ...] = (
    (bool, "boolean"),
    (int, "integer"),
    (float, "number"),
    (str, "string"),
)


def _socket_of_built(cls: type) -> SocketType:
    """What a value node's ``object`` output carries: the scalar its class IS — a ``float`` subclass (a number written
    with its unit, ``recordstream.quantity.Quantity``) is a ``number``, and meets a number setting — else ``object``
    (user pick 2026-10-09: any node whose result is a number feeds a number setting). The palette's
    ``_built_socket`` is the same rule."""
    return next((word for scalar, word in _BUILT_SCALARS if issubclass(cls, scalar)), OBJECT)


def _socket_of_annotation(annotation: Any) -> SocketType:  # any annotation form
    """An annotation → socket type: a registered item by name, a scalar by its JSON word,
    ``List[str]`` by itself, a class by what it produces, anything else ``object``. Several types one of which is an
    item (``Union[Image, np.ndarray]``) are drawn as that item."""
    if item_class(annotation) is not None:
        return contract_type(annotation)
    plain = _unwrap(annotation)
    if isinstance(plain, type):
        item = _item_name(plain)
        if item is not None:
            return item
        if plain in _SCALARS:
            return _SCALARS[plain]
        return _socket_of_class(plain)
    if get_origin(plain) in (list, List) and get_args(plain) == (str,):
        return LIST_STR
    return OBJECT


def _socket_of_value(annotation: Any) -> SocketType:  # any annotation form
    """The type of an entry an algorithm reads or writes: as :func:`_socket_of_annotation`, but a value in a record is
    never a card's own object — an array or a dict, which can be iterated, is no ``Source``."""
    found = _socket_of_annotation(annotation)
    return OBJECT if found in (STREAM, SOURCE, OP, SINK) else found


def _entry_type(declared: str) -> SocketType:
    """A ``consumes`` / ``produces`` value → socket type: an item name, ``*``, or a scalar word."""
    if declared in item_type_names() or declared == ANY:
        return declared
    return _SLOT_KINDS.get(declared, declared)


def _schema_types(schema: Mapping[str, Any]) -> Tuple[SocketType, ...]:
    """The socket types a parameter's JSON-schema fragment accepts (``*`` for an open one)."""
    found: List[SocketType] = []

    def visit(fragment: Mapping[str, Any]) -> None:
        if "anyOf" in fragment:
            for member in fragment["anyOf"]:
                visit(member)
            return
        if "$ref" in fragment:
            found.append(OBJECT)
            return
        kind = fragment.get("type")
        if kind is None:
            found.append(ANY)
        elif kind == "array":
            found.append(LIST_STR if fragment.get("items", {}).get("type") == "string" else OBJECT)
        elif kind != "null":
            found.append(str(kind))

    visit(schema)
    return tuple(dict.fromkeys(found)) or (ANY,)


def _param_type(schema: Mapping[str, Any]) -> SocketType:
    """The one word a parameter socket shows: its first accepted type."""
    return _schema_types(schema)[0]


def _meets(source: SocketType, target: SocketType) -> bool:
    """Do two socket types MEET — identical, a wildcard, a registered item into its base, a declared subtype."""
    if source == target or ANY in (source, target):
        return True
    registered = item_type_names()
    if source in registered and target in (*registered, NDArrayItem.__name__):
        return fits_type(source, target) is True
    return target in _SUBTYPES.get(source, ())


def _meets_any(source: SocketType, targets: Iterable[SocketType]) -> bool:
    return any(_meets(source, target) for target in targets)


def supertypes() -> Dict[SocketType, List[SocketType]]:
    """Every socket type that has supertypes, with the types it may be wired INTO — the meet rule of
    :func:`_meets` as a table, for a page that cannot call ``issubclass``.

    A registered item lists its registered bases (``issubclass`` between registered items is the one
    subtyping rule), an array item ``NDArrayItem`` too — what an input taking any array is; ``Stream`` lists
    ``Source`` and ``integer`` lists ``number`` (:data:`_SUBTYPES`).
    Every registered item appears, with ``[]`` when it has no registered base, so a consumer can tell
    "no ancestors" from "not a type". Identity and the ``*`` wildcard are not listed: they hold for
    every type and the consumer applies them itself.
    """
    table: Dict[SocketType, List[SocketType]] = {
        name: [
            other for other in (*item_type_names(), NDArrayItem.__name__) if other != name and fits_type(name, other)
        ]
        for name in item_type_names()
    }
    for source, targets in _SUBTYPES.items():
        table.setdefault(source, []).extend(targets)
    return table


def _split_loc(loc: str) -> Tuple[str, int, int]:
    """``file:line:col`` → ``(file, line, col)``; the file may itself contain colons."""
    file, line, col = loc.rsplit(":", 2)
    return file, int(line), int(col)


# ================================================================================================
# a class, described
# ================================================================================================


class _Declaration(NamedTuple):
    """What an op declares about the record: by NAME, by TYPE, or not at all."""

    consumes: Dict[str, SocketType]
    produces: Dict[str, SocketType]
    types_only: str  # the note when the declaration is a tuple of classes, else blank
    flags: Tuple[str, ...]
    reports: str
    requires: str


_NO_DECLARATION = _Declaration({}, {}, "", (), "", "")


def _dotted(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _build(marker: Target, kwargs: Dict[str, Any]) -> Tuple[Any, Optional[str]]:
    """The marker's object built from ITS kwargs (nested markers or references: nothing built).

    Constructors do no work (workspace rule), so building is what makes the declarations readable
    — an Algorithm derives ``consumes`` from ``keys``, a domain op from ``field`` — and it is where
    confluid's validation lives: a value outside a ``Literal`` is refused HERE, located.
    """
    if any(_holds_fluid(value) for value in kwargs.values()):
        return None, None
    standalone = copy.copy(marker)
    standalone.kwargs = dict(kwargs)
    try:
        return confluid.flow(standalone), None
    except Exception as exc:  # noqa: BLE001 — every constructor failure is a located problem
        return None, str(exc)


def _holds_reference(value: Any) -> bool:  # any document value
    """Does ``value`` hold a ``!ref:`` anywhere (inside markers too) — something only the whole document resolves."""
    if isinstance(value, Reference):
        return True
    if isinstance(value, Fluid):
        return _holds_reference(value.kwargs)
    if isinstance(value, (list, tuple)):
        return any(_holds_reference(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_reference(item) for item in value.values())
    return False


def _open_subgraph(op: Any) -> None:  # op: a built recordstream.flow.subgraph.Subgraph
    """Parse a built subgraph's inside — where the engine refuses what a subgraph cannot hold (a ``result:``
    naming no inner step, an expanding inner op, an inner step reading a step outside), before any record."""
    op.flow_steps


def _build_subgraph(marker: Target) -> Tuple[Optional["Subgraph"], Optional[str]]:
    """A subgraph marker BUILT, and its inside opened — or ``(None, the refusal)``.

    :func:`_build` builds nothing whose settings hold markers, and a subgraph's ``steps`` always do: without
    this the chain check had no op for the step and skipped the WHOLE flow (measured on the prototype: a
    real defect two steps later went unreported, ``check() == []``). The marker is deep-copied so the
    derivation's own markers stay as they were loaded; a ``!ref:`` inside is left to the whole document
    (``None, None``: nothing is refused, the step is simply not checked).
    """
    kwargs = {str(k): v for k, v in marker.kwargs.items() if str(k) not in RESERVED_STEP_KEYS}
    if _holds_reference(kwargs):
        return None, None
    standalone = copy.deepcopy(marker)
    standalone.kwargs = {k: v for k, v in standalone.kwargs.items() if str(k) not in RESERVED_STEP_KEYS}
    try:
        built = cast("Subgraph", confluid.flow(standalone))  # kind "subgraph": the marker names the engine's Subgraph
        _open_subgraph(built)
    except Exception as exc:  # noqa: BLE001 — the engine's refusal (or a constructor's) is a located problem
        return None, str(exc)
    return built, None


def _declared(instance: Any, cls: type, name: str) -> Any:  # a declaration attribute of any shape
    """One declaration, read off the instance when there is one, else off the class (a property there is unreadable)."""
    if instance is not None:
        try:
            return getattr(instance, name, None)
        except Exception:
            return None
    value = getattr(cls, name, None)
    return None if isinstance(value, property) else value


def _declaration_of(cls: type, instance: Any) -> _Declaration:  # instance: the built op of any class, or None
    consumes = _declared(instance, cls, "consumes")
    produces = _declared(instance, cls, "produces")
    flags = tuple(str(flag) for flag in (_declared(instance, cls, "flags") or ()))
    reports = str(_declared(instance, cls, "reports") or "")
    requires = str(_declared(instance, cls, GATE_PARAM) or "")
    tuples = [value for value in (consumes, produces) if isinstance(value, (tuple, list)) and value]
    if tuples:
        names = " → ".join(
            ", ".join(getattr(kind, "__name__", str(kind)) for kind in value) or "nothing"
            for value in (consumes or (), produces or ())
        )
        note = (
            f"{cls.__name__} declares the TYPES it consumes and produces ({names}), not the record "
            "entries — nothing can be checked by name here; the run shows what it wrote"
        )
        return _Declaration({}, {}, note, flags, reports, requires)
    return _Declaration(
        {str(k): _entry_type(str(v)) for k, v in consumes.items()} if isinstance(consumes, dict) else {},
        {str(k): _entry_type(str(v)) for k, v in produces.items()} if isinstance(produces, dict) else {},
        "",
        flags,
        reports,
        requires,
    )


def _output_sockets(cls: type) -> List[Socket]:
    """A node's ``@output`` properties as sockets, each typed by the class's ``sockets``, else from its getter's return
    annotation."""
    sockets: List[Socket] = []
    try:
        specs = output_specs(cls)
    except Exception:
        return sockets
    declared = _declared_sockets(cls) or {}
    for spec in specs:
        name = spec["name"]
        kind = declared[name] if name in declared else _annotated_output(cls, name)
        sockets.append(Socket(name, kind, doc=spec["description"]))
    return sockets


def _annotated_output(cls: type, name: str) -> SocketType:
    """The socket type of the ``@output`` ``name`` read from its getter's return annotation."""
    member = getattr(cls, name, None)
    annotation: Any = Any
    if isinstance(member, property) and member.fget is not None:
        try:
            annotation = get_type_hints(member.fget).get("return", Any)
        except Exception:
            annotation = Any
    return _socket_of_annotation(annotation)


def _object_socket(cls: type) -> SocketType:
    """What a value node's ``object`` output carries: the class's ``sockets["object"]``, else
    :func:`_socket_of_built`."""
    return (_declared_sockets(cls) or {}).get("object") or _socket_of_built(cls)


def guesses(cls: type) -> List[str]:
    """What the drawing of ``cls`` rests on that the class does not DECLARE, one plain line each — its kind read from
    its shape, a slot or an ``@output`` typed from its annotation, a value's ``object`` typed from its class. ``[]``
    for a class that declares all it is drawn as (its kind by ``node_kind``, category or role, its sockets by
    ``sockets``): a reader without Python's introspection draws it the same."""
    found: List[str] = []
    kind = _declared_kind(cls)
    if kind is None:
        kind = _guessed_kind(cls)
        found.append(f"its kind, {kind}, by its shape")
    declared = _declared_sockets(cls)
    if kind not in ("contract", "subgraph") and declared is None:
        hints = _hints(cls)
        for parameter in _signature(cls):
            annotation = hints.get(parameter.name, parameter.annotation)
            if _engine_slot(parameter.name, annotation) is None and _wired_by_annotation(annotation):
                found.append(f"the slot {parameter.name}, {_socket_of_annotation(annotation)}, by its annotation")
    if kind not in ("contract", "algorithm"):
        try:
            specs = output_specs(cls)
        except Exception:
            specs = []
        for spec in specs:
            if spec["name"] not in (declared or {}):
                found.append(f"the output {spec['name']}, {_annotated_output(cls, spec['name'])}, by its annotation")
    if kind == "value" and "object" not in (declared or {}) and _socket_of_built(cls) != OBJECT:
        found.append(f"the output object, {_socket_of_built(cls)}, by its class")
    return found


class _Description(NamedTuple):
    params: Dict[str, Param]
    inputs: List[Socket]
    outputs: List[Socket]
    note: str
    instance: Any  # the built object, or None
    declaration: _Declaration
    error: Optional[str]  # the constructor's refusal, located


def _describe(cls: type, kind: NodeKind, kwargs: Dict[str, Any], marker: Target) -> _Description:
    """Params and sockets of a class as the document configures it."""
    if kind == "contract":
        if _sides_spelled(kwargs):
            return _describe_gives(kwargs, format_yaml_loc(marker))
        return _describe_contract(kwargs)
    if kind == "subgraph":
        # Its steps are its inside (Model.inside), never a slot and never a form field: a form edit of
        # `steps` replaced the whole block with one flow-style line (measured: 18 -> 11 lines, 4 -> 3 comments).
        instance, error = _build_subgraph(marker)
        inputs: List[Socket] = []
        socket_names = {"steps"}
    else:
        instance, error = _build(marker, kwargs)
        inputs, socket_names = _slot_sockets(cls, kwargs)
    declaration = _declaration_of(cls, instance) if kind in ("op", "algorithm", "subgraph") else _NO_DECLARATION
    params = _params(cls, kwargs, socket_names)
    outputs: List[Socket] = []
    note = ""
    if kind == "algorithm":
        entry_inputs, entry_outputs = _algorithm_sockets(cls, kwargs)
        inputs = [Socket("record", RECORD), *inputs, *entry_inputs]
        outputs = [
            Socket("record", RECORD),
            Socket("op", OP),
            *entry_outputs,
            *map(_outcome, declaration.flags),
        ]
    elif kind in ("op", "subgraph"):
        inputs = [
            Socket("record", RECORD),
            *inputs,
            *(Socket(k, t, required=True, entry=k) for k, t in declaration.consumes.items()),
        ]
        outputs = [
            Socket("record", RECORD),
            Socket("op", OP),
            *(Socket(k, t, entry=k) for k, t in declaration.produces.items()),
            *_output_sockets(cls),
            *map(_outcome, declaration.flags),
        ]
        if declaration.reports:
            outputs.append(Socket(f"report:{declaration.reports}", "string", doc="this node's finding"))
        note = declaration.types_only
    elif kind == "source":
        outputs = [Socket("stream", SOURCE), *_entry_outputs(cls, instance), *_output_sockets(cls)]
    elif kind == "engine":
        outputs = [Socket("stream", STREAM), *_output_sockets(cls)]
    elif kind == "sink":
        outputs = [Socket("sink", SINK), *_output_sockets(cls)]
    elif kind == "runnable":
        outputs = [Socket("runnable", OBJECT), *_output_sockets(cls)]
    else:  # value
        outputs = [*_output_sockets(cls), Socket("object", _object_socket(cls))]
    return _Description(params, inputs, outputs, note, instance, declaration, error)


def _outcome(flag: str) -> Socket:
    """The output of an outcome a step raises: what a step gated on it (``requires``) hangs off."""
    return Socket(flag, RECORD, doc="the record, when this outcome fires")


def _entry_outputs(cls: type, instance: Any) -> List[Socket]:  # instance: the built source of any class, or None
    """A source's record entries as OUTPUT sockets — its ``produces`` (``{"image": "Image", "class": "Label"}``), the
    declaration an op makes, read off the BUILT source when there is one: a source may answer it from its settings
    (a HuggingFace source lists the metadata columns it keeps), so the outputs follow a setting's edit. Each carries
    its record key as ``entry``, which is what a wire from it into a root's record entry is saved as."""
    produces = _declared(instance, cls, "produces")
    if not isinstance(produces, dict):
        return []
    return [Socket(str(key), _entry_type(str(kind)), entry=str(key)) for key, kind in produces.items()]


#: The doc of a parameter that stands for a value written straight under a root's ``delivered:`` — a typed list in an
#: output slot (``classes: [cat, dog]``), the key a record entry is read from (``input: image``).
DELIVERED_LITERALLY = "delivered literally"

#: The doc of a root's input for an ``optional_records`` entry: a record may lack it (recordstream checks its type only
#: when a record carries it).
OPTIONAL_RECORD_ENTRY = "optional: a record may lack this entry"


def _describe_contract(kwargs: Dict[str, Any]) -> _Description:
    """A ``GraphContract``: one INPUT per declared output slot (required), then one per ``records`` entry (an ENTRY
    socket, never required: an entry nothing is wired into is read under its own name), then one per
    ``optional_records`` entry (an entry a record may lack — wired and saved like a ``records`` entry, its socket says
    it is optional), then one per ``optional`` slot
    (never required: the host has its own answer for a slot left unwired — wired, it is saved and checked like an
    output). NO output: what the contract's ``inputs`` declare is the host card's (:meth:`_Builder.root_host`), so the
    root draws only what is wired INTO it.

    A slot delivered by a LITERAL (``classes: [cat, dog]``, ``input: image``) is recorded as a spelled parameter of
    the slot's name, so the dangling check sees it filled — a record entry's key is drawn as a wire as well, from the
    card that writes it (:meth:`_Builder.record_entry_wires`); a slot delivered by a marker or a reference becomes a
    wire.
    """
    raw_outputs, raw_optional, raw_delivered = kwargs.get("outputs"), kwargs.get("optional"), kwargs.get("delivered")
    raw_records, raw_optional_records = kwargs.get("records"), kwargs.get("optional_records")
    declared_outputs: Dict[str, Any] = raw_outputs if isinstance(raw_outputs, dict) else {}
    declared_optional: Dict[str, Any] = raw_optional if isinstance(raw_optional, dict) else {}
    declared_records: Dict[str, Any] = raw_records if isinstance(raw_records, dict) else {}
    maybe_records: Dict[str, Any] = raw_optional_records if isinstance(raw_optional_records, dict) else {}
    inputs = [Socket(str(slot), _slot_kind(kind), required=True) for slot, kind in declared_outputs.items()]
    inputs += [Socket(str(entry), _entry_type(str(kind)), entry=str(entry)) for entry, kind in declared_records.items()]
    inputs += [
        Socket(str(entry), _entry_type(str(kind)), doc=OPTIONAL_RECORD_ENTRY, entry=str(entry))
        for entry, kind in maybe_records.items()
    ]
    inputs += [Socket(str(slot), _slot_kind(kind)) for slot, kind in declared_optional.items()]
    params = _params(GraphContract, kwargs, {"delivered", "takes", "gives"})
    delivered: Dict[str, Any] = raw_delivered if isinstance(raw_delivered, dict) else {}
    for slot, value in delivered.items():
        if value is not None and not _holds_fluid(value):
            kind = declared_outputs.get(
                slot, declared_records.get(slot, maybe_records.get(slot, declared_optional.get(slot, ANY)))
            )
            params[str(slot)] = Param(str(slot), _slot_kind(kind), value, None, DELIVERED_LITERALLY, {}, True)
    return _Description(params, inputs, [], "", None, _NO_DECLARATION, None)


def _sides_spelled(kwargs: Mapping[str, Any]) -> bool:
    """Whether a contract is written as ``takes`` / ``gives``."""
    return kwargs.get("takes") is not None or kwargs.get("gives") is not None


def _read_sides(kwargs: Mapping[str, Any]) -> GraphContract:
    """The contract as its two blocks say it — raises :class:`ContractError` for one that cannot be read."""
    return GraphContract(name=str(kwargs.get("name") or ""), takes=kwargs.get("takes"), gives=kwargs.get("gives"))


def _side_socket(line: Line, *, required: bool = False) -> Socket:
    kind = _entry_type(line.kind) if line.entry else _slot_kind(line.kind)
    doc = OPTIONAL_RECORD_ENTRY if line.optional and line.entry else ""
    if line.fills:
        doc = f"put into {' and '.join(line.fills)}"
    return Socket(line.name, kind, required, doc, line.entry, line.section, line.optional)


def _describe_gives(kwargs: Dict[str, Any], loc: str) -> _Description:
    """A ``GraphContract`` written as ``takes`` / ``gives``: what it GIVES, an input per line of the block
    (:func:`~recordstream.flow.side_cards.given_lines`). What it takes is the host card's (:meth:`_Builder.root_host`).
    An object it must be given (its dataset, a sink) is a required input; one the block names is a spelled parameter,
    so a name that is nothing of the graph is one problem and not a second, "nothing is wired into it"."""
    params = {name: param for name, param in _params(GraphContract, kwargs, set()).items() if name == "name"}
    try:
        given = _read_sides(kwargs).given
    except ContractError as exc:
        return _Description(params, [], [], "", None, _NO_DECLARATION, f"{exc} at {loc}")
    inputs = []
    for line in given_lines(given):
        inputs.append(_side_socket(line, required=not line.entry and not line.optional))
        if line.read_from:
            params[line.name] = Param(line.name, "string", line.read_from, None, DELIVERED_LITERALLY, {}, True)
    for slot, one in given.slots.items():
        if one.typed is not None:
            params[slot] = Param(slot, _slot_kind(one.kind), list(one.typed), None, DELIVERED_LITERALLY, {}, True)
    return _Description(params, inputs, [], "", None, _NO_DECLARATION, None)


def _contract_slots(root: Node, declaration: str) -> Dict[str, str]:
    """``{slot: kind}`` a root's ``declaration`` (``inputs``, ``outputs``, ``optional``, ``records``) spells —
    ``{}`` when it spells none, or something that is not a mapping (the constructor's refusal says so)."""
    found = root.params.get(declaration)
    value = found.value if found is not None else None
    return {str(slot): str(kind) for slot, kind in value.items()} if isinstance(value, dict) else {}


def _slot_kind(kind: Any) -> SocketType:  # a declared kind: a string in the document
    return _SLOT_KINDS.get(str(kind), str(kind))


def _hints(cls: type) -> Dict[str, Any]:
    try:
        return get_type_hints(getattr(cls, "__init__"), include_extras=True)
    except Exception:
        return {}


def _engine_slot(name: str, annotation: Any) -> Optional[Tuple[SocketType, bool]]:  # any annotation form
    """What the engine grammar wires into a parameter called ``name`` (:data:`_NAMED_SLOTS`) — unless its annotation
    names a card of another sort: a mixture's ``source: Optional[waivefront.mixture.Source]`` is the transmitter it
    simulates, not a source of records."""
    slot = _NAMED_SLOTS.get(name)
    if slot is not None and _wired_by_annotation(annotation) and not _meets(_socket_of_annotation(annotation), slot[0]):
        return None
    return slot


def _slot_sockets(cls: type, kwargs: Dict[str, Any]) -> Tuple[List[Socket], Set[str]]:
    """Constructor parameters that are WIRED: by name (the engine grammar), by the class's ``sockets`` — or, of a
    class that declares none, by annotation (an item or a configurable class) — or because the document puts a
    marker or reference there."""
    sockets: List[Socket] = []
    names: Set[str] = set()
    try:
        required = {spec["name"]: bool(spec["required"]) for spec in input_specs(cls)}
    except Exception:
        required = {}
    declared = _declared_sockets(cls)
    hints = _hints(cls)
    for parameter in _signature(cls):
        name = parameter.name
        annotation = hints.get(name, parameter.annotation)
        value = kwargs.get(name)
        many = False
        socket_type: Optional[SocketType] = None
        engine_slot = _engine_slot(name, annotation)
        if engine_slot is not None:
            socket_type, many = engine_slot
        elif declared is not None and name in declared:
            socket_type = declared[name]
        elif declared is None and _wired_by_annotation(annotation):
            socket_type = _socket_of_annotation(annotation)
        elif isinstance(value, Fluid):
            socket_type = ANY
        elif isinstance(value, (list, tuple)) and any(isinstance(item, Fluid) for item in value):
            socket_type, many = ANY, True
        if socket_type is None:
            continue
        names.add(name)
        if many:
            count = len(value) if isinstance(value, (list, tuple)) and value else 1
            sockets.extend(
                Socket(f"{name}[{i}]", socket_type, required=required.get(name, False)) for i in range(count)
            )
        else:
            sockets.append(Socket(name, socket_type, required=required.get(name, False)))
    return sockets, names


def _params(cls: type, kwargs: Dict[str, Any], sockets: Set[str]) -> Dict[str, Param]:
    """Every constructor parameter that is not a socket, with the document's value or the default."""
    try:
        required = {spec["name"]: bool(spec["required"]) for spec in input_specs(cls)}
    except Exception:
        required = {}
    try:
        from confluid import to_pydantic

        schema = to_pydantic(cls).model_json_schema().get("properties", {})
    except Exception:
        schema = {}
    try:
        docs = parse_param_docs(cls)
    except Exception:
        docs = {}
    params: Dict[str, Param] = {}
    for parameter in _signature(cls):
        name = parameter.name
        if name in sockets or name in RESERVED_STEP_KEYS:
            continue
        default = None if parameter.default is inspect.Parameter.empty else parameter.default
        spelled = name in kwargs
        fragment = dict(schema.get(name, {}))
        params[name] = Param(
            name,
            _param_type(fragment),
            kwargs[name] if spelled else default,
            default,
            docs.get(name, ""),
            fragment,
            spelled,
            required.get(name, parameter.default is inspect.Parameter.empty),
        )
    return params


def _algorithm_sockets(cls: type, kwargs: Dict[str, Any]) -> Tuple[List[Socket], List[Socket]]:
    """What an Algorithm's ``compute`` takes and gives as entry sockets, each entry the one ``keys`` names, else the
    slot's own name (an output named like an input: the input's). An input whose entry is not there is wired from the
    one found by its type (:meth:`_Builder.entry_wires`)."""
    spec = algorithm_spec(cls)
    raw_keys = kwargs.get("keys")
    keys: Dict[str, Any] = raw_keys if isinstance(raw_keys, dict) else {}
    entries = {slot.name: str(keys.get(slot.name, slot.name)) for slot in spec.inputs + spec.outputs}
    inputs = [
        Socket(slot.name, _socket_of_value(slot.annotation), slot.required, slot.doc, entries[slot.name])
        for slot in spec.inputs
    ]
    outputs = [
        Socket(slot.name, _socket_of_value(slot.annotation), False, slot.doc, entries[slot.name])
        for slot in spec.outputs
    ]
    return inputs, outputs


# ================================================================================================
# deriving the model from a document
# ================================================================================================


class _Step(NamedTuple):
    """One flow step as the derivation saw it."""

    name: str
    source: Optional[str]  # the step whose record it reads (``from:`` or the previous step)
    merge_from: Tuple[str, ...]
    bind: Dict[str, str]
    reserved: Dict[str, Any]  # the raw reserved keys, handed to the engine's parser for the check


class _Flow(NamedTuple):
    steps: List[_Step]
    outputs: str
    sound: bool  # no structural problem (an unknown ``from:`` / ``bind:``) — the chain check may run


class Derivation(NamedTuple):
    """A model plus what the check needs that the model does not show."""

    model: Model
    instances: Dict[str, Any]  # node name -> the built object (None when nothing could be built)
    flow: Optional[_Flow]
    streams: List[Tuple[str, List[str]]]  # (stream node, its member nodes)
    contract: Optional[str]  # the contract node's name
    provided: Dict[str, str]  # the record entries the host provides, each with its type's name
    files: List[Path]  # the main file and every included one
    subflows: Dict[str, _Flow]  # each subgraph node's inner steps, by its (qualified) name
    sides: Optional[GraphContract] = None  # the contract, when it is written as ``takes`` / ``gives``
    top: Tuple[str, ...] = ()  # the document's top-level keys: what the two blocks may name


#: A ``!ref:`` still to be wired: (target node, target socket, the reference, the wire kind).
_Pending = Tuple[str, str, Reference, WireKind]
#: What a key that is no parameter of a node answers where a parameter is asked for.
_NO_PARAM = Param("", ANY, None, None)
#: What :meth:`_Builder.value_of` answers for a key that names no plain value (``None`` is a value).
_NO_VALUE = object()
#: The tag of a null scalar — a parameter written with nothing after its colon (``settings:``).
_NULL_TAG = "tag:yaml.org,2002:null"


def _value_schema(value: Any) -> Dict[str, Any]:  # a plain document value of any shape
    """The JSON-schema fragment a ``values`` card's field gets from the value it holds."""
    if isinstance(value, bool):
        return {"type": "boolean"}
    for scalar, word in ((int, "integer"), (float, "number"), (str, "string")):
        if isinstance(value, scalar):
            return {"type": word}
    if isinstance(value, (list, tuple)):  # an empty list is a list of names to fill in (``only: []``)
        if all(isinstance(item, str) for item in value):
            return {"type": "array", "items": {"type": "string"}}
        return {"type": "array"}
    if isinstance(value, dict):
        return {"type": "object"}
    return {}


def _import_classes(value: Any) -> None:  # any part of a loaded document
    """Import the classes ``value`` names, before its first card is drawn: a module registers its item types as it is
    imported, and a contract is drawn before the steps beside it. Measured 2026-12-15: the first opening of a pane
    in a process drew two wires less than the second, its ``input: Signal`` not yet known as a record entry."""
    if isinstance(value, Target):
        _resolve(value.target)
        value = value.kwargs
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for each in value:
            _import_classes(each)


class _Builder:
    """Derives a :class:`Model` from a loaded document — one pass, in document order.

    Args:
        path: The document's file.
        prefix: What every node name of this level starts with — ``""`` at the top, ``"prep/"`` for the
            inside of the subgraph ``prep`` (a child builder derives each inside).
        pending: The root's list of ``!ref:`` still to wire. A reference names a TOP-LEVEL key, which an
            inside may use too, so every level hands its references to the root, which resolves them once
            every level's nodes exist.
        values: The root's top-level PLAIN values by key (``limit: 3`` — nothing of a class inside), which a
            parameter of any level may read with ``!ref:<key>``, or ``!ref:<key>.<sub>`` into a mapping
            (:meth:`value_references`).
        block_locs: Where each top-level plain MAPPING's value starts in the main file (``file:line:col``) — the
            location of its ``values`` card, which :meth:`Graph.set_param` patches.
    """

    def __init__(
        self,
        path: Path,
        prefix: str = "",
        pending: Optional[List[_Pending]] = None,
        values: Optional[Dict[str, Any]] = None,
        block_locs: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.path = path
        self.prefix = prefix
        self.values: Dict[str, Any] = {} if values is None else values
        self.block_locs: Mapping[str, str] = {} if block_locs is None else block_locs
        #: ``(block, key, card, parameter)`` of every parameter of this level reading a key of a ``values`` card,
        #: wired once every card exists (:meth:`block_wires`).
        self.block_reads: List[Tuple[str, str, str, str]] = []
        self.model = Model()
        self.instances: Dict[str, Any] = {}
        self.declarations: Dict[str, _Declaration] = {}
        self.seen: Dict[int, str] = {}
        self.pending: List[_Pending] = [] if pending is None else pending
        self.refused: Set[Tuple[str, str]] = set()
        self.flow: Optional[_Flow] = None
        self.subflows: Dict[str, _Flow] = {}
        self.streams: List[Tuple[str, List[str]]] = []
        #: per top-level key holding a LIST of cards (``prepare: [!class:…, …]``), its cards in order: what
        #: ``ops: !ref:prepare`` hands over (:meth:`wire_list`)
        self.lists: Dict[str, List[str]] = {}
        #: per Stream that can be a box (:meth:`stream_candidate`): its source written in place, else ``None``
        self.boxable: Dict[str, Optional[str]] = {}
        #: per runnable that may hold a stream box (:meth:`hold_stream`): the cards it holds whole — written in its
        #: slots or read there by ``!ref:<card>`` — decided once every card of the level is known (:meth:`stream_boxes`)
        self.box_holders: List[Tuple[str, List[str]]] = []
        self.contract: Optional[str] = None
        #: the contract, when it is written as ``takes`` / ``gives``
        self.sides: Optional[GraphContract] = None
        self.host: Optional[Node] = None
        self.provided: Dict[str, str] = {}

    # -- entry -------------------------------------------------------------------------------

    def derive(self, doc: Any) -> Derivation:  # the loaded document: a mapping, or a root marker
        _import_classes(doc)
        if isinstance(doc, Target):
            self.add_marker(self.path.stem, doc)
        elif isinstance(doc, dict):
            self.values.update(
                (str(key), value) for key, value in doc.items() if not _not_a_node(key) and not _holds_fluid(value)
            )
            self.chain_values(doc)
            for key, value in doc.items():
                key = str(key)
                if key == "flow" and isinstance(value, dict):
                    continue  # after the top-level nodes: a step may bind to them
                if key == "outputs" and isinstance(value, str):
                    self.model.outputs = [value]
                elif _not_a_node(key):
                    continue
                elif isinstance(value, Target):
                    self.add_marker(key, value)
                elif isinstance(value, dict) and any(isinstance(item, Fluid) for item in value.values()):
                    for sub, item in value.items():
                        if isinstance(item, Target):
                            self.add_marker(f"{key}.{sub}", item)
                elif isinstance(value, dict) and value and key in self.values:
                    self.add_block(key, value)
                elif isinstance(value, list) and any(isinstance(item, Fluid) for item in value):
                    for index, item in enumerate(value):
                        if isinstance(item, Target):
                            self.add_marker(f"{key}[{index}]", item)
                    if all(isinstance(item, (Target, Reference)) for item in value):
                        self.lists[key] = [
                            str(item.target) if isinstance(item, Reference) else f"{key}[{index}]"
                            for index, item in enumerate(value)
                        ]
            if isinstance(doc.get("flow"), dict):
                self.derive_flow(doc["flow"], str(doc.get("outputs", "") or ""))
        self.stream_boxes()
        self.resolve_references()
        self.block_wires()
        self.stream_entry_wires()
        if self.sides is None:
            self.record_entry_wires()
            self.host_wires()
        else:
            self.given_wires(self.sides.given)
            self.taken_wires(self.sides.taken, self.sides.given.dataset)
        if self.host is not None:
            self.model.nodes.append(self.host)
        return Derivation(
            self.model,
            self.instances,
            self.flow,
            self.streams,
            self.contract,
            self.provided,
            [self.path.resolve()],
            self.subflows,
            self.sides,
            tuple(str(key) for key in doc) if isinstance(doc, dict) else (),
        )

    def derive_inside(self, steps: "Steps", result: str, file: str) -> None:
        """A subgraph's inside, as a child builder: its steps (the flow grammar, names qualified by the
        prefix), the boundary ``<in>`` — the record, and every entry nothing inside produces, wired to the
        steps that read it — and ``<out>``, fed by the result step (blank = the last step)."""
        receives = Node(self.prefix + BOUNDARY_IN, "", "boundary", {}, [], [Socket("record", RECORD)], "", file)
        receives.note = "what the subgraph receives: the record, and every entry its inside reads from it"
        self.host = receives
        self.derive_flow(steps, result, file)
        assert self.flow is not None
        self.model.nodes.insert(0, receives)
        head = self.flow.steps[0] if self.flow.steps else None
        if head is not None and head.source is None and "from" not in head.reserved:
            self.model.wires.insert(0, Wire(receives.name, "record", head.name, "record", "record", RECORD))
        returns = Node(self.prefix + BOUNDARY_OUT, "", "boundary", {}, [Socket("record", RECORD)], [], "", file)
        result_step = self.flow.outputs
        returns.note = f"what the subgraph returns: the record of {result_step[len(self.prefix):]!r}"
        self.model.nodes.append(returns)
        if result_step in [step.name for step in self.flow.steps]:
            self.model.wires.append(Wire(result_step, "record", returns.name, "record", "record", RECORD))
            self.model.outputs = [result_step]

    def add_inside(self, node: Node, kwargs: Dict[str, Any], refusal: Optional[str]) -> None:
        """Derive the inside of the subgraph ``node`` into ``model.inside[node.name]``; its problems are this
        level's problems too (so the top model lists every problem of the document).

        ``refusal`` is the engine's (or a constructor's) refusal to build and open the subgraph. It is this
        node's problem only when the inside derived clean — a defect the inside already places at its own
        line (a refused ``Literal`` of an inner op, an inner ``from:`` naming a step outside) would otherwise
        be reported twice, once at the inner node and once at the subgraph (measured: both messages)."""
        steps, result = kwargs.get("steps"), kwargs.get("result")
        values, file, pipeline = self.values, node.source_file, None
        if node.class_path == PIPELINE_CLASS:
            said = len(self.model.problems)
            pipeline = self.pipeline_inside(node, kwargs)
            if pipeline is not None:
                steps, result, values, file = pipeline
            elif len(self.model.problems) > said:
                refusal = None  # the file's problem is said already: the engine's refusal says it again
        child = _Builder(self.path, prefix=node.name + SEPARATOR, pending=self.pending, values=values)
        child.derive_inside(steps if isinstance(steps, dict) else {}, result if isinstance(result, str) else "", file)
        if pipeline is not None:
            for level in child.model.levels():
                level.read_only = level.read_only or file  # a pipeline inside it keeps its own file
            for inner in child.model.nodes:
                if inner.kind == "boundary" and inner.name.endswith(BOUNDARY_IN):
                    inner.note = (
                        f"{inner.note} — READ-ONLY here: these are the steps of {file}, with this use's settings; "
                        "they are changed in that file, never from the graph that uses it"
                    )
        self.model.inside[node.name] = child.model
        # an outcome a step INSIDE is gated on (a rule's ``cfar``, whose own step reads it) is the inside's business:
        # its output is left off the card; :meth:`gate_wires` puts it back where a step outside is gated on it too
        answered = {wire.source_socket for level in child.model.levels() for wire in level.wires if wire.kind == "gate"}
        node.outputs = [out for out in node.outputs if not (out.name in answered and out == _outcome(out.name))]
        assert child.flow is not None
        self.subflows[node.name] = child.flow
        self.subflows.update(child.subflows)
        self.model.problems.extend(child.model.problems)
        if refusal and not child.model.problems:
            self.problem(f"{node.name}: {refusal}", node.loc)

    def pipeline_inside(
        self, node: Node, kwargs: Dict[str, Any]
    ) -> Optional[Tuple[Dict[Any, Any], str, Dict[str, Any], str]]:
        """The inside of a ``PipelineFile`` step: the ``flow:`` of the file it names, read from disk, its settings —
        the file's own with this use's ``settings`` over them — as the values its steps read by ``!ref:``. Answers
        ``(steps, result, values, file)``, or ``None`` (a problem placed on the step) when the file cannot be read.
        A relative ``file`` is read from the folder of the file the step is written in."""
        from recordstream.flow.pipeline import FLOW_KEY, OUTPUTS_KEY, _path, pipeline_settings

        named = kwargs.get("file")
        if not isinstance(named, str) or not named:
            return None
        path = _path(named)
        if not path.is_absolute() and "://" not in named:
            path = Path(node.source_file or self.path).parent / path
        try:
            document = confluid.load(str(path), until="document")
            values = dict(pipeline_settings(str(path)))
        except Exception as exc:  # any refusal to read the file is the step's problem, in its own words
            self.problem(f"{node.name}: cannot read the pipeline file {path}: {exc}", node.loc)
            return None
        flow = document.get(FLOW_KEY) if isinstance(document, Mapping) else None
        if not isinstance(flow, Mapping):
            self.problem(f"{node.name}: {path} holds no {FLOW_KEY}: mapping of steps", node.loc)
            return None
        settings = kwargs.get("settings")
        if isinstance(settings, Mapping):  # a use inside another pipeline may hand on that one's setting by !ref:
            for key, value in settings.items():
                read = str(value.target) if isinstance(value, Reference) else ""
                values[str(key)] = self.values[read] if read in self.values else value
        return dict(flow), str(document.get(OUTPUTS_KEY) or ""), values, str(path)

    # -- nodes -------------------------------------------------------------------------------

    def problem(self, message: str, loc: str) -> None:
        self.model.problems.append(Problem(message, loc))

    def file_of(self, loc: str) -> str:
        return _split_loc(loc)[0] if loc else str(self.path)

    def add_marker(self, name: str, marker: Target, in_flow: bool = False) -> Node:
        """A node for a marker: its class described, its nested values wired into its slots."""
        loc = format_yaml_loc(marker)
        if id(marker) in self.seen:
            original = self.model.node(self.seen[id(marker)])
            alias = Node(
                name, original.class_path, "alias", original.params, [], original.outputs, loc, self.file_of(loc)
            )
            alias.alias_of = original.name
            alias.note = f"the same object as {original.name}"
            self.model.nodes.append(alias)
            return alias
        self.seen[id(marker)] = name
        kwargs = {str(k): v for k, v in marker.kwargs.items() if str(k) not in RESERVED_STEP_KEYS}
        cls = _resolve(marker.target)
        if cls is None:
            node = Node(name, str(marker.target), "op" if in_flow else "value", {}, [], [], loc, self.file_of(loc))
            if in_flow:
                node.inputs, node.outputs = [Socket("record", RECORD)], [Socket("record", RECORD), Socket("op", OP)]
            self.model.nodes.append(node)
            self.problem(f"{name}: cannot resolve the class {str(marker.target)!r} at {loc}", loc)
            return node
        kind = class_kind(cls)
        read = self.value_references(kind, kwargs)
        described = _describe(
            cls, kind, {**kwargs, **{param: self.value_of(key) for param, key in read.items()}}, marker
        )
        for param, key in read.items():
            if param in described.params:
                described.params[param] = replace(described.params[param], ref=key)
                block, _dot, rest = key.partition(".")
                if rest and not self.prefix and isinstance(self.values.get(block), dict):
                    self.block_reads.append((block, rest.partition(".")[0], name, param))
        node = Node(
            name, _dotted(cls), kind, described.params, described.inputs, described.outputs, loc, self.file_of(loc)
        )
        node.note = described.note
        node.opens = config_parameter(node.class_path)
        self.model.nodes.append(node)
        self.instances[name] = described.instance
        self.declarations[name] = described.declaration
        if described.error and kind != "subgraph":  # a subgraph's refusal waits for its inside (add_inside)
            self.problem(f"{name}: {described.error}", loc)
        if kind == "contract":
            if self.contract is None:
                self.contract = name
                if _sides_spelled(kwargs) and not described.error:
                    self.sides = _read_sides(kwargs)
                    self.side_cards(node, self.sides)
                else:
                    self.root_host(node)
            else:
                self.problem(f"{name}: a second graph contract at {loc} — the root is {self.contract}", loc)
        if kind == "subgraph":
            self.add_inside(node, kwargs, described.error)  # its steps are its inside, never nodes of this level
            return node
        members: List[str] = []
        for key, value in kwargs.items():
            if not node.params.get(key, _NO_PARAM).ref:  # a value read from a key is the field's, never a wire
                self.wire_value(node, key, value, kind, members)
        if kind == "engine" and members:
            self.streams.append((name, members))
            self.chain(members)
        if kind == "engine":
            self.stream_candidate(node, kwargs, members)
        if kind == "runnable":
            self.add_sequences(node, kwargs, cls)
            self.hold_stream(node, kwargs)
        return node

    # -- stream boxes ------------------------------------------------------------------------

    def in_place(self, value: Any, name: str) -> bool:
        """Is ``value`` a marker written in place as the node ``name`` (not an alias of one written elsewhere)?"""
        return isinstance(value, Target) and self.seen.get(id(value)) == name

    def stream_candidate(self, node: Node, kwargs: Dict[str, Any], members: Sequence[str]) -> None:
        """Note the Stream ``node`` as a box (:class:`StreamBox`) when its ``ops`` list is empty, not written (it takes
        one: an ``ops[0]`` input), or holds ops all written in place; anything else (a ``Pipeline``'s ``transforms``)
        is drawn as before. A box with neither an op nor a source counts only once a runnable holds it
        (:meth:`stream_boxes`): a new ``DatasetProcessor``'s Stream, its first op still to come."""
        ops = kwargs.get("ops")
        if ops is None and node.input("ops[0]") is not None:
            ops = []
        if not isinstance(ops, (list, tuple)):
            return
        items = list(ops)
        if not all(self.in_place(item, f"{node.name}.ops[{index}]") for index, item in enumerate(items)):
            return
        if len(members) != len(items):
            return
        source_name = f"{node.name}.source"
        source = source_name if self.in_place(kwargs.get("source"), source_name) else None
        self.boxable[node.name] = source

    def hold_stream(self, node: Node, kwargs: Dict[str, Any]) -> None:
        """Note what the runnable ``node`` holds whole in its slots — a card written in place, or a card of its own read
        by ``!ref:<card>`` (the shape of a graph made on the canvas: ``{stream: !ref:stream_2 , sink: !ref:sink}``) —
        for :meth:`stream_boxes` to pick its stream and sink from. A runnable that holds a sequence holds no stream."""
        if any(each.holder == node.name for each in self.model.sequences):
            return
        held = []
        for key, value in kwargs.items():
            if self.in_place(value, f"{node.name}.{key}"):
                held.append(f"{node.name}.{key}")
            elif isinstance(value, Reference) and "." not in str(value.target):
                held.append(str(value.target))
        self.box_holders.append((node.name, held))

    def stream_holders(self) -> Dict[str, Tuple[str, Optional[str]]]:
        """Per boxable Stream, the runnable that holds it and the sink that ends its chain: a runnable holding ONE
        boxable Stream and at most one sink (``DatasetProcessor``'s ``stream`` and ``sink``), written in place or read
        by ``!ref:``. A Stream two runnables read stays its own box (or card); so does every Stream of a runnable that
        holds several streams or sinks."""
        names = set(self.model.names())
        chosen: Dict[str, List[Tuple[str, Optional[str]]]] = {}
        for holder, held in self.box_holders:
            streams = [name for name in held if name in self.boxable]
            sinks = [name for name in held if name in names and self.model.node(name).kind == "sink"]
            if len(streams) == 1 and len(sinks) <= 1:
                chosen.setdefault(streams[0], []).append((holder, sinks[0] if sinks else None))
        return {stream: holders[0] for stream, holders in chosen.items() if len(holders) == 1}

    def stream_boxes(self) -> None:
        """Every boxable Stream of the level as a :class:`StreamBox`, its ``feed`` wires drawn — except one written
        in another node's source slot (a stream read by a stream), which stays a card in that node's column."""
        read_as_source = {
            wire.source for wire in self.model.wires if wire.kind == "ref" and _SOURCE_SLOT.match(wire.target_socket)
        }
        read_as_source |= {
            str(ref.target) for _target, socket, ref, _kind in self.pending if _SOURCE_SLOT.match(socket)
        }
        holders = self.stream_holders()
        for stream, source in self.boxable.items():
            if stream in read_as_source:
                continue
            holder, sink = holders.get(stream, (stream, None))
            members = next((tuple(names) for name, names in self.streams if name == stream), ())
            if holder == stream and source is None and not members:
                continue  # a Stream of its own holding nothing yet stays a card
            box = StreamBox(holder, stream, "ops", members, source, sink)
            self.model.streams.append(box)
            self.feed_chain(box)

    def feed_chain(self, box: StreamBox) -> None:
        """The ``feed`` wires of a stream box: its source's records into its first op (straight into the sink when it
        has no op), and its last op's into the sink. The source gets a ``record`` output and the sink a ``record``
        input for them — the records a stream reads and writes, never a slot."""
        ends: List[str] = [name for name in (box.source, *box.members, box.sink) if name is not None]
        if box.source is not None:
            source = self.model.node(box.source)
            if source.output("record") is None:
                source.outputs.append(Socket("record", RECORD, doc="the records it reads, into the stream's first op"))
        if box.sink is not None:
            sink = self.model.node(box.sink)
            if sink.input("record") is None:
                sink.inputs.insert(0, Socket("record", RECORD, doc="the records the stream ends with, written here"))
        pairs = list(zip(ends, ends[1:]))
        members = set(box.members)
        for previous, current in pairs:
            if previous in members and current in members:
                continue  # two ops: their record wire is the op chain's (:meth:`chain`)
            source, target = self.model.node(previous), self.model.node(current)
            if source.output("record") is None or target.input("record") is None:
                continue
            self.model.wires.append(Wire(previous, "record", current, "record", "feed", RECORD))

    def add_sequences(self, node: Node, kwargs: Dict[str, Any], cls: type) -> None:
        """Each list parameter of the runnable ``node`` whose every item is a runnable written in place is a SEQUENCE
        (:class:`RunnableList`): recorded, and its members chained by ``then`` wires. A list holding anything else (a
        ``!ref:``, a value, a ``None``) is drawn as it was — one input per item. A :data:`RUNNABLE_LISTS` parameter
        annotated as a list that is empty or not written is a sequence with no member: no field, a box to add to."""
        hints = _hints(cls)
        for parameter in _signature(cls):
            key = parameter.name
            if key not in RUNNABLE_LISTS or kwargs.get(key) not in (None, [], ()):
                continue
            if get_origin(_unwrap(hints.get(key, parameter.annotation))) not in (list, List):
                continue
            node.params.pop(key, None)
            self.model.sequences.append(RunnableList(node.name, key, ()))
        for key, value in kwargs.items():
            if not isinstance(value, (list, tuple)) or not value or not all(isinstance(item, Target) for item in value):
                continue
            names = [f"{node.name}.{key}[{index}]" for index in range(len(value))]
            if not all(self.seen.get(id(item)) == name for item, name in zip(value, names)):
                continue  # an item that is an alias of a node written elsewhere is no member of its own
            if not all(self.model.node(name).kind == "runnable" for name in names):
                continue
            self.model.sequences.append(RunnableList(node.name, key, tuple(names)))
            self.then_chain(names)

    def then_chain(self, members: Sequence[str]) -> None:
        """A sequence's members: an ``after`` input and a ``then`` output on each, and a ``then`` wire from each to the
        next — the order they run in, as :meth:`chain` draws a Stream's ops."""
        for name in members:
            node = self.model.node(name)
            if node.input("after") is None:
                node.inputs.insert(0, Socket("after", RUN, doc="runs after the runnable before it in the list"))
            if node.output("then") is None:
                node.outputs.insert(0, Socket("then", RUN, doc="the runnable after it in the list runs next"))
        for previous, current in zip(members, members[1:]):
            self.model.wires.append(Wire(previous, "then", current, "after", "then", RUN))

    def value_references(self, kind: NodeKind, kwargs: Dict[str, Any]) -> Dict[str, str]:
        """The parameters the document fills with ``!ref:<key>`` where ``<key>`` is a top-level plain value, each by
        its key — the knobs a graph keeps at its top (``stop: !ref:limit`` under ``limit: 3``). Such a parameter is
        described and built with the VALUE: a field of the card, not a slot waiting for a card (measured before: an
        open ``*`` socket, a card never built, and ``names no node`` for each). A root and a subgraph marker have
        none: their parameters are slots and steps."""
        if kind in ("contract", "subgraph"):
            return {}
        return {
            param: str(value.target)
            for param, value in kwargs.items()
            if isinstance(value, Reference) and self.has_value(str(value.target))
        }

    def chain_values(self, doc: Dict[Any, Any]) -> None:
        """A top-level key that is a ``!ref:`` to another plain value IS that value
        (``label_names: !ref:standards_names``, which a scope's block then sets to its own): ``!ref:label_names`` reads
        it as the key it names, however many references stand between. A reference to a card, or round in a circle, is
        never one."""
        for _ in range(len(doc)):
            added = False
            for key, value in doc.items():
                key = str(key)
                if key in self.values or _not_a_node(key) or not isinstance(value, Reference):
                    continue
                if self.has_value(str(value.target)):
                    self.values[key] = self.value_of(str(value.target))
                    added = True
            if not added:
                return

    def has_value(self, key: str) -> bool:
        """Does ``key`` name a top-level plain value — ``limit``, or a key inside a mapping, ``standardize.only``?"""
        return self.value_of(key, _NO_VALUE) is not _NO_VALUE

    def value_of(self, key: str, missing: Any = None) -> Any:  # a document value of any shape
        """The plain value ``key`` names: a top-level key, then one key of a mapping per dotted part."""
        head, *rest = key.split(".")
        value = self.values.get(head, missing)
        for part in rest:
            if not isinstance(value, dict) or part not in value:
                return missing
            value = value[part]
        return value

    def add_block(self, key: str, mapping: Dict[Any, Any]) -> Node:
        """A ``values`` card for the top-level plain mapping ``key``: a field and an output per key of it (the field
        sets the key, the output is wired to every parameter that reads it, :meth:`block_wires`)."""
        loc = self.block_locs.get(key, "")
        params: Dict[str, Param] = {}
        outputs: List[Socket] = []
        for sub, value in mapping.items():
            sub = str(sub)
            schema = _value_schema(value)
            kind = ANY if value is None or value == [] else _param_type(schema)
            params[sub] = Param(sub, _param_type(schema), value, value, f"{key}.{sub}", schema, spelled=True)
            outputs.append(Socket(sub, kind, doc=f"!ref:{key}.{sub}"))
        node = Node(key, "", "values", params, [], outputs, loc, self.file_of(loc) if loc else "")
        self.model.nodes.append(node)
        return node

    def block_wires(self) -> None:
        """A wire from each ``values`` card's key to every parameter that reads it with ``!ref:<card>.<key>`` — the
        field keeps the value (it was described and built with it); the wire says where it comes from. No meet test:
        the constructor took the value, and a refusal of it is already the card's problem."""
        names = set(self.model.names())
        for block, key, card, param in self.block_reads:
            if block not in names or card not in names:
                continue
            output = self.model.node(block).output(key)
            if output is not None:
                self.model.wires.append(Wire(block, key, card, param, "ref", output.type))

    def wire_value(self, node: Node, key: str, value: Any, kind: NodeKind, members: List[str]) -> None:
        """A nested marker, a reference, or a container of them under ``key`` → child nodes and wires."""
        if isinstance(value, Reference):
            self.pending.append((node.name, key, value, "delivered" if kind == "contract" else "ref"))
        elif isinstance(value, Target):
            child = self.add_marker(f"{node.name}.{key}", value)
            self.wire_into(child, node, key, "ref")
        elif isinstance(value, (list, tuple)) and any(isinstance(item, Fluid) for item in value):
            for index, item in enumerate(value):
                socket = f"{key}[{index}]"
                if isinstance(item, Reference):
                    self.pending.append((node.name, socket, item, "list"))
                elif isinstance(item, Target):
                    child = self.add_marker(f"{node.name}.{socket}", item, in_flow=key in _NAMED_SLOTS)
                    self.wire_into(child, node, socket, "list")
                    if key in ("ops", "transforms"):
                        members.append(child.name)
        elif isinstance(value, dict) and any(isinstance(item, Fluid) for item in value.values()):
            delivered = kind == "contract" and key == "delivered"
            for sub, item in value.items():
                socket = str(sub) if delivered else f"{key}.{sub}"
                if isinstance(item, Reference):
                    self.pending.append((node.name, socket, item, "delivered" if delivered else "ref"))
                elif isinstance(item, Target):
                    child = self.add_marker(f"{node.name}.{key}.{sub}", item)
                    self.wire_into(child, node, socket, "delivered" if delivered else "ref")

    def wire_into(self, source: Node, target: Node, socket: str, kind: WireKind) -> None:
        """Wire a child's chosen output into ``socket`` of its parent, creating the socket when the class
        did not declare the slot (a parameter the document filled with a marker)."""
        accepted = self.accepted_types(target, socket)
        output = self.choose_output(source, accepted)
        if output is None:
            self.problem(f"{target.name}.{socket}: {source.name} has no output socket at {target.loc}", target.loc)
            return
        if target.input(socket) is None and socket not in target.params:
            target.inputs.append(Socket(socket, output.type))
            accepted = (output.type,)
        self.wire(source, output, target, socket, kind, accepted)

    def accepted_types(self, node: Node, socket: str) -> Tuple[SocketType, ...]:
        """What a target socket takes: the input's type, a parameter's schema types, or anything."""
        declared = node.input(socket)
        if declared is not None:
            return (declared.type,)
        if socket in node.params:
            return _schema_types(node.params[socket].schema)
        return (ANY,)

    @staticmethod
    def choose_output(node: Node, accepted: Iterable[SocketType]) -> Optional[Socket]:
        """The output a bare reference to ``node`` means: the first that meets the target, else its object. A record
        ENTRY output (``image`` of a source) is never one: a ``!ref:`` hands over the object, not an entry of each of
        its records."""
        accepted = tuple(accepted)
        for output in node.outputs:
            if not output.entry and _meets_any(output.type, accepted):
                return output
        primary = node.output(_PRIMARY_OUTPUT.get(node.kind, ""))
        return primary or (node.outputs[0] if node.outputs else None)

    def wire(
        self, source: Node, output: Socket, target: Node, socket: str, kind: WireKind, accepted: Iterable[SocketType]
    ) -> bool:
        """Add a wire when the types meet, else a located problem."""
        accepted = tuple(accepted)
        if not _meets_any(output.type, accepted):
            shown = accepted[0] if len(accepted) == 1 else " | ".join(accepted)
            self.problem(
                f"cannot wire {source.name}.{output.name} ({output.type}) into {target.name}.{socket} ({shown}) "
                f"at {target.loc}: the types do not meet",
                target.loc,
            )
            self.refused.add((target.name, socket))
            return False
        # A !ref: the root resolves may point into a subgraph: the wire belongs to the level that draws its target.
        (self.model.holder(target.name) or self.model).wires.append(
            Wire(source.name, output.name, target.name, socket, kind, output.type)
        )
        return True

    def resolve_references(self) -> None:
        names = self.model.names()
        for target_name, socket, ref, kind in self.pending:
            target = self.model.node(target_name)
            wanted = str(ref.target)
            if self.read_from_card(target, socket, wanted):
                continue
            if wanted not in names and self.read_as_value(target, socket, wanted):
                continue
            if kind == "ref" and wanted not in names and set(self.lists.get(wanted, [""])) <= set(names):
                self.wire_list(target, socket, self.lists[wanted])
                continue
            if wanted not in names:
                what = (
                    f"names the top-level value {wanted}, and a card is wired here"
                    if self.has_value(wanted)
                    else "names no node and no top-level value"
                )
                self.problem(
                    f"{target_name}.{socket}: !ref:{wanted} {what} at {target.loc} (the nodes are: {names})",
                    target.loc,
                )
                continue
            self.wire_into(self.model.node(wanted), target, socket, kind)

    def wire_list(self, target: Node, socket: str, cards: List[str]) -> None:
        """``<socket>: !ref:<key>`` of a top-level list of ``cards``: one input per card, as a list written in place is
        drawn. A Stream's ``ops`` read so are its steps — chained, their entries wired and the chain checked — and
        several Streams may share them (a training's ``train_set`` and ``val_set``): the cards are drawn once."""
        at = next((i for i, each in enumerate(target.inputs) if each.name in (socket, f"{socket}[0]")), None)
        slot = target.inputs.pop(at) if at is not None else Socket(socket, ANY)
        place = len(target.inputs) if at is None else at
        target.inputs[place:place] = [replace(slot, name=f"{socket}[{index}]") for index in range(len(cards))]
        for index, card in enumerate(cards):
            self.wire_into(self.model.node(card), target, f"{socket}[{index}]", "list")
        if target.kind == "engine" and socket in OP_LISTS:
            if cards not in [members for _stream, members in self.streams]:
                self.chain(cards)
            self.streams.append((target.name, cards))

    def read_as_value(self, target: Node, socket: str, wanted: str) -> bool:
        """Is ``!ref:<wanted>`` at ``socket`` the top-level plain value ``wanted``, in a place that takes a value — a
        list member (``sets: [!ref:folder]``) or an entry of a map (``train_config: {lr: !ref:learning_rate}``) of a
        parameter, never a slot a class declares for a card (``source:``, ``ops``: a source's slot is not filled by a
        value)? Nothing is wired for it: confluid hands the value over, as it does for a field."""
        if not self.has_value(wanted):
            return False
        declared = target.input(socket)
        return declared is None or declared.type == ANY

    def read_from_card(self, target: Node, socket: str, wanted: str) -> bool:
        """Wire ``!ref:<card>.<key>`` — written where no field reads it (an entry of a mapping, a slot) — from the
        ``values`` card's output ``key``; answer whether it did. Only on the top level: a card is a top-level key."""
        head, _dot, rest = wanted.partition(".")
        if not rest or SEPARATOR in target.name or head not in self.model.names():
            return False
        card = self.model.node(head)
        output = card.output(rest.partition(".")[0]) if card.kind == "values" else None
        if output is None:
            return False
        if target.input(socket) is None and socket not in target.params:
            target.inputs.append(Socket(socket, ANY))
        self.model.wires.append(Wire(card.name, output.name, target.name, socket, "ref", output.type))
        return True

    def record_entry_wires(self) -> None:
        """A root's record entry read from a KEY (``delivered: {input: image}``) is drawn as a wire from the card that
        writes that key into the stream the root delivers (:func:`_record_writer`) — after every reference is wired,
        since the delivered stream and its source are references. A key no card declares draws no wire; the entry's
        socket is filled by the spelled parameter (:func:`_describe_contract`)."""
        if self.contract is None:
            return
        root = self.model.node(self.contract)
        for socket in root.inputs:
            param = root.params.get(socket.name)
            if (
                not socket.entry
                or param is None
                or param.doc != DELIVERED_LITERALLY
                or not isinstance(param.value, str)
            ):
                continue
            found = _record_writer(self.model, root.name, param.value)
            if found is not None:
                self.wire(found[0], found[1], root, socket.name, "delivered", (socket.type,))

    def root_host(self, root: Node) -> None:
        """The HOST card of a rooted graph: one output per slot the contract's ``inputs`` declare — what the host hands
        the graph when it runs it (``files · List[str]``). An item-typed slot (a pane's ``input · Signal``) is an ENTRY
        of the record the host hands in, which a step reads by name (:meth:`entry_wires`). No card when the contract
        declares no input, or inside a subgraph (whose ``<in>`` is its host side).

        It replaces the root's own outputs (before 2026-10-05 the root drew the inputs as outputs, and the wires a step
        read from them left the root): the root now draws only what is wired INTO it, and the host's side is one card,
        as for a graph without a root."""
        if self.prefix or self.host is not None:
            return
        declared = _contract_slots(root, "inputs")
        if not declared:
            return
        names = item_type_names()
        outputs = [
            Socket(slot, kind, entry=slot) if kind in names else Socket(slot, _slot_kind(kind))
            for slot, kind in declared.items()
        ]
        self.host = Node(HOST, "", "host", {}, [], outputs, "", str(self.path))
        self.host.note = f"the inputs {root.name} declares — what the host hands the graph when it runs it"

    def side_cards(self, root: Node, sides: GraphContract) -> None:
        """The two cards of a contract written as ``takes`` / ``gives``: ``root`` is what the graph gives, the host
        card what it takes — an output per dataset and entry, per axis of the selection, per other value."""
        given = sides.given
        root.side = "gives"
        if given.model:
            root.rows.append(Row(given.model, MODEL))
        root.rows += [Row(metric, METRICS) for metric in given.metrics]
        if self.prefix or self.host is not None:
            return
        self.host = Node(HOST, "", "host", {}, [], [_side_socket(line) for line in taken_lines(sides.taken)])
        self.host.source_file = str(self.path)
        self.host.side = "takes"

    def given_wires(self, given: Given) -> None:
        """What each line of the ``gives`` card is read from: the object the block names, wired ``delivered``; and for
        a record entry the card that writes its key LAST into the records the graph gives (:meth:`given_records`) —
        ``delivered`` where the block names the key, else an ``entry`` wire, as a step reads an entry."""
        if self.contract is None:
            return
        root = self.model.node(self.contract)
        lines = given_lines(given)
        for line in lines:
            if line.entry or not line.read_from:
                continue
            if line.read_from in self.model.names():
                self.wire_into(self.model.node(line.read_from), root, line.name, "delivered")
            elif self.has_value(line.read_from):
                self.problem(
                    f"{root.name}: gives {line.name} is read from {line.read_from!r}, which is a value and no object "
                    f"of the graph at {root.loc}",
                    root.loc,
                )
        written: Dict[str, Tuple[Node, Socket]] = {}
        for name in self.given_records(given):
            card = self.model.node(name)
            written.update({output.entry: (card, output) for output in card.outputs if output.entry})
        for line in lines:
            found = written.get(line.read_from or line.entry) if line.entry else None
            socket = root.input(line.name)
            if found is None or socket is None:
                continue
            accepted = (ANY,) if line.section == LABEL else (socket.type,)  # a path into the entry, not the entry
            self.wire(*found, root, line.name, "delivered" if line.read_from else "entry", accepted)

    def given_records(self, given: Given) -> List[str]:
        """The cards that write the records a graph gives, in order: the given stream's, else the steps its
        ``outputs`` step comes after and that step, else the one Stream's the graph holds."""
        names = self.model.names()
        if given.dataset is not None:
            return self.stream_cards(given.dataset) if given.dataset in [name for name, _ in self.streams] else []
        if self.flow is not None:
            last = self.flow.outputs
            before = reversed(_lineages(self.flow.steps).get(last, []))
            return [name for name in (*before, last) if name in names]
        return self.stream_cards(self.streams[0][0]) if len(self.streams) == 1 else []

    def taken_wires(self, taken: Taken, stream: Optional[str]) -> None:
        """Where the app puts what a graph takes, each a ``host`` wire: a dataset into the source slot the given stream
        leaves open (the last of its chain), a drawn box into every node holding both parameters of an axis. A dataset
        whose folder is put in a key of the graph is wired once every value is read (:func:`_wire_taken_folders`); an
        entry is wired into the steps that read it as any entry is (:meth:`entry_wires`)."""
        host = self.host
        if host is None:
            return
        for line in taken_lines(taken):
            output = host.output(line.name)
            if output is None:  # pragma: no cover - the card was made from these lines
                continue
            if line.section == SELECTION:
                for level in self.model.levels():
                    for node in level.nodes:
                        if all(name in node.params for name in line.fills):
                            level.wires += [
                                Wire(HOST, line.name, node.name, name, "host", output.type) for name in line.fills
                            ]
            elif output.type == STREAM and len(taken.datasets) == 1 and stream and stream in self.model.names():
                last = _source_chain(self.model, stream)[-1]
                if "source" in _parameter_names(last):
                    if last.input("source") is None and "source" not in last.params:
                        last.inputs.append(Socket("source", STREAM))
                    self.model.wires.append(Wire(HOST, line.name, last.name, "source", "host", output.type))

    def host_wires(self) -> None:
        """Where the host PUTS what it hands in: for each output of the host card that names a constructor PARAMETER of
        exactly one card of the delivered stream's source chain (:func:`_source_chain`), a ``host`` wire into that
        parameter — the rule a host fills a graph's ``files`` by: an object in that chain with a ``files`` it can set.
        None or several such cards draw no wire, and neither does a parameter whose type does not take the slot's.

        Derived from the document's shape and never written: no text spells it, so it can be neither saved nor
        removed (:data:`WIRE_FROM_THE_HOST`). A parameter the card does not show as a socket or a setting gets an input
        socket of its own, as :meth:`wire_into` gives an undeclared slot."""
        if self.contract is None or self.host is None:
            return
        _slot, stream = _delivered_stream(self.model, self.contract)
        if stream is None:
            return
        chain = _source_chain(self.model, stream)
        for output in self.host.outputs:
            takers = [card for card in chain if output.name in _parameter_names(card)]
            if len(takers) != 1:
                continue
            card = takers[0]
            if card.input(output.name) is None and output.name not in card.params:
                card.inputs.append(Socket(output.name, output.type))
            if _meets_any(output.type, self.accepted_types(card, output.name)):
                self.model.wires.append(Wire(HOST, output.name, card.name, output.name, "host", output.type))

    # -- chains ------------------------------------------------------------------------------

    def chain(self, members: Sequence[str]) -> None:
        """A Stream's ops: a record chain in list order."""
        for previous, current in zip(members, members[1:]):
            source, target = self.model.node(previous), self.model.node(current)
            self.wire(source, Socket("record", RECORD), target, "record", "record", (RECORD,))

    def stream_entry_wires(self) -> None:
        """The entry wires of every Stream's ops — after the references, since a source may be one: what an op reads
        comes from the ops before it, or from the source whose records the first of them is handed."""
        for stream, members in self.streams:
            cards = self.stream_cards(stream)
            for name in members:
                if name in cards:  # one whose wire into the list was refused is no step, and its problem says why
                    self.entry_wires(name, list(reversed(cards[: cards.index(name)])), host=False)
        # steps two streams share are walked once per stream: a wire between two of them, and a refusal, is one
        self.model.wires[:] = dict.fromkeys(self.model.wires)
        self.model.problems[:] = dict.fromkeys(self.model.problems)

    def stream_cards(self, stream: str, inner: Tuple[str, ...] = ()) -> List[str]:
        """The cards a stream's records pass, in order: its source — where that is a stream itself, the cards of that
        one — then its ops."""
        cards: List[str] = []
        for name in _stream_cards(self.model, stream):
            nested = self.model.node(name).kind == "engine" and name not in (stream, *inner)
            cards += self.stream_cards(name, (stream, *inner)) if nested else [name]
        return cards

    def found_by_type(self, name: str, there: Mapping[str, SocketType]) -> Dict[str, str]:
        """``{input: entry}`` for the inputs of ``name`` that read an entry of another name than their own because of
        its type (:func:`recordstream.ops.contract.match_entries`), out of the entries ``there`` with their types."""
        op = self.instances.get(name)
        if op is None or _declaration(op) == "types":
            return {}
        return match_entries(op, there).reads

    def made_by_type(self, name: str, socket: Socket, producers: Sequence[str]) -> bool:
        """Whether ``name`` finds the entry of ``socket`` by its type and a step before it says it makes that type, but
        not under which name: the record wire brings it, not the host."""
        if not callable(getattr(self.instances.get(name), "match_entries", None)):
            return False
        return any(makes_type(self.instances.get(producer), str(socket.type)) for producer in producers)

    def picks_entries(self, name: str) -> bool:
        """Whether ``name`` is an op that picks its entries out of the record itself (a ``match_entries`` of its own);
        an algorithm's are its slots, and a subgraph's come from its inside."""
        op = self.instances.get(name)
        return self.model.node(name).kind == "op" and callable(getattr(op, "match_entries", None))

    def picked_entries(self, node: Node, there: Mapping[str, SocketType]) -> None:
        """The entries an op picks out of the ones ``there`` and its settings do not name — every ``Regions`` of the
        record — as an input and an output of its card, so the card shows what it works on in this graph."""
        if not self.picks_entries(node.name):
            return
        op = self.instances[node.name]
        match = match_entries(op, there)
        shown = {socket.entry for socket in node.inputs}
        node.inputs += [
            Socket(entry, there[entry], entry=entry) for entry in match.reads.values() if entry not in shown
        ]
        if not match.writes:
            kinds = ", ".join(str(getattr(kind, "__name__", kind)) for kind in getattr(op, "handles", None) or ())
            node.note = (
                f"{type(op).__name__} takes the entries it finds in the record by their type ({kinds}), and no step "
                "before it says it writes one — the run shows which it read"
            )
        written = {socket.entry for socket in node.outputs}
        node.outputs += [
            Socket(entry, _entry_type(kind), entry=entry)
            for entry, kind in match.writes.items()
            if entry not in written
        ]

    def entry_types(self, name: str, socket: Socket) -> Tuple[SocketType, ...]:
        """What the entry input ``socket`` of ``name`` takes: the type it shows, or anything where its algorithm says so
        beside that type (``Union[NDArrayItem, Any]``: a mask step reads a source's ``Label`` around a picture)."""
        if self.model.node(name).kind == "algorithm":
            cls = _resolve(self.model.node(name).class_path)
            slots = algorithm_spec(cls).inputs if cls is not None else ()
            if any(slot.name == socket.name and takes_anything(slot.annotation) for slot in slots):
                return (ANY,)
        return (socket.type,)

    def entry_wires(self, name: str, producers: Sequence[str], *, host: bool) -> None:
        """Who produced what ``name`` reads: the nearest node in its record lineage with that entry — the entry of the
        socket's name, or the one the op finds by its type."""
        node = self.model.node(name)
        if not any(socket.entry for socket in node.inputs) and not self.picks_entries(name):
            return
        names = self.model.names()  # a ``from:`` naming no step is in the lineage, and no node
        there: Dict[str, Tuple[Node, Socket]] = {}  # the record as it reaches ``name``: each entry with its last writer
        for candidate in ([self.host] if self.host is not None else []) + [
            self.model.node(producer) for producer in reversed(producers) if producer in names
        ]:
            there.update({out.entry: (candidate, out) for out in candidate.outputs if out.entry})
        types = {entry: out.type for entry, (_writer, out) in there.items()}
        self.picked_entries(node, types)
        reads = self.found_by_type(name, types)
        for socket in list(node.inputs):
            if not socket.entry:
                continue
            accepted = self.entry_types(name, socket)
            producer = there.get(reads.get(socket.name, socket.entry))
            if producer is not None and producer[0] is not self.host:
                self.wire(producer[0], producer[1], node, socket.name, "entry", accepted)
                continue
            if producer is not None and reads.get(socket.name, socket.entry) != socket.entry:
                self.wire(producer[0], producer[1], node, socket.name, "entry", accepted)
                continue
            if self.contract is not None:
                # a rooted graph: the host card hands in what the contract declares (root_host), and nothing more
                declared = self.host.output(socket.entry) if self.host is not None else None
                if self.host is not None and declared is not None:
                    self.wire(self.host, declared, node, socket.name, "entry", accepted)
                continue
            if host and not self.made_by_type(name, socket, producers):
                if self.host is None:
                    self.host = Node(HOST, "", "host", {}, [], [], "", str(self.path))
                    self.host.note = "what the host provides — this graph declares no contract"
                if self.host.output(socket.entry) is None:
                    self.host.outputs.append(Socket(socket.entry, socket.type, entry=socket.entry))
                out = self.host.output(socket.entry)
                assert out is not None
                self.wire(self.host, out, node, socket.name, "entry", accepted)

    def derive_flow(self, flow: Dict[Any, Any], outputs: str, file: str = "") -> None:
        """A ``flow:`` mapping: one node per step; record wires from ``from:`` (or the previous step)
        and ``merge_from:``; bind wires from a step's output; gate wires from ``requires``; entry wires
        along the record lineage.

        Inside a subgraph every name is qualified by the builder's prefix — the step ``grey`` is the node
        ``prep/grey``, and ``from: grey`` there names ``prep/grey``, never an outer ``grey`` — while a problem
        quotes the reference as the document spells it."""
        steps: List[_Step] = []
        sound = True
        previous: Optional[str] = None
        for raw_name, value in flow.items():
            name = self.prefix + str(raw_name)
            marker: Optional[Target] = None
            reserved: Dict[str, Any] = {}
            if isinstance(value, Target):
                marker = value
                reserved = {k: value.kwargs[k] for k in RESERVED_STEP_KEYS if k in value.kwargs}
            elif isinstance(value, dict):
                op = value.get("op")
                marker = op if isinstance(op, Target) else None
                reserved = {k: v for k, v in value.items() if k in RESERVED_STEP_KEYS}
            if marker is not None:
                node = self.add_marker(name, marker, in_flow=True)
            else:
                node = Node(
                    name,
                    "",
                    "op",
                    {},
                    [Socket("record", RECORD)],
                    [Socket("record", RECORD)],
                    "",
                    file or str(self.path),
                )
                node.note = "a fan-in step: it merges records and has no op"
                self.model.nodes.append(node)
                self.instances[name] = None
                self.declarations[name] = _NO_DECLARATION
            known = [step.name for step in steps]
            from_ = reserved.get("from")
            source = self.prefix + str(from_) if from_ is not None else previous
            if from_ is not None and source not in known:
                self.problem(
                    f"{name}: from: {str(from_)!r} does not name an earlier step{self.inside()} at {node.loc}", node.loc
                )
                sound, source = False, None
            merge_raw = reserved.get("merge_from") or ()
            written = (str(merge_raw),) if isinstance(merge_raw, str) else tuple(str(m) for m in merge_raw)
            merge_from = tuple(self.prefix + ref for ref in written)
            for ref in written:
                if self.prefix + ref not in known:
                    self.problem(
                        f"{name}: merge_from: {ref!r} does not name an earlier step{self.inside()} at {node.loc}",
                        node.loc,
                    )
                    sound = False
            bind = (
                {str(k): str(v) for k, v in (reserved.get("bind") or {}).items()}
                if isinstance(reserved.get("bind"), dict)
                else {}
            )
            if source is not None:
                self.wire(self.model.node(source), Socket("record", RECORD), node, "record", "record", (RECORD,))
            for ref in merge_from:
                if ref in known:
                    self.wire(self.model.node(ref), Socket("record", RECORD), node, "record", "record", (RECORD,))
            for param, ref in bind.items():
                if not self.bind_wire(node, param, ref, known):
                    sound = False
            steps.append(_Step(name, source, merge_from, bind, reserved))
            previous = name
        self.flow = _Flow(steps, self.prefix + outputs if outputs else (steps[-1].name if steps else ""), sound)
        self.gate_wires(steps)
        lineage = _lineages(steps)
        for step in steps:
            self.entry_wires(step.name, lineage[step.name], host=self.contract is None)
        if self.contract is not None:
            declared = _contract_slots(self.model.node(self.contract), "inputs")
            self.provided = self.sides.inputs if self.sides is not None else declared
        elif self.host is not None:
            self.provided = {socket.name: socket.type for socket in self.host.outputs}

    def inside(self) -> str:
        """What a refused step reference adds inside a subgraph — where it must point and why, since a step
        outside is right there in the file and still out of reach; nothing at the top."""
        if not self.prefix:
            return ""
        return (
            f" inside the subgraph {self.prefix[:-1]!r} — a step inside a subgraph reads only the record the "
            "subgraph receives and the steps before it inside"
        )

    def bind_wire(self, node: Node, param: str, ref: str, known: Sequence[str]) -> bool:
        """``bind: {param: step.attr | step[key] | step}`` → a wire from that step's output into the parameter."""
        step, attr, key = _split_bind(ref)
        if self.prefix + step not in known:
            self.problem(
                f"{node.name}.{param}: bind {ref!r} names no earlier step{self.inside()} at {node.loc}", node.loc
            )
            return False
        producer = self.model.node(self.prefix + step)
        if attr:
            output = producer.output(attr)
            if output is None:
                self.problem(
                    f"{node.name}.{param}: bind {ref!r} — {step} has no output {attr!r} at {node.loc} "
                    f"(its outputs are: {[s.name for s in producer.outputs]})",
                    node.loc,
                )
                return False
        elif key:
            output = next((s for s in producer.outputs if s.entry == key), None) or Socket(key, ANY, entry=key)
        else:
            output = Socket("record", RECORD)
        self.wire(producer, output, node, param, "bind", self.accepted_types(node, param))
        return True

    def gate_wires(self, steps: Sequence[_Step]) -> None:
        """``requires: X`` hangs a step off the outcome socket of the EARLIER step raising X; a flag no
        step raises is left to the chain check, which says so in recordstream's words."""
        raised: Dict[str, str] = {}
        for step in steps:
            declaration = self.declarations.get(step.name, _NO_DECLARATION)
            node = self.model.node(step.name)
            gate = declaration.requires or str(node.params.get(GATE_PARAM, Param("", "", "", "")).value or "")
            if gate and gate in raised:
                producer = self.model.node(raised[gate])
                out = producer.output(gate)
                if out is None:  # a subgraph's, which a step inside it answers as well (:meth:`add_inside`)
                    out = _outcome(gate)
                    producer.outputs.append(out)
                self.wire(producer, out, node, "record", "gate", (RECORD,))
            for flag in declaration.flags:
                raised.setdefault(flag, step.name)


def _lineages(steps: Sequence[_Step]) -> Dict[str, List[str]]:
    """Per step, the steps its record came through, the nearest first."""
    lineage: Dict[str, List[str]] = {}
    for step in steps:
        reaching: List[str] = []
        for head in ([step.source] if step.source else []) + list(step.merge_from):
            for candidate in [head, *lineage.get(head, [])]:
                if candidate not in reaching:
                    reaching.append(candidate)
        lineage[step.name] = reaching
    return lineage


def _delivered_stream(model: Model, root: str) -> Tuple[Optional[str], Optional[str]]:
    """``(the root's Stream output slot, the card wired into it)`` — ``(None, None)`` when the root declares no
    ``Stream`` output, ``(slot, None)`` when nothing is wired into it yet."""
    node = model.node(root)
    slot = next((s.name for s in node.inputs if not s.entry and s.type == STREAM), None)
    if slot is None:
        return None, None
    wired = next((w.source for w in model.wires if w.target == root and w.target_socket == slot), None)
    return slot, wired


def _source_chain(model: Model, card: str) -> List[Node]:
    """The card ``card`` (the stream a root delivers) and the cards its records come from: the card wired into its
    ``source`` slot, that card's own ``source``, … — where a host looks for the object to fill (``files``)."""
    chain: List[Node] = []
    name: Optional[str] = card
    while name is not None and name not in [node.name for node in chain]:
        chain.append(model.node(name))
        name = next(iter(_sources_of(model, name)), None)
    return chain


def _sources_of(model: Model, card: str) -> List[str]:
    """The cards whose RECORDS ``card`` reads: what is wired into its ``source`` slot and hands over a source (a
    mixture's ``source`` takes its transmitter, which hands over no record)."""
    return [
        wire.source
        for wire in model.wires
        if wire.target == card and wire.target_socket == "source" and _meets(wire.type, SOURCE)
    ]


def _parameter_names(node: Node) -> Set[str]:
    """The constructor parameter names of a card's class — ``set()`` for a card without one (a synthetic card, a class
    that does not resolve)."""
    cls = _resolve(node.class_path) if node.class_path else None
    return {parameter.name for parameter in _signature(cls)} if cls is not None else set()


def _stream_cards(model: Model, stream: str) -> List[str]:
    """The cards of a Stream in the order they write into its records: its source, then its ``ops`` members."""
    source = _sources_of(model, stream)
    members: List[Tuple[int, str]] = []
    for wire in model.wires:
        found = re.fullmatch(r"ops\[(\d+)\]", wire.target_socket) if wire.target == stream else None
        if found is not None and wire.kind == "list":
            members.append((int(found.group(1)), wire.source))
    return source[:1] + [name for _index, name in sorted(members)]


def _record_writer(model: Model, root: str, key: str) -> Optional[Tuple[Node, Socket]]:
    """The card — and its output — that writes the record key ``key`` into the stream ``root`` delivers: the LAST
    member of its ``ops`` that produces ``key``, else its source when that produces it — what a record entry read
    from ``key`` (``delivered: {input: key}``) is drawn from. ``None`` when no card declares it."""
    _slot, stream = _delivered_stream(model, root)
    if stream is None:
        return None
    for name in reversed(_stream_cards(model, stream)):
        node = model.node(name)
        output = next((s for s in node.outputs if s.entry == key), None)
        if output is not None:
            return node, output
    return None


def _head(name: str) -> str:
    """The top-level key a node name starts with — ``stream`` for ``stream.source`` and ``stream.ops[1]``."""
    return re.split(r"[.\[/]", name, maxsplit=1)[0]


def _wire_ends(model: Model) -> Set[Tuple[str, str, str, str]]:
    """Every wire of every level as its four ends."""
    return {(w.source, w.source_socket, w.target, w.target_socket) for level in model.levels() for w in level.wires}


def _is_entry_input(model: Model, node: str, socket: str) -> bool:
    """Whether ``node.socket`` is an entry input — a root's record entry, a step's read of the record."""
    holder = model.holder(node)
    found = model.node(node).input(socket) if holder is not None else None
    return found is not None and bool(found.entry)


def _drawn(wanted: Tuple[str, str, str, str]) -> Callable[["Derivation"], None]:
    """A check of a wire edit's candidate: refused unless the wire it wrote is drawn exactly as it was drawn."""

    def check(derivation: Derivation) -> None:
        if wanted not in _wire_ends(derivation.model):
            raise ValueError(WIRE_NOT_YET)

    return check


def _taking(node: Node, kind: SocketType) -> Optional[str]:
    """The first input of ``node`` a wire carrying ``kind`` can be saved into — a slot, then a setting, in the order the
    card draws them — never the record, a record entry or a list member, which no saved wire goes into; ``None`` when no
    input takes it. Where a wire dragged OUT of an output lands on the card added for it (``Graph.add_node``)."""
    for socket in node.inputs:
        if (
            socket.type != RECORD
            and not socket.entry
            and not _LIST_SOCKET.match(socket.name)
            and _meets(kind, socket.type)
        ):
            return socket.name
    for name, param in node.params.items():
        if node.input(name) is None and _meets_any(kind, _schema_types(param.schema)):
            return name
    return None


def _a(kind: str) -> str:
    """The article a node kind takes in a sentence: ``an engine``, ``a value``."""
    return "an" if kind[:1] in "aeiou" else "a"


def _split_bind(ref: str) -> Tuple[str, str, str]:
    """A bind reference → ``(step, attr, key)`` — the three spellings of ``recordstream.flow.steps``."""
    if ref.endswith("]") and "[" in ref:
        head, _, inner = ref[:-1].partition("[")
        if head and inner and "." not in head:
            return head, "", inner
    head, dot, attr = ref.partition(".")
    return head, attr if dot else "", ""


# ================================================================================================
# loading: the graph's path and every text the editor holds, handed to confluid
# ================================================================================================


#: Held around every read and every write of a file on disk. A write (:meth:`Graph.save`, :meth:`Graph.save_as`,
#: :meth:`Graph.create`) empties the file before it writes the new text, and the files are shared by every document
#: and every request of the process (the editor serves requests on threads — a page and an agent's tool; two graphs
#: may include one steps file), so a read overlapping a write would see the file half-written. Measured 2026-09-30,
#: loads writing nothing: graph A saved a steps file 300 times while graph B, which includes it without holding it,
#: was checked 352 times — without the lock 4 of B's loads read the file half-written (``Subgraph: steps is empty``,
#: a ``ParserError``), with it none. The reads it covers: Open, :meth:`Graph.disk_state`, the changed-on-disk check
#: of a save, a file the editor does not hold (:meth:`Graph._text_of`) — and every load (:func:`_load_document`),
#: because confluid reads each included file the editor does NOT hold from disk. A load writes nothing: a held text
#: reaches confluid as ``texts=``.
DISK_LOCK = threading.RLock()


def _load_document(
    path: Path,
    texts: Mapping[Path, str],
    *,
    build: bool = False,
    solidify: bool = False,
    scopes: Optional[List[str]] = None,
    settled: bool = False,
) -> Tuple[Any, List[Path]]:
    """``confluid.load(until="document")`` of the graph as the FILE it is — its path — with every text the editor
    holds, the graph's own among them, handed over as ``texts=``. confluid parses a held text in place of the file
    (it never reads the disk for one, and nothing is written: a steps file Move to its own file… made stays in the
    editor until Save, even in a folder that cannot be written), resolves every ``include:`` from the folder of the
    file that names it through its own search, and names the real file in every ``file:line:col`` and every message.
    Needs confluid 0.4.0, the release carrying ``load(..., texts=)``.

    Measured before 2026-09-30, when the graph's text was parsed here and handed over as DATA: confluid names data
    ``<cwd>/string.yaml``, so a missing steps file was reported as ``/Users/…/editor/string.yaml includes
    prep.steps.yaml: Not found: prep.steps.yaml (searched: /Users/…/editor/prep.steps.yaml, …)`` — included by
    a file that does not exist, searched for in the editor's working directory and not in the graph's folder. Now:
    ``…/graphs/demo.yaml includes prep.steps.yaml: Not found: prep.steps.yaml (searched:
    …/graphs/prep.steps.yaml, …)``, whatever the working directory.

    ``build=True`` runs the load to the OBJECTS stage instead (without ``solidify`` by default:
    constructors do no work, and the expensive finish is not what is being checked) — the stage every
    consumer loads to, and the only one where a top-level key is handed to a same-named constructor
    parameter. ``solidify=True`` adds the finish, which is what a RUN needs (:meth:`Graph.load`).

    ``scopes`` are the scopes the load runs under (``recordstream run --scope``'s): a full run's, and a drawing's under
    scopes (:meth:`Graph.under`) — never the document's own model. ``settled=True`` stops with every value delivered
    to the markers that take it (a top-level key broadcast into a same-named parameter), no object built.

    The load runs under :data:`DISK_LOCK`: an included file the editor does not hold is read from disk, and a save
    (of another graph including the same file) is never read half-written."""
    until: Literal["objects", "document", "settled"] = "objects" if build else "settled" if settled else "document"
    with DISK_LOCK:
        doc, paths = confluid.load(
            path.resolve(), until=until, solidify=solidify, return_paths=True, texts=texts, scopes=scopes
        )
    return doc, [Path(p).resolve() for p in paths]


def _unwritable(path: Path) -> Optional[int]:
    """The ``errno`` a write of ``path`` would fail with, as far as the disk can tell BEFORE writing — else None.

    Checked for every file of a save before the first one is written (:meth:`Graph._refuse_unwritable`): an
    existing file must be writable itself (overwriting needs no write permission on its folder), a new one needs a
    folder that exists and can be written. What no check can foresee (a full disk) still fails at the write."""
    if path.exists():
        if path.is_dir():
            return errno.EISDIR
        return None if os.access(path, os.W_OK) else errno.EACCES
    folder = path.parent
    if not folder.exists():
        return errno.ENOENT
    if not folder.is_dir():
        return errno.ENOTDIR
    return None if os.access(folder, os.W_OK | os.X_OK) else errno.EACCES


def _load_problem(
    path: Path,
    exc: BaseException,
    verb: str = "does not load",
    *,
    texts: Optional[Mapping[Path, str]] = None,
    included: Collection[Path] = (),
) -> Problem:
    """A document that does not load (or does not build) is ONE located problem, never an exception.

    The message always starts with the GRAPH (``<graph>: does not load: …``); the location is where the error is:
    for a YAML error, the file PyYAML's mark names (:func:`_mark_file`), which for a syntax error in an included
    steps file is that steps file, not the graph; for a missing included file, the ``include:`` entry naming it
    (:func:`_include_loc`); else the ``file:line:col`` the message names (:func:`_message_loc`); else the graph.
    ``texts`` are the files the editor holds (resolved path → text, the graph's own among them), ``included`` the
    files the load read — known only when it got that far (a build error)."""
    held: Mapping[Path, str] = texts or {}
    mark = getattr(exc, "problem_mark", None)
    if mark is not None:
        loc = f"{_mark_file(path, mark, held)}:{mark.line + 1}:{mark.column + 1}"
    else:
        found = _include_loc(str(exc), held) if isinstance(exc, ConfigFileNotFoundError) else None
        loc = found or _message_loc(str(exc), [path, *held, *included]) or str(path)
    message = " ".join(str(exc).split())
    return Problem(f"{path}: {verb}: {type(exc).__name__}: {message}", loc)


def _include_loc(message: str, texts: Mapping[Path, str]) -> Optional[str]:
    """The ``file:line:col`` of the ``include:`` entry a missing-file message names — confluid's ``<file> includes
    <entry>: Not found: …`` — when the including file is one the editor holds (the graph always is), else ``None``.

    Measured before 2026-09-30: the problem pointed at the bare graph file (``…/demo.yaml``); now at the entry,
    ``…/demo.yaml:5:18``. An entry is matched by every name confluid may give it (:func:`_include_names`); the first
    one in the text wins (confluid stops at the first file it cannot find)."""
    for file in sorted(texts, key=lambda key: len(str(key)), reverse=True):
        named = re.match(re.escape(str(file)) + r" includes (.+?): ", message)
        if named is None:
            continue
        text = YamlText(texts[file])
        try:
            nodes = text.nodes()
        except yaml.YAMLError:
            return None
        for node in nodes:
            pair = text.pair(node, _INCLUDE) if isinstance(node, yaml.MappingNode) else None
            if pair is None:
                continue
            entries = pair[1].value if isinstance(pair[1], yaml.SequenceNode) else [pair[1]]
            for entry in entries:
                if isinstance(entry, yaml.ScalarNode) and named.group(1) in _include_names(entry.value, file.parent):
                    return f"{file}:{entry.start_mark.line + 1}:{entry.start_mark.column + 1}"
        return None
    return None


def _include_names(entry: str, folder: Path) -> Set[str]:
    """The names confluid may give the ``include:`` entry of a file in ``folder`` after ``… includes``: the entry as
    written (``str(Path(entry))``), and the path confluid's own resolver made of it — :func:`resolve_config_path`,
    the function confluid resolved it with — which is ``~`` expanded (``~/nope.steps.yaml`` →
    ``/home/me/nope.steps.yaml``) and, when its search found something there, the path found (a folder
    ``adir.steps.yaml`` beside the file → ``<folder>/adir.steps.yaml``, one in the working directory →
    ``<cwd>/adir.steps.yaml``). Measured before 2026-09-30: only the first was compared, so a missing
    ``~/nope.steps.yaml`` and an include naming a folder pointed at the bare graph file."""
    names = {str(Path(entry))}
    try:
        names.add(str(resolve_config_path(entry, base_dir=folder)))
    except RuntimeError:  # `~someone/x` for a user this machine does not know: no home to expand into
        pass
    return names


def _message_loc(message: str, known: Iterable[Path]) -> Optional[str]:
    """The ``file:line:col`` a message names after `` at `` — how confluid locates an error it has no YAML mark for
    (``Failed to construct GraphContract at <file>:1:11: …``, ``duplicate key 'flow' at <file>:5:1 …``) — or ``None``.

    A path may hold spaces (the workspace's data folders do), so no pattern can tell where one begins. The location
    is read as one of the files the document knows (``known``: the graph, the texts it holds, the files a load read;
    the longest spelling first, the one the message names first wins), else as a file on disk (an included file the
    editor does not hold — a load that fails never says which files it read), else as before: up to the first space.
    Measured before 2026-09-30, with the last reading alone: in a folder ``with space/`` a build error pointed at the
    bare graph file while its message named ``…/with space/demo.yaml:1:11``."""
    names = sorted({str(file) for file in known}, key=len, reverse=True)
    if names:
        found = re.search(" at (" + "|".join(re.escape(name) for name in names) + r"):(\d+):(\d+)", message)
        if found is not None:
            return f"{found.group(1)}:{found.group(2)}:{found.group(3)}"
    for found in re.finditer(r" at (?=(.+?):(\d+):(\d+))", message):
        if os.path.isfile(found.group(1)):
            return f"{found.group(1)}:{found.group(2)}:{found.group(3)}"
    located = re.search(r" at (\S+:\d+:\d+)", message)
    return located.group(1) if located else None


def _mark_file(path: Path, mark: yaml.Mark, held: Collection[Path]) -> str:
    """The file a PyYAML ``mark`` is in, as the mark spells it: the graph or an included file (confluid parses each
    under its real path, :func:`_load_document`), on disk or held by the editor and not saved — else the graph, for a
    stream that is no file (``<unicode string>``).

    Measured before 2026-09-30: a syntax error on line 3 of an included ``prep.steps.yaml`` was located at
    ``demo.yaml:3:7`` — the graph with the steps file's line — while the message named ``prep.steps.yaml``."""
    named = Path(mark.name)
    if named.resolve() in held or named.is_file():
        return str(mark.name)
    return str(path)


def _entry(path: Path, texts: Mapping[Path, str], settings: Optional[Path]) -> Tuple[Path, Mapping[Path, str]]:
    """What confluid loads for the graph ``path``: the graph itself, or — with its ``settings`` file among ``texts`` —
    the HELD document that is the graph with the settings over it (``flow.settings.composed``), its text
    added to the texts. Nothing is written either way."""
    if settings is None:
        return path, texts
    held = texts.get(Path(path).resolve())
    if held is not None and included_settings(path, held) == Path(settings).resolve():
        return path, texts  # the graph names its settings file in its own include: line — it is the whole document
    wrapper, text = composed(path, settings)
    return wrapper, {**texts, wrapper: text}


def passed_over(
    graph: Path, entry: Path, texts: Mapping[Path, str], passed: Mapping[str, Any]
) -> Tuple[Path, Mapping[Path, str]]:  # passed: a setting's value of any YAML type
    """What confluid loads for ``entry`` (the graph, or the graph with its settings) with ``passed`` laid over it: the
    settings a workflow step runs the graph with (``recordstream run <graph> key=value``), as a HELD text included
    after ``entry`` — a line each, ``runnable.workers: auto`` reaching the node as a settings file's line does — so a
    passed value wins over the graph's, a scope's included, as a command-line key does (measured 2026-12-02 on a
    dataset conversion: the same values both ways, with and without its scope). Nothing is written; each value is
    spelled as JSON, so its type is the one the step holds."""
    folder = Path(graph).resolve().parent
    stem = Path(graph).stem
    held = folder / f".{stem}.passed.yaml"
    wrapper = folder / f".{stem}.run.yaml"
    lines = "".join(f"{json.dumps(str(key))}: {json.dumps(_jsonable(value))}\n" for key, value in passed.items())
    including = f"include: [{json.dumps(str(Path(entry).resolve()))}, {json.dumps(str(held))}]\n"
    return wrapper, {**texts, held: lines, wrapper: including}


def _jsonable(value: Any) -> Any:  # a passed setting's value → what json can spell: a Path or another object as text
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


@functools.lru_cache(maxsize=1)
def _config_parameters() -> Dict[str, str]:
    """``{class path: parameter}`` of every class an installed package registers as starting another config
    (liquifai's ``liquifai.config_refs`` entry points — a workflow step that runs a config), read once per process."""
    from liquifai.completion.config_refs import reference_names  # stdlib-only at import

    return {owner: sorted(parameters)[0] for owner, parameters in reference_names().items() if parameters}


def config_parameter(class_path: str) -> str:
    """The parameter of ``class_path`` that names a config it starts, or ``""`` (:func:`_config_parameters`)."""
    return _config_parameters().get(class_path, "") if class_path else ""


def settings_texts(graph: Path) -> Dict[Path, str]:
    """The settings file ``graph`` names in its own ``include:`` line as a held text — ``{}`` when it names none or
    the file is not there (under :data:`DISK_LOCK`). A file beside the graph that it does not include is no part of
    it."""
    named = included_settings(graph)
    return {named: named.read_text()} if named is not None and named.is_file() else {}


def _setting_nodes(model: Model) -> List[SettingNode]:
    """Every node of every level, as the settings read it (the gate a branch sets is never a setting)."""
    return [
        SettingNode(node.name, node.class_path, tuple(name for name in node.params if name != GATE_PARAM))
        for level in model.levels()
        for node in level.nodes
        if node.class_path
    ]


def settings_declared(text: str, path: Path, model: Model) -> Declared:
    """The settings the graph ``text`` declares (its ``app:`` block), resolved against its drawing ``model``."""
    return declared_settings(text, path, _setting_nodes(model), gate=GATE_PARAM)


def _apply_settings(model: Model, path: Path, texts: Mapping[Path, str], settings: Path) -> None:
    """Show every setting of the ``settings`` file on its node, and add a located problem for each line that is none
    of the graph's settings (``flow.settings.read_settings``).

    The model applies them ITSELF: confluid delivers a class line (``SetFloor.floor_db: -60.0``, a node with no name)
    only at its ``settled`` stage, after the ``document`` stage the model is derived at — measured 2026-10-05, the
    canvas showed ``-90.0`` while a run used ``-60.0``. A node's line (``flow.first.op.level``) is already in the
    document; setting it again changes nothing."""
    key = path.resolve()
    graph_text = texts[key] if key in texts else path.read_text()
    found = settings_declared(graph_text, path, model)
    entries, problems = read_settings(texts[settings], settings, found, graph_name(settings))
    for field_, value in entries:
        if not field_.node:  # a top-level value: the document was loaded with the settings over it, and has it
            continue
        node = model.node(field_.node)
        param = node.params.get(field_.param)
        if param is not None:
            node.params[field_.param] = replace(param, value=value, spelled=True)
    model.problems.extend(Problem(message, loc) for message, loc in problems)


def derive(
    path: Path,
    texts: Mapping[Path, str],
    settings: Optional[Path] = None,
    scopes: Optional[List[str]] = None,
    passed: Optional[Mapping[str, Any]] = None,  # a workflow step's settings, of any YAML type
) -> Derivation:
    """The model of the document at ``path`` as the texts spell it — never raises.

    ``scopes`` are the scopes the document is read under (``recordstream run --scope``'s): the drawing is then of the
    document with their blocks applied — what a run under them builds. Without any, no scope block is applied.
    ``passed`` are the settings a workflow step hands the graph, laid over it as a run's are (:func:`passed_over`).

    ``settings`` is the graph's settings file when its text is among ``texts`` (resolved, as every key): the graph is
    then loaded with the settings over it (:func:`_entry`), each setting shows on its node, and a line that is none of
    the graph's settings is a located problem (:func:`_apply_settings`). Every message and location names the graph or
    the settings file — never the held document that joins them."""
    entry, loaded = _entry(path, texts, settings)
    joined = {entry.resolve()}  # the held documents confluid reads on the graph's behalf: never one of its files
    if passed:
        entry, handed = passed_over(path, entry, loaded, passed)
        joined |= {held.resolve() for held in set(handed) - set(loaded)}
        loaded = handed
    try:
        doc, included = _load_document(entry, loaded, scopes=scopes)
    except Exception as exc:  # noqa: BLE001 — every failure to load is reported as a problem
        problem = _load_problem(path, exc, texts=loaded)
        return Derivation(Model(problems=[problem]), {}, None, [], None, {}, [path.resolve()], {})
    derivation = _Builder(path, block_locs=_block_locs(path, texts)).derive(doc)
    _interpolation_wires(derivation.model, path, texts)
    aside = {path.resolve()} | joined | ({settings} if settings is not None else set())
    files = [path.resolve()] + [p for p in included if p not in aside]
    if settings is not None:
        _apply_settings(derivation.model, path, texts, settings)
    if not derivation.model.problems:
        _handed_by_name(derivation.model, doc, entry, loaded, scopes, path, texts)
    if derivation.sides is not None:
        _fill_sides(derivation, doc, texts[path.resolve()] if path.resolve() in texts else path.read_text(), path)
    if not derivation.model.problems:
        # The document stage keeps the markers, so it can derive a document that does not BUILD — a
        # top-level key handed to a same-named constructor parameter, a value its class refuses. Only when
        # deriving found nothing, so one defect is one message.
        try:
            _load_document(entry, loaded, build=True, scopes=scopes)
        except Exception as exc:  # noqa: BLE001 — every failure to build is reported as a problem
            known = [*files, *([settings] if settings is not None else [])]
            problem = _load_problem(path, exc, "does not build", texts=loaded, included=known)
            derivation.model.problems.append(problem)
    return derivation._replace(files=files)


def _fill_sides(derivation: Derivation, doc: Any, text: str, path: Path) -> None:  # doc: the loaded document
    """The ``takes`` card's rows — a parameter a person sets, each where the graph's settings resolve it
    (:func:`settings_declared`), or a model that is an object of the graph — and its wires into every parameter that
    reads the key a dataset's folder is put in, by ``!ref:`` or by its name: once every value is read."""
    model, sides = derivation.model, derivation.sides
    host = next((node for node in model.nodes if node.kind == "host"), None)
    if sides is None or host is None:
        return
    taken = sides.taken
    fields = settings_declared(text, path, model).fields
    if taken.model and not any(each.section == MODEL for each in fields):
        host.rows.append(Row(taken.model, MODEL))
    for each in fields:
        row = Row(each.param, each.section, each.node, each.param)
        if not each.node and isinstance(doc, dict):
            value = doc.get(each.param)
            row = replace(row, value=value, schema=_value_schema(value))
        host.rows.append(row)
    for line in taken_lines(taken):
        if line.entry or line.section == SELECTION or not line.fills:
            continue
        for level in model.levels():
            for node in level.nodes:
                level.wires += [
                    Wire(HOST, line.name, node.name, param.name, "host", _slot_kind(line.kind))
                    for param in node.params.values()
                    if line.fills[0] in (param.ref, param.by_name)
                ]


# ================================================================================================
# a drawing under scopes
# ================================================================================================


def _by_name(model: Model) -> Dict[str, Node]:
    """Every node of every level, by its qualified name."""
    return {node.name: node for level in model.levels() for node in level.nodes}


def _spelled_value(value: Any) -> str:  # any document value → a text two loads of it agree on
    return json.dumps(value, default=repr)


def _delivered_values(
    path: Path, entry: Path, texts: Mapping[Path, str], scopes: Optional[List[str]]
) -> Dict[Tuple[str, str], Any]:  # {(node, param): the value, of any YAML type}
    """What each card's parameter is HANDED under ``scopes``: confluid's settled document, where a top-level key has
    reached every same-named parameter — plain values only. Empty when the document does not settle."""
    try:
        doc, _included = _load_document(entry, texts, scopes=scopes, settled=True)
        model = _Builder(path, block_locs=_block_locs(path, texts)).derive(doc).model
    except Exception:  # noqa: BLE001 — a document that does not settle delivers nothing; its problems say why
        return {}
    return {
        (name, param.name): param.value
        for name, node in _by_name(model).items()
        for param in node.params.values()
        if not _holds_fluid(param.value)
    }


def _deliver(
    model: Model, plain: Mapping[Tuple[str, str], Any], scoped: Mapping[Tuple[str, str], Any]
) -> Dict[Tuple[str, str], Any]:
    """Show on the cards of ``model`` every value the scopes change by DELIVERY — a top-level key a scope sets reaches
    a parameter no line of its card spells, which the document stage does not show — and answer what each such
    parameter was handed without them. ``plain`` and ``scoped`` are :func:`_delivered_values` of both readings."""
    nodes = _by_name(model)
    was: Dict[Tuple[str, str], Any] = {}
    for (name, param), value in scoped.items():
        if (name, param) not in plain or _spelled_value(plain[(name, param)]) == _spelled_value(value):
            continue
        node = nodes.get(name)
        if node is None or param not in node.params:
            continue
        was[(name, param)] = plain[(name, param)]
        node.params[param] = replace(node.params[param], value=value, spelled=True)
    return was


def _scope_changes(
    plain: Model, scoped: Model, delivered: Mapping[Tuple[str, str], Any]
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """:attr:`Scoped.changes` and :attr:`Scoped.removed` of ``scoped`` against ``plain``; ``delivered`` names the
    parameters a scope changes by delivery, with what each was handed without it (:func:`_deliver`)."""
    before, after = _by_name(plain), _by_name(scoped)
    changes: Dict[str, Dict[str, Any]] = {}
    for name, node in after.items():
        was = before.get(name)
        if was is None or (was.class_path, was.kind, was.loc) != (node.class_path, node.kind, node.loc):
            changes[name] = {"new": True, "params": {}}
            continue
        params: Dict[str, Dict[str, Any]] = {}
        for param, now in node.params.items():
            old = was.params.get(param)
            if (name, param) in delivered:
                params[param] = {"was": delivered[(name, param)]}
            elif old is None:
                params[param] = {}
            elif _spelled_value([old.value, old.ref, old.spelled]) != _spelled_value([now.value, now.ref, now.spelled]):
                params[param] = {"was": old.value}
        if params:
            changes[name] = {"new": False, "params": params}
    return changes, [name for name in before if name not in after]


#: The head of the value a passed setting is replaced by to find what it reaches (:func:`_under_step`).
_STEP_MARK = "recordstream-step-setting-"


def _under_step(
    path: Path,
    entry: Path,
    texts: Mapping[Path, str],
    scopes: Optional[List[str]],
    passed: Mapping[str, Any],  # a workflow step's settings, of any YAML type
    plain: Mapping[Tuple[str, str], Any],
    without: Tuple[Model, Mapping[Tuple[str, str], Any]],
    handed: Model,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Show on the cards of ``handed`` (the drawing with the ``passed`` settings) every value they hand over, and answer
    what they set, in :attr:`Scoped.changes`' and :attr:`Scoped.removed`'s shapes, each marked ``step``. ``plain`` is
    what the cards are handed with neither scope nor step; ``without`` the drawing under ``scopes`` alone and what its
    cards are handed.

    What a setting REACHES is found by loading once more with each value replaced by a mark of its own: a step that
    hands a card the value its file already spells still sets it, which no comparison of the two readings shows."""
    drawing, scoped = without
    delivered = _delivered_values(path, *passed_over(path, entry, texts, passed), scopes)
    marked = {key: f"{_STEP_MARK}{index}" for index, key in enumerate(passed)}
    reached = {
        at
        for at, value in _delivered_values(path, *passed_over(path, entry, texts, marked), scopes).items()
        if _STEP_MARK in _spelled_value(value)
    }
    _deliver(handed, plain, delivered)
    changes, removed = _scope_changes(drawing, handed, _deliver(handed, scoped, delivered))
    for change in changes.values():
        change["params"] = {param: {**found, "step": True} for param, found in change["params"].items()}
        if change["new"]:
            change["step"] = True
    before, after = _by_name(drawing), _by_name(handed)
    for name, param in sorted(reached):
        node, was = after.get(name), before.get(name)
        if node is None or param not in node.params or changes.get(name, {}).get("new"):
            continue
        if (name, param) in delivered:
            node.params[param] = replace(node.params[param], value=delivered[(name, param)], spelled=True)
        found: Dict[str, Any] = {"step": True}
        if (name, param) in scoped:
            found["was"] = scoped[(name, param)]
        elif was is not None and param in was.params:
            found["was"] = was.params[param].value
        changes.setdefault(name, {"new": False, "params": {}})["params"][param] = found
    return changes, removed


def _undrawn_values(
    path: Path, entry: Path, texts: Mapping[Path, str], scopes: List[str], model: Model
) -> Dict[str, Any]:  # {top-level key: its value, of any YAML type}
    """:attr:`Scoped.values`: the top-level plain values ``scopes`` set or change that ``model`` draws no card for."""
    try:
        plain, _ = _load_document(entry, texts)
        scoped, _ = _load_document(entry, texts, scopes=scopes)
    except Exception:  # noqa: BLE001 — a document that does not load sets nothing; its problems say why
        return {}
    if not isinstance(plain, dict) or not isinstance(scoped, dict):
        return {}
    drawn = {name.split(".")[0].split("[")[0] for name in model.names()}
    return {
        str(key): value
        for key, value in scoped.items()
        if not _not_a_node(key)
        and str(key) not in drawn
        and not _holds_fluid(value)
        and (key not in plain or _spelled_value(plain[key]) != _spelled_value(value))
    }


# ================================================================================================
# the check
# ================================================================================================


def _block_locs(path: Path, texts: Mapping[Path, str]) -> Dict[str, str]:
    """Where each top-level MAPPING of the main file starts (``file:line:col``, 1-based, at its first key or its
    ``{``) — a ``values`` card's location; empty for a text that does not compose."""
    key = path.resolve()
    try:
        text = texts[key] if key in texts else key.read_text(encoding="utf-8")
        root = YamlText(text).root
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return {}
    if not isinstance(root, yaml.MappingNode):
        return {}
    return {
        str(name.value): f"{key}:{value.start_mark.line + 1}:{value.start_mark.column + 1}"
        for name, value in root.value
        if isinstance(name, yaml.ScalarNode) and isinstance(value, yaml.MappingNode)
    }


#: ``${<card>.<key>`` inside a value: what :func:`_interpolation_wires` draws from a ``values`` card.
_INTERPOLATION = re.compile(r"\$\{([A-Za-z_]\w*)\.([A-Za-z_]\w*)")


def _plain_scalars(node: yaml.Node) -> List[yaml.ScalarNode]:
    """The untagged scalars of ``node`` — never inside a marker, a ``!ref:`` or any other tagged node (a nested
    marker is a card of its own, with its own wires)."""
    if str(node.tag).startswith("!"):
        return []
    if isinstance(node, yaml.ScalarNode):
        return [node]
    if isinstance(node, yaml.MappingNode):
        return [scalar for _key, value in node.value for scalar in _plain_scalars(value)]
    if isinstance(node, yaml.SequenceNode):
        return [scalar for item in node.value for scalar in _plain_scalars(item)]
    return []


def _interpolation_wires(model: Model, path: Path, texts: Mapping[Path, str]) -> None:
    """A ``text`` wire from a ``values`` card's key to every parameter of a top-level card whose value spells
    ``${<card>.<key>}`` (``settings: {runnable.workers: "${standardize.workers}"}``) — read from the main file's text,
    since the document stage has already put the value in its place."""
    cards = {node.name: node for node in model.nodes if node.kind == "values"}
    key = path.resolve()
    if not cards:
        return
    try:
        text = YamlText(texts[key] if key in texts else key.read_text(encoding="utf-8"))
        text.root
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return
    drawn = _wire_ends(model)
    for node in list(model.nodes):
        if not node.loc or node.kind in ("values", "alias", "host", "boundary"):
            continue
        file, line, col = _split_loc(node.loc)
        if Path(file).resolve() != key:
            continue
        try:
            marker = text.node_at(line, col)
        except (LookupError, ValueError):
            continue
        if not isinstance(marker, yaml.MappingNode):
            continue
        for name, value in marker.value:
            param = str(name.value) if isinstance(name, yaml.ScalarNode) else ""
            if param not in node.params and node.input(param) is None:
                continue
            for scalar in _plain_scalars(value):
                for found in _INTERPOLATION.finditer(scalar.value):
                    card = cards.get(found.group(1))
                    output = card.output(found.group(2)) if card is not None else None
                    ends = (found.group(1), found.group(2), node.name, param)
                    if output is not None and ends not in drawn:
                        model.wires.append(Wire(*ends, "text", output.type))
                        drawn.add(ends)


def _markers_of(value: Any) -> Iterator[Target]:  # any settled document value
    """Every marker in ``value``, at any depth: inside lists, mappings and other markers' parameters."""
    if isinstance(value, Target):
        yield value
        for item in value.kwargs.values():
            yield from _markers_of(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _markers_of(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _markers_of(item)


def _reads_a_key(value: Any) -> bool:  # a document-stage value of any shape
    """Whether ``value`` reads another key (``!ref:folder``) anywhere inside it — and holds no card."""
    if isinstance(value, Reference):
        return True
    if isinstance(value, Target):
        return False
    if isinstance(value, (list, tuple)):
        return any(_reads_a_key(item) for item in value)
    if isinstance(value, dict):
        return any(_reads_a_key(item) for item in value.values())
    return False


def _reference_spelling(value: Any) -> str:  # a document-stage value of any shape
    """``value`` as the text spells it, each reference as ``!ref:<key>``: ``[!ref:folder]``, ``{lr: !ref:rate}``."""
    if isinstance(value, Reference):
        return f"!ref:{value.target}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_reference_spelling(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key}: {_reference_spelling(item)}" for key, item in value.items()) + "}"
    return json.dumps(value, default=repr)


def _handed_cards(value: Any, key: Any) -> Optional[List[Target]]:  # a parameter's and a top-level key's settled value
    """The cards ``value`` is made of when it IS the top-level key's — the same marker, or a list of the same markers,
    as confluid hands them over (measured: the list is a copy, its members the key's own objects). ``None`` when it
    holds no card or other ones."""
    if isinstance(value, Target):
        return [value] if value is key else None
    if isinstance(value, (list, tuple)) and isinstance(key, (list, tuple)) and value and len(value) == len(key):
        if all(isinstance(item, Target) and item is own for item, own in zip(value, key)):
            return list(value)
    return None


def _handed_by_name(
    model: Model,
    document: Any,
    entry: Path,
    texts: Mapping[Path, str],
    scopes: Optional[List[str]],
    path: Path,
    graph_texts: Mapping[Path, str],
) -> None:  # document: the loaded document, a mapping or a root marker
    """Show what confluid hands a parameter BY ITS NAME: a top-level key reaches every same-named parameter its card
    spells nothing for (``pattern: [...]``, ``sets: [!class:…]`` beside a ``FileSelection``), which
    the document stage the model is derived at does not show — measured 2026-12-03, a file selection's card read
    ``pattern = **/*`` and an unwired ``sets`` while a run read the config's globs and its dataset.

    Read from confluid's own ``settled`` reading of the same texts and scopes, never a rule of the editor's: a parameter
    no line of its card spells that the settled reading fills with the top-level key's value is marked
    :attr:`Param.by_name` — a plain value laid on the card, a card handed over drawn as a ``named`` wire from it. A
    value that equals the key's but came another way (a parent's block, a setting) is not the key's: a setting is
    spelled by then (:func:`_apply_settings`), and a card must be the key's very object. A field the graph's ``app:``
    block names stays a setting the form sets (:meth:`Graph.set_param` writes it to the settings file), so it is
    left as it is. A document that does not settle shows nothing more; its problems say why.

    The settled reading is one more load of the whole graph, so it is made only when a key has the name of a parameter
    or a slot its card leaves open: no other key can show anything."""
    if not isinstance(document, dict):
        return
    keys = {str(key) for key in document if not _not_a_node(key)}
    at: Dict[str, Node] = {}
    for level in model.levels():
        for node in level.nodes:
            if node.loc and node.kind not in ("alias", "host", "boundary"):
                at.setdefault(node.loc, node)
    # the slots the text already wires (``source: !ref:x``, a marker written in place): the card's own, never the key's
    wired = {(wire.target, wire.target_socket.split("[")[0]) for level in model.levels() for wire in level.wires}

    def left_open(taker: Node, param: str) -> bool:
        """The card has the parameter, or the named slot (``ConcatSource.sources``: ``sources[0]`` for a list), and no
        line of it spells one: a key of that name may reach it."""
        known = taker.params.get(param)
        if known is None and taker.input(param) is None and taker.input(f"{param}[0]") is None:
            return False
        return not (known is not None and (known.spelled or known.ref)) and (taker.name, param) not in wired

    if not any(left_open(node, key) for node in at.values() for key in keys):
        return
    try:
        settled, _included = _load_document(entry, texts, scopes=scopes, settled=True)
    except Exception:  # noqa: BLE001 — a document that does not settle hands nothing over; its problems say why
        return
    if not isinstance(settled, dict):
        return
    declared: Optional[Declared] = None
    if "app" in document:
        key_path = path.resolve()
        try:
            graph_text = graph_texts[key_path] if key_path in graph_texts else key_path.read_text(encoding="utf-8")
            declared = settings_declared(graph_text, path, model)
        except (OSError, UnicodeDecodeError, ValueError):
            declared = None
    drawn = _wire_ends(model)
    seen: Set[int] = set()
    for marker in (found for value in settled.values() for found in _markers_of(value)):
        if id(marker) in seen:
            continue
        seen.add(id(marker))
        taker = at.get(format_yaml_loc(marker))
        if taker is None:
            continue
        holder = model.holder(taker.name) or model
        for param, value in marker.kwargs.items():
            param = str(param)
            if param not in keys or param not in settled or not left_open(taker, param):
                continue
            known = taker.params.get(param)
            # a named SLOT (``ConcatSource.sources``) is an input socket, ``sources[0]`` for a list, and no field
            slot = taker.input(param) or taker.input(f"{param}[0]")
            if declared is not None and declared.field(taker.name, param) is not None:
                continue
            key = settled[param]
            cards = _handed_cards(value, key)
            if cards is not None:
                sources = [at[loc] for loc in map(format_yaml_loc, cards) if loc in at]
                # a wire joins two cards of one level: a top-level card reaching inside a subgraph is not drawn
                if len(sources) != len(cards) or any(model.holder(source.name) is not holder for source in sources):
                    continue
                listed = known is None and slot is not None and slot.name != param
                accepted = (slot.type,) if slot is not None else _schema_types(cast(Param, known).schema)
                for index, source in enumerate(sources):
                    output = _Builder.choose_output(source, accepted)
                    if output is None:
                        continue
                    socket = f"{param}[{index}]" if listed else param
                    if taker.input(socket) is None and socket not in taker.params:
                        taker.inputs.append(Socket(socket, output.type))
                    ends = (source.name, output.name, taker.name, socket)
                    if ends not in drawn:
                        holder.wires.append(Wire(*ends, "named", output.type))
                        drawn.add(ends)
                if known is not None:
                    taker.params[param] = replace(
                        known, by_name=param, by_name_cards=tuple(source.name for source in sources)
                    )
            elif known is not None and not _holds_fluid(value) and _spelled_value(value) == _spelled_value(key):
                spelled = _reference_spelling(document.get(param)) if _reads_a_key(document.get(param)) else ""
                taker.params[param] = replace(known, value=value, by_name=param, by_name_spelled=spelled)


def check(derivation: Derivation, path: Path) -> List[Problem]:
    """Every problem of a derived document: what deriving found, the dangling required inputs, the
    contract's declaration, and recordstream's own chain check — never raises."""
    model = derivation.model
    problems = list(model.problems)  # every level's: an inside's problems are its parent's too
    for level in model.levels():
        problems.extend(_dangling(level))
    if derivation.contract is not None:
        problems.extend(_contract_problems(derivation))
    problems.extend(_chain_problems(derivation, path))
    return problems


def _dangling(model: Model) -> List[Problem]:
    wired = {(wire.target, wire.target_socket) for wire in model.wires}
    refused = [problem.message for problem in model.problems if problem.message.startswith("cannot wire ")]
    out: List[Problem] = []
    for node in model.nodes:
        for socket in node.inputs:
            if not socket.required or (node.name, socket.name) in wired:
                continue
            if socket.entry:
                continue  # an entry nothing produces is the chain check's finding, in recordstream's words
            if socket.name in node.params and node.params[socket.name].spelled:
                continue
            if any(f" into {node.name}.{socket.name} (" in message for message in refused):
                continue  # a wire WAS drawn to it and refused: that problem is already reported
            out.append(Problem(_unwired(node, socket), node.loc))
    return out


def _with_parents(node: yaml.Node) -> Iterator[Tuple[yaml.Node, Union[str, int, None], yaml.Node]]:
    """Every node under ``node`` with the collection holding it and its place there — a mapping's key, a list's
    index — depth first."""
    if isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            place = key.value if isinstance(key, yaml.ScalarNode) else None
            yield node, place, value
            yield from _with_parents(value)
    elif isinstance(node, yaml.SequenceNode):
        for index, value in enumerate(node.value):
            yield node, index, value
            yield from _with_parents(value)


def _holder_of(root: yaml.MappingNode, marker: yaml.Node) -> Optional[Tuple[yaml.MappingNode, str]]:
    """The mapping holding ``marker`` as a value, and its key there — ``None`` when no mapping does."""
    for parent, place, value in _with_parents(root):
        if value is marker and isinstance(parent, yaml.MappingNode) and isinstance(place, str):
            return parent, place
    return None


def _pair_of(mapping: yaml.MappingNode, key: str) -> Tuple[yaml.ScalarNode, yaml.Node]:
    found = YamlText.pair(mapping, key)
    assert found is not None
    return found


def _inside(node: yaml.Node, container: yaml.Node) -> bool:
    """Is ``node`` written inside ``container`` (or is it)?"""
    return container.start_mark.index <= node.start_mark.index and node.end_mark.index <= container.end_mark.index


def _scalars(node: yaml.Node) -> Iterator[yaml.ScalarNode]:
    """Every scalar of ``node``, at any depth."""
    if isinstance(node, yaml.ScalarNode):
        yield node
    for _parent, _place, value in _with_parents(node):
        if isinstance(value, yaml.ScalarNode):
            yield value


def _unwired(node: Node, socket: Socket) -> str:
    """The problem of a required input nothing is wired into — what removing the wire into it leaves, and may."""
    return f"{node.name}.{socket.name} ({socket.type}) is required and nothing is wired into it at {node.loc}"


def _contract_problems(derivation: Derivation) -> List[Problem]:
    """``GraphContract.check_declaration`` over the declaration, with a zero-arg instance of each
    delivered node's class standing in for the object (the name collision it refuses is a property
    of the CLASS)."""
    assert derivation.contract is not None
    model = derivation.model
    root = model.node(derivation.contract)
    if root.side:
        return _sides_problems(derivation, root)
    delivered: Dict[str, Any] = {}
    for wire in model.wires:
        socket = root.input(wire.target_socket)
        if wire.target == root.name and wire.kind == "delivered" and socket is not None and not socket.entry:
            cls = _resolve(model.node(wire.source).class_path)
            if cls is not None:
                try:
                    delivered[wire.target_socket] = cls()
                except Exception:
                    continue
    for name, param in root.params.items():
        if param.doc == DELIVERED_LITERALLY:
            delivered[name] = param.value
    contract = GraphContract(
        name=str(root.params["name"].value or ""),
        inputs=_contract_slots(root, "inputs"),
        outputs=_contract_slots(root, "outputs"),
        records=_contract_slots(root, "records"),
        delivered=delivered,
        optional=_contract_slots(root, "optional"),
        optional_records=_contract_slots(root, "optional_records"),
    )
    try:
        contract.check_declaration()
    except ContractError as exc:
        return [Problem(f"{exc} at {root.loc}", root.loc)]
    return []


def _sides_problems(derivation: Derivation, root: Node) -> List[Problem]:
    """What ``GraphContract`` refuses of a contract written as ``takes`` / ``gives``: a type or an axis nothing
    registered, a name that is nothing at the top of the graph."""
    if derivation.sides is None:
        return []  # the blocks could not be read: that problem is the node's
    try:
        derivation.sides.check_declaration()
        derivation.sides.bound({name: None for name in derivation.top if name != root.name})
    except ContractError as exc:
        return [Problem(f"{exc} at {root.loc}", root.loc)]
    return []


def _chain_problems(derivation: Derivation, path: Path) -> List[Problem]:
    """recordstream's own check, over the engine's own objects: ``Tracer.check`` on a ``FlowGraph`` of
    the flow's built ops, and on a ``Stream`` of each ops list — a refusal is its located
    ``ChainContractError`` text, placed at the node it names."""
    from recordstream.core.stream import Stream

    model = derivation.model
    problems: List[Problem] = []
    flow = derivation.flow
    if flow is not None and flow.sound and flow.steps:
        built = {step.name: derivation.instances.get(step.name) for step in flow.steps}
        if all(built[step.name] is not None or model.node(step.name).class_path == "" for step in flow.steps):
            flow_doc: Dict[str, Any] = {}
            for step in flow.steps:
                spec: Dict[str, Any] = dict(step.reserved)
                if built[step.name] is not None:
                    spec["op"] = built[step.name]
                flow_doc[step.name] = spec
            graph = FlowGraph(flow=flow_doc, outputs=flow.outputs)
            problems.extend(_trace_problems(graph, str(path), derivation.provided, model))
    for stream_name, members in derivation.streams:
        ops = [derivation.instances.get(member) for member in members]
        if any(op is None for op in ops):
            continue
        head = model.node(members[0])
        provided = {socket.entry: socket.type for socket in head.inputs if socket.entry}
        source = next((name for name in _stream_cards(model, stream_name) if name not in members), None)
        given = {out.entry: out.type for out in model.node(source).outputs if out.entry} if source is not None else {}
        provided.update(given or _asked_of_outside(ops, provided))
        stream = Stream(ops=ops)
        cards = {f"ops[{index}]": member for index, member in enumerate(members)}
        problems.extend(_trace_problems(stream, f"{path}:{stream_name}", provided, model, cards=cards))
    return problems


def _asked_of_outside(ops: Sequence[Any], provided: Mapping[str, str]) -> Dict[str, str]:
    """The entries the algorithms of a chain read that none of its ops writes — what its records must bring where no
    source says what they hold. An entry a LATER op writes is none of them: that is a chain in the wrong order."""
    available, asked = dict(provided), {}
    matches = []
    for op in ops:
        match = match_entries(op, available)
        available.update(match.writes)
        matches.append((op, match))
    for op, match in matches:
        if callable(getattr(op, "match_entries", None)):
            asked.update({entry: kind for entry, kind in match.missing.items() if entry not in available})
    return asked


def _trace_problems(
    graph: Any,
    where: str,
    provided: Mapping[str, str],
    model: Model,
    *,
    cards: Mapping[str, str] = MappingProxyType({}),
) -> List[Problem]:  # graph: a Stream or a FlowGraph — the two facades the Tracer takes, with no common base
    """What the ``Tracer`` refuses in ``graph``, placed at the card it names: ``cards`` says which card a Stream's
    ``ops[1]`` is (``train_set.ops[1]``, or ``prepare[1]`` of a list several Streams share)."""
    tracer = Tracer(graph, where=where)
    try:
        tracer.check(provided=provided)
    except ChainContractError as refusal:
        # The tracer descends into a subgraph and names the inner node it refused (``prep/grey``), the
        # document's own qualified name — so the problem lands on that node's line.
        head, inside, rest = str(tracer.report[-1]["node"] if tracer.report else "").partition(SEPARATOR)
        node_name = cards.get(head, head) + inside + rest
        holder = model.holder(node_name) if node_name else None
        loc = model.node(node_name).loc if holder is not None else ""
        return [Problem(str(refusal), loc)]
    except Exception as exc:  # noqa: BLE001 — the engine refused the graph for another reason: still a problem
        return [Problem(f"{where}: {type(exc).__name__}: {exc}", "")]
    return []


# ================================================================================================
# the document
# ================================================================================================

Texts = Dict[Path, str]

#: What a clipboard text holds: flow steps (a steps mapping) or list members (a YAML sequence).
ClipKind = Literal["steps", "ops"]

#: The one plain line each wire the editor cannot save yet is refused with (``Graph.add_wire`` /
#: ``remove_wires``); the page shows it in a toast as it is, and nothing is drawn or written. A Stream's record
#: wires ARE its ``ops:`` order, and a member of an op list is placed by its position in it.
WIRE_CHANGES_ORDER = "This wire would change the order of the steps — the editor can't save that yet."
#: A ``then`` wire IS a sequence's order (:class:`RunnableList`): it changes when a member is moved, never as a wire.
WIRE_IS_THE_ORDER = "This wire is the order of the sequence — drag a runnable to another place in its box to change it."
#: A ``feed`` wire IS a stream's shape (:class:`StreamBox`): its source, its ops' order and its sink say where it runs.
WIRE_IS_THE_STREAM = (
    "This wire is how the stream's records flow — set its source with Set source…, drag an op to another place in its "
    "box, or change the sink on its card."
)
#: A flow's wires are its steps' ``from:`` / ``bind:`` / gates, which no route writes yet.
WIRE_IN_A_FLOW = "The editor can't save wires in this kind of graph yet."
#: Any other wire there is no spelling for yet.
WIRE_NOT_YET = "The editor can't save this wire yet."
WIRE_INSIDE_A_SUBGRAPH = "The editor can't save wires inside a subgraph yet."
#: A document whose root is ONE marker has no top-level key a ``!ref:`` could name.
WIRE_ONE_OBJECT = (
    "The editor can't save wires in this graph yet: the whole file is one object, with no top-level name a wire can "
    "point at."
)
#: Only an entry output (a source's ``image``) can feed a root's record entry — what it is saved as is its key.
WIRE_ENTRY_ONLY = "Only a record entry — like a source's image — can be wired into {entry}."
#: A ``host`` wire is where the host puts what it hands in (``_Builder.host_wires``): no text spells it, so no edit
#: takes it out.
WIRE_FROM_THE_HOST = "The host fills this when it runs the graph — it isn't a wire you can remove."
#: A ``named`` wire is confluid handing a top-level key to a same-named parameter (:func:`_handed_by_name`): the key's
#: NAME is the wire, so no edit of a card takes it out.
WIRE_BY_NAME = (
    "The top-level key {key} reaches this parameter by its name — rename or remove {key} in the text tab to undo it."
)
#: A field confluid fills by its name from a top-level key: the key may feed several cards, and a value spelled on one
#: card would leave it — and every scope that sets the key — behind.
BY_NAME_FIELD = "{at} is handed the top-level key {key} by its name — change {key} in the text tab"
#: The host card (``<host>``) is drawn, never written: it cannot be renamed or removed.
HOST_NOT_A_NODE = "{name} is the host's side of the graph, not a node of the document"

#: The node kinds that are added AFTER a step or INTO an op list (``Graph.add_step``); a class of any other kind is a
#: CARD of its own (``Graph.add_node``) — the kind the document derives (``class_kind``), never the catalogue's word.
_STEP_KINDS: Tuple[NodeKind, ...] = ("op", "algorithm", "subgraph")
#: A card asked of a flow graph, whose top level is steps — the user's words (2026-10-05); ``{article} {kind}`` is the
#: class's node kind (``a value``, ``an engine``).
CARD_IN_A_FLOW = "The editor can't add {article} {kind} card to a flow graph yet — pick an op."
#: The same inside a subgraph: its inside is a flow of its own.
CARD_INSIDE_A_SUBGRAPH = "The editor can't add {article} {kind} card inside a subgraph yet — pick an op."
#: An op asked as a card: it goes after a step or into an op list (``Graph.add_step``).
CARD_IS_AN_OP = "{name} is an op — the editor adds it after a step or to an op list, never as a card of its own."
#: A document whose root is ONE marker has no top-level key a card could take.
CARD_ONE_OBJECT = (
    "The editor can't add a card to this graph yet: the whole file is one object, with no top-level name a card can "
    "take."
)
#: A wire dropped on empty canvas names the end it was dragged out of; the card added for it is the other end.
CARD_WIRE_ENDS = (
    "a wire dropped on empty canvas names the end it was dragged out of — {source, source_socket} or "
    "{target, target_socket}; the new card is its other end"
)

#: The ends of one wire, as the routes and the page name them: ``(source, source_socket, target, target_socket)``.
WireEnds = Tuple[str, str, str, str]
#: A socket that is a member of a list slot — ``ops[1]`` — and the slot.
_LIST_SOCKET = re.compile(r"^(?P<slot>.+)\[\d+\]$")


def _one_end(wire: WireEnds) -> bool:
    """Whether a wire dropped on empty canvas names exactly the end it was dragged out of — ``(source, source_socket)``
    or ``(target, target_socket)``, the other two blank (they are the card added for it)."""
    source, source_socket, target, target_socket = wire
    return (bool(source) and bool(source_socket) and not target and not target_socket) or (
        bool(target) and bool(target_socket) and not source and not source_socket
    )


#: A list member's node name, ``<owner>.<slot>[<i>]`` or ``<top-level key>[<i>]`` (the ``Tracer`` scheme).
_LIST_MEMBER = re.compile(r"^(?P<owner>.+)\[(?P<index>\d+)\]$")
#: The steps-mapping key that is a loader directive, never a step (``flow: {include: …}``).
_INCLUDE = "include"


def _free_step_name(name: str, used: Set[str]) -> str:
    """``grey`` → ``grey_2`` (then ``_3`` …): the first suffix no name in ``used`` has."""
    index = 2
    while f"{name}_{index}" in used:
        index += 1
    return f"{name}_{index}"


#: What a step the editor NAMES may be called (Convert to subgraph, Insert steps file / template): a letter
#: or ``_``, then letters, digits, ``_`` or ``-`` — never ``/`` (a qualified name's separator) or ``.``
#: (``step.attr`` in ``bind:``), the two the engine refuses, and nothing YAML would read as more than a key.
_STEP_NAME = re.compile(r"[A-Za-z_][\w-]*")
#: Where a word boundary of a class name falls: ``ConvertMode`` → ``convert_mode``, ``HTTPServer`` → ``http_server``.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _check_step_name(name: str) -> str:
    """``name`` when a new step may be called that, else the refusal naming the rule."""
    if not _STEP_NAME.fullmatch(name) or name == _INCLUDE:
        raise ValueError(
            f"{name!r} cannot name a step — use letters, digits, '_' or '-', starting with a letter or '_' "
            f"(and not {_INCLUDE!r})"
        )
    return name


def _step_name_of(text: str) -> str:
    """A step name made from any text — a file stem, a template name, a class name: every other character
    becomes ``_``, and one that could not start a name gets a ``_`` in front."""
    name = re.sub(r"[^\w-]", "_", text) or "_"
    return name if _STEP_NAME.fullmatch(name) and name != _INCLUDE else f"_{name}"


def _snake(class_path: str) -> str:
    """``recordstream.ops.image.ConvertMode`` → ``convert_mode``: a generated step name for a list member, and the
    top-level key a card moved out of a slot takes (:meth:`Graph._moved_key`)."""
    return _step_name_of(_CAMEL_BOUNDARY.sub("_", class_path.rsplit(".", 1)[-1]).lower())


def _spelled(node: yaml.Node) -> str:
    """A ``from:`` / ``merge_from:`` value re-spelled on one line: ``a``, or ``[a, b]``."""
    if isinstance(node, yaml.SequenceNode):
        return spell([str(item.value) for item in node.value if isinstance(item, yaml.ScalarNode)])
    return spell(str(node.value)) if isinstance(node, yaml.ScalarNode) else ""


def _own_stop_line(text: YamlText, stop: int, column: int) -> int:
    """``stop`` — the first line after a block, by the ``pair_stop_line`` rule — moved up past the comment lines
    at the block's end written LEFT of ``column`` (the block's keys): such a comment sits directly above the line
    that follows — ``outputs:``, a step's own ``from:`` — and is about THAT line, so it stays with it when the
    block moves (measured before: Convert took a column-0 ``# before outputs`` into the subgraph, and Move to
    its own file wrote ``# prep reads the probe explicitly`` into the steps file). A comment at the keys' own
    column still travels with the block above it, the ``pair_stop_line`` rule."""
    lines = text.text.splitlines()
    own = stop
    for line in range(min(stop, len(lines)) - 1, -1, -1):
        stripped = lines[line].strip()
        if not stripped:
            continue
        if not stripped.startswith("#") or len(lines[line]) - len(lines[line].lstrip(" ")) >= column:
            break
        own = line
    return own


def _at(key: Path, node: yaml.Node) -> str:
    """``file:line:col`` of a composed node of the file ``key`` — what a refusal about that line starts with."""
    return f"{key}:{node.start_mark.line + 1}:{node.start_mark.column + 1}"


class _Level(NamedTuple):
    """One steps mapping an edit changes: the top ``flow:``, or the ``steps:`` of a subgraph — written inline,
    or in the steps file its ``steps: {include: …}`` names (then the steps and the marker's ``result:``
    live in two files, each edited against its own text).

    Args (fields):
        name: ``""`` for the top flow, else the subgraph node's (qualified) name.
        prefix: What the level's node names start with (``""``, ``"prep/"``).
        flow: The level's steps as the derivation saw them (names qualified).
        key / text / steps: The file holding the steps mapping, its held text, the mapping node.
        result_key / result_text / result: The file holding the marker (the main file for the top), its
            text, and the ``result:`` (``outputs:`` at the top) scalar when spelled.
        marker: The subgraph marker's mapping node (``None`` for the top).
        label: How a message names the level.
    """

    name: str
    prefix: str
    flow: _Flow
    key: Path
    text: YamlText
    steps: yaml.MappingNode
    result_key: Path
    result_text: YamlText
    result: Optional[yaml.ScalarNode]
    marker: Optional[yaml.MappingNode]
    label: str

    def local(self, name: str) -> str:
        """A node name of this level without the level's prefix (``prep/grey`` → ``grey``)."""
        return name[len(self.prefix) :]

    def step_names(self) -> List[str]:
        return [step.name for step in self.flow.steps]

    def step(self, name: str) -> _Step:
        return next(step for step in self.flow.steps if step.name == name)

    @property
    def included(self) -> bool:
        """Whether the steps live in a file of their own (``steps: {include: …}``)."""
        return self.key != self.result_key


class _Edits:
    """Edits to several held files as ONE change — each file's edits against the text their offsets were read
    from (a subgraph whose steps come from a steps file edits two files: the steps there, ``result:`` here)."""

    def __init__(self) -> None:
        self._by_file: Dict[Path, Tuple[YamlText, List[Edit]]] = {}

    def add(self, key: Path, text: YamlText, edits: Iterable[Edit]) -> None:
        held = self._by_file.setdefault(key, (text, []))
        if held[0].text != text.text:
            raise AssertionError(f"two different texts of {key} in one change")
        held[1].extend(edits)

    def texts(self) -> Texts:
        return {key: text.apply(edits) for key, (text, edits) in self._by_file.items()}


#: A shift of the positional names of one list's members: ``(owner, first, shift)`` — every member
#: ``owner[i]`` with ``i >= first`` becomes ``owner[i + shift]`` (and every name under it); with a negative
#: shift the members ``first + shift … first - 1`` are gone first (:meth:`Graph._shift_members`).
MemberShift = Tuple[str, int, int]

#: A reorder of one list's members: ``(owner, order)`` — the member now ``owner[i]`` was ``owner[order[i]]``, and every
#: name under it moved with it (:meth:`Graph._reorder_members`).
MemberOrder = Tuple[str, Tuple[int, ...]]


#: A location inside a problem's message: confluid's ``file:line:col`` (relative or absolute) and PyYAML's
#: ``line N, column M``.
_MESSAGE_LOCATION = re.compile(r"\S+:\d+:\d+|line \d+, column \d+")


def _where_free(message: str) -> str:
    """A problem's message with every location taken out — what stays the same when an edit only moves lines."""
    return _MESSAGE_LOCATION.sub("<loc>", message)


def _gained(before: Sequence[Problem], after: Sequence[Problem]) -> List[Problem]:
    """The problems ``after`` holds beyond ``before``: compared by message with the locations taken out, and COUNTED.

    Measured before 2026-09-30: problems were compared by their whole message, location included, so a step
    inserted above an existing problem moved it from ``flow.yaml:6:9`` to ``flow.yaml:9:9`` and the edit was
    refused for "gaining" the problem that was already there. Counting keeps the other half: the same problem
    moved is not gained, a second copy of it is.
    """
    left = Counter(_where_free(problem.message) for problem in before)
    gained: List[Problem] = []
    for problem in after:
        key = _where_free(problem.message)
        if left[key] > 0:
            left[key] -= 1
        else:
            gained.append(problem)
    return gained


_Method = TypeVar("_Method", bound=Callable[..., Any])
_G = TypeVar("_G", bound="Graph")


def rename_key(name: str, old: str, new: str) -> str:
    """``name`` after the node ``old`` is renamed ``new``: ``old`` itself, and every name DERIVED from it — a
    node inside the subgraph ``old`` (``old/…``: ``prep/grey``, ``prep/inner/x``), a nested marker in one of its
    slots (``old.…``: ``stream.source``, ``maybe.op/grey``) and a member of a list it holds at the top level
    (``old[…``: ``ops[1]``). A step name holds no ``/``, ``.`` or ``[`` (the engine refuses the first two, YAML
    keys of the third are not steps), so each can only mean under ``old``; ``prepare`` is not under ``prep``,
    and ``stream.ops[10]`` is not under ``stream.ops[1]``."""
    if name == old:
        return new
    if name.startswith((f"{old}/", f"{old}.", f"{old}[")):
        return new + name[len(old) :]
    return name


def _structural(method: _Method) -> _Method:
    """Mark a :class:`Graph` method that edits the graph ITSELF (a node, a wire, a step, the text): on a graph that
    offers its settings only (``app: {graph: settings-only}``) it is refused FIRST, before any check of its own —
    ``flow.settings.LOCKED``, whatever else would have been wrong with it. ``_commit`` refuses the same
    for any other change of such a graph (a parameter that is not one of its settings)."""

    @functools.wraps(method)
    def guarded(self: "Graph", *args: Any, **kwargs: Any) -> Any:  # answers what the method answers
        if self.read_only:
            raise ValueError(f"{self.path.name} is read-only: {self.read_only}")
        if self.mode == SETTINGS_ONLY:
            raise ValueError(LOCKED.format(name=self.path.stem))
        self._refuse_in_pipeline([*args, *kwargs.values()])
        return method(self, *args, **kwargs)

    return cast(_Method, guarded)


class Graph:
    """A confluid YAML graph on disk, its derived model, and the edits that patch it in place.

    Every edit changes the texts this object HOLDS, after the check every edit passes (:meth:`_commit`): the
    candidate is derived and checked, and an edit that gains a problem is refused with nothing changed.
    :meth:`write` puts the held texts on disk. It keeps no history, no saved baseline and no drawing: a class that
    needs those overrides the hooks an accepted edit calls (:meth:`_accepted`, :meth:`_renamed`,
    :meth:`_members_shifted`, :meth:`_members_reordered`, :meth:`_places`, :meth:`_fresh_settings`,
    :meth:`_derived`) and :meth:`_one_edit`.

    Args:
        path: The graph's file.
        texts: The text of every file the graph spans, by resolved path (the main file at least).

    The graph's SETTINGS file (:attr:`settings_path`, ``recordstream.flow.settings``) is one more text it holds — read
    with the graph when it is there, held from the first setting changed when it is not.
    """

    def __init__(self, path: Path, texts: Texts) -> None:
        # Stores only: the model is derived on first use and cached per text.
        self.path = Path(path)
        #: Why the graph is READ-ONLY (its host shows a file it must never change), ``""`` while it is not: every
        #: edit is then refused in these words, before anything is held (:meth:`_refuse_locked`).
        self.read_only = ""
        self._texts: Texts = dict(texts)
        self._cache: Optional[Tuple[Tuple[Tuple[Path, str], ...], Derivation, Optional[List[Problem]]]] = None
        # What each file NOT held read as, the last time an operation read it (:meth:`_text_of`): the baseline an
        # edit of that file starts from.
        self._read: Texts = {}

    @classmethod
    def open(cls: Type[_G], path: Union[str, Path], **options: Any) -> _G:  # options: the subclass's own
        """Read the file's text, and its settings file's when it has one; parse nothing."""
        given = Path(path)
        with DISK_LOCK:
            texts = {given.resolve(): given.read_text()}
            texts.update(settings_texts(given))
        return cls(given, texts, **options)

    def write(self) -> List[Path]:
        """Put every held text on disk that the disk does not hold already, and answer the files written, sorted.

        The disk is read now and nothing else is compared: a file someone changed since :meth:`open` is written over
        when this graph holds another text of it. A settings file holding nothing is removed (:meth:`_write`).
        Refused before the first write when the disk will not take one of the files."""
        changed: List[Path] = []
        with DISK_LOCK:
            for key, text in sorted(self._texts.items()):
                on_disk = key.read_text() if key.is_file() else None
                if on_disk == text or (
                    on_disk is None and not text.strip() and is_settings_file(key) and not self._named(key)
                ):
                    continue
                changed.append(key)
            self._refuse_unwritable(changed)
            for key in changed:
                self._write(key, self._texts[key], self._named(key))
        return [self._given(key) for key in changed]

    def _named(self, key: Path) -> bool:
        """Whether the graph's held text names the file ``key`` in its ``include:`` line (it must then be there)."""
        held = self._texts.get(self.path.resolve())
        return held is not None and included_settings(self.path, held) == key

    def _given(self, key: Path) -> Path:
        """``key`` (a resolved path) as the caller named the graph's folder."""
        folder = self.path.parent
        return folder / key.name if key.parent == folder.resolve() else key

    # -- the hooks of an accepted edit: nothing here, a subclass's history and drawing ------------------------------

    def _accepted(
        self,
        before: Texts,
        after: Texts,
        what: str,
        *,
        first_held: Texts,
        renames: Tuple[Tuple[str, str], ...] = (),
        shifts: Tuple[MemberShift, ...] = (),
        orders: Tuple[MemberOrder, ...] = (),
    ) -> None:
        """An edit passed its check: ``before`` are the texts held now, ``after`` the ones held next. ``first_held``
        are the files it changes for the first time, as they were read; ``renames``, ``shifts`` and ``orders`` are the
        node names it moved. Called once per accepted edit, never for a refused one."""

    def _renamed(self, old: str, new: str, places: Any = None) -> None:  # places: what `_places` answered
        """The node ``old`` is ``new`` now, and every name under it follows (:func:`rename_key`). ``places`` is what
        :meth:`_places` answered before the edit, when the edit asked."""

    def _members_shifted(self, owner: str, first: int, shift: int) -> None:
        """The members of the list ``owner`` from ``first`` on are ``shift`` places further (a member added or
        removed): ``owner[i]`` is ``owner[i + shift]`` now."""

    def _members_reordered(self, owner: str, order: Tuple[int, ...]) -> None:
        """The members of the list ``owner`` stand in ``order`` now (:data:`MemberOrder`)."""

    def _places(self) -> Any:  # whatever the subclass's `_renamed` reads back
        """What a subclass keeps of the nodes BEFORE an edit that moves a card to another name."""
        return None

    def _fresh_settings(self) -> None:
        """Called before an edit of the settings file reads it: a subclass following the disk reads it again."""

    def _derived(self, derivation: Derivation) -> None:
        """Called with every new derivation of the held texts."""

    @contextmanager
    def _one_edit(self) -> Iterator[None]:
        """Several commits as ONE edit: all of them, or none — a refusal of any puts the texts back, unwritten."""
        texts, cache = dict(self._texts), self._cache
        try:
            yield
        except BaseException:
            self._texts, self._cache = texts, cache
            raise

    def load(
        self, scopes: Optional[List[str]] = None, passed: Optional[Mapping[str, Any]] = None
    ) -> Any:  # the built document: a mapping of top-level objects, or the root object itself
        """The document BUILT from the texts the editor holds — saved or not, what the canvas shows — to
        the objects stage, solidified: what a run executes. Every call builds fresh objects (a run's ops
        keep state), and a document that does not build raises confluid's own located error. ``scopes`` are the
        scopes a run is asked under (``recordstream run --scope``'s); :meth:`under` draws them. ``passed`` are the
        settings a workflow step hands this config (``recordstream run <config> key=value``'s, :func:`passed_over`):
        laid over the graph and its settings file, so each wins over what they spell, a scope's value included."""
        entry, texts = _entry(self.path, self._texts, self._settings_in(self._texts))
        if passed:
            entry, texts = passed_over(self.path, entry, texts, passed)
        built, _paths = _load_document(entry, texts, build=True, solidify=True, scopes=scopes)
        return built

    def under(self, scopes: Sequence[str], passed: Optional[Mapping[str, Any]] = None) -> Scoped:
        """The document READ UNDER ``scopes``: each active scope's block applied — the values it sets, the nodes it
        adds, replaces or leaves out, the top-level keys it hands to same-named parameters — and how that differs from
        the drawing without them. ``passed`` are the settings a workflow step hands the graph, read over that as a run
        from the step reads them (:meth:`load`). Never raises for a document's problems, changes nothing:
        :attr:`model` and every edit stay those of the text without either."""
        asked, handed = list(scopes), dict(passed or {})
        settings = self._settings_in(self._texts)
        entry, texts = _entry(self.path, self._texts, settings)
        plain = _delivered_values(self.path, entry, texts, None) if asked or handed else {}
        changes: Dict[str, Dict[str, Any]] = {}
        removed: List[str] = []
        values: Dict[str, Any] = {}
        # under the scopes alone: the drawing they are marked on, and what a step's settings are compared with
        derivation = derive(self.path, self._texts, settings, asked or None)
        problems = check(derivation, self.path)
        model, scoped = derivation.model, plain
        if asked:
            scoped = _delivered_values(self.path, entry, texts, asked)
            changes, removed = _scope_changes(self.model, model, _deliver(model, plain, scoped))
            values = _undrawn_values(self.path, entry, texts, asked, model)
        if handed:
            derivation = derive(self.path, self._texts, settings, asked or None, handed)
            problems = check(derivation, self.path)
            by_step, gone = _under_step(
                self.path, entry, texts, asked or None, handed, plain, (model, scoped), derivation.model
            )
            model = derivation.model
            for name, change in by_step.items():
                if change["new"] or name not in changes:
                    changes[name] = change
                else:  # a card both touch keeps the scope's marks; what the step sets is the step's
                    changes[name]["params"].update(change["params"])
            removed = removed + [name for name in gone if name not in removed]
            values = {key: value for key, value in values.items() if key not in handed}
        return Scoped(model, problems, changes, removed, values)

    def declared_scopes(self) -> List[str]:
        """The scopes the graph declares by name (``smoke: !scope:smoke``), its included files' among them, sorted —
        what a full run may be asked under."""
        entry, texts = _entry(self.path, self._texts, self._settings_in(self._texts))
        with DISK_LOCK:
            raw = confluid.load(entry.resolve(), until="raw", texts=texts)
        return sorted(discover_boolean_scopes(raw))

    @property
    def text(self) -> str:
        """The main file's text as the document currently holds it (saved or not)."""
        return self._texts[self.path.resolve()]

    @property
    def files(self) -> List[Path]:
        """The main file and every file an ``include:`` brought, resolved."""
        return list(self._derivation().files)

    @property
    def _folder(self) -> Path:
        """The folder the graph's own ``include:`` entries are read from: its REAL file's, the folder confluid reads
        them from (the graph reaches confluid resolved, :func:`_load_document`). For a graph that is a symbolic link
        to a FILE the link's folder is another folder — measured before 2026-09-30: Copy and Save as template read a
        ``prep.steps.yaml`` beside the link (``mode: RGB``) while the canvas, a check and a run read the one beside
        the real file (``mode: L``), and with none beside the link they were refused for a graph that loaded clean."""
        return self.path.resolve().parent

    @property
    def settings_path(self) -> Path:
        """The graph's settings file: the one its own ``include:`` line names, else ``<graph>.settings.yaml`` beside
        :attr:`path` — where the first setting changed puts one, and the line naming it (``flow.settings``)."""
        held = self._texts.get(self.path.resolve())
        return included_settings(self.path, held) or settings_path_of(self.path)

    def _including(self, settings: Path) -> Dict[Path, str]:
        """The graph's text naming ``settings`` in its ``include:`` line, by its key — ``{}`` when it does already: the
        change a settings edit carries, so the graph file alone stays the whole document."""
        key = self.path.resolve()
        text = self._text_of(key)
        try:
            including = include_settings(text, self.path, settings)
        except SettingsError as refused:
            raise ValueError(str(refused)) from None
        return {} if including == text else {key: including}

    @property
    def mode(self) -> GraphMode:
        """What the graph lets a person change, as its ``app: {graph: …}`` says (``editable`` without the line)."""
        return graph_mode(self.text, self.path)[0]

    def declared(self) -> Declared:
        """The graph's settings, as its ``app:`` block declares them over the drawing the editor shows."""
        return settings_declared(self.text, self.path, self.model)

    def _settings_in(self, texts: Mapping[Path, str]) -> Optional[Path]:
        """The settings file's key when ``texts`` hold its text, else ``None`` (the graph alone is loaded)."""
        key = self.settings_path.resolve()
        return key if key in texts else None

    @property
    def model(self) -> Model:
        """The drawing derived from the current text (cached until the text changes)."""
        return self._derivation().model

    def check(self) -> List[Problem]:
        """Every problem of the current document; never raises."""
        key = self._key()
        if self._cache is None or self._cache[0] != key:
            self._derivation()
        assert self._cache is not None
        problems = self._cache[2]
        if problems is None:
            problems = check(self._cache[1], self.path)
            self._cache = (key, self._cache[1], problems)
        return list(problems)

    def _key(self) -> Tuple[Tuple[Path, str], ...]:
        return tuple(sorted(self._texts.items()))

    def _derivation(self) -> Derivation:
        key = self._key()
        if self._cache is None or self._cache[0] != key:
            self._cache = (key, derive(self.path, self._texts, self._settings_in(self._texts)), None)
            self._derived(self._cache[1])
        return self._cache[1]

    # -- editing -----------------------------------------------------------------------------

    def set_param(self, node: str, param: str, value: Any) -> None:  # value: any YAML scalar or container
        """Set one parameter: the located line is patched, or the line is inserted under the node when
        the file left it at its default. Comments and ``$VAR`` spellings elsewhere are untouched.

        A SETTING (a field the graph's ``app:`` block, or what its contract takes, names) goes to the settings file,
        never the graph: its line there is replaced, or one is appended (``flow.settings.set_setting``). A setting at
        the top of the graph (``batch_size``) is named with a blank ``node``. One the block names but no
        setting can reach — two nodes with no name share its class — is refused, saying so."""
        found = self._own_param(node, param)
        settings = self.declared()
        setting = settings.field(node, param)
        if setting is not None:
            at = f"{node}.{param}" if node else param
            self._set_fields([(setting, value)], f"{at} = {value!r}", found.loc)
            return
        if not node:
            raise ValueError(f"{param} is not a setting of {self.path.stem} — change it in the text tab")
        unreachable = settings.unaddressable.get((node, param))
        if unreachable is not None:
            raise ValueError(f"{node}.{param} cannot be set: {unreachable}")
        if found.params[param].by_name:
            raise ValueError(BY_NAME_FIELD.format(at=f"{node}.{param}", key=found.params[param].by_name))
        if not found.loc:
            raise ValueError(f"{node} has no location in the document — nothing to patch")
        file, line, col = _split_loc(found.loc)
        key = Path(file).resolve()
        patched = YamlText(self._text_of(key)).set_kwarg(line, col, param, value)
        self._commit({key: patched}, f"{node}.{param} = {value!r}", found.loc)

    def set_settings(self, values: Mapping[str, Any]) -> bool:  # a value: any YAML scalar or container
        """Set the settings ``values`` names by their KEY (:meth:`declared`) as ONE edit: the settings file's text gets
        every line, then the graph is derived and checked once, all of them together. Answers whether there was
        anything to set.

        Refused, changing nothing: a key that is no setting of the graph (the message names its settings), a setting
        :meth:`set_param` refuses, and values the graph gains a problem with.

        One edit because each is a derivation and a check of the whole graph (0.11 s for a pane of 36 settings, 4 s
        for a saved set of them), and because two settings may hold only together (the key one step writes and the
        next one reads): one by one, the first was refused in either order."""
        fields = {setting.key: setting for setting in self.declared().fields}
        unknown = [key for key in values if key not in fields]
        if unknown:
            raise ValueError(
                f"{', '.join(unknown)} is not a setting of {self.path.stem} — its settings are: "
                f"{', '.join(fields) or 'none'}"
            )
        if not values:
            return False
        chosen = [(fields[key], value) for key, value in values.items()]
        located = [self._own_param(setting.node, setting.param).loc for setting, _value in chosen]
        if len(chosen) == 1:
            setting, value = chosen[0]
            at = f"{setting.node}.{setting.param}" if setting.node else setting.param
            self._set_fields(chosen, f"{at} = {value!r}", located[0])
        else:
            self._set_fields(chosen, f"{len(chosen)} settings", "")  # each problem names its own place
        return True

    def top_setting(self, key: str) -> Row:
        """The setting ``key`` at the top of the graph (``batch_size``, a :class:`SettingField` with a blank ``node``),
        as the ``takes`` card lists it: its value and its schema."""
        rows = [row for node in self.model.nodes if node.side == "takes" for row in node.rows]
        found = next((row for row in rows if row.param == key and not row.node), None)
        if found is None:
            raise ValueError(f"{self.path.stem} takes no setting {key!r} at its top")
        return found

    def setting_values(self) -> Dict[str, Any]:  # {key: any YAML scalar or container}
        """``{key: value}`` of the graph's settings as held now (:meth:`declared`), in the order they are declared."""
        return {
            field.key: (
                self.model.node(field.node).params[field.param].value
                if field.node
                else self.top_setting(field.param).value
            )
            for field in self.declared().fields
        }

    def _own_param(self, node: str, param: str) -> Node:
        """The card whose ``param`` an edit sets — or the refusal: a step of a pipeline file, a parameter the card has
        not, and one whose value is a top-level key's (``!ref:``), set there. A blank ``node`` is a value at the top of
        the graph, which the ``takes`` card lists: that card."""
        if not node:
            self.top_setting(param)
            return next(each for each in self.model.nodes if each.side == "takes")
        self._refuse_in_pipeline([node])
        found = self.model.node(node)
        if param not in found.params:
            raise ValueError(f"{node} has no parameter {param!r} (its parameters are: {list(found.params)})")
        knob = found.params[param].ref
        if knob:
            card, dot, entry = knob.partition(".")
            where = f"set {entry} on the {card} card" if dot else f"change {knob} in the text tab"
            if self.declared().field("", knob) is not None:
                where = f"set {knob} on the takes card"
            raise ValueError(f"{node}.{param} is the value of the top-level key {knob} (!ref:{knob}) — {where}")
        return found

    def _set_fields(self, values: Sequence[Tuple[SettingField, Any]], what: str, loc: str) -> None:
        """Commit ``values`` into the settings file's text, every line in one change."""
        self._fresh_settings()  # a change starts from what the file holds, unless an unsaved one is held
        key = self.settings_path.resolve()
        text = self._text_of(key) if key in self._texts or key.is_file() else ""
        for setting, value in values:
            text = set_setting(text, setting, value)
        self._commit({key: text, **self._including(key)}, what, loc)

    def _map_of(self, node: str, param: str) -> Tuple[Node, Path, int, int, YamlText, Optional[yaml.MappingNode]]:
        """The card, its file and location, the file's text and the mapping its ``param`` spells (``None`` when the
        parameter is not written, or written empty) — or the refusal saying why the parameter is no map to edit."""
        found = self.model.node(node)
        if param not in found.params:
            raise ValueError(f"{node} has no parameter {param!r} (its parameters are: {list(found.params)})")
        if found.params[param].ref:
            raise ValueError(f"{node}.{param} is read from {found.params[param].ref} — change it there")
        if found.params[param].by_name:
            raise ValueError(BY_NAME_FIELD.format(at=f"{node}.{param}", key=found.params[param].by_name))
        if not found.loc:
            raise ValueError(f"{node} has no location in the document — nothing to patch")
        file, line, col = _split_loc(found.loc)
        path = Path(file).resolve()
        text = YamlText(self._text_of(path))
        marker = text.node_at(line, col)
        held = text.pair(marker, param) if isinstance(marker, yaml.MappingNode) else None
        if held is None or (isinstance(held[1], yaml.ScalarNode) and held[1].tag == _NULL_TAG):
            return found, path, line, col, text, None
        if not isinstance(held[1], yaml.MappingNode) or str(held[1].tag).startswith("!"):
            raise ValueError(f"{found.loc}: {node}.{param} is not written as a map — change it in the text tab")
        return found, path, line, col, text, held[1]

    def map_entries(self, node: str, param: str) -> List[Dict[str, Any]]:  # JSON: key, text, lines
        """The entries of the map ``node.param`` as the TEXT spells them — ``{key, text, lines}`` each, ``text`` the
        value verbatim (``"${standardize.workers}"``, ``!ref:knobs.stop`` stay what they are), ``lines`` true for a
        value written over several lines (shown, not edited). Empty when the parameter is not written."""
        _found, _path, _line, _col, text, mapping = self._map_of(node, param)
        out: List[Dict[str, Any]] = []
        for key_node, value in mapping.value if mapping is not None else []:
            spelled = text.text[value.start_mark.index : value.end_mark.index].rstrip()
            out.append({"key": str(key_node.value), "text": spelled, "lines": "\n" in spelled})
        return out

    @_structural
    def set_map(self, node: str, param: str, entries: Sequence[Tuple[str, str]]) -> None:
        """Make the map ``node.param`` hold ``entries`` — ``(key, text)`` each, the value as YAML text — as ONE edit
        held until Save: an entry no longer there is cut, a changed one rewritten in place, a new one appended; one
        left as it was is not touched, nor are its comments. No entry left takes the parameter out (back to its
        default). Refused, nothing changed: a key twice or empty, a value that is no one-line YAML, a parameter written
        as something else than a map."""
        found, path, line, col, text, _mapping = self._map_of(node, param)
        keys = [key for key, _text in entries]
        if any(not key.strip() for key in keys):
            raise ValueError(f"{node}.{param}: every entry needs a name")
        twice = sorted({key for key in keys if keys.count(key) > 1})
        if twice:
            raise ValueError(f"{node}.{param}: {', '.join(twice)} is written twice")
        for key, spelled in entries:
            if "\n" in spelled.strip():
                continue  # a value over several lines is handed back as it is (map_entries' ``lines``)
            try:
                yaml.compose(f"x: {spelled}", Loader=yaml.SafeLoader)
            except yaml.YAMLError as exc:
                said = getattr(exc, "problem", None) or str(exc).splitlines()[0]
                raise ValueError(f"{node}.{param}.{key}: {spelled!r} is no YAML value — {said}") from None
        before = {entry["key"]: entry["text"] for entry in self.map_entries(node, param)}
        wanted = dict(entries)
        current = text
        for key in before:
            if key not in wanted:
                current = YamlText(current.apply([current.cut_entry_edit(line, col, param, key)]))
        for key, spelled in wanted.items():
            if before.get(key) != spelled.rstrip():
                current = YamlText(current.apply(current.set_entry_edits(line, col, param, key, spelled.strip())))
        if current.text == text.text:
            return
        self._commit({path: current.text}, f"{node}.{param} = {{{', '.join(wanted)}}}", found.loc)

    def reset_settings(self) -> bool:
        """Every setting back to the value the graph itself gives its node: the settings file emptied as ONE edit,
        held until Save — which then writes it empty while the graph's ``include:`` line names it, else removes it
        (:meth:`_write`) — and undone like any other edit. Answers whether the settings held anything to reset
        (``False`` changes nothing). Refused, changing nothing, when the graph without its settings gains a problem (the
        edit's own check)."""
        self._fresh_settings()
        key = self.settings_path.resolve()
        current = self._text_of(key) if key in self._texts or key.is_file() else ""
        if not current.strip():
            return False
        self._commit({key: ""}, "every setting back to the graph's own value", "")
        return True

    @_structural
    def set_slot(self, node: str, slot: str, class_path: str, params: Dict[str, Any]) -> str:
        """Put a new object into the single slot ``slot`` of ``node`` — ``slot: !class:<class_path> {<params>}`` —
        replacing what it held (a marker, a ``!ref:``, nothing), and answer the name of the node now wired into it
        (``stream.source``). ONE edit, held until Save; every comment outside the replaced value stays
        (:meth:`YamlText.set_marker`). The canvas's *set source…*: a source into ``stream.source``.

        Refused, changing nothing, in words: a LIST slot (``stream.ops`` — a member is added or removed, the list is
        never set whole), a typed parameter (its value is set, not an object), a name that is neither; and — the
        edit's own test — a class whose output does not meet the slot's type, or that does not resolve.
        """
        found = self.model.node(node)
        slots = [socket.name for socket in found.inputs if not socket.entry and socket.name != "record"]
        singles = [name for name in slots if "[" not in name]
        listed = ", ".join(singles) or "none"
        if any(name.startswith(f"{slot}[") for name in slots):
            raise ValueError(f"{node}.{slot} is a list — add a member to it, or remove one; it is never set whole")
        if slot not in singles:
            if slot in found.params:
                raise ValueError(
                    f"{slot} is a parameter of {node}, not a slot — set its value instead (the slots of {node} are: "
                    f"{listed})"
                )
            raise ValueError(f"{node} has no slot {slot!r} (its slots are: {listed})")
        if not found.loc:
            raise ValueError(f"{node} has no location in the document — nothing to patch")
        file, line, col = _split_loc(found.loc)
        key = Path(file).resolve()
        marker = f"!class:{class_path} {spell_mapping(params)}"
        patched = YamlText(self._text_of(key)).set_marker(line, col, slot, marker)
        self._commit({key: patched}, f"{node}.{slot} = {marker}", found.loc)
        wired = (wire.source for wire in self.model.wires if wire.target == node and wire.target_socket == slot)
        return next(wired, f"{node}.{slot}")

    # -- wires -------------------------------------------------------------------------------

    @_structural
    def add_wire(self, source: str, source_socket: str, target: str, target_socket: str) -> str:
        """Save the wire ``source.source_socket → target.target_socket`` drawn on the canvas, in the document's own
        spelling, as ONE edit held until Save; answer the name of the card the wire now comes from.

        Three spellings, each a text patch where it belongs: (a) into an OUTPUT slot of a ``GraphContract`` root,
        ``delivered: {<slot>: !ref:<P>}`` — ``delivered:`` is made when the root has none; (b) into a single slot or
        parameter of any other card, ``<slot>: !ref:<P>`` on that card's marker; (c) from a record ENTRY output (a
        source's ``image``) into a record entry of the root, ``delivered: {<entry>: <key>}`` — the plain key the entry
        is read from (:meth:`_wire_record_entry`). Whatever the input held is replaced.

        ``P`` is the producer's TOP-LEVEL key: a ``!ref:`` names nothing else (confluid refuses ``!ref:stream.source``).
        A producer written inside another card's slot (``stream.source``) is first MOVED OUT to a top-level key named
        after its CLASS (:meth:`_moved_key`: ``hugging_face_source``, or ``hugging_face_source_2`` …), inserted above
        the top-level key that held it and dedented, and the slot reads ``!ref:<P>``; its sidecar position and groups
        follow the new name, those of the cards under it too, and it keeps the place it was drawn at. An ``alias`` card
        wires as the card it is.

        A bare ``!ref:P`` is DRAWN from P's first output that fits the input (:meth:`_Builder.choose_output`), so only
        that output can be wired; and every edit must draw exactly the wire asked for, or it is refused unwritten.
        Refused before anything is written, in one plain line: a record wire or a wire into an op list's member
        (:data:`WIRE_CHANGES_ORDER`), a wire of a flow (:data:`WIRE_IN_A_FLOW`), one inside a subgraph, in a document
        that is one object, from a card inside a list, and any other wire there is no spelling for yet.
        """
        derivation = self._derivation()
        model = derivation.model
        producer, taker = model.node(source), model.node(target)
        output = producer.output(source_socket)
        if output is None:
            shown = ", ".join(s.name for s in producer.outputs)
            raise ValueError(f"{source} has no output {source_socket!r} (its outputs are: {shown})")
        origin = model.node(producer.alias_of) if producer.kind == "alias" else producer
        held_map, dot, entry = target_socket.partition(".")
        if origin.kind == "values" and dot and held_map in taker.params and taker.kind not in ("contract", "values"):
            self._refuse_wire_place(derivation, source, target)
            if (source, source_socket, target, target_socket) in _wire_ends(model):
                raise ValueError(f"{source}.{source_socket} is already wired into {target}.{target_socket}.")
            return self._wire_into_entry(origin, source_socket, taker, held_map, entry)
        socket = taker.input(target_socket)
        if socket is None and target_socket not in taker.params:
            shown = ", ".join([s.name for s in taker.inputs] + [n for n in taker.params if taker.input(n) is None])
            raise ValueError(f"{target} has no input {target_socket!r} (its inputs are: {shown})")
        self._refuse_wire_place(derivation, source, target)
        if (source, source_socket, target, target_socket) in _wire_ends(model):
            raise ValueError(f"{source}.{source_socket} is already wired into {target}.{target_socket}.")
        if output.type == RUN or (socket is not None and socket.type == RUN):
            raise ValueError(WIRE_IS_THE_ORDER)
        if output.type == RECORD or (socket is not None and socket.type == RECORD):
            raise ValueError(WIRE_CHANGES_ORDER)
        listed = _LIST_SOCKET.match(target_socket)
        if listed is not None:
            if listed.group("slot") in OP_LISTS:
                raise ValueError(WIRE_CHANGES_ORDER)
            raise ValueError(f"The editor can't save this wire yet: {target}.{target_socket} is a member of a list.")
        accepted = _Builder(self.path).accepted_types(taker, target_socket)
        if not _meets_any(output.type, accepted):
            shown = accepted[0] if len(accepted) == 1 else " | ".join(accepted)
            raise ValueError(
                f"{source}.{source_socket} ({output.type}) cannot be wired into {target}.{target_socket} ({shown}): "
                "the types do not meet."
            )
        if taker.kind == "contract" and socket is not None and socket.entry:
            return self._wire_record_entry(derivation, producer, output, taker, socket)
        if output.entry:
            raise ValueError(
                f"The editor can't save this wire yet: {source}.{source_socket} is an entry of every record, and only "
                "a record entry of the graph's root can take one."
            )
        if socket is not None and socket.entry:
            raise ValueError(
                f"The editor can't save this wire yet: {target}.{target_socket} reads the record entry "
                f"'{socket.entry}' from the record it is handed."
            )
        under = (origin.name, f"{origin.name}.", f"{origin.name}/", f"{origin.name}[")
        if (
            origin.kind == "host"  # the host card is never written: where it puts an input is the host's own rule
            or taker.kind in ("alias", "host", "boundary", "subgraph", "values")
            or not taker.loc
            or target.startswith(under)
        ):
            raise ValueError(WIRE_NOT_YET)
        if taker.kind == "contract" and socket is None:
            raise ValueError(WIRE_NOT_YET)  # the root's own declaration (name, outputs …) is typed, never wired
        if origin.kind == "values":  # each key is an output of its own: !ref:<card>.<key>
            if taker.side:
                raise ValueError(WIRE_NOT_YET)  # a contract's block names an object of the graph, never a value
            return self._wire_from_card(origin, source_socket, taker, target_socket)
        moving = origin.name not in self._top_keys()
        owner, slot = self._movable(origin, model) if moving else ("", "")
        first = _Builder.choose_output(origin, accepted)
        if first is None or first.name != source_socket:
            only = first.name if first is not None else "none"
            raise ValueError(
                f"{source} has more than one output that fits {target}.{target_socket}; only {only} can be wired into "
                "it."
            )
        main = self.path.resolve()
        main_text = YamlText(self.text)
        edits = _Edits()
        name, rename, hoist = origin.name, None, []
        if moving:
            name = self._moved_key(origin, model)
            _file, line, col = _split_loc(model.node(owner).loc)
            mapping = main_text.node_at(line, col)
            assert isinstance(mapping, yaml.MappingNode)
            above = main_text.top_key_line(_head(origin.name))
            hoist = main_text.hoist_edits(mapping, slot, name, above, keep_slot=True)
            rename = (origin.name, name)
        file, line, col = _split_loc(taker.loc)
        key = Path(file).resolve()
        text = main_text if key == main else YamlText(self._text_of(key))
        reference = f"!ref:{name}"
        if taker.side:  # a contract of two blocks holds names, never a reference
            taking = wire_edits(text, target_socket, name)
        elif taker.kind == "contract":
            taking = text.set_entry_edits(line, col, "delivered", target_socket, reference)
        else:
            taking = [text.set_marker_edit(line, col, target_socket, reference)]
        if hoist:
            edits.add(main, main_text, hoist)  # first: an insertion at the same place as the target's goes below it
        edits.add(key, text, taking)
        places = self._places() if rename is not None else None
        self._commit(
            edits.texts(),
            f"the wire {source}.{source_socket} → {target}.{target_socket}",
            taker.loc,
            rename=rename,
            verify=_drawn((name, source_socket, target, target_socket)),
        )
        if rename is not None:
            self._renamed(*rename, places)
        return name

    def _wire_from_card(self, card: Node, key: str, taker: Node, target_socket: str) -> str:
        """:meth:`add_wire` from a ``values`` card: ``<slot>: !ref:<card>.<key>`` on the taker, ONE edit."""
        file, line, col = _split_loc(taker.loc)
        path = Path(file).resolve()
        text = YamlText(self._text_of(path))
        reference = f"!ref:{card.name}.{key}"
        if taker.kind == "contract":
            taking = text.set_entry_edits(line, col, "delivered", target_socket, reference)
        else:
            taking = [text.set_marker_edit(line, col, target_socket, reference)]
        edits = _Edits()
        edits.add(path, text, taking)
        self._commit(
            edits.texts(),
            f"the wire {card.name}.{key} → {taker.name}.{target_socket}",
            taker.loc,
            verify=_drawn((card.name, key, taker.name, target_socket)),
        )
        return card.name

    def _wire_into_entry(self, card: Node, key: str, taker: Node, mapping: str, entry: str) -> str:
        """:meth:`add_wire` from a ``values`` card into the ENTRY ``entry`` of the map parameter ``mapping``
        (``settings``): ``<entry>: "${<card>.<key>}"`` in that map, ONE edit — spelled as the map's other entries read
        a card, and drawn as their dotted ``text`` wire into the map itself, not into an input of the entry's own. The
        entry is replaced when it is written, else appended, and the map written when the parameter holds none.
        Refused like :meth:`set_map`: a parameter that is no map, or is read from a key."""
        if not entry.strip() or entry != entry.strip():
            raise ValueError(f"{taker.name}.{mapping}: the entry needs a name without spaces around it")
        _found, path, line, col, text, _held = self._map_of(taker.name, mapping)
        spelled = f'"${{{card.name}.{key}}}"'
        self._commit(
            {path: text.apply(text.set_entry_edits(line, col, mapping, entry, spelled))},
            f"the wire {card.name}.{key} → {taker.name}.{mapping}.{entry}",
            taker.loc,
            verify=_drawn((card.name, key, taker.name, mapping)),
        )
        return card.name

    @_structural
    def remove_wires(self, wires: Sequence[WireEnds]) -> None:
        """Take one or several wires out as ONE edit — all of them or none, one undo entry (Delete on selected wires).

        A wire into a root's slot or record entry drops its ``delivered:`` pair (and ``delivered:`` with its last one);
        a ``!ref:`` drops its pair from the card it fills, whose parameter returns to its default; a card written INSIDE
        the slot the wire fills is moved out to a top-level key named after its class, as :meth:`add_wire` moves one
        (:meth:`_moved_key` — never a name the slot's owner takes as a parameter, or confluid would hand the card
        straight back into the slot), and the slot is dropped: both cards stay, only the wire goes. The one problem a
        removal may gain is the input it leaves open, when that input is required (``contract.stream (Stream) is
        required and nothing is wired into it``); any other refuses it. Refused like :meth:`add_wire`, in one plain
        line: a Stream's record wires, a flow's, a wire inside a subgraph, a wire drawn from what steps read and write
        — and a ``host`` wire, which no text spells (:data:`WIRE_FROM_THE_HOST`)."""
        if not wires:
            raise ValueError("remove needs at least one wire")
        model = self._derivation().model
        drawn = _wire_ends(model)
        for wire in wires:
            if tuple(wire) not in drawn:
                raise ValueError(f"{wire[0]}.{wire[1]} → {wire[2]}.{wire[3]} is not a wire of this graph")
        # a root's record entry is drawn from the stream the root delivers: it goes before that stream's own wire would
        ordered = sorted(wires, key=lambda wire: 0 if _is_entry_input(model, wire[2], wire[3]) else 1)
        renames: List[Tuple[str, str]] = []
        with self._one_edit():
            for wire in ordered:
                ends = list(wire)
                for old, new in renames:  # a card an earlier wire moved out is named by its new name now
                    ends[0], ends[2] = rename_key(ends[0], old, new), rename_key(ends[2], old, new)
                moved = self._remove_wire(ends[0], ends[1], ends[2], ends[3])
                if moved is not None:
                    renames.append(moved)

    def _remove_wire(
        self, source: str, source_socket: str, target: str, target_socket: str
    ) -> Optional[Tuple[str, str]]:
        """One wire of :meth:`remove_wires`, committed; the ``(old, new)`` name of a card it moved out, else
        ``None``."""
        derivation = self._derivation()
        model = derivation.model
        wire = next(
            (
                w
                for level in model.levels()
                for w in level.wires
                if (w.source, w.source_socket, w.target, w.target_socket)
                == (source, source_socket, target, target_socket)
            ),
            None,
        )
        if wire is None:
            raise ValueError(f"{source}.{source_socket} → {target}.{target_socket} is not a wire of this graph")
        if wire.kind == "host":
            raise ValueError(WIRE_FROM_THE_HOST)
        if wire.kind == "named":
            raise ValueError(WIRE_BY_NAME.format(key=target_socket.split("[")[0]))
        if wire.kind == "text":
            self._unspell_interpolation(model, source, source_socket, target, target_socket)
            return None
        self._refuse_wire_place(derivation, source, target)
        if wire.kind == "then":
            raise ValueError(WIRE_IS_THE_ORDER)
        if wire.kind == "feed":
            raise ValueError(WIRE_IS_THE_STREAM)
        if wire.kind in ("record", "list"):
            raise ValueError(WIRE_CHANGES_ORDER)
        if wire.kind in ("bind", "gate"):
            raise ValueError(WIRE_IN_A_FLOW)
        if wire.kind == "entry" and model.node(target).side:
            raise ValueError(
                f"{target}.{target_socket} is read from the record under its own name — wire another entry into it, or "
                "take it out of the contract in the text tab."
            )
        if wire.kind == "entry":
            raise ValueError(
                f"The editor can't save this wire yet: {target}.{target_socket} is fed by what the steps before it "
                "write into the record, which no setting spells."
            )
        taker = model.node(target)
        socket = taker.input(target_socket)
        allow = [_unwired(taker, socket)] if socket is not None and socket.required else []
        what = f"removing the wire {source}.{source_socket} → {target}.{target_socket}"
        file, line, col = _split_loc(taker.loc)
        key = Path(file).resolve()
        text = YamlText(self._text_of(key))
        if taker.side:
            edits = (
                entry_edits(text, socket.entry, None) if socket and socket.entry else unwire_edits(text, target_socket)
            )
            self._commit({key: text.apply(edits)}, what, taker.loc, allow=allow)
            return None
        marker = text.node_at(line, col)
        delivered = wire.kind == "delivered"
        found = text.pair(marker, "delivered") if delivered and isinstance(marker, yaml.MappingNode) else None
        mapping = found[1] if found is not None else marker
        held = text.pair(mapping, target_socket) if isinstance(mapping, yaml.MappingNode) else None
        entry = self._map_entry(text, marker, target_socket) if held is None and not delivered else None
        if entry is not None:  # a reference written as an entry of a mapping setting (settings: {deep: !ref:…})
            self._commit({key: text.apply([text.cut_entry_edit(line, col, *entry)])}, what, taker.loc, allow=allow)
            return None
        if held is None or not isinstance(mapping, yaml.MappingNode):
            raise ValueError(WIRE_NOT_YET)
        if source != (f"{target}.delivered.{target_socket}" if delivered else f"{target}.{target_socket}"):
            if delivered:
                edits = [text.cut_entry_edit(line, col, "delivered", target_socket)]
            elif str(held[1].tag).startswith("!ref:"):
                edits = [text.cut_pair_edit(mapping, target_socket)]
            else:
                raise ValueError(WIRE_NOT_YET)
            self._commit({key: text.apply(edits)}, what, taker.loc, allow=allow)
            return None
        # the card is written INSIDE the slot: it moves out to a top-level key, and the slot goes
        if key != self.path.resolve():
            raise ValueError(f"The editor can't save this yet: {source} comes from {file}.")
        assert isinstance(marker, yaml.MappingNode) and isinstance(mapping, yaml.MappingNode)
        name = self._moved_key(model.node(source), model)
        above = text.top_key_line(_head(source))
        hoist = text.hoist_edits(mapping, target_socket, name, above, keep_slot=False)
        if delivered and len(mapping.value) == 1:
            hoist = [hoist[0], text.cut_pair_edit(marker, "delivered")]
        places = self._places()
        self._commit({key: text.apply(hoist)}, what, taker.loc, rename=(source, name), allow=allow)
        self._renamed(source, name, places)
        return source, name

    @staticmethod
    def _map_entry(text: YamlText, marker: yaml.Node, socket: str) -> Optional[Tuple[str, str]]:
        """``(parameter, entry)`` when ``socket`` (``settings.deep``) is a ``!ref:`` entry of a mapping the marker
        spells under one of its parameters, else ``None``."""
        if not isinstance(marker, yaml.MappingNode):
            return None
        for param, _dot, entry in (socket.partition("."),):
            found = text.pair(marker, param) if entry else None
            if found is not None and isinstance(found[1], yaml.MappingNode):
                held = text.pair(found[1], entry)
                if held is not None and str(held[1].tag).startswith("!ref:"):
                    return param, entry
        return None

    def _unspell_interpolation(self, model: Model, card: str, key: str, target: str, param: str) -> None:
        """Take out a ``text`` wire: every ``${<card>.<key>}`` in the parameter's value is replaced by the key's value
        as the card holds it — the setting keeps what it was, and no longer reads the card. ONE edit."""
        value = model.node(card).params[key].value
        taker = model.node(target)
        file, line, col = _split_loc(taker.loc)
        path = Path(file).resolve()
        text = YamlText(self._text_of(path))
        marker = text.node_at(line, col)
        found = text.pair(marker, param) if isinstance(marker, yaml.MappingNode) else None
        spelled = f"${{{card}.{key}}}"
        edits: List[Edit] = []
        for scalar in _plain_scalars(found[1]) if found is not None else []:
            if spelled not in scalar.value:
                continue
            if scalar.value == spelled:  # the whole value: the key's value in its own spelling
                edits.append(text.replace_scalar_edit(scalar, spell(value)))
                continue
            if isinstance(value, (dict, list, tuple)) or value is None:
                raise ValueError(
                    f"{target}.{param} spells {spelled} inside a text, and {card}.{key} is no text or number — change "
                    "it in the text tab."
                )
            replaced = scalar.value.replace(spelled, str(value))
            edits.append(text.replace_scalar_edit(scalar, spell(replaced)))
        if not edits:
            raise ValueError(
                f"{target}.{param} spells no {spelled} the editor can take out — change it in the text tab."
            )
        self._commit({path: text.apply(edits)}, f"removing the wire {card}.{key} → {target}.{param}", taker.loc)

    def _refuse_wire_place(self, derivation: Derivation, *names: str) -> None:
        """Refuse, in one plain line, a wire between ``names`` the editor has no spelling for by WHERE they are:
        inside a subgraph, in a document that is one object, in a flow (its wires are ``from:`` / ``bind:`` /
        gates)."""
        if any(SEPARATOR in name for name in names):
            raise ValueError(WIRE_INSIDE_A_SUBGRAPH)
        try:
            root = YamlText(self.text).root
        except yaml.YAMLError:
            raise ValueError(WIRE_NOT_YET) from None
        if not isinstance(root, yaml.MappingNode) or str(root.tag).startswith("!") or "_target_" in YamlText.keys(root):
            raise ValueError(WIRE_ONE_OBJECT)
        steps = {step.name for step in derivation.flow.steps} if derivation.flow is not None else set()
        if any(_head(name) in steps for name in names):
            raise ValueError(WIRE_IN_A_FLOW)

    def _top_keys(self) -> List[str]:
        """The main file's top-level keys — the names a ``!ref:`` can point at."""
        root = YamlText(self.text).root
        return YamlText.keys(root) if isinstance(root, yaml.MappingNode) else []

    def _movable(self, node: Node, model: Model) -> Tuple[str, str]:
        """``(owner, slot)`` of a card written in a single slot of another card of the main file — the card a wire from
        it moves out — or the refusal saying why it cannot move: it sits inside a list, in a plain mapping, or in an
        included file."""
        name = node.name
        if "[" in name:
            raise ValueError(
                f"The editor can't save a wire from {name} yet: it sits inside a list ({name[: name.index(']') + 1]})."
            )
        owner, dot, slot = name.rpartition(".")
        holder = model.holder(owner) if dot else None
        if holder is None or not model.node(owner).loc:
            raise ValueError(
                f"The editor can't save a wire from {name} yet: it sits in a plain mapping ({owner}), not in a card's "
                "slot."
            )
        for each in (node, model.node(owner)):
            if each.source_file and Path(each.source_file).resolve() != self.path.resolve():
                raise ValueError(f"The editor can't save a wire from {name} yet: it comes from {each.source_file}.")
        return owner, slot

    def _moved_key(self, node: Node, model: Model) -> str:
        """The top-level key the card ``node``, moved out of a slot, takes: its CLASS name in snake case (:func:`_snake`
        — ``HuggingFaceSource`` → ``hugging_face_source``, ``HTTPSource`` → ``http_source``), else the first free
        ``_2``, ``_3`` …. A key says what the card IS; the slot's name said only where it sat (every source moved out of
        a Stream was ``source``, ``source_2`` …).

        TAKEN is a top-level key, a loader word (``flow``, ``include`` …), a node — and a constructor parameter of ANY
        card, the slot's owner included: confluid hands a top-level key to every constructor taking a parameter of that
        name. Measured 2026-10-04: a top-level ``source`` reached a second Stream's unspelled ``source``, and overrode
        the ``source`` a card ABOVE it spelled (last spec wins) — a wire nobody drew, and one silently lost; 2026-10-05:
        ``second (no source written) got: FilesSource ['a.png']``. The owner too, since its slot may lose the reference
        later (a removed wire), and a key named like it would then flow straight back in."""
        return self._free_key(node.class_path or node.name, model)

    def _free_key(self, class_path: str, model: Model) -> str:
        """The top-level key a card of ``class_path`` takes by :meth:`_moved_key`'s rule — a card moved out of a slot,
        and a card ADDED as one of its own (:meth:`add_node`) alike, so the two never name a card differently."""
        wanted = _snake(class_path)
        taken = set(self._top_keys()) | set(_TOP_LEVEL_NOT_NODES) | set(model.all_names())
        for level in model.levels():
            for each in level.nodes:
                taken.update(_parameter_names(each))
        return wanted if wanted not in taken else _free_step_name(wanted, taken)

    def _wire_record_entry(
        self, derivation: Derivation, producer: Node, output: Socket, root: Node, socket: Socket
    ) -> str:
        """:meth:`add_wire` into a record entry of the root: ``delivered: {<entry>: <key>}``, the key ``output`` writes
        (a plain word — never a ``!ref:``, so the producer never moves). Only an entry output can feed it, and only the
        card that writes that key LAST into the stream the root delivers — that is the card the entry is read from."""
        model = derivation.model
        entry = socket.name
        if not output.entry:
            raise ValueError(WIRE_ENTRY_ONLY.format(entry=entry))
        slot, stream = _delivered_stream(model, root.name)
        if slot is None and root.side:
            raise ValueError(
                f"{root.name} gives one record, not a dataset: {entry} is read from it under its own name."
            )
        if slot is None:
            raise ValueError(
                f"{root.name} delivers no stream, and {root.name}.{entry} is read from a stream's records."
            )
        if stream is None:
            raise ValueError(
                f"Wire a stream into {root.name}.{slot} first — {root.name}.{entry} is read from the records it "
                "delivers."
            )
        if producer.name not in _stream_cards(model, stream):
            raise ValueError(
                f"{producer.name} does not feed the stream {root.name} delivers ({stream}) — {root.name}.{entry} is "
                "read from that stream's records."
            )
        writer = _record_writer(model, root.name, output.entry)
        if writer is not None and writer[0].name != producer.name:
            raise ValueError(
                f"{root.name}.{entry} would be read from {writer[0].name}.{writer[1].name}, which writes "
                f"'{output.entry}' after {producer.name} does."
            )
        file, line, col = _split_loc(root.loc)
        key = Path(file).resolve()
        text = YamlText(self._text_of(key))
        edits = _Edits()
        taking = text.set_entry_edits(line, col, "delivered", entry, spell(output.entry)) if not root.side else []
        edits.add(key, text, entry_edits(text, socket.entry, output.entry) if root.side else taking)
        self._commit(
            edits.texts(),
            f"the wire {producer.name}.{output.name} → {root.name}.{entry}",
            root.loc,
            verify=_drawn((producer.name, output.name, root.name, entry)),
        )
        return producer.name

    # -- cards: a class that is not an op ------------------------------------------------------

    @_structural
    def add_node(self, class_path: str, params: Dict[str, Any], *, wire: Optional[WireEnds] = None) -> str:
        """Add ``class_path`` — a class that is NOT an op — as a CARD of its own and answer its name: a new top-level
        key ``<key>: !class:<class_path> {<params>}``, ONE edit held until Save (the user's design, 2026-10-05).

        The key is :meth:`_moved_key`'s (:meth:`_free_key` — ``ClassNamesScan`` → ``class_names_scan``, ``_2`` … when
        that name is a top-level key, a node or a constructor parameter of any card: confluid hands a top-level key to
        every same-named parameter). The line goes directly ABOVE the graph's root and the comment lines written over
        it (:meth:`YamlText.top_key_line`), so the root stays last, or at the end of the file when there is no root.

        ``wire`` is a wire dragged out of a socket and dropped on empty canvas, its other end blank — the new card:
        ``("", "", target, target_socket)`` (the card's first output that fits feeds that input) or ``(source,
        source_socket, "", "")`` (that output goes into the card's first input that takes it, :func:`_taking`). It is
        saved in the document's own spelling (:meth:`add_wire`) in the SAME edit — one undo takes both — or nothing is
        added and the wire's refusal is the answer.

        Refused before anything is written, in one plain line: an op (:data:`CARD_IS_AN_OP` — it goes after a step or
        into a list), a flow graph (:data:`CARD_IN_A_FLOW`), a document that is one object or does not parse, a class
        that does not resolve, a wire that does not name exactly one end (:data:`CARD_WIRE_ENDS`)."""
        if wire is not None and not _one_end(wire):
            raise ValueError(CARD_WIRE_ENDS)
        derivation = self._derivation()
        cls = _resolve(class_path)
        if cls is None:
            raise ValueError(f"cannot resolve the class {class_path!r}")
        kind = class_kind(cls)
        if kind in _STEP_KINDS:
            raise ValueError(CARD_IS_AN_OP.format(name=class_path.rsplit(".", 1)[-1]))
        text = YamlText(self.text)
        root = self._card_root(text)
        if root is not None and "flow" in YamlText.keys(root):
            raise ValueError(CARD_IN_A_FLOW.format(article=_a(kind), kind=kind))
        slot_holder = self._runnable_slot(wire, derivation)
        if slot_holder is not None:
            return self._add_in_slot(class_path, params, slot_holder, wire[3])  # type: ignore[index]
        name = self._free_key(class_path, derivation.model)
        line = f"{name}: !class:{class_path} {spell_mapping(params)}"
        head = _head(derivation.contract) if derivation.contract is not None else None
        if root is not None and head is not None and head in YamlText.keys(root):
            edit = text.insert_lines_edit(text.top_key_line(head), [line])
        elif root is not None and any(is_include_key(key) for key in YamlText.keys(root)[-1:]):
            # above the line naming the settings file, which stays last so each setting wins (flow.settings)
            edit = text.insert_lines_edit(text.top_key_line(YamlText.keys(root)[-1], last=True), [line])
        else:
            end = len(text.text)
            edit = (end, end, ("\n" if text.text and not text.text.endswith("\n") else "") + line + "\n")
        changes = {self.path.resolve(): text.apply([edit])}
        if wire is None:
            self._commit(changes, f"add {class_path} as {name}", "")
            return name
        with self._one_edit():
            self._commit(changes, f"add {class_path} as {name}", "")
            self._wire_card(name, wire)
        return name

    def _runnable_slot(self, wire: Optional[WireEnds], derivation: Derivation) -> Optional[Node]:
        """The RUNNABLE whose single slot ``wire`` was dragged out of (``dataset_processor.stream``), when the card
        :meth:`add_node` adds goes INTO that slot — written inside the runnable, where a stream box finds it — else
        ``None``: a card of its own, as before. Only a runnable of the main file, on the main level, and a slot that is
        no list item."""
        if wire is None or not wire[2] or "[" in wire[3] or SEPARATOR in wire[2]:
            return None
        holder = next((each for each in derivation.model.nodes if each.name == wire[2]), None)
        if holder is None or holder.kind != "runnable" or not holder.loc:
            return None
        if holder.source_file and Path(holder.source_file).resolve() != self.path.resolve():
            return None
        return holder

    def _add_in_slot(self, class_path: str, params: Dict[str, Any], holder: Node, slot: str) -> str:
        """:meth:`add_node` into the slot ``slot`` of the runnable ``holder``: ``<slot>: !class:<class_path> {…}``
        written INSIDE it as ONE edit (the user's request 2026-12-03: "how do I create a DatasetProcessor with an
        engine?" — a Stream added as a card of its own and read by ``!ref:`` is never the runnable's box). A holder
        written in braces on one line is opened into a block mapping first (:meth:`_open_for_steps`), so what goes
        into the new card later has lines of its own; what the slot held is replaced. Refused, unwritten, when the
        card's output does not fit the slot."""
        name = f"{holder.name}.{slot}"
        _file, line, col = _split_loc(holder.loc)
        text = self._open_for_steps(YamlText(self.text), YamlText(self.text).node_at(line, col), slot)
        spelled = f"!class:{class_path} {spell_mapping(params)}"
        marker = text.node_at(line, col)
        if isinstance(marker, yaml.MappingNode) and not marker.flow_style and text.pair(marker, slot) is None:
            written = text.apply([text.append_pair_edit(marker, slot, spelled)])  # after the slots it spells
        else:
            written = text.set_marker(line, col, slot, spelled)

        def fits(derivation: Derivation) -> None:
            if not any(
                wire.source == name and wire.target == holder.name and wire.target_socket == slot
                for wire in derivation.model.wires
            ):
                raise ValueError(f"{class_path.rsplit('.', 1)[-1]} does not fit {holder.name}.{slot}")

        self._commit({self.path.resolve(): written}, f"add {class_path} into {name}", holder.loc, verify=fits)
        return name

    def _card_root(self, text: YamlText) -> Optional[yaml.MappingNode]:
        """The main file's top-level mapping a card is added to — ``None`` while the text holds nothing — or the refusal
        saying why a card has no place: the text does not parse (located where it breaks), or the whole file is one
        object (:data:`CARD_ONE_OBJECT`)."""
        try:
            root = text.root
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)  # a ReaderError (a control character) carries none
            where = f"{self.path.resolve()}" + (f":{mark.line + 1}:{mark.column + 1}" if mark is not None else "")
            raise ValueError(f"{where}: the text does not parse — fix it, then add the card") from None
        if root is None:
            return None
        if not isinstance(root, yaml.MappingNode) or str(root.tag).startswith("!") or "_target_" in YamlText.keys(root):
            raise ValueError(CARD_ONE_OBJECT)
        return root

    def _wire_card(self, name: str, wire: WireEnds) -> None:
        """Save the dropped ``wire`` to the card ``name`` :meth:`add_node` has just written — inside its one edit: into
        the input the wire was dragged out of, from the card's first output that fits it; out of the output it was
        dragged out of, into the card's first input that takes it (:func:`_taking`)."""
        source, source_socket, target, target_socket = wire
        model = self._derivation().model
        card = model.node(name)
        if target:
            output = _Builder.choose_output(card, _Builder(self.path).accepted_types(model.node(target), target_socket))
            if output is None:
                raise ValueError(f"{name} has no output a wire into {target}.{target_socket} could come from.")
            self.add_wire(name, output.name, target, target_socket)
            return
        producer = model.node(source)
        given = producer.output(source_socket)
        if given is None:
            shown = ", ".join(socket.name for socket in producer.outputs)
            raise ValueError(f"{source} has no output {source_socket!r} (its outputs are: {shown})")
        taking = _taking(card, given.type)
        if taking is None:
            raise ValueError(f"{name} has no input that takes {source}.{source_socket} ({given.type}).")
        self.add_wire(source, source_socket, name, taking)

    @_structural
    def add_step(
        self,
        name: str,
        after: Optional[str],
        class_path: str,
        params: Dict[str, Any],
        *,
        into: Optional[str] = None,
        wire: Optional[WireEnds] = None,
    ) -> str:
        """Add ``class_path`` after the node ``after`` and answer the new node's name.

        After a flow step: a new STEP on its level (inside ``prep``'s ``steps:`` for ``after='prep/grey'``; ``name``
        bare or qualified by that level); the step that read ``after`` now reads the new one, and the level's output
        (``outputs:`` / ``result:``) moves to it when ``after`` was the tail.

        After a member of an op list (``stream.ops[1]``, :data:`OP_LISTS`), or with no ``after`` and ``into`` naming
        the list (``stream.ops``, for "at the end"): a new MEMBER, written in the list's own style — its own
        ``- !class:…`` line in a block list, ``, !class:…`` inside a one-line ``[…]``; an empty ``ops: []`` under a
        block marker becomes a block list, and a list the marker does not spell is added. A member is named by its
        position (``name`` does not apply), and the later members' positions and groups follow them.

        The host card and the root are never an anchor (the user's rule, 2026-10-05): ``after`` naming one counts as
        none. A class whose node kind is not an op's (:data:`_STEP_KINDS`, as the DOCUMENT derives it — the catalogue
        lists 35 classes as values the document derives as ops, ``FilterOp`` among them) has no place after a step or in
        a list: it is a card of its own, :meth:`add_node` with ``wire`` — ``after``, ``into`` and ``name`` placing ops
        only — and inside a subgraph it is refused (:data:`CARD_INSIDE_A_SUBGRAPH`). An op's ``wire`` is its place.
        """
        derivation = self._derivation()
        if after is not None and (derivation.model.node(after).kind == "host" or after == derivation.contract):
            after = None
        cls = _resolve(class_path)
        kind = class_kind(cls) if cls is not None else None
        if kind == "runnable":
            member = self._op_member(after) if after is not None else None
            target = member[0] if member is not None else (into if after is None else None)
            if target is not None and derivation.model.sequence(target) is not None:
                return self._add_member(after, into, class_path, params)
        if kind is not None and kind not in _STEP_KINDS:
            if after is not None and SEPARATOR in after:
                raise ValueError(CARD_INSIDE_A_SUBGRAPH.format(article=_a(kind), kind=kind))
            return self.add_node(class_path, params, wire=wire)
        if after is None or self._op_member(after) is not None:
            return self._add_member(after, into, class_path, params)
        if into is not None:
            raise ValueError(
                f"{after!r} is not a member of {into} — name one of its members, or none to add at its end"
            )
        if not name:
            raise ValueError(f"a new flow step needs a name — after {after!r}, it has none")
        model = derivation.model
        anchor = model.node(after)
        level, after_local = self._level_of_step(anchor, derivation)
        local = self._local_name(name, level, after)
        qualified = level.prefix + local
        if qualified in model.all_names():
            raise ValueError(f"{qualified!r} is already a node (the nodes are: {self._level_model(level).names()})")
        edits = _Edits()
        body = [f"op: !class:{class_path} {spell_mapping(params)}", f"from: {after_local}"]
        self._insert_step(edits, level, after_local, local, body)
        self._commit(edits.texts(), f"add_step {qualified!r} after {after!r}", anchor.loc)
        return qualified

    @_structural
    def remove_step(self, name: str) -> None:
        """Remove a step of any level; what read it now reads what it read from, and the level's output moves
        to that step when the removed one was it. A member of an op list (``stream.ops[1]``) is taken out of its
        list, the later members' positions and groups following them; the last one leaves ``ops: []``."""
        if self._op_member(name) is not None:
            self._remove_member(name)
            return
        derivation = self._derivation()
        node = derivation.model.node(name)
        if node.kind == "host":
            raise ValueError(HOST_NOT_A_NODE.format(name=name))
        if self._is_card(node, derivation):
            self._remove_card(node, derivation)
            return
        level, local = self._level_of_step(node, derivation)
        step = level.step(name)
        text = level.text
        self._refuse_one_line(level, "remove a step")
        found = text.pair(level.steps, local)
        assert found is not None
        changes: List[Edit] = [text.remove_pair_edit(*found)]
        upstream = level.local(step.source) if step.source is not None else None
        for other in text.keys(level.steps):
            if other == local:
                continue
            value = text.pair(level.steps, other)
            assert value is not None
            if not isinstance(value[1], yaml.MappingNode):
                continue
            reads = text.pair(value[1], "from")
            if reads is not None and isinstance(reads[1], yaml.ScalarNode) and reads[1].value == local:
                if upstream is not None:
                    changes.append(text.replace_scalar_edit(reads[1], upstream))
                else:
                    changes.append(text.drop_pair_edit(value[1], "from"))
        edits = _Edits()
        edits.add(level.key, text, changes)
        if level.flow.outputs == name:
            if upstream is None:
                if level.name:
                    raise ValueError(
                        f"{name!r} is the only step of the subgraph {level.name!r} — nothing would be left for it to "
                        f"return; remove {level.name!r} instead"
                    )
                raise ValueError(f"{name!r} is the only step of the flow — nothing would be left to output")
            self._result_edit(edits, level, local, upstream)
        self._commit(edits.texts(), f"remove_step {name!r}", node.loc)

    @_structural
    def remove_steps(self, names: Sequence[str]) -> None:
        """Remove several steps as ONE edit — all of them or none, and one undo entry (Cut, Delete of a
        selection). A step inside a subgraph that is removed too goes with it; the rest are removed last
        first, in document order, each by the :meth:`remove_step` rule, and a refusal of any restores
        everything, unwritten (measured before, one request per step: a Select-all + Delete inside a
        subgraph removed ``scaled``, then refused ``grey`` — half applied)."""
        if not names:
            raise ValueError("remove needs at least one node")
        model = self._derivation().model
        for name in names:
            model.node(name)  # an unknown one is a KeyError naming the nodes, before anything changes
        chosen = list(dict.fromkeys(names))
        removed = [name for name in chosen if not any(name.startswith(other + SEPARATOR) for other in chosen)]
        order = model.all_names()
        with self._one_edit():
            for name in sorted(removed, key=order.index, reverse=True):
                self.remove_step(name)

    @staticmethod
    def _is_card(node: Node, derivation: Derivation) -> bool:
        """Is ``node`` a CARD of the main level — a top-level key (``stream_2``) or a card written in another card's
        slot (``runnable.sink``) — rather than a flow step, a list member or anything inside a subgraph?"""
        if SEPARATOR in node.name or "[" in node.name or node.kind in ("boundary", "host"):
            return False
        steps = [step.name for step in derivation.flow.steps] if derivation.flow is not None else []
        return node.name not in steps

    def _remove_card(self, node: Node, derivation: Derivation) -> None:
        """:meth:`remove_step` for a CARD (:meth:`_is_card`; the user's request 2026-12-03 — before, Delete refused a
        card the editor had added: "'stream_2' is not a flow step"): a top-level key's lines go, or a card written in a
        slot leaves that slot; every ``!ref:`` that reads the whole card goes with it — its pair, or its list item —
        so what read it is left unwired, its required input open (allowed). Refused, changing nothing: the graph's
        root, a card of another file, and a card a text reads another way (``"${ref:<card>}"`` inside a value,
        ``_ref_: <card>``) — that line is the person's to change first. (confluid reads no key of a card, so nothing
        reads one in part.)"""
        name = node.name
        if node.source_file and Path(node.source_file).resolve() != self.path.resolve():
            raise ValueError(f"{name} comes from {node.source_file}; remove it in that file")
        if derivation.contract is not None and name == _head(derivation.contract):
            raise ValueError(
                f"{name} is the graph's root — it says what the graph takes and gives; it can't be removed"
            )
        text = YamlText(self.text)
        root = text.root
        if not isinstance(root, yaml.MappingNode) or not node.loc:
            raise ValueError(f"{name!r} has no location in the document — it cannot be removed")
        _file, line, col = _split_loc(node.loc)
        marker = text.node_at(line, col)
        edits: List[Edit] = []
        held = _holder_of(root, marker)
        if held is None:  # pragma: no cover - a card the model names is a value of some mapping
            raise ValueError(f"{node.loc}: {name} is not a value of a mapping — remove it in the text")
        mapping, key = held
        edits.append(
            text.drop_pair_edit(mapping, key) if mapping is not root else text.remove_pair_edit(*_pair_of(root, key))
        )
        tag = f"!ref:{name}"
        for parent, place, value in _with_parents(root):
            spelled = str(value.tag)
            where = f"{self.path.resolve()}:{value.start_mark.line + 1}:{value.start_mark.column + 1}"
            if isinstance(value, yaml.ScalarNode) and not spelled.startswith("!") and f"${{ref:{name}}}" in value.value:
                raise ValueError(f"{where} reads {name} inside its text — change that line first, then remove {name}")
            if isinstance(parent, yaml.MappingNode) and isinstance(place, str) and place == _REF_KEY:
                if any(scalar.value == name for scalar in _scalars(value)):
                    raise ValueError(f"{where} names {name} — change that line first, then remove {name}")
            if spelled != tag or _inside(value, marker):
                continue
            if isinstance(parent, yaml.MappingNode) and isinstance(place, str):
                edits.append(text.drop_pair_edit(parent, place))
            elif isinstance(parent, yaml.SequenceNode) and isinstance(place, int):
                edits.append(self._drop_item_edit(text, parent, place))
        if derivation.sides is not None:
            for each in given_lines(derivation.sides.given):
                if each.read_from == name and not each.entry:
                    edits.extend(unwire_edits(text, each.name))
        allow = []
        for wire in derivation.model.wires:
            if wire.source == name and wire.kind in ("ref", "delivered", "list"):
                taker = derivation.model.node(wire.target)
                socket = taker.input(wire.target_socket)
                if socket is not None and socket.required:
                    allow.append(_unwired(taker, socket))
        self._commit({self.path.resolve(): text.apply(edits)}, f"remove {name}", node.loc, allow=allow)

    def _drop_item_edit(self, text: YamlText, sequence: yaml.SequenceNode, index: int) -> Edit:
        """The edit taking item ``index`` out of ``sequence``: its lines in a block list (from its ``-``), its text and
        ONE separating comma in a flow list."""
        items = sequence.value
        item = items[index]
        if not sequence.flow_style:
            return (
                text.line_start(self._dash_line(text, item)),
                text.line_start(text.item_stop_line(sequence, index)),
                "",
            )
        if index > 0:
            return (items[index - 1].end_mark.index, item.end_mark.index, "")
        if len(items) > 1:
            return (item.start_mark.index, items[1].start_mark.index, "")
        return (item.start_mark.index, item.end_mark.index, "")

    @_structural
    def rename_node(self, old: str, new: str) -> None:
        """Rename a node in ONE operation: its key, every ``from:`` / ``merge_from:`` / ``bind:`` / ``!ref:`` /
        ``outputs:`` that names it, its sidecar entry and every group that lists it.

        A node inside a subgraph is renamed on its own level only (``prep/grey`` → ``prep/mono``, or the bare
        ``mono``): its subgraph's ``steps:`` and ``result:`` change and nothing else, and a new name on
        another level is refused. A step name is scoped to its steps mapping, so renaming an outer ``grey``
        leaves a subgraph's inner ``from: grey`` alone. Renaming a subgraph renames every ``prep/…`` position
        and group member with it."""
        derivation = self._derivation()
        model = derivation.model
        node = model.node(old)
        level_name, _sep, local = old.rpartition(SEPARATOR)
        head, sep, new_local = new.rpartition(SEPARATOR)
        if sep and head != level_name:
            where = f"'{level_name}{SEPARATOR}<name>' or a bare name" if level_name else "a name without '/'"
            at = f"{node.loc}: " if node.loc else ""
            raise ValueError(f"{at}{old} can only be renamed on its own level — {where}, not {new!r}")
        qualified = f"{level_name}{SEPARATOR}{new_local}" if level_name else new_local
        if qualified in model.all_names():
            shown = model.names() if not level_name else model.inside_of(level_name).names()
            raise ValueError(f"{qualified!r} is already a node (the nodes are: {shown})")
        if node.kind == "host":
            raise ValueError(HOST_NOT_A_NODE.format(name=old))
        if node.kind == "boundary":
            raise ValueError(f"{old} is the boundary of the subgraph {level_name!r}, not a node of the document")
        if "[" in local:
            raise ValueError(f"{old} is a list member, named by its position — move it instead")
        if "." in local:
            raise ValueError(f"{old} is nested and named by the slot it fills — rename the slot's owner instead")
        if not level_name:
            if node.source_file and Path(node.source_file).resolve() != self.path.resolve():
                raise ValueError(f"{old} comes from {node.source_file}; rename it in that file")
            changes = {self.path.resolve(): YamlText(self.text).rename(old, new_local)}
        else:
            level = self._level(level_name, derivation)
            edits = _Edits()
            edits.add(level.key, level.text, level.text.step_rename_edits(level.steps, local, new_local))
            self._result_edit(edits, level, local, new_local)
            changes = edits.texts()
        self._commit(changes, f"rename {old!r} to {qualified!r}", node.loc, rename=(old, qualified))
        self._renamed(old, qualified)

    # -- subgraphs ---------------------------------------------------------------------------

    @_structural
    def convert_to_subgraph(self, nodes: Sequence[str], name: str) -> str:
        """Make CONSECUTIVE steps of one level (or consecutive members of one ``ops`` list) one subgraph step,
        as ONE edit; answer its node name.

        The moved steps keep their own lines and comments (re-indented); ``result:`` is the last of them. The
        first one's ``from:`` / ``merge_from:`` move to the subgraph step (inside, it reads what the subgraph
        receives), and every outer reference to the last one names the subgraph. Refused, naming the step:
        an outer step reading a selected step other than the last (it would move out of its reach), and a
        selected step reading a step left outside (a step inside reads only the inside). List members are
        named by position, so ``name`` does not apply to them; their steps are named after their classes.
        """
        if not nodes:
            raise ValueError("convert to subgraph needs at least one node")
        derivation = self._derivation()
        model = derivation.model
        for each in nodes:
            model.node(each)
        levels = {each.rpartition(SEPARATOR)[0] for each in nodes}
        if len(levels) > 1:
            first = nodes[0]
            other = next(each for each in nodes if each.rpartition(SEPARATOR)[0] != first.rpartition(SEPARATOR)[0])
            raise ValueError(
                f"the nodes to convert must be steps of ONE level — {first!r} and {other!r} are on different levels"
            )
        level_name = levels.pop()
        members = [each for each in nodes if _LIST_MEMBER.match(each.rpartition(SEPARATOR)[2])]
        if members and not level_name:
            if len(members) != len(nodes):
                raise ValueError("convert to subgraph takes flow steps or list members, not both")
            return self._convert_members(nodes, derivation)
        return self._convert_steps(nodes, name, self._level(level_name, derivation), derivation)

    @_structural
    def extract_steps(self, node: str, target: Path) -> Path:
        """*Move to its own file*: the inline steps of the subgraph ``node`` become the steps file ``target``
        (held in the editor like every other change — Save writes it) and its ``steps:`` becomes
        ``{include: <target, relative to the file holding the subgraph>}``. One edit; the inner nodes keep
        their names, now located in the new file."""
        derivation = self._derivation()
        level = self._level(node, derivation)
        if level.included:
            raise ValueError(f"{node}'s steps are already in their own file ({level.key}) — nothing to move")
        if not target.name.endswith(STEPS_SUFFIX):
            raise ValueError(f"a steps file is named *{STEPS_SUFFIX} — got {target.name}")
        if not target.parent.is_dir():
            raise KeyError(f"no directory {target.parent} — the steps file cannot be written there")
        key = target.resolve()
        if key in self._texts or target.exists():
            raise ValueError(f"{target} already exists — choose another file")
        assert level.marker is not None
        steps_pair = level.result_text.pair(level.marker, "steps")
        assert steps_pair is not None
        steps_key, steps_value = steps_pair
        assert isinstance(steps_value, yaml.MappingNode)  # _level found a steps mapping there
        replacement = spell_mapping({_INCLUDE: os.path.relpath(key, level.result_key.parent)})
        text = level.result_text
        if steps_value.flow_style:
            edit: Edit = (steps_value.start_mark.index, steps_value.end_mark.index, replacement)
        else:
            column = (
                int(steps_value.value[0][0].start_mark.column) if steps_value.value else steps_key.start_mark.column
            )
            stop = text.line_start(_own_stop_line(text, text.pair_stop_line(steps_key, steps_value), column))
            edit = (steps_key.end_mark.index, stop, f": {replacement}\n")
        changes = {level.result_key: text.apply([edit]), key: self._steps_text(level)}
        self._commit(changes, f"move the steps of {node!r} to {target}", derivation.model.node(node).loc)
        return target

    @_structural
    def include_steps(self, after: str, target: Path, name: Optional[str] = None) -> str:
        """*Insert steps file*: a new subgraph step after ``after`` (on its level) whose ``steps:`` is
        ``{include: <target, relative to the file the step is written in>}``; named ``name``, else after the
        file (made unique with ``_2`` …). Answers its node name."""
        derivation = self._derivation()
        model = derivation.model
        anchor = model.node(after)
        level, after_local = self._level_of_step(anchor, derivation)
        key = target.resolve()
        if key not in self._texts and not target.is_file():
            raise KeyError(f"no file {target}")
        stem = target.name[: -len(STEPS_SUFFIX)] if target.name.endswith(STEPS_SUFFIX) else target.stem
        local = self._fresh_step_name(level, name, stem)
        body = [
            f"op: !class:{SUBGRAPH_CLASS}",
            f"  steps: {spell_mapping({_INCLUDE: os.path.relpath(key, level.key.parent)})}",
            f"from: {after_local}",
        ]
        edits = _Edits()
        self._insert_step(edits, level, after_local, local, body)
        self._commit(edits.texts(), f"insert the steps file {target} after {after!r}", anchor.loc)
        return level.prefix + local

    @_structural
    def insert_steps(self, after: str, steps_text: str, base: str) -> str:
        """A COPY of ``steps_text`` (a steps file's text: a template) as a new subgraph step after ``after``,
        named after ``base`` (made unique with ``_2`` …), ``result:`` its last step. Nothing links back.

        The paste rule applies to the copy: a step reading a step the text does not hold reads the one before
        it, and the first one reads what the subgraph receives (its ``from:`` is dropped) — a template saved
        from flow steps still names a step of the graph it came from."""
        try:
            parsed = YamlText(steps_text)
            root = parsed.root
        except yaml.YAMLError as exc:
            raise ValueError(f"the steps are not YAML: {' '.join(str(exc).split())}") from None
        keys = parsed.keys(root) if isinstance(root, yaml.MappingNode) else []
        if not keys:
            raise ValueError(f"{base!r} holds no steps")
        if _INCLUDE in keys:
            raise ValueError(f"{base!r} includes another file — insert that file with Insert steps file… instead")
        rewired: List[Edit] = []
        assert isinstance(root, yaml.MappingNode)
        for position, key in enumerate(keys):
            found = parsed.pair(root, key)
            assert found is not None
            value = found[1]
            reads = parsed.pair(value, "from") if isinstance(value, yaml.MappingNode) else None
            if reads is None or not isinstance(reads[1], yaml.ScalarNode) or reads[1].value in keys:
                continue
            assert isinstance(value, yaml.MappingNode)
            if position:
                rewired.append(parsed.replace_scalar_edit(reads[1], keys[position - 1]))
            else:
                rewired.append(parsed.drop_pair_edit(value, "from"))
        copied = dedent(parsed.apply(rewired), int(root.start_mark.column))
        derivation = self._derivation()
        anchor = derivation.model.node(after)
        level, after_local = self._level_of_step(anchor, derivation)
        local = self._fresh_step_name(level, None, base)
        body = [
            f"op: !class:{SUBGRAPH_CLASS}",
            "  steps:",
            *indent_lines(copied, "    "),
            f"  result: {keys[-1]}",
            f"from: {after_local}",
        ]
        edits = _Edits()
        self._insert_step(edits, level, after_local, local, body)
        self._commit(edits.texts(), f"insert {base!r} after {after!r}", anchor.loc)
        return level.prefix + local

    @_structural
    def replace_text(self, text: str) -> None:
        """Make ``text`` the main file's text: checked as a whole, refused (nothing changes) when it gains a
        problem over the current text. Nothing is written."""
        self._refuse_locked({self.path.resolve(): text})
        candidate: Texts = {**self._texts, self.path.resolve(): text}
        before = self.check()
        derivation = derive(self.path, candidate, self._settings_in(candidate))
        after = check(derivation, self.path)
        gained = _gained(before, after)
        if gained:
            raise ValueError("; ".join(problem.message for problem in gained))
        self._texts = candidate
        self._cache = (self._key(), derivation, after)
        self._derived(derivation)

    # -- the clipboard -----------------------------------------------------------------------

    def copy_text(self, nodes: Sequence[str]) -> Tuple[str, ClipKind]:
        """The YAML text of ``nodes``, as the clipboard holds it, in document order.

        Flow steps give a steps mapping — each step's own lines (the comments below it travel with it,
        the ``pair_stop_line`` rule) dedented to the left edge; list members (``stream.ops[1]``) give a
        block sequence the same way. Nothing else is copied, and the two never mix. The steps of a
        subgraph's inside copy the same way (``prep/grey`` gives ``grey:`` …); the nodes are of ONE level.
        A copied subgraph whose steps are ``{include: <file>}`` carries that file's steps INLINE
        (:meth:`_inline_includes`): a copy is a full, independent copy of the block.
        """
        if not nodes:
            raise ValueError("copy needs at least one node")
        derivation = self._derivation()
        model = derivation.model
        for name in nodes:
            model.node(name)
        levels = [name.rpartition(SEPARATOR)[0] for name in nodes]
        if len(set(levels)) > 1:
            other = next(name for name, level in zip(nodes, levels) if level != levels[0])
            raise ValueError(f"copy takes the nodes of ONE level — {nodes[0]!r} and {other!r} are on different levels")
        if levels[0]:
            level = self._level(levels[0], derivation)
            others = [name for name in nodes if name not in level.step_names()]
            if others:
                raise ValueError(f"{others[0]!r} is not a flow step or a list member — only those can be copied")
            block = self._steps_block(level.text, level.steps, [level.local(name) for name in nodes])
            return self._inline_includes(block, level.key.parent), "steps"
        steps = [step.name for step in derivation.flow.steps] if derivation.flow is not None else []
        step_names = [name for name in nodes if name in steps]
        members = [name for name in nodes if name not in steps and _LIST_MEMBER.match(name)]
        others = [name for name in nodes if name not in step_names and name not in members]
        if others:
            raise ValueError(f"{others[0]!r} is not a flow step or a list member — only those can be copied")
        if step_names and members:
            raise ValueError("copy takes flow steps or list members, not both")
        text = YamlText(self.text)
        if step_names:
            for name in step_names:
                self._flow_step_in_main(model.node(name), derivation)
            flow_node = text.path("flow")
            assert isinstance(flow_node, yaml.MappingNode)
            return self._inline_includes(self._steps_block(text, flow_node, step_names), self._folder), "steps"
        pieces: List[Tuple[int, str]] = []
        for name in members:
            sequence, index = self._list_of(text, name, derivation)
            item = sequence.value[index]
            # the member's own lines — the comments written for it above, never the next member's (what Cut removes)
            block = text.lines(self._member_start(text, sequence, index), self._member_stop(text, sequence, index))
            column = int(sequence.start_mark.column)
            pieces.append((int(item.start_mark.index), dedent(block, column)))
        return self._inline_includes("".join(piece for _at, piece in sorted(pieces)), self._folder), "ops"

    @_structural
    def paste_text(self, clip: str, after: str) -> List[str]:
        """Insert the clipboard ``clip`` after the node ``after`` as ONE edit; answer the new nodes' names.

        Flow steps land as a chain after ``after``: a taken name gets the next free ``_2`` suffix and every
        reference AMONG the pasted steps follows it; a pasted step reading a step that was NOT pasted reads
        the one before it in the paste instead (the first one reads ``after``); the step that read
        ``after`` now reads the last pasted one, and the output moves to it when ``after`` was the tail —
        the :meth:`add_step` rule. List members are inserted after the member ``after`` in its list.
        """
        try:
            pasted = YamlText(clip)
            root = pasted.root
        except yaml.YAMLError as exc:
            raise ValueError(f"the pasted text is not YAML: {' '.join(str(exc).split())}") from None
        derivation = self._derivation()
        anchor = derivation.model.node(after)
        if isinstance(root, yaml.MappingNode):
            return self._paste_steps(pasted, root, anchor, derivation)
        if isinstance(root, yaml.SequenceNode):
            return self._paste_members(pasted, root, anchor, derivation)
        shown = "nothing" if root is None else f"a single value ({' '.join(clip.split())[:60]!r})"
        raise ValueError(f"the pasted text is not flow steps or a list — it is {shown}")

    def template_text(self, nodes: Sequence[str]) -> str:
        """The steps a template saves from ``nodes``: ONE subgraph step gives its INNER steps (its own lines,
        or the text of the file its ``steps:`` includes); flow steps give themselves (:meth:`copy_text`)."""
        if len(nodes) == 1:
            inner = self._subgraph_steps(nodes[0])
            if inner is not None:
                return inner
        text, kind = self.copy_text(nodes)
        if kind != "steps":
            raise ValueError(f"a template holds flow steps — {nodes[0]!r} is a list member")
        return text

    @staticmethod
    def _refuse_unwritable(keys: Iterable[Path]) -> None:
        """Refuse a save BEFORE it writes anything when the disk will not take one of ``keys``, in the words a failed
        write gives (``<path> cannot be written: Permission denied``, ``… No such file or directory``). A save writes
        several files, and a refusal changes nothing: measured before (2026-09-30), a Save whose new steps file sat in
        a read-only folder wrote the graph first, then refused — leaving a graph on disk that includes a file that is
        not there (a fresh ``confluid.load`` of it: ``ConfigFileNotFoundError``)."""
        for key in keys:
            reason = _unwritable(key)
            if reason is not None:
                raise ValueError(f"{key} cannot be written: {os.strerror(reason)}")

    @staticmethod
    def _write(key: Path, text: str, named: bool = False) -> None:
        """Write one file, refused in words naming it when the disk says no (``<path> cannot be written: No such file
        or directory``) — never a bare ``OSError`` (measured before: a Save into a folder moved away was an HTML 500).

        A graph's SETTINGS file whose text holds nothing (every setting reset, :meth:`Graph.reset_settings`) is
        REMOVED instead: no file is what "no setting changed" is on disk, for the editor and for a host reading the
        folder alike.
        """
        try:
            if not text.strip() and is_settings_file(key) and not named:
                key.unlink(missing_ok=True)
                return
            key.write_text(text)
        except OSError as exc:
            raise ValueError(f"{key} cannot be written: {exc.strerror or exc}") from None

    @staticmethod
    def _steps_block(text: YamlText, steps_node: yaml.MappingNode, names: Sequence[str]) -> str:
        """The lines of the steps ``names`` of one steps mapping, in document order, dedented to column 0."""
        pieces: List[str] = []
        for key in text.keys(steps_node):
            if key not in names:
                continue
            found = text.pair(steps_node, key)
            assert found is not None
            key_node, value_node = found
            block = text.lines(int(key_node.start_mark.line), text.pair_stop_line(key_node, value_node))
            pieces.append(dedent(block, int(key_node.start_mark.column)))
        return "".join(pieces)

    def _inline_includes(self, text: str, base_dir: Path) -> str:
        """``text`` with every subgraph whose ``steps:`` is ``{include: <file>}`` given that file's steps INLINE —
        its lines and comments, re-indented under ``steps:`` — read from ``base_dir`` (the folder of the file
        the text came from); an include inside the inlined steps is read from THAT file's folder, recursively.

        Why: DESIGN §0.3.1 — Copy pastes a full, independent copy of a block; sharing one steps file is what
        *Insert steps file…* is for. Measured before: a copied ``steps: {include: prep.steps.yaml}`` pasted
        into a graph in another folder bound silently to THAT folder's ``prep.steps.yaml``, and in the same
        graph editing the copy edited the original's file. A comment after the braces stays on the
        ``steps:`` line; the file's own comments come along."""
        try:
            parsed = YamlText(text)
            nodes = parsed.nodes()
        except yaml.YAMLError:
            return text
        edits: List[Edit] = []
        for node in nodes:
            if not isinstance(node, yaml.MappingNode) or not is_subgraph_marker(node):
                continue
            found = parsed.pair(node, "steps")
            if found is None or not isinstance(found[1], yaml.MappingNode) or parsed.keys(found[1]) != [_INCLUDE]:
                continue
            steps_key, steps_node = found
            assert isinstance(steps_node, yaml.MappingNode)  # checked just above, on found[1]
            entry = parsed.pair(steps_node, _INCLUDE)
            assert entry is not None
            entries = entry[1].value if isinstance(entry[1], yaml.SequenceNode) else [entry[1]]
            if node.flow_style:
                raise ValueError(
                    f"a copied subgraph written on one line ({{…}}) includes {spell(str(entries[0].value))} — spell "
                    "it as a block mapping to copy it"
                )
            inner = ""
            for item in entries:
                target = self._include_target(str(item.value), base_dir)
                if target.resolve() not in self._texts and not target.is_file():
                    raise ValueError(f"the steps file {item.value!r} does not exist (looked for {target})")
                inner += self._inline_includes(self._text_of(target.resolve()), target.parent)
            indent = " " * (int(steps_key.start_mark.column) + 2)
            body = "".join(line + "\n" for line in indent_lines(inner, indent))
            next_line = parsed.line_start(int(steps_key.start_mark.line) + 1)
            if steps_node.flow_style:  # `steps: {include: x}   # a comment` — the comment stays on the steps: line
                tail = parsed.text[steps_node.end_mark.index : next_line].rstrip("\n")
                edits.append((int(steps_key.end_mark.index), next_line, f":{tail}\n{body}"))
            else:  # `steps:` then `include: x` on a line of its own
                head = parsed.text[steps_key.end_mark.index : next_line].rstrip("\n")
                stop = parsed.line_start(int(entries[-1].end_mark.line) + 1)
                edits.append((int(steps_key.end_mark.index), stop, f"{head}\n{body}"))
        return parsed.apply(edits)

    def _list_of(self, text: YamlText, name: str, derivation: Derivation) -> Tuple[yaml.SequenceNode, int]:
        """The BLOCK sequence of the main text holding the list member ``name``, and its index there."""
        node = derivation.model.node(name)
        match = _LIST_MEMBER.match(name)
        if match is None:
            raise ValueError(f"{name!r} is not a list member")
        if node.source_file and Path(node.source_file).resolve() != self.path.resolve():
            raise ValueError(f"{name!r} comes from {node.source_file}; edit that list there")
        owner_path, index = match.group("owner"), int(match.group("index"))
        owner, dot, slot = owner_path.rpartition(".")
        container: Optional[yaml.Node] = text.root
        if dot:
            owner_loc = derivation.model.node(owner).loc
            if not owner_loc:
                raise ValueError(f"{owner!r} has no location in the document — its list cannot be edited")
            container = text.node_at(*_split_loc(owner_loc)[1:])
        else:
            slot = owner_path
        found = text.pair(container, slot) if isinstance(container, yaml.MappingNode) else None
        if found is None or not isinstance(found[1], yaml.SequenceNode):
            raise ValueError(f"{owner_path} is not a list the document spells in block form")
        sequence = found[1]
        if sequence.flow_style:
            raise ValueError(
                f"{owner_path} is written on one line ([…]) — spell it as a block list (one '- ' item per line) "
                "to copy from it or paste into it"
            )
        return sequence, index

    def _paste_steps(self, pasted: YamlText, root: yaml.MappingNode, anchor: Node, derivation: Derivation) -> List[str]:
        """Flow steps after ``anchor`` on ITS level — the top ``flow:`` or a subgraph's ``steps:`` (the paste
        rules in :meth:`paste_text`); answers the pasted nodes' (qualified) names."""
        try:
            level, after = self._level_of_step(anchor, derivation)
        except ValueError as exc:
            raise ValueError(f"the clipboard holds flow steps; {exc}") from None
        originals = pasted.keys(root)
        if not originals:
            raise ValueError("the pasted text holds no steps")
        if _INCLUDE in originals:
            raise ValueError("the pasted text holds an include: — paste the steps it includes instead")
        taken = {level.local(name) for name in self._level_model(level).names()}
        used = taken | set(originals)
        renames: Dict[str, str] = {}
        for name in originals:
            if name in taken:
                renames[name] = _free_step_name(name, used)
                used.add(renames[name])
        new_names = [renames.get(name, name) for name in originals]
        edits: List[Edit] = []
        for old, new in renames.items():
            edits.extend(pasted.rename_edits(old, new, flow_key=None))
        for position, name in enumerate(originals):
            found = pasted.pair(root, name)
            assert found is not None
            reads = pasted.pair(found[1], "from") if isinstance(found[1], yaml.MappingNode) else None
            if reads is not None and isinstance(reads[1], yaml.ScalarNode) and reads[1].value not in originals:
                chained = new_names[position - 1] if position else after
                edits.append(pasted.replace_scalar_edit(reads[1], chained))
        respelled = dedent(pasted.apply(edits), int(root.start_mark.column))
        self._refuse_one_line(level, "paste into it")
        text = level.text
        found_anchor = text.pair(level.steps, after)
        assert found_anchor is not None
        key_node, value_node = found_anchor
        lines = indent_lines(respelled, " " * int(key_node.start_mark.column))
        out = _Edits()
        out.add(level.key, text, [text.insert_lines_edit(text.pair_stop_line(key_node, value_node), lines)])
        self._reroute(out, level, after, new_names[-1])
        self._commit(out.texts(), f"paste after {anchor.name!r}", anchor.loc)
        return [level.prefix + name for name in new_names]

    def _paste_members(
        self, pasted: YamlText, root: yaml.SequenceNode, anchor: Node, derivation: Derivation
    ) -> List[str]:
        if _LIST_MEMBER.match(anchor.name) is None:
            raise ValueError(
                f"the clipboard holds list members; {anchor.name!r} is not a list member — paste them after one"
            )
        if root.flow_style:
            raise ValueError("the pasted list is written on one line ([…]) — paste a block list, one '- ' per item")
        if not root.value:
            raise ValueError("the pasted list holds no members")
        text = YamlText(self.text)
        sequence, index = self._list_of(text, anchor.name, derivation)
        # after the member's own lines, above the comments written for the member after it (:meth:`_member_start`)
        stop = self._member_stop(text, sequence, index)
        lines = indent_lines(dedent(pasted.text, int(root.start_mark.column)), " " * int(sequence.start_mark.column))
        owner = anchor.name[: anchor.name.rindex("[")]
        new_names = [f"{owner}[{index + 1 + offset}]" for offset in range(len(root.value))]
        shift: MemberShift = (owner, index + 1, len(root.value))
        self._commit(
            {self.path.resolve(): text.apply([text.insert_lines_edit(stop, lines)])},
            f"paste after {anchor.name!r}",
            anchor.loc,
            members=shift,
        )
        return new_names

    # -- op lists: members added and removed -----------------------------------------------------

    def _op_member(self, name: str) -> Optional[Tuple[str, int]]:
        """``(the list, the index)`` when ``name`` is a member of an op list — ``stream.ops[1]`` → ``("stream.ops",
        1)``, also inside a subgraph (``prep/pipe.transforms[0]``) — or of a sequence (``runnable.steps[2]``,
        :class:`RunnableList`), else ``None``. The list must be a SLOT of a node (``<node>.ops``): a top-level ``ops:``
        key is a list of the document, not of a Stream."""
        match = _LIST_MEMBER.match(name)
        if match is None:
            return None
        owner_path = match.group("owner")
        owner, dot, slot = owner_path.rpartition(".")
        if not dot or not owner or SEPARATOR in slot:
            return None
        if slot not in OP_LISTS and self._derivation().model.sequence(owner_path) is None:
            return None
        return owner_path, int(match.group("index"))

    def _op_list(
        self, owner_path: str, derivation: Derivation, *, create: bool
    ) -> Tuple[YamlText, yaml.MappingNode, yaml.ScalarNode, yaml.SequenceNode]:
        """The main text (with the list added when ``create`` and the marker spells none), the marker owning the op
        list ``owner_path`` (``stream.ops``), its key and the list — refused, naming why, when that is not an op list
        of a node the main file spells, or not a list."""
        owner, dot, slot = owner_path.rpartition(".")
        if not dot or not owner or (slot not in OP_LISTS and derivation.model.sequence(owner_path) is None):
            lists = ", ".join(f"'<node>.{each}'" for each in OP_LISTS)
            raise ValueError(
                f"{owner_path!r} is not an op list — a class is added to the ops of a Stream or the transforms of a "
                f"Pipeline ({lists})"
            )
        node = derivation.model.node(owner)
        sequence = derivation.model.sequence(owner_path)
        if sequence is None and not any(socket.name.startswith(f"{slot}[") for socket in node.inputs):
            raise ValueError(f"{owner} ({node.class_path or node.kind}) takes no {slot} list")
        if node.source_file and Path(node.source_file).resolve() != self.path.resolve():
            raise ValueError(f"{owner_path} comes from {node.source_file}; edit that list there")
        if not node.loc:
            raise ValueError(f"{owner!r} has no location in the document — its list cannot be edited")
        _file, line, col = _split_loc(node.loc)
        text = YamlText(self.text)
        marker = text.node_at(line, col)
        empty_box = any(box.name == owner_path and not box.members for box in derivation.model.streams)
        if create and ((sequence is not None and not sequence.members) or empty_box):
            text = self._open_for_steps(text, marker, slot)
            marker = text.node_at(line, col)
        found = text.pair(marker, slot) if isinstance(marker, yaml.MappingNode) else None
        if found is None and create:
            text = YamlText(text.set_kwarg(line, col, slot, []))
            marker = text.node_at(line, col)
            found = text.pair(marker, slot) if isinstance(marker, yaml.MappingNode) else None
        if found is None:
            raise ValueError(f"{node.loc}: {owner} spells no {slot} list")
        key, value = found
        if not isinstance(value, yaml.SequenceNode):
            raise ValueError(
                f"{_at(self.path.resolve(), value)}: {owner_path} is not a list the document spells — write it as a "
                f"list ({slot}: []) to add to it"
            )
        assert isinstance(marker, yaml.MappingNode)
        if value.flow_style and value.start_mark.line != value.end_mark.line:
            raise ValueError(
                f"{_at(self.path.resolve(), value)}: {owner_path} is written in brackets over several lines — spell "
                "it as a block list (one '- ' item per line) to add to it or remove from it"
            )
        return text, marker, key, value

    @staticmethod
    def _open_for_steps(text: YamlText, marker: yaml.Node, slot: str) -> YamlText:
        """The text made ready for the FIRST member of a sequence (:data:`RUNNABLE_LISTS`): a holder written on one line
        in braces (``sequence: !class:…Sequence {title: t}``, as a card added from the sidebar is) becomes a block
        mapping — each pair as written, one per line, then ``steps: []`` when it spells none — so its steps are a
        block list, one runnable per line, not a line growing to the right; a ``steps:`` holding nothing becomes
        ``steps: []``. Anything else is left as it is."""
        if isinstance(marker, yaml.MappingNode) and marker.flow_style:
            if marker.start_mark.line != marker.end_mark.line:
                return text
            brace = text.text.index("{", marker.start_mark.index)
            if brace >= marker.end_mark.index:
                return text
            line_start = text.line_start(int(marker.start_mark.line))
            first = text.text[line_start:]
            content = len(first) - len(first.lstrip(" -"))  # a list item's keys line up under its value
            indent = " " * (content if first.lstrip(" ").startswith("-") else content + 2)
            pairs = [text.text[key.start_mark.index : value.end_mark.index] for key, value in marker.value]
            if not any(key.value == slot for key, _value in marker.value):
                pairs.append(f"{slot}: []")
            rest = text.text[marker.end_mark.index :]
            stop = rest.find("\n")
            tail = (rest if stop < 0 else rest[:stop]).rstrip()  # a comment after the braces stays on the holder's line
            head = text.text[:brace].rstrip(" ")
            block = (tail if tail.strip() else "") + "".join(f"\n{indent}{pair}" for pair in pairs)
            end = marker.end_mark.index + (len(rest) if stop < 0 else stop)
            return YamlText(head + block + text.text[end:])
        if isinstance(marker, yaml.MappingNode):
            found = text.pair(marker, slot)
            if found is not None:
                key, value = found
                if isinstance(value, yaml.ScalarNode) and value.tag == "tag:yaml.org,2002:null" and value.value == "":
                    return YamlText(text.apply([text.replace_value_edit(key, value, "[]")]))
        return text

    @staticmethod
    def _dash_line(text: YamlText, item: yaml.Node) -> int:
        """The line of a block list item's ``-`` — the item's own line, or the line above when the ``-`` stands
        alone there (``-`` then the value on the next line)."""
        line = int(item.start_mark.line)
        lines = text.text.splitlines()
        if line > 0 and not lines[line].lstrip().startswith("-") and lines[line - 1].strip() == "-":
            return line - 1
        return line

    def _member_start(self, text: YamlText, sequence: yaml.SequenceNode, index: int) -> int:
        """The first line of the member ``index`` of a block list: its ``-`` line with the comment lines written
        directly above it, at the ``-``'s column — a comment on its own line above a member is about THAT member, so
        it goes when the member goes, moves when it is cut and pasted, and a member inserted before it goes above it.
        Measured before: removing ``ConvertMode`` also took the ``# then the mask`` line of the member below it, and a
        member added after ``ConvertMode`` landed between that comment and its member. The comments above the FIRST
        member are the list's (written under its key) and stay with the list."""
        dash = self._dash_line(text, sequence.value[index])
        if index == 0:
            return dash
        lines = text.text.splitlines()
        column = int(sequence.start_mark.column)
        start = dash
        while start > 0:
            above = lines[start - 1]
            if not above.lstrip().startswith("#") or len(above) - len(above.lstrip()) != column:
                break
            start -= 1
        return start

    def _member_stop(self, text: YamlText, sequence: yaml.SequenceNode, index: int) -> int:
        """The first line after the member ``index`` of a block list: where the next member starts
        (:meth:`_member_start` — above the comments written for it); for the last one,
        :meth:`YamlText.item_stop_line` moved up past the blank lines and the comments written LEFT of the
        list's ``-`` that end it (such a comment is about the line after the list, and stays with it)."""
        if index + 1 < len(sequence.value):
            return self._member_start(text, sequence, index + 1)
        stop = text.item_stop_line(sequence, index)
        column = int(sequence.start_mark.column)
        lines = text.text.splitlines()
        first = int(sequence.value[index].start_mark.line)
        own = stop
        for line in range(min(stop, len(lines)) - 1, first, -1):
            stripped = lines[line].strip()
            if stripped and not (stripped.startswith("#") and len(lines[line]) - len(lines[line].lstrip()) < column):
                break
            own = line
        return own

    def _add_member(self, after: Optional[str], into: Optional[str], class_path: str, params: Dict[str, Any]) -> str:
        """:meth:`add_step` for an op list: the new member after the member ``after``, or at the end of ``into``."""
        derivation = self._derivation()
        if after is None:
            if into is None:
                raise ValueError(
                    "adding a class needs 'after' (the node to add it after) or 'list' (the op list to add it to the "
                    "end of, e.g. stream.ops)"
                )
            owner_path, position, loc = into, -1, ""
        else:
            anchor = derivation.model.node(after)
            member = self._op_member(after)
            assert member is not None  # add_step routes only members here
            owner_path, position, loc = member[0], member[1] + 1, anchor.loc
            if into is not None and into != owner_path:
                raise ValueError(f"{after!r} is a member of {owner_path}, not of {into}")
        self._refuse_misfit(owner_path, class_path, derivation)
        text, marker, key, sequence = self._op_list(owner_path, derivation, create=after is None)
        items = sequence.value
        position = len(items) if position < 0 else position
        spelled = f"!class:{class_path} {spell_mapping(params)}"
        edits: List[Edit]
        if not sequence.flow_style:
            at = position if position < len(items) else None
            line = (
                self._member_start(text, sequence, at)
                if at is not None
                else self._member_stop(text, sequence, len(items) - 1)
            )
            edits = [text.insert_lines_edit(line, [" " * int(sequence.start_mark.column) + "- " + spelled])]
        elif not items and not marker.flow_style:
            # `ops: []` under a block marker becomes a block list: the key keeps its line (and its comment)
            colon = text.text.index(":", key.end_mark.index)
            column = int(key.start_mark.column) + 2
            edits = [
                (colon + 1, sequence.end_mark.index, ""),
                text.insert_lines_edit(int(key.start_mark.line) + 1, [" " * column + "- " + spelled]),
            ]
        elif not items:
            edits = [(sequence.start_mark.index + 1, sequence.start_mark.index + 1, spelled)]
        else:
            end = items[position - 1].end_mark.index
            edits = [(end, end, f", {spelled}")]
        shift: MemberShift = (owner_path, position, 1)
        self._commit(
            {self.path.resolve(): text.apply(edits)},
            f"add {class_path} to {owner_path} at [{position}]",
            loc or derivation.model.node(owner_path.rpartition(".")[0]).loc,
            members=shift,
        )
        return f"{owner_path}[{position}]"

    @staticmethod
    def _refuse_misfit(owner_path: str, class_path: str, derivation: Derivation) -> None:
        """A sequence takes runnables and an op list takes ops: a class of the other kind is refused, naming both."""
        cls = _resolve(class_path)
        kind = class_kind(cls) if cls is not None else None
        runs = derivation.model.sequence(owner_path) is not None
        short = class_path.rsplit(".", 1)[-1]
        if runs and kind is not None and kind != "runnable":
            raise ValueError(
                f"{owner_path} is a sequence of runnables — {short} is {_a(kind)} {kind}; pick a runnable, or select "
                "a node outside the sequence"
            )
        if not runs and kind == "runnable":
            raise ValueError(f"{owner_path} is a list of ops — {short} is a runnable")

    @_structural
    def move_member(self, name: str, index: int) -> str:
        """Move the list member ``name`` (``runnable.steps[3]``) to place ``index`` of its list — its lines, with the
        comment lines written above it, cut and put in front of the member now at ``index`` (moving up) or after it
        (moving down); every other line stays byte for byte. ONE edit; answers its new name (``runnable.steps[1]``).
        :meth:`move_members` with one member."""
        return self.move_members([name], index)[0]

    @_structural
    def move_members(self, names: Sequence[str], index: int) -> List[str]:
        """Move several members of ONE list together (the cards dragged at once) so that, in their list order and
        side by side, the first of them is at place ``index`` of the list they make — the members left between them
        close up. Each member's lines move with the comment lines written above it (:meth:`_member_start`), every
        other line stays byte for byte. ONE edit; answers their new names, in list order. A member is named by its
        position, so the others take new names with them — and what the sidecar holds of each (a box's direction,
        connector sides, a place, its groups) moves with it (:meth:`_reorder_members`), an undo moving it back.

        Refused, unwritten: a node that is no list member, a member the list has not, members of two lists, a place
        the list has not, a list written on one line."""
        if not names:
            raise ValueError("no member to move — name one or more members of a list")
        derivation = self._derivation()
        places: List[Tuple[str, int]] = []
        for name in names:
            member = self._op_member(name)
            if member is None:
                raise ValueError(f"{name!r} is not a member of a list — only a list's members move")
            places.append(member)
        owners = sorted({owner for owner, _at in places})
        if len(owners) > 1:
            raise ValueError(
                f"{', '.join(names)} are members of {len(owners)} lists ({', '.join(owners)}) — members move together "
                "only within one list"
            )
        owner_path = owners[0]
        group = sorted({at for _owner, at in places})
        text, _marker, _key, sequence = self._op_list(owner_path, derivation, create=False)
        count = len(sequence.value)
        for name, (_owner, at) in zip(names, places):
            if at >= count:
                raise KeyError(f"no member {name!r}")
        if not 0 <= index <= count - len(group):
            if len(group) == 1:
                raise ValueError(f"{owner_path} has {count} members — [{index}] is no place in it")
            raise ValueError(
                f"{owner_path} has {count} members — {len(group)} moved together start at "
                f"[0] … [{count - len(group)}], not at [{index}]"
            )
        rest = [at for at in range(count) if at not in group]
        order = rest[:index] + group + rest[index:]
        moved = [f"{owner_path}[{index + offset}]" for offset in range(len(group))]
        if order == list(range(count)):
            return moved
        if sequence.flow_style:
            raise ValueError(
                f"{_at(self.path.resolve(), sequence)}: {owner_path} is written on one line ([…]) — spell it as a "
                "block list (one '- ' item per line) to move its members"
            )
        body = text.text if text.text.endswith("\n") else text.text + "\n"
        lines = body.splitlines(keepends=True)
        # the list's members are one run of lines: each starts where the one before it stops
        starts = [self._member_start(text, sequence, at) for at in range(count)]
        stops = [self._member_stop(text, sequence, at) for at in range(count)]
        blocks = [lines[starts[at] : stops[at]] for at in range(count)]
        moved_text = "".join(lines[: starts[0]] + [line for at in order for line in blocks[at]] + lines[stops[-1] :])
        node = derivation.model.node(names[0])
        what = repr(names[0]) if len(names) == 1 else f"{len(group)} members of {owner_path}"
        self._commit(
            {self.path.resolve(): moved_text}, f"move {what} to [{index}]", node.loc, order=(owner_path, tuple(order))
        )
        return moved

    def _remove_member(self, name: str) -> None:
        """:meth:`remove_step` for a member of an op list: its lines (or its text and one comma in a one-line
        ``[…]``) go; the last member of a block list leaves ``ops: []``."""
        derivation = self._derivation()
        node = derivation.model.node(name)
        member = self._op_member(name)
        assert member is not None
        owner_path, index = member
        text, _marker, key, sequence = self._op_list(owner_path, derivation, create=False)
        items = sequence.value
        if index >= len(items):  # pragma: no cover - the model names only the members the list has
            raise KeyError(f"no member {name!r}")
        edits: List[Edit]
        if sequence.flow_style:
            if index > 0:
                edits = [(items[index - 1].end_mark.index, items[index].end_mark.index, "")]
            elif len(items) > 1:
                edits = [(items[0].start_mark.index, items[1].start_mark.index, "")]
            else:
                edits = [(items[0].start_mark.index, items[0].end_mark.index, "")]
        else:
            start = text.line_start(self._member_start(text, sequence, index))
            edits = [(start, text.line_start(self._member_stop(text, sequence, index)), "")]
            if len(items) == 1:
                colon = text.text.index(":", key.end_mark.index)
                edits.append((colon + 1, colon + 1, " []"))
        shift: MemberShift = (owner_path, index + 1, -1)
        self._commit({self.path.resolve(): text.apply(edits)}, f"remove {name!r}", node.loc, members=shift)

    def _subgraph_steps(self, name: str) -> Optional[str]:
        """The inner steps text of the subgraph node ``name`` — its ``steps:`` lines dedented, or the text of
        the file(s) ``steps: {include: …}`` names — else ``None`` (not a subgraph).

        A top-level flow step is read off the TEXT, so a document whose included steps file is missing (it
        does not load, so it has no model) still names that file in the refusal; a node inside a subgraph, a
        list member or a subgraph in another op's slot (``maybe.op``) is found through the model's levels. An
        include inside the steps is written inline (:meth:`_inline_includes`): a template lives in another
        folder, where the include would name nothing."""
        if SEPARATOR in name or "." in name or _LIST_MEMBER.match(name):
            derivation = self._derivation()
            if derivation.model.node(name).kind != "subgraph":
                return None
            level = self._level(name, derivation)
            return self._inline_includes(self._steps_text(level), level.key.parent)
        text = YamlText(self.text)
        flow_node = text.path("flow")
        found = text.pair(flow_node, name) if isinstance(flow_node, yaml.MappingNode) else None
        if found is None:
            return None
        value = found[1]
        op = text.pair(value, "op") if isinstance(value, yaml.MappingNode) and not is_subgraph_marker(value) else None
        marker = op[1] if op is not None else value
        if not (isinstance(marker, yaml.MappingNode) and is_subgraph_marker(marker)):
            return None
        steps = text.pair(marker, "steps")
        if steps is None:
            return None
        steps_key, steps_node = steps
        if not isinstance(steps_node, yaml.MappingNode):
            return None
        if text.keys(steps_node) == [_INCLUDE]:
            include = text.pair(steps_node, _INCLUDE)
            assert include is not None
            entries = include[1].value if isinstance(include[1], yaml.SequenceNode) else [include[1]]
            return "".join(
                self._inline_includes(
                    self._included_text(str(entry.value)),
                    self._include_target(str(entry.value), self._folder).parent,
                )
                for entry in entries
            )
        if steps_node.flow_style:
            return self.text[steps_node.start_mark.index : steps_node.end_mark.index] + "\n"
        block = text.lines(int(steps_key.start_mark.line) + 1, text.pair_stop_line(steps_key, steps_node))
        first_key = steps_node.value[0][0] if steps_node.value else steps_key
        return self._inline_includes(dedent(block, int(first_key.start_mark.column)), self._folder)

    def _included_text(self, entry: str) -> str:
        """The text of an included file as the editor holds it (a pending edit wins over the disk, and a steps
        file moved there and not saved yet is found)."""
        found = self._include_target(entry, self._folder)
        key = found.resolve()
        if key in self._texts:
            return self._texts[key]
        if not found.is_file():
            raise ValueError(f"{self.path}: the steps file {entry!r} does not exist (looked for {found})")
        return self._text_of(key)

    def _text_of(self, key: Path) -> str:
        """The text of ``key`` as the editor holds it — its held text, else the disk's, read NOW.

        Reading never makes the editor HOLD a file: a read-only operation (Copy, Save as template, the level
        an edit looks at) would otherwise pin a copy the canvas then keeps showing and a trace keeps running,
        whatever a teammate wrote since (measured before: after a Copy, the canvas said ``mode L`` while the
        file said RGB). Only an edit that changes the file makes the editor hold it (:meth:`_commit`), with the
        text read here as its baseline."""
        if key in self._texts:
            return self._texts[key]
        with DISK_LOCK:
            text = key.read_text()
        self._read[key] = text
        return text

    def _flow_step_in_main(self, node: Node, derivation: Derivation) -> _Step:
        steps = [step.name for step in derivation.flow.steps] if derivation.flow is not None else []
        if node.name not in steps:
            raise ValueError(f"{node.name!r} is not a flow step (the steps are: {steps})")
        assert derivation.flow is not None
        if node.source_file and Path(node.source_file).resolve() != self.path.resolve():
            raise ValueError(f"{node.name!r} comes from {node.source_file}; edit the steps of that file there")
        return next(step for step in derivation.flow.steps if step.name == node.name)

    # -- levels: the steps mapping a node lives in ----------------------------------------------

    def _level(self, name: str, derivation: Derivation) -> _Level:
        """The level ``name`` names: ``""`` the top ``flow:``, else the subgraph node ``name`` — its ``steps:``
        mapping, found at the marker's own ``file:line:col``, or the root mapping of the steps file its
        ``steps: {include: …}`` names (that file's text is then held here like any edited file)."""
        if not name:
            if derivation.flow is None:
                raise ValueError(f"{self.path} has no flow: steps")
            main = self.path.resolve()
            text = YamlText(self.text)
            steps = text.path("flow")
            assert isinstance(steps, yaml.MappingNode)  # a derived flow came from a flow: mapping
            outputs = text.pair(text.root, "outputs") if isinstance(text.root, yaml.MappingNode) else None
            result = outputs[1] if outputs is not None and isinstance(outputs[1], yaml.ScalarNode) else None
            return _Level("", "", derivation.flow, main, text, steps, main, text, result, None, "the flow")
        node = derivation.model.node(name)
        if node.kind != "subgraph":
            raise ValueError(f"{name!r} is not a subgraph")
        file, line, col = _split_loc(node.loc)  # a subgraph node always comes from a located marker
        key = Path(file).resolve()
        text = YamlText(self._text_of(key))
        marker = text.node_at(line, col)
        found = text.pair(marker, "steps") if isinstance(marker, yaml.MappingNode) else None
        if found is None or not isinstance(found[1], yaml.MappingNode):
            raise ValueError(f"{name} spells no steps: mapping at {node.loc}")
        assert isinstance(marker, yaml.MappingNode)
        steps, steps_key, steps_text = found[1], key, text
        if text.keys(steps) == [_INCLUDE]:
            entry = text.pair(steps, _INCLUDE)
            assert entry is not None
            if not isinstance(entry[1], yaml.ScalarNode):
                raise ValueError(f"{name}'s steps come from several files ({node.loc}) — edit each file on its own")
            target = self._include_target(str(entry[1].value), key.parent)
            steps_key = target.resolve()
            if steps_key not in self._texts and not target.is_file():
                raise ValueError(f"{self.path}: the steps file {entry[1].value!r} does not exist (looked for {target})")
            steps_text = YamlText(self._text_of(steps_key))
            root = steps_text.root
            if not isinstance(root, yaml.MappingNode) or _INCLUDE in steps_text.keys(root):
                raise ValueError(f"{name}'s steps file {target} is not a plain steps mapping — edit it there")
            steps = root
        result_pair = text.pair(marker, "result")
        result = result_pair[1] if result_pair is not None and isinstance(result_pair[1], yaml.ScalarNode) else None
        flow = derivation.subflows[name]
        return _Level(
            name,
            name + SEPARATOR,
            flow,
            steps_key,
            steps_text,
            steps,
            key,
            text,
            result,
            marker,
            f"the subgraph {name!r}",
        )

    def _include_target(self, entry: str, base_dir: Path) -> Path:
        """The file an ``include:`` entry names, read from ``base_dir``: the file beside it when the disk or the
        editor has it (a steps file moved there and not saved yet counts), else confluid's own search."""
        beside = base_dir / Path(entry).expanduser()
        if beside.resolve() in self._texts or beside.is_file():
            return beside
        return resolve_config_path(entry, base_dir=base_dir)

    def _level_of_step(self, node: Node, derivation: Derivation) -> Tuple[_Level, str]:
        """The level the STEP ``node`` is a step of, and its name there (``prep/grey`` → prep's, ``grey``)."""
        level_name, _sep, local = node.name.rpartition(SEPARATOR)
        if not level_name:
            self._flow_step_in_main(node, derivation)
        else:
            flow = derivation.subflows.get(level_name)
            names = [step.name for step in flow.steps] if flow is not None else []
            if node.name not in names:
                loc = node.loc or derivation.model.node(level_name).loc  # a boundary has no line: its subgraph's
                at = f"{loc}: " if loc else ""
                raise ValueError(
                    f"{at}{node.name!r} is not a step of the subgraph {level_name!r} (the steps are: {names})"
                )
        return self._level(level_name, derivation), local

    def _level_model(self, level: _Level) -> Model:
        model = self.model
        return model if not level.name else model.inside_of(level.name)

    @staticmethod
    def _local_name(given: str, level: _Level, anchor: str) -> str:
        """A new step's name on ``level``, given bare (``mid``) or qualified by that level (``prep/mid``)."""
        head, sep, tail = given.rpartition(SEPARATOR)
        if not sep:
            return given
        if head == level.name:
            return tail
        spelled = f"{tail!r} or {level.prefix + tail!r}" if level.name else repr(tail)
        raise ValueError(f"{given!r} is not a name on the level of {anchor!r} — name it {spelled}")

    def _fresh_step_name(self, level: _Level, given: Optional[str], base: str) -> str:
        """A new step's name on ``level``: ``given`` when it is free (refused when taken), else ``base`` made a
        step name (:func:`_step_name_of`) and unique with ``_2`` …"""
        taken = {level.local(name) for name in self._level_model(level).names()}
        if given:
            local = _check_step_name(self._local_name(given, level, level.name or "the flow"))
            if local in taken:
                raise ValueError(f"a step named {local!r} is already there — choose another name")
            return local
        name = _step_name_of(base)
        return name if name not in taken else _free_step_name(name, taken)

    @staticmethod
    def _refuse_one_line(level: _Level, what: str) -> None:
        if level.steps.flow_style:
            raise ValueError(
                f"{_at(level.key, level.steps)}: the steps of {level.label} are written on one line ({{…}}) — spell "
                f"them as a block mapping, one step per line, to {what}"
            )

    def _insert_step(self, edits: _Edits, level: _Level, after: str, local: str, body: Sequence[str]) -> None:
        """Insert the step ``local`` (its lines under the key: ``body``, relative) after ``after`` on ``level``,
        and re-route what read ``after`` (:meth:`_reroute`)."""
        self._refuse_one_line(level, "add a step")
        text = level.text
        found = text.pair(level.steps, after)
        assert found is not None
        key_node, value_node = found
        indent = " " * key_node.start_mark.column
        lines = [f"{indent}{local}:", *(f"{indent}  {line}" if line else "" for line in body)]
        edits.add(level.key, text, [text.insert_lines_edit(text.pair_stop_line(key_node, value_node), lines)])
        self._reroute(edits, level, after, local)

    def _reroute(self, edits: _Edits, level: _Level, after: str, new: str) -> None:
        """The ``add_step`` rule for a step inserted after ``after``: the step that read ``after`` (its
        ``from:``) now reads ``new``, and the level's output moves to ``new`` when ``after`` was the tail."""
        text = level.text
        steps = text.keys(level.steps)
        position = steps.index(after)
        if position + 1 < len(steps):
            following = text.pair(level.steps, steps[position + 1])
            assert following is not None
            reads = text.pair(following[1], "from") if isinstance(following[1], yaml.MappingNode) else None
            if reads is not None and isinstance(reads[1], yaml.ScalarNode) and reads[1].value == after:
                edits.add(level.key, text, [text.replace_scalar_edit(reads[1], new)])
        else:
            self._result_edit(edits, level, after, new)

    @staticmethod
    def _result_edit(edits: _Edits, level: _Level, old: str, new: str) -> None:
        """Re-point the level's spelled output (``outputs:`` / ``result:``) from ``old`` to ``new``."""
        if level.result is not None and level.result.value == old:
            edits.add(level.result_key, level.result_text, [level.result_text.replace_scalar_edit(level.result, new)])

    def _steps_text(self, level: _Level) -> str:
        """A subgraph level's steps as a steps file holds them: the included file's text, else its inline
        ``steps:`` lines dedented (or the one-line mapping as written)."""
        if level.included:
            return level.text.text
        assert level.marker is not None
        text = level.result_text
        found = text.pair(level.marker, "steps")
        assert found is not None
        steps_key, steps_node = found
        assert isinstance(steps_node, yaml.MappingNode)  # _level found a steps mapping there
        if steps_node.flow_style:
            return text.text[steps_node.start_mark.index : steps_node.end_mark.index] + "\n"
        first_key = steps_node.value[0][0] if steps_node.value else steps_key
        column = int(first_key.start_mark.column)
        stop = _own_stop_line(text, text.pair_stop_line(steps_key, steps_node), column)
        return dedent(text.lines(int(steps_key.start_mark.line) + 1, stop), column)

    # -- convert to subgraph -----------------------------------------------------------------

    @staticmethod
    def _reads(step: _Step) -> List[Tuple[str, str, str, str]]:
        """What a step reads, as the document spells it: ``(key, step read, how it is written, attr)``."""
        reads: List[Tuple[str, str, str, str]] = []
        from_ = step.reserved.get("from")
        if from_ is not None:
            reads.append(("from", str(from_), f"from: {from_}", ""))
        merge = step.reserved.get("merge_from") or ()
        for ref in [merge] if isinstance(merge, str) else list(merge):
            reads.append(("merge_from", str(ref), f"merge_from: {ref}", ""))
        bind = step.reserved.get("bind")
        for param, ref in bind.items() if isinstance(bind, dict) else []:
            read, attr, _key = _split_bind(str(ref))
            reads.append(("bind", read, f"bind: {param}={ref}", attr))
        return reads

    @staticmethod
    def _read_at(level: _Level, reader: str, key: str) -> str:
        """``file:line:col: `` of the line where the step ``reader`` of ``level`` spells ``key`` (``from:``,
        ``merge_from:``, ``bind:``) — its key line when that is not found; ``""`` when the step is not there."""
        found = level.text.pair(level.steps, reader)
        if found is None:
            return ""
        node: yaml.Node = found[0]
        if isinstance(found[1], yaml.MappingNode):
            spelled = level.text.pair(found[1], key)
            if spelled is not None:
                node = spelled[0]
        return f"{_at(level.key, node)}: "

    def _convert_steps(self, nodes: Sequence[str], name: str, level: _Level, derivation: Derivation) -> str:
        order = level.step_names()
        strangers = [each for each in nodes if each not in order]
        if strangers:
            raise ValueError(f"{strangers[0]!r} is not a step of {level.label} (the steps are: {order})")
        for each in nodes:
            if level.text.pair(level.steps, level.local(each)) is None:
                raise ValueError(f"{each!r} comes from another file; edit the steps of that file there")
        indices = sorted({order.index(each) for each in nodes})
        span = order[indices[0] : indices[-1] + 1]
        if len(span) != len(indices):
            between = ", ".join(level.local(each) for each in span if each not in nodes)
            raise ValueError(
                f"{level.local(span[0])} and {level.local(span[-1])} are not consecutive steps — select the steps "
                f"between them too ({between})"
            )
        selected = [level.local(each) for each in span]
        first, last = selected[0], selected[-1]
        taken = {level.local(each) for each in self._level_model(level).names()} - set(selected)
        local = _check_step_name(self._local_name(name, level, span[0]))
        if local in taken:
            raise ValueError(f"a step named {local!r} is already there — choose another name")
        inside = set(selected)
        for step in level.flow.steps:
            reader = level.local(step.name)
            for key, read, shown, attr in self._reads(step):
                if reader not in inside and read in inside and read != last:
                    raise ValueError(
                        f"{self._read_at(level, reader, key)}{reader} reads {read} ({shown}), which would move inside "
                        f"the subgraph — select {reader} too, or leave {read} out"
                    )
                if reader not in inside and read == last and attr:
                    raise ValueError(
                        f"{self._read_at(level, reader, key)}{reader} reads {read}.{attr} ({shown}), a value of "
                        f"{read}, which would move inside the subgraph — a step outside a subgraph cannot read a "
                        f"value of a step inside it; leave {read} out"
                    )
                if reader in inside and read not in inside and not (reader == first and key != "bind"):
                    raise ValueError(
                        f"{self._read_at(level, reader, key)}{reader} reads {read} ({shown}), which would stay "
                        "outside the subgraph — a step inside a subgraph reads only the record the subgraph "
                        f"receives and the steps before it inside; select {read} too, or leave {reader} out"
                    )
        output = level.local(level.flow.outputs)
        if output in inside and output != last:
            key = "result" if level.name else "outputs"
            at = f"{_at(level.result_key, level.result)}: " if level.result is not None else ""
            raise ValueError(
                f"{at}{level.label} returns {output} ({key}: {output}), which would move inside the subgraph — make "
                f"{output} the last selected step, or leave it out"
            )
        self._refuse_one_line(level, "convert them")
        text = level.text
        first_pair, last_pair = text.pair(level.steps, first), text.pair(level.steps, last)
        assert first_pair is not None and last_pair is not None
        column = int(first_pair[0].start_mark.column)
        start = text.line_start(first_pair[0].start_mark.line)
        stop_line = _own_stop_line(text, text.pair_stop_line(*last_pair), column)
        stop = text.line_start(stop_line)
        moved: List[Edit] = []
        outer: List[str] = []
        head = first_pair[1]
        if isinstance(head, yaml.MappingNode):
            for key in ("from", "merge_from"):
                found = text.pair(head, key)
                if found is None:
                    continue
                if head.flow_style:  # `{op: x, from: a}`: the pair has no line of its own to move
                    moved.append(text.drop_pair_edit(head, key))
                    outer.append(f"{key}: {_spelled(found[1])}")
                    continue
                # its own lines, as written — a trailing comment, a block list and the comments in it
                key_node, value_node = found
                pair_start = text.line_start(key_node.start_mark.line)
                own = _own_stop_line(text, text.pair_stop_line(key_node, value_node), int(key_node.start_mark.column))
                pair_stop = text.line_start(min(own, stop_line))
                moved.append((pair_start, pair_stop, ""))
                outer.extend(dedent(text.text[pair_start:pair_stop], int(key_node.start_mark.column)).splitlines())
        block = text.text[start:stop]
        for edit_start, edit_stop, replacement in sorted(moved, reverse=True):
            block = block[: edit_start - start] + replacement + block[edit_stop - start :]
        body = block.splitlines()
        trailing = 0
        while body and not body[-1].strip():
            body.pop()
            trailing += 1
        indent = " " * column
        lines = [
            f"{indent}{local}:",
            f"{indent}  op: !class:{SUBGRAPH_CLASS}",
            f"{indent}    steps:",
            *indent_lines(dedent("".join(line + "\n" for line in body), column), indent + "      "),
            f"{indent}    result: {last}",
            *(f"{indent}  {line}" if line.strip() else "" for line in outer),
            *([""] * trailing),
        ]
        edits = _Edits()
        edits.add(level.key, text, [(start, stop, "".join(line + "\n" for line in lines))])
        if local != last:
            others = [key for key in text.keys(level.steps) if key not in inside]
            edits.add(level.key, text, text.reference_edits(level.steps, last, local, only=others))
            self._result_edit(edits, level, last, local)
        qualified = level.prefix + local
        loc = derivation.model.node(span[0]).loc
        self._commit(edits.texts(), f"convert {selected} to the subgraph {qualified!r}", loc)
        return qualified

    def _convert_members(self, nodes: Sequence[str], derivation: Derivation) -> str:
        """Consecutive members of ONE ``ops`` list become one member ``!class:…Subgraph``, whose steps are named
        after their classes (``convert_mode``, ``scale``, …) and hold each member's own lines as its ``op:``."""
        owners = {each[: each.rindex("[")] for each in nodes}
        if len(owners) > 1:
            raise ValueError(f"the members to convert must be of ONE list — {sorted(owners)} are several")
        owner = owners.pop()
        text = YamlText(self.text)
        found = [self._list_of(text, each, derivation) for each in nodes]
        sequence = found[0][0]
        indices = sorted({index for _sequence, index in found})
        missing = [f"{owner}[{index}]" for index in range(indices[0], indices[-1] + 1) if index not in indices]
        if missing:
            raise ValueError(
                f"{owner}[{indices[0]}] and {owner}[{indices[-1]}] are not consecutive members — select the members "
                f"between them too ({', '.join(missing)})"
            )
        first_item = sequence.value[indices[0]]
        column = int(first_item.start_mark.column)
        names: List[str] = []
        body: List[str] = []
        for index in indices:
            item = sequence.value[index]
            base = _snake(derivation.model.node(f"{owner}[{index}]").class_path)
            step = base if base not in names else _free_step_name(base, set(names))
            names.append(step)
            head = text.text[item.start_mark.index : text.line_start(item.start_mark.line + 1)].rstrip("\n")
            rest = dedent(text.lines(item.start_mark.line + 1, text.item_stop_line(sequence, index)), column)
            if str(item.tag or "").startswith("!"):
                body += [f"{step}:", f"  op: {head}", *indent_lines(rest, "    ")]
            else:  # a plain `_target_:` mapping: the whole item goes under `op:`
                body += [f"{step}:", "  op:", f"    {head}", *indent_lines(rest, "    ")]
        trailing = 0
        while body and not body[-1].strip():
            body.pop()
            trailing += 1
        start = text.line_start(first_item.start_mark.line)
        stop = text.line_start(text.item_stop_line(sequence, indices[-1]))
        dash = text.text[start : first_item.start_mark.index]
        indent = " " * column
        lines = [
            f"{dash}!class:{SUBGRAPH_CLASS}",
            f"{indent}steps:",
            *(f"{indent}  {line}" if line else "" for line in body),
            f"{indent}result: {names[-1]}",
            *([""] * trailing),
        ]
        new = f"{owner}[{indices[0]}]"
        loc = derivation.model.node(nodes[0]).loc
        shift: Optional[MemberShift] = (owner, indices[-1] + 1, 1 - len(indices)) if len(indices) > 1 else None
        self._commit(
            {self.path.resolve(): text.apply([(start, stop, "".join(line + "\n" for line in lines))])},
            f"convert {[f'{owner}[{index}]' for index in indices]} to one subgraph member",
            loc,
            members=shift,
        )
        return new

    def _commit(
        self,
        changes: Texts,
        what: str,
        loc: str,
        *,
        rename: Optional[Tuple[str, str]] = None,
        members: Optional[MemberShift] = None,
        order: Optional[MemberOrder] = None,
        allow: Collection[str] = (),
        verify: Optional[Callable[[Derivation], None]] = None,
    ) -> None:
        """Validate a candidate text, then make it the document's — or refuse it, unwritten.

        ``allow`` are problems the edit may gain because gaining them is what it is FOR, each at most once and compared
        without its location: removing a wire into a required input leaves exactly that input open (``contract.stream
        (Stream) is required and nothing is wired into it``), and nothing else — any other problem it gains still
        refuses it. ``verify`` reads the candidate's derivation and raises to refuse it (a wire edit checks that the
        wire it wrote is drawn exactly as it was drawn).

        A file this edit changes for the FIRST time (an included steps file) becomes held here, with the text
        it was read as (:meth:`_text_of`) as its saved baseline — and that text is what it held before every
        earlier edit too, so each older history entry gets it: undoing past this edit restores the file,
        rather than falling back to the disk, which a Save may have changed since (measured before: undo
        after Save showed the saved ``RGB``, and the next Save wrote it back)."""
        self._refuse_locked(changes)
        before = self.check()
        candidate: Texts = {**self._texts, **changes}
        derivation = derive(self.path, candidate, self._settings_in(candidate))
        after = check(derivation, self.path)
        gained = _gained(before, after)
        spare = Counter(_where_free(message) for message in allow)
        kept: List[Problem] = []
        for problem in gained:
            key = _where_free(problem.message)
            if spare[key] > 0:
                spare[key] -= 1
            else:
                kept.append(problem)
        if kept:
            where = f" at {loc}" if loc else ""
            raise ValueError(f"{what} refused{where}: " + "; ".join(problem.message for problem in kept))
        if verify is not None:
            verify(derivation)
        first_held = {key: self._read[key] for key in changes if key not in self._texts and key in self._read}
        shifts: Tuple[MemberShift, ...] = () if members is None else (members,)
        for shift in shifts:
            self._members_shifted(*shift)
        orders: Tuple[MemberOrder, ...] = () if order is None else (order,)
        for each in orders:
            self._members_reordered(*each)
        renames: Tuple[Tuple[str, str], ...] = () if rename is None else (rename,)
        self._accepted(
            self._texts, candidate, what, first_held=first_held, renames=renames, shifts=shifts, orders=orders
        )
        self._texts = candidate
        self._cache = (self._key(), derivation, after)
        self._derived(derivation)

    def _refuse_in_pipeline(self, named: Sequence[Any]) -> None:
        """Refuse an edit that names a node of a level read from a pipeline file (:attr:`Model.read_only`) — the
        arguments of the edit, a name each, or a list of names, or wire ends — FIRST, in the words that say why:
        :meth:`_refuse_locked` refuses the change it would make too, but after the edit's own checks, whose words are
        about the graph's own text."""
        if self.read_only:
            raise ValueError(f"{self.path.name} is read-only: {self.read_only}")
        names: List[str] = []
        for each in named:
            if isinstance(each, str):
                names.append(each)
            elif isinstance(each, (list, tuple)):
                names.extend(one for one in each if isinstance(one, str))
                ends = [getattr(one, end) for one in each for end in ("source", "target") if hasattr(one, end)]
                names.extend(str(end) for end in ends)
        model = self.model
        if not any(level.read_only for level in model.levels()):
            return
        for name in names:
            holder = model.holder(name)
            if holder is not None and holder.read_only:
                raise ValueError(
                    f"{name} is a step of the pipeline {holder.read_only}, used here as one step: its steps are "
                    "read-only here — change the step's settings, or the pipeline itself where it is kept"
                )

    def _refuse_locked(self, changes: Mapping[Path, str]) -> None:
        """Refuse every change of a READ-ONLY graph (:attr:`read_only`), every change of a file a ``PipelineFile``
        step reads (:attr:`Model.read_only`: its steps are changed in that file, never from a graph that uses it),
        and every change but the settings file's of a graph that offers its settings only
        (``app: {graph: settings-only}``, ``flow.settings.LOCKED``) — before anything is held."""
        if self.read_only:
            raise ValueError(f"{self.path.name} is read-only: {self.read_only}")
        read = {Path(level.read_only).resolve(): level.read_only for level in self.model.levels() if level.read_only}
        touched = sorted(read[key] for key in (Path(path).resolve() for path in changes) if key in read)
        if touched:
            raise ValueError(
                f"{touched[0]} is a pipeline this graph uses as one step: its steps are read-only here — change the "
                "step's settings, or the pipeline itself where it is kept"
            )
        if self.mode != SETTINGS_ONLY:
            return
        settings = self.settings_path.resolve()
        try:  # the line naming the settings file is the settings' own, never an edit of the graph
            naming = self._including(settings)
        except ValueError:
            naming = {}
        if any(
            key != settings and text != self._texts.get(key) and text != naming.get(key)
            for key, text in changes.items()
        ):
            raise ValueError(LOCKED.format(name=self.path.stem))


__all__ = [
    "ANY",
    "BOUNDARY_IN",
    "BOUNDARY_OUT",
    "CARD_INSIDE_A_SUBGRAPH",
    "CARD_IN_A_FLOW",
    "CARD_IS_AN_OP",
    "CARD_ONE_OBJECT",
    "CARD_WIRE_ENDS",
    "CLASS_KINDS",
    "ClipKind",
    "Graph",
    "HOST",
    "LIST_STR",
    "Model",
    "Node",
    "NodeKind",
    "OBJECT",
    "OP",
    "Param",
    "Problem",
    "RECORD",
    "Row",
    "SEPARATOR",
    "SINK",
    "SOURCE",
    "STEPS_SUFFIX",
    "STREAM",
    "SUBGRAPH_CLASS",
    "Socket",
    "SocketType",
    "WIRE_CHANGES_ORDER",
    "WIRE_ENTRY_ONLY",
    "WIRE_INSIDE_A_SUBGRAPH",
    "WIRE_IN_A_FLOW",
    "WIRE_NOT_YET",
    "WIRE_ONE_OBJECT",
    "Wire",
    "WireEnds",
    "WireKind",
    "check",
    "class_kind",
    "derive",
    "guesses",
]
