"""A graph's SETTINGS — the values a person changed, in a file of their own beside the graph.

A graph names the parameters a person tunes without the canvas in its ``app:`` block (``[Class, param]`` pairs, a field
on every node of the class, or ``[node, param]``, a field on that one named node). The values they change go into
``<graph>.settings.yaml`` beside the graph — never into the graph — one line each::

    flow.classify.op.line_db: 9.5        # a flow step, by its NAME (two nodes of one class are set apart)
    sink.output_dir: /data/out           # a top-level object, by its KEY
    AcfSlice.max_points: 512             # a node with no name (a member of an ops: list), by its CLASS —
                                         # only while that class is used by one node of the graph
    floor_db: -60.0                      # a parameter ONE node of the graph alone has — bare, confluid's own
                                         # spelling (its broadcast reaches that one node); a parameter two
                                         # nodes share is refused naming the full keys to write

The graph NAMES its settings file, in its own last line — confluid's ``include: <graph>.settings.yaml`` — so the graph
file alone is the whole document and plain confluid reads it with its settings: no host has to know where a graph's
settings are kept. Being the last line, a setting wins over what the graph spells (:func:`include_settings`;
:func:`write_settings` writes a settings file and that line together). A settings file a host keeps elsewhere — a
shipped graph's, in the host's own folder — is laid over the graph as a held, never-written document
``include: [<graph>, <settings>]`` (:func:`composed`). Nothing else is added to confluid: no second precedence rule,
no new spelling.

A setting that names none of the graph's settings is REFUSED where it is written (:func:`read_settings`) — confluid by
itself warns and ignores an unknown key, and measured before (2026-10-05) a misspelt ``line_dbb`` loaded with a warning
while the pane ran the graph's value. So is a ``flow:`` block (confluid merges it by moving the step to the END of the
flow, which breaks the schedule — measured: ``from: 'classify' does not name an EARLIER step``) and a class block that
two nodes with no name share.

A graph may offer its settings and nothing else: ``app: {graph: settings-only}`` (:data:`GraphMode`). The editor then
refuses every other edit (:data:`LOCKED`).

Which node a setting names is read off the graph itself (:func:`setting_nodes`): every ``!class:`` marker of the
document is one node, named as :class:`~recordstream.flow.trace.Tracer` names it — a step by its key, a member of a
list ``stream.ops[1]``, a nested marker by its path, a step inside a subgraph ``prep/grey``.

:func:`load_graph` is what a host runs; a visual editor reads and writes the settings file through the same functions.
"""

import inspect
import json
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

import confluid
import yaml
from confluid import marks
from confluid.fluid import Fluid, Reference, Target
from confluid.keys import is_include_key

from recordstream.exceptions import RecordstreamError
from recordstream.flow.classes import resolve_target
from recordstream.flow.steps import RESERVED_STEP_KEYS, SUBGRAPH_SEPARATOR
from recordstream.flow.yamltext import YamlText, spell
from recordstream.items import item_types
from recordstream.ops.contract import GraphContract
from recordstream.sides import split_parameter

#: The suffix of a graph's settings file: ``view_bte.yaml`` → ``view_bte.settings.yaml``.
SETTINGS_SUFFIX = ".settings.yaml"

#: What a graph lets a person change: everything (the default), or its settings alone.
GraphMode = Literal["editable", "settings-only"]
GRAPH_MODES: Tuple[str, ...] = get_args(GraphMode)
EDITABLE: GraphMode = "editable"
SETTINGS_ONLY: GraphMode = "settings-only"

#: The refusal of any edit of a settings-only graph that is not one of its settings.
LOCKED = "{name} offers its settings only — its graph is fixed where it is shipped"

#: The parameter a branch sets on a step (``requires: <flag>``): step wiring, never a setting.
GATE_PARAM = "requires"

_APP = "app"
_INPUTS = "inputs"
_MODE = "graph"
_FLOW = "flow"
_OP = "op"
#: ``<param>__lo`` / ``<param>__hi``: a range field written as its two halves, which an ``app:`` block may name — one
#: field, ``<param>``.
_RANGE_HALVES = ("__lo", "__hi")


class SettingsError(RecordstreamError, ValueError):
    """A settings file that cannot be applied to its graph — the message starts with its ``file:line:col``."""


class SettingNode(NamedTuple):
    """What the settings need of one node of a graph's drawing.

    Args:
        name: The node's name, in the drawing's one scheme (a step by its key, ``stream.ops[1]``, ``prep/grey``).
        class_path: Its dotted class path.
        params: Its constructor parameters, the gate a branch sets left out.
    """

    name: str
    class_path: str
    params: Tuple[str, ...]


class SettingField(NamedTuple):
    """One setting of a graph: a node's parameter, the key that names it in the settings file, and the ``app:`` entry
    that declares it.

    Args:
        node: The node's name; blank for a value at the top of the graph (``batch_size: 8``).
        param: The parameter (a range's two halves are one parameter).
        key: Its key in the settings file — ``flow.<step>.op.<param>``, ``<key>.<param>``, ``<Class>.<param>``, or a
            top-level value's own key.
        loc: The ``file:line:col`` of the entry that names it.
    """

    node: str
    param: str
    key: str
    loc: str


class Declared(NamedTuple):
    """A graph's settings, as its contract's ``takes`` block or its ``app:`` block declares them.

    Args:
        declared: Whether the graph has an ``app:`` block listing its inputs.
        mode: What the graph lets a person change (:data:`GraphMode`).
        fields: Every setting, in the block's order — one per node of a class the block names.
        unaddressable: A node's parameter the block names that NO setting can reach — two nodes with no name share its
            class, so a class line would set both — with why, in words.
        problems: ``(message, loc)`` of every entry that names nothing, and of a mode word the graph does not know.
        bare: Parameter name → the setting's key, for every setting whose parameter ONE node of the graph alone has:
            written bare (``floor_db: -60.0``), confluid's own broadcast of the key reaches exactly that node.
        ambiguous: Parameter name → why a bare line is refused, for a declared parameter two or more nodes have.
    """

    declared: bool
    mode: GraphMode
    fields: Tuple[SettingField, ...]
    unaddressable: Mapping[Tuple[str, str], str]
    problems: Tuple[Tuple[str, str], ...]
    bare: Mapping[str, str] = {}
    ambiguous: Mapping[str, str] = {}

    def field(self, node: str, param: str) -> Optional[SettingField]:
        """The setting of ``node.param``, or ``None`` when it is not one."""
        return next((field for field in self.fields if field.node == node and field.param == param), None)


def settings_path(graph: Path) -> Path:
    """The settings file of ``graph`` — beside it, under its name (``view_bte.yaml`` → ``view_bte.settings.yaml``)."""
    return Path(graph).with_suffix(SETTINGS_SUFFIX)


def graph_name(settings: Path) -> str:
    """The graph a settings file belongs to, by name (``view_bte.settings.yaml`` → ``view_bte``)."""
    name = Path(settings).name
    return name[: -len(SETTINGS_SUFFIX)] if name.endswith(SETTINGS_SUFFIX) else Path(settings).stem


def is_settings_file(path: Path) -> bool:
    """Whether ``path`` is a graph's settings file (never a graph of its own)."""
    return Path(path).name.endswith(SETTINGS_SUFFIX)


def _at(file: Path, node: yaml.Node) -> str:
    return f"{file}:{node.start_mark.line + 1}:{node.start_mark.column + 1}"


def _short(class_path: str) -> str:
    return class_path.rsplit(".", 1)[-1]


def _block_name(class_path: str) -> str:
    """The name confluid hands a class block to this class by — its registered name, else its own; the head of a
    settings line naming it by its class. A target that resolves to no class answers the last part of its path."""
    cls = resolve_target(class_path)
    if cls is None:
        return _short(class_path)
    return marks(cls).name or cls.__name__


def _field_param(param: str, known: Sequence[str]) -> Optional[str]:
    """The parameter an ``app:`` entry names among ``known``: itself, or ``<param>`` for one of a range's halves."""
    if param in known:
        return param
    for half in _RANGE_HALVES:
        if param.endswith(half) and param[: -len(half)] in known:
            return param[: -len(half)]
    return None


def _app_entry(entry: yaml.Node) -> Optional[Tuple[str, str]]:
    """``(class, param)`` of one ``app.inputs`` entry — a sequence of two scalars — else ``None``."""
    if not isinstance(entry, yaml.SequenceNode) or len(entry.value) != 2:
        return None
    first, second = entry.value
    if not isinstance(first, yaml.ScalarNode) or not isinstance(second, yaml.ScalarNode):
        return None
    return str(first.value), str(second.value)


class _Named(NamedTuple):
    """One parameter a graph names as a setting, where it is written."""

    loc: str
    #: The node or the class; blank for a value at the top of the graph.
    word: str
    param: str
    #: The entry as a refusal names it.
    spelled: str
    #: Whether a parameter that holds an object is passed over: a taken model may be one, and no form sets it.
    may_be_object: bool = False


def _is_contract(node: yaml.Node) -> bool:
    """Whether a node of the text is a :class:`GraphContract`, in either of confluid's spellings."""
    if not isinstance(node, yaml.MappingNode):
        return False
    target = YamlText.pair(node, "_target_")
    spelled = [node.tag, target[1].value if target is not None and isinstance(target[1], yaml.ScalarNode) else ""]
    return any(_short(str(one).rsplit(":", 1)[-1].split("(", 1)[0]) == GraphContract.__name__ for one in spelled)


def _taken_node(root: Optional[yaml.Node]) -> Optional[yaml.MappingNode]:
    """The ``takes`` block of the contract the text holds; ``None`` without one."""
    if not isinstance(root, yaml.MappingNode):
        return None
    for node in [root, *(value for _key, value in root.value)]:
        found = YamlText.pair(node, "takes") if _is_contract(node) and isinstance(node, yaml.MappingNode) else None
        if found is not None and isinstance(found[1], yaml.MappingNode):
            return found[1]
    return None


def _taken_settings(takes: yaml.MappingNode, file: Path) -> List[_Named]:
    """What a ``takes`` block names for a person to set, in the order a form shows it: the model, each method with its
    parameters, then the parameters. What is no name is left out: the contract itself refuses it, in its own words."""
    found: List[_Named] = []

    def take(node: Optional[yaml.Node], may_be_object: bool = False) -> None:
        if isinstance(node, yaml.SequenceNode):
            for one in node.value:
                take(one)
        elif isinstance(node, yaml.ScalarNode) and node.value:
            word, param = split_parameter(str(node.value))
            found.append(_Named(_at(file, node), word, param, str(node.value), may_be_object))

    def held(node: yaml.Node, key: str) -> Optional[yaml.Node]:
        pair = YamlText.pair(node, key) if isinstance(node, yaml.MappingNode) else None
        return pair[1] if pair is not None else None

    take(held(takes, "model"), True)
    methods = held(takes, "methods")
    for _name, method in methods.value if isinstance(methods, yaml.MappingNode) else ():
        take(held(method, "pick"))
        take(held(method, "parameters"))
    take(held(takes, "parameters"))
    return found


def graph_mode(text: str, file: Path) -> Tuple[GraphMode, Optional[Tuple[str, str]]]:
    """What the graph ``text`` lets a person change — its ``app: {graph: …}`` word, ``editable`` without one — and the
    located problem of a word that is not a :data:`GraphMode` (the graph is then ``editable``)."""
    try:
        word = YamlText(text).path(_APP, _MODE)
    except yaml.YAMLError:
        return EDITABLE, None
    if word is None:
        return EDITABLE, None
    if isinstance(word, yaml.ScalarNode) and word.value in GRAPH_MODES:
        return cast(GraphMode, word.value), None  # one of the Literal's own values, checked just above
    spelled = word.value if isinstance(word, yaml.ScalarNode) else "a block"
    loc = _at(file, word)
    return EDITABLE, (
        f"{loc}: graph: {spelled} is not what a graph lets a person change — one of: " f"{', '.join(GRAPH_MODES)}",
        loc,
    )


def declared_settings(text: str, file: Path, nodes: Sequence[SettingNode], *, gate: str) -> Declared:
    """The settings the graph ``text`` (the file ``file``) declares, resolved against its drawing's ``nodes``.

    Every ``app.inputs`` entry ``[Class, param]`` (the short or the dotted class name) gives one field per node of
    that class, in the block's order; ``[node, param]`` gives the one field of a NAMED node — a flow step, a top-level
    object — so two nodes of one class are given fields apart. ``<param>__lo`` / ``<param>__hi`` name ONE field. A
    field's key names its node: a flow step by its name (``flow.<step>.op``), a top-level object by its key, any other
    node by its class — the name confluid hands the class a block by, its registered name — while the class is that
    node's alone and that name holds no dot — else the node is :attr:`Declared.unaddressable`. An entry that is not a
    pair, names the gate a branch sets (``gate``), a word that is both a named node and a class, no node, or no
    parameter of its node or class is a located problem in words.

    A graph whose contract is written as ``takes`` / ``gives`` names them there and has no ``app.inputs``: its
    ``model``, each method's ``pick`` and ``parameters``, and ``parameters``, in that order, each ``<node or
    Class>.<param>`` or a bare key at the top of the graph. A model that is an object of the graph is no field.
    """
    mode, mode_problem = graph_mode(text, file)
    problems: List[Tuple[str, str]] = [mode_problem] if mode_problem is not None else []
    try:
        yaml_text = YamlText(text)
        inputs = yaml_text.path(_APP, _INPUTS)
        root = yaml_text.root
    except yaml.YAMLError:
        return Declared(False, mode, (), {}, tuple(problems))
    takes = _taken_node(root)
    taken = _taken_settings(takes, file) if takes is not None else []
    if not isinstance(inputs, yaml.SequenceNode) and not taken:
        return Declared(False, mode, (), {}, tuple(problems))
    listed_entries = inputs.value if isinstance(inputs, yaml.SequenceNode) else []
    if taken and listed_entries and inputs is not None:
        loc = _at(file, inputs)
        problems.append(
            (f"{loc}: the graph lists its settings twice, as app: inputs and in what its contract takes", loc)
        )
        listed_entries = []
    # The drawing names a top-level object by its key — a plain name; a nested one or a list member by a path.
    top: Set[str] = set(YamlText.keys(root)) if isinstance(root, yaml.MappingNode) else set()
    flow = yaml_text.path(_FLOW)
    steps: Set[str] = set()
    if isinstance(flow, yaml.MappingNode):
        steps = {
            key
            for key, value in ((k.value, v) for k, v in flow.value if isinstance(k, yaml.ScalarNode))
            if isinstance(value, yaml.MappingNode) and YamlText.pair(value, _OP) is not None
        }
    classed = [node for node in nodes if node.class_path]
    classes = ", ".join(sorted({_short(node.class_path) for node in classed})) or "none"
    users: Dict[str, List[str]] = {}
    for node in classed:
        users.setdefault(node.class_path, []).append(node.name)

    def by_name(node: SettingNode) -> Optional[str]:
        """The head of the node's key when the node is named — a flow step, a top-level object."""
        if node.name in steps:
            return f"{_FLOW}.{node.name}.{_OP}"
        if node.name in top and not any(mark in node.name for mark in ".[/"):
            return node.name
        return None

    def owner(node: SettingNode) -> Optional[str]:
        head = by_name(node)
        if head is not None:
            return head
        if len(users[node.class_path]) == 1 and "." not in _block_name(node.class_path):
            return _block_name(node.class_path)
        return None

    named_nodes = {node.name: node for node in classed if by_name(node) is not None}
    known_names = f"its named nodes are: {', '.join(sorted(named_nodes)) or 'none'}; its classes are: {classes}"
    fields: List[SettingField] = []
    unaddressable: Dict[Tuple[str, str], str] = {}

    def named_settings() -> Iterator[_Named]:  # read one by one, so the problems stand in the block's order
        yield from taken
        for entry in listed_entries:
            loc = _at(file, entry)
            pair = _app_entry(entry)
            if pair is None:
                problems.append((f"{loc}: an app input is a [node, param] or [Class, param] pair", loc))
                continue
            yield _Named(loc, *pair, f"[{pair[0]}, {pair[1]}]")

    what = "parameter" if taken else "app input"
    for loc, word, param, spelled, may_be_object in named_settings():
        if param == gate:
            problems.append(
                (f"{loc}: the {what} {spelled} is the gate a branch sets, not a setting — it is never a field", loc)
            )
            continue
        if not word:  # a value at the top of the graph: ``batch_size``, set by its own key
            is_object = any(node.name == param for node in classed)
            if param not in top:
                problems.append((f"{loc}: the {what} {spelled} is nothing at the top of this graph", loc))
            elif is_object and not may_be_object:
                problems.append((f"{loc}: the {what} {spelled} is an object of this graph, not a value", loc))
            elif not is_object and not any(field.key == param for field in fields):
                fields.append(SettingField("", param, param, loc))
            continue
        matched = [node for node in classed if word in (node.class_path, _short(node.class_path))]
        if word in named_nodes and matched:
            problems.append(
                (
                    f"{loc}: the {what} {spelled} names both the node {word} and the class {word} — give the "
                    "node another name",
                    loc,
                )
            )
            continue
        if word in named_nodes:
            matched = [named_nodes[word]]
        if not matched:
            problems.append((f"{loc}: the {what} {spelled} names no node of this graph ({known_names})", loc))
            continue
        known = matched[0].params
        field_param = _field_param(param, known)
        if field_param is None and may_be_object and param in _parameters(matched[0].class_path):
            continue
        if field_param is None:
            listed = ", ".join(sorted(known)) or "none"
            problems.append(
                (
                    f"{loc}: the {what} {spelled} names no parameter of {word} (its parameters are: {listed})",
                    loc,
                )
            )
            continue
        shared: List[str] = []
        for node in matched:
            if any(field.node == node.name and field.param == field_param for field in fields):
                continue  # the other half of a range, or the same pair twice: one field
            if (node.name, field_param) in unaddressable:
                continue
            head = owner(node)
            if head is None:
                sharing = users[node.class_path]
                registered = _block_name(node.class_path)
                if len(sharing) == 1:  # alone, yet no line reaches it: a dotted line head is read as nested keys
                    why = (
                        f"{_short(node.class_path)} is registered as {registered!r} — a settings line cannot name "
                        "a class by a dotted name; give its node a name (a flow step) to set it"
                    )
                else:
                    why = (
                        f"{_short(node.class_path)} is the class of {len(sharing)} nodes with no name "
                        f"({', '.join(sharing)})"
                        " — a setting cannot tell them apart; give them names (flow steps) to set each"
                    )
                unaddressable[(node.name, field_param)] = why
                shared.append(why)
                continue
            fields.append(SettingField(node.name, field_param, f"{head}.{field_param}", loc))
        if shared:
            problems.append((f"{loc}: the {what} {spelled} names {shared[0]}", loc))
    for field in [one for one in fields if not one.node]:
        sharing = [one.key for one in fields if one.node and one.param == field.param]
        if sharing:  # its line would be read as that node's bare one
            problems.append(
                (
                    f"{field.loc}: the parameter {field.key} is a value at the top of the graph and {sharing[0]} a "
                    f"parameter of the same name — a line {field.key}: could mean either, so name only one",
                    field.loc,
                )
            )
            fields.remove(field)
    # A parameter ONE node of the whole drawing has may be written bare: confluid broadcasts a bare key to every node
    # with that parameter, so the bare line is exact only then; shared by two or more, the full keys are the spelling.
    carriers: Dict[str, List[SettingNode]] = {}
    for node in classed:
        for param in node.params:
            carriers.setdefault(param, []).append(node)
    bare: Dict[str, str] = {}
    ambiguous: Dict[str, str] = {}
    for param, holders in carriers.items():
        keyed = [field for field in fields if field.param == param and field.node]
        named = [node for node in holders if (node.name, param) in unaddressable]
        if not keyed and not named:
            continue  # no app: entry names it: not a setting, bare or not
        if len(holders) == 1:
            if keyed:  # a node no key reaches (a class registered under a dotted name) gets no bare spelling either
                bare[param] = keyed[0].key
        else:
            names = ", ".join(node.name for node in holders)
            how = (
                f"write {' or '.join(field.key for field in keyed)}"
                if keyed
                else "give them names (flow steps) to set each"
            )
            ambiguous[param] = (
                f"{param} is a parameter of {len(holders)} nodes ({names}) — a bare line would set them all; {how}"
            )
    return Declared(True, mode, tuple(fields), unaddressable, tuple(problems), bare, ambiguous)


def _first_leaf(node: yaml.Node, path: List[str]) -> Tuple[List[str], Optional[yaml.Node]]:
    """The key path down to the first value of ``node`` that is not a mapping."""
    while isinstance(node, yaml.MappingNode) and node.value:
        key, node = node.value[0]
        path = [*path, str(key.value)]
    return path, node


def read_settings(
    text: str, file: Path, declared: Declared, graph: str
) -> Tuple[List[Tuple[SettingField, Any]], List[Tuple[str, str]]]:  # each value: what the line holds, any YAML value
    """The settings the text of ``file`` sets, each with its value — and ``(message, loc)`` of every line that is not
    one of ``graph``'s settings (:class:`Declared`).

    A line is ``<key>: value`` — or a block ``<Class>:`` / ``<key>:`` holding ``<param>: value`` lines, the same
    settings spelled as one block (confluid reads both alike). A key that is none of the graph's settings, a class that
    two nodes with no name share and a ``flow:`` block are refused where they are written. A text that does not parse
    answers nothing here: loading the two together reports it, in the settings file (:func:`load_graph`).
    """
    try:
        root = yaml.compose(text, Loader=yaml.SafeLoader)
        values = yaml.safe_load(text)
    except yaml.YAMLError:
        return [], []
    if root is None:
        return [], []
    if not isinstance(root, yaml.MappingNode) or not isinstance(values, dict):
        loc = _at(file, root)
        return [], [
            (
                f"{loc}: a settings file maps each setting to its value, one per line (flow.<step>.op.<param>: "
                "value)",
                loc,
            )
        ]
    by_key = {field.key: field for field in declared.fields}
    owners = {field.key.rsplit(".", 1)[0] for field in declared.fields if field.node}
    shared = {why.split(" ", 1)[0]: why for why in declared.unaddressable.values()}
    listed = ", ".join(sorted(by_key)) if by_key else "none — it has no app: block naming any"
    if declared.bare:
        listed += f" (a parameter one node alone has may be written bare: {', '.join(sorted(declared.bare))})"
    entries: List[Tuple[SettingField, Any]] = []
    problems: List[Tuple[str, str]] = []

    def take(key: str, key_node: yaml.Node, value: Any) -> None:  # value: what the line holds, any YAML value
        loc = _at(file, key_node)
        field = by_key.get(key)
        if field is None and key in declared.bare:
            field = by_key[declared.bare[key]]
        if field is not None:
            entries.append((field, value))
        elif key in declared.ambiguous:
            problems.append((f"{loc}: {declared.ambiguous[key]}", loc))
        elif key.count(".") == 1 and key.split(".")[0] in shared:
            problems.append((f"{loc}: {shared[key.split('.')[0]]}", loc))
        else:
            problems.append((f"{loc}: {key} is not a setting of {graph} — its settings are: {listed}", loc))

    for key_node, value_node in root.value:
        key = str(key_node.value)
        value = values.get(key_node.value)
        if key == _FLOW and isinstance(value_node, yaml.MappingNode):
            path, leaf = _first_leaf(value_node, [_FLOW])
            leaf_value: Any = yaml.safe_load(yaml.serialize(leaf)) if leaf is not None else None
            loc = _at(file, key_node)
            problems.append(
                (
                    f"{loc}: a flow: block moves its steps to the end of the flow — "
                    f"write each setting on a line of its own: {'.'.join(path)}: {spell(leaf_value)}",
                    loc,
                )
            )
            continue
        if (key in owners or key in shared) and isinstance(value_node, yaml.MappingNode) and isinstance(value, dict):
            for inner_node, _inner_value in value_node.value:
                take(f"{key}.{inner_node.value}", inner_node, value.get(inner_node.value))
            continue
        take(key, key_node, value)
    return entries, problems


def set_setting(text: str, field: SettingField, value: Any) -> str:  # value: a document value — a scalar or a list
    """The settings ``text`` with ``field`` set to ``value``: its own line replaced where the text has it (spelled as
    one line, or as a param of its owner's block), else appended as a line of its own. Every other line — comments
    included — stays as it was."""
    spelled = spell(value)
    owner, param = split_parameter(field.key)  # no owner: a value at the top of the graph, set by its own line
    yaml_text = YamlText(text)
    root = yaml_text.root if text.strip() else None
    if isinstance(root, yaml.MappingNode):
        found = YamlText.pair(root, field.key) or YamlText.pair(root, field.param)  # its full line, or its bare one
        if found is not None:
            return yaml_text.apply([yaml_text.replace_value_edit(found[0], found[1], spelled)])
        block = YamlText.pair(root, owner) if owner else None
        if block is not None and isinstance(block[1], yaml.MappingNode) and not block[1].flow_style:
            inner = YamlText.pair(block[1], param)
            if inner is not None:
                return yaml_text.apply([yaml_text.replace_value_edit(inner[0], inner[1], spelled)])
            return yaml_text.apply([yaml_text.append_pair_edit(block[1], param, spelled)])
    lead = "" if text == "" or text.endswith("\n") else "\n"
    return f"{text}{lead}{field.key}: {spelled}\n"


def composed(graph: Path, settings: Path) -> Tuple[Path, str]:
    """The document that is ``graph`` with ``settings`` over it — ``(path, text)``: confluid's ``include:`` of the two,
    in that order, so a setting wins over what the graph spells. HELD, never written: its path sits beside the settings
    (a hidden name), its text is handed to ``confluid.load(texts=…)``, and every location names the graph or the
    settings file, never it."""
    wrapper = Path(settings).parent / f".{graph_name(settings)}.composed.yaml"
    entries = ", ".join(json.dumps(str(Path(path).resolve())) for path in (graph, settings))
    return wrapper.resolve(), f"include: [{entries}]\n"


#: confluid's directive naming the files a document includes — how a graph names its settings file.
INCLUDE_KEY = "include"
#: The include a graph names its settings file in when it already holds an ``include:``: confluid reads every
#: ``include-<name>:`` key as an include, pasted where it stands, so no key is written twice.
SETTINGS_INCLUDE_KEY = "include-settings"


def _include_pairs(text: str) -> Tuple[YamlText, Optional[yaml.MappingNode], List[Tuple[yaml.ScalarNode, yaml.Node]]]:
    """The graph text parsed, its top mapping (``None`` for a text that holds none) and its top include pairs in their
    order — ``include:`` and every named ``include-<name>:``, each pasted where it stands (``confluid.keys``)."""
    parsed = YamlText(text)
    root = parsed.root if text.strip() else None
    if not isinstance(root, yaml.MappingNode):
        return parsed, None, []
    pairs = [
        (key, value) for key, value in root.value if isinstance(key, yaml.ScalarNode) and is_include_key(key.value)
    ]
    return parsed, root, pairs


def _named(value: yaml.Node) -> List[str]:
    """The file names an ``include:`` value spells: one name, or a list of them."""
    if isinstance(value, yaml.ScalarNode):
        return [str(value.value)]
    if isinstance(value, yaml.SequenceNode):
        return [str(item.value) for item in value.value if isinstance(item, yaml.ScalarNode)]
    return []


def included_settings(graph: Path, text: Optional[str] = None) -> Optional[Path]:
    """The settings file ``graph`` names in an include line of its own — the included file whose name ends in
    ``.settings.yaml``, resolved against the graph's folder — or ``None`` for a graph that includes none. Nothing is
    found by a naming rule: a settings file the graph does not include is no part of it.

    ``text`` is the graph's text when it is held (an editor's, not saved); else the file is read."""
    graph = Path(graph)
    try:
        _parsed, _root, pairs = _include_pairs(graph.read_text() if text is None else text)
    except yaml.YAMLError:  # a text plain YAML does not read (``sources: [!ref:own]``) names nothing; confluid says why
        return None
    for _key, value in reversed(pairs):
        for name in _named(value):
            if is_settings_file(Path(name)):
                return (graph.resolve().parent / Path(name).expanduser()).resolve()
    return None


def include_settings(text: str, graph: Path, settings: Path) -> str:
    """The graph ``text`` naming ``settings`` in an include line — ``text`` itself when it does already. The line is
    the graph's LAST top-level pair, so each setting wins over what the graph spells (confluid pastes an include at
    its line; position is its one precedence). A graph whose last pair is an include gets the settings added after
    the files it names; any other gets a line of its own appended: ``include: <name>``, or — for a graph that holds an
    include already, a base written first and overridden below it — the named ``include-settings: <name>``
    (:data:`SETTINGS_INCLUDE_KEY`, then ``include-settings-2`` … when that is taken), since a key is written once.
    The name is relative to the graph's folder.

    Raises:
        SettingsError: the text holds no top mapping."""
    graph = Path(graph)
    folder = graph.resolve().parent
    target = Path(settings).resolve()
    name = _name_from(folder, target)
    parsed, root, pairs = _include_pairs(text)
    if root is None:
        raise SettingsError(f"{graph}: holds no mapping to include {name} in")
    for _key, value in pairs:
        if any((folder / Path(item).expanduser()).resolve() == target for item in _named(value)):
            return text
    if pairs and root.value[-1][0] is pairs[-1][0]:
        key, value = pairs[-1]
        return parsed.apply([parsed.replace_value_edit(key, value, spell([*_named(value), name]))])
    taken = {key.value for key, _value in pairs}
    free = [INCLUDE_KEY, SETTINGS_INCLUDE_KEY, *(f"{SETTINGS_INCLUDE_KEY}-{n}" for n in range(2, len(taken) + 3))]
    key_name = next(candidate for candidate in free if candidate not in taken)
    lead = "" if text.endswith("\n") or not text else "\n"
    return f"{text}{lead}{key_name}: {spell(name)}\n"


def _name_from(folder: Path, file: Path) -> str:
    """How a graph in ``folder`` names ``file``: relative to its folder, else in full."""
    try:
        return str(file.relative_to(folder))
    except ValueError:
        return str(file)


def included_renamed(text: str, graph: Path, old: Path, new: Path) -> str:
    """The graph ``text`` naming ``new`` where an include line of it named ``old`` — what a graph copied or renamed
    together with its settings file needs, so it names its own. The line is ``include:`` or a named
    ``include-<name>:``, holding one name or a list, and stays written as it was. ``text`` itself for a graph that
    names no such file, and for a text plain YAML does not read."""
    folder = Path(graph).resolve().parent
    target = Path(old).resolve()
    try:
        parsed, _root, pairs = _include_pairs(text)
    except yaml.YAMLError:
        return text
    for key, value in pairs:
        names = _named(value)
        renamed = [
            _name_from(folder, Path(new).resolve()) if (folder / Path(name).expanduser()).resolve() == target else name
            for name in names
        ]
        if renamed != names:
            spelled = spell(renamed[0] if isinstance(value, yaml.ScalarNode) else renamed)
            return parsed.apply([parsed.replace_value_edit(key, value, spelled)])
    return text


def write_settings(graph: Path, text: str, settings: Optional[Path] = None) -> List[Path]:
    """Write the settings ``text`` of ``graph`` and make the graph include it (:func:`include_settings`), so the graph
    file alone is the whole document: ``settings`` is the file the graph includes, else ``<graph>.settings.yaml``
    beside it (where a new one is put). An empty text is written as an empty file — the graph names it. Answers the
    files written.

    Raises:
        SettingsError: the graph cannot name the file (:func:`include_settings`)."""
    graph = Path(graph)
    file = Path(settings) if settings is not None else (included_settings(graph) or settings_path(graph))
    graph_text = graph.read_text()
    including = include_settings(graph_text, graph, file)
    written = []
    if not file.is_file() or file.read_text() != text:
        file.write_text(text)
        written.append(file)
    if including != graph_text:
        graph.write_text(including)
        written.append(graph)
    return written


#: Top-level keys that are not nodes: the flow grammar, the loader's directives, a settings form.
_TOP_LEVEL_NOT_NODES = frozenset({"flow", "outputs", "app", "include", "import", "default_scopes", "scope_aliases"})


def _not_a_node(key: object) -> bool:
    """Whether the top-level ``key`` is one of the document's own words — never a node: the names above, and every
    named include (``include-<name>:``)."""
    return str(key) in _TOP_LEVEL_NOT_NODES or is_include_key(str(key))


#: Constructor parameters another node is WIRED into, by name — the engine grammar (``Stream.source`` / ``.ops``,
#: ``JointStream.streams``, ``ConcatSource.sources``, ``DatasetProcessor.stream`` / ``.sink``, ``Pipeline.transforms``,
#: ``RandomApply.op``). Their annotations are ``Any``-shaped on purpose, so the name is the only honest signal.
WIRED_SLOTS = frozenset({"source", "sources", "stream", "streams", "sink", "op", "ops", "transforms"})


def _holds_fluid(value: Any) -> bool:  # any document value
    if isinstance(value, Fluid):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_fluid(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_fluid(item) for item in value.values())
    return False


def _unwrap(annotation: Any) -> Any:  # any annotation form
    """``Annotated[X, …]`` → ``X``; ``Optional[X]`` → ``X``; anything else unchanged."""
    while hasattr(annotation, "__metadata__"):
        annotation = annotation.__origin__
    if get_origin(annotation) is Union:
        members = [member for member in get_args(annotation) if member is not type(None)]
        if len(members) == 1:
            return _unwrap(members[0])
    return annotation


def _is_configurable(cls: Any) -> bool:  # any annotation leaf: a class, or something that is not one
    try:
        return bool(marks(cls).configurable) or marks(cls).category is not None
    except Exception:
        return False


def _wired_by_annotation(annotation: Any) -> bool:  # any annotation form
    """Does the annotation alone say another node is wired in — an item, or a configurable class?"""
    plain = _unwrap(annotation)
    return isinstance(plain, type) and (issubclass(plain, item_types()) or _is_configurable(plain))


def _declared_sockets(cls: type) -> Optional[Dict[str, str]]:
    """The socket types a class DECLARES (``sockets = {"picture": "Image", "level": "number"}``): a wired slot and an
    ``@output`` by name, beside the engine grammar's slots; ``None`` when it declares none."""
    declared = getattr(cls, "sockets", None)
    return {str(name): str(kind) for name, kind in declared.items()} if isinstance(declared, dict) else None


def _signature(cls: type) -> List[inspect.Parameter]:
    try:
        parameters = list(inspect.signature(cls).parameters.values())
    except (TypeError, ValueError):
        return []
    return [p for p in parameters if p.name not in ("self", "cls") and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]


def _typed_params(cls: type, kwargs: Mapping[str, Any], wired: Sequence[str] = ()) -> Tuple[str, ...]:
    """The constructor parameters of ``cls`` a VALUE is typed into, in the constructor's order: every parameter but
    the ones another node is wired into — ``wired`` by rule, else by name (:data:`WIRED_SLOTS`), by the class's
    ``sockets`` — or, of a class that declares none, by annotation (an item or a configurable class) — or because the
    document puts a marker or a reference there — and but the step grammar's keys and the gate."""
    try:
        hints = get_type_hints(getattr(cls, "__init__"), include_extras=True)
    except Exception:
        hints = {}
    declared = _declared_sockets(cls)
    found: List[str] = []
    for parameter in _signature(cls):
        name = parameter.name
        value = kwargs.get(name)
        if name in RESERVED_STEP_KEYS or name == GATE_PARAM:
            continue
        if wired:
            if name in wired:
                continue
        elif (
            name in WIRED_SLOTS
            or (declared is not None and name in declared)
            or (declared is None and _wired_by_annotation(hints.get(name, parameter.annotation)))
            or isinstance(value, Fluid)
            or (isinstance(value, (list, tuple)) and any(isinstance(item, Fluid) for item in value))
        ):
            continue
        found.append(name)
    return tuple(found)


def _parameters(class_path: str) -> Tuple[str, ...]:
    """Every constructor parameter of the class at ``class_path``, wired ones too; none when it cannot be found."""
    cls = resolve_target(class_path)
    return tuple(parameter.name for parameter in _signature(cls)) if cls is not None else ()


class _Nodes:
    """One level of a graph's nodes — the document's top, or the inside of one subgraph (``prefix``: ``prep/``)."""

    def __init__(self, values: Mapping[str, Any], prefix: str = "") -> None:
        self.values = values
        self.prefix = prefix
        self.nodes: List[SettingNode] = []
        self.inside: List["_Nodes"] = []
        self.seen: Dict[int, SettingNode] = {}

    def every(self) -> List[SettingNode]:
        """This level's nodes, then each subgraph's inside, depth first."""
        return self.nodes + [node for inner in self.inside for node in inner.every()]

    def marker(self, name: str, marker: Target) -> None:
        """The node of one marker, then the nodes of the markers its values hold."""
        if id(marker) in self.seen:  # one object under a second name
            first = self.seen[id(marker)]
            self.nodes.append(SettingNode(name, first.class_path, first.params))
            return
        kwargs = {str(k): v for k, v in marker.kwargs.items() if str(k) not in RESERVED_STEP_KEYS}
        cls = resolve_target(marker.target)
        if cls is None:
            self.seen[id(marker)] = SettingNode(name, str(marker.target), ())
            self.nodes.append(self.seen[id(marker)])
            return
        class_path = f"{cls.__module__}.{cls.__qualname__}"
        if issubclass(cls, GraphContract):
            params = list(_typed_params(GraphContract, kwargs, ("delivered", "takes", "gives")))
            delivered = kwargs.get("delivered")
            for slot, value in delivered.items() if isinstance(delivered, dict) else ():
                # a slot delivered by a value written in place (``classes: [cat, dog]``) is set there
                if value is not None and not _holds_fluid(value) and str(slot) not in params:
                    params.append(str(slot))
            node = SettingNode(name, class_path, tuple(params))
        elif getattr(cls, "FLOW_SUBGRAPH", False) is True:
            node = SettingNode(name, class_path, _typed_params(cls, kwargs, ("steps",)))
        else:
            # ``stop: !ref:limit`` under a top-level ``limit: 3`` is that value: a parameter, never a wire
            read = {
                param
                for param, value in kwargs.items()
                if isinstance(value, Reference) and str(value.target) in self.values
            }
            kwargs = {param: (self.values[str(v.target)] if param in read else v) for param, v in kwargs.items()}
            node = SettingNode(name, class_path, _typed_params(cls, kwargs))
        self.seen[id(marker)] = node
        self.nodes.append(node)
        if getattr(cls, "FLOW_SUBGRAPH", False) is True and not issubclass(cls, GraphContract):
            inner = _Nodes(self.values, prefix=name + SUBGRAPH_SEPARATOR)
            steps = kwargs.get("steps")
            inner.flow(steps if isinstance(steps, dict) else {})
            self.inside.append(inner)
            return
        for key, value in kwargs.items():
            if isinstance(value, Target):
                self.marker(f"{name}.{key}", value)
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    if isinstance(item, Target):
                        self.marker(f"{name}.{key}[{index}]", item)
            elif isinstance(value, dict):
                for sub, item in value.items():
                    if isinstance(item, Target):
                        self.marker(f"{name}.{key}.{sub}", item)

    def flow(self, flow: Mapping[Any, Any]) -> None:
        """A ``flow:`` mapping: one node per step that has an op."""
        for raw_name, value in flow.items():
            op = value if isinstance(value, Target) else value.get("op") if isinstance(value, dict) else None
            if isinstance(op, Target):
                self.marker(self.prefix + str(raw_name), op)

    def document(self, doc: Any, stem: str) -> None:  # the loaded document: a mapping, or a root marker
        if isinstance(doc, Target):
            self.marker(stem, doc)
        if not isinstance(doc, dict):
            return
        for key, value in doc.items():
            key = str(key)
            if _not_a_node(key):
                continue
            if isinstance(value, Target):
                self.marker(key, value)
            elif isinstance(value, dict):
                for sub, item in value.items():
                    if isinstance(item, Target):
                        self.marker(f"{key}.{sub}", item)
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    if isinstance(item, Target):
                        self.marker(f"{key}[{index}]", item)
        if isinstance(doc.get("flow"), dict):
            self.flow(doc["flow"])


def setting_nodes(graph: Path, texts: Optional[Mapping[Path, str]] = None) -> List[SettingNode]:
    """Every node of the graph at ``graph`` — one per ``!class:`` marker of its document, the included files' too —
    each with its name, its class and the parameters a value is typed into.

    The names are :class:`~recordstream.flow.trace.Tracer`'s: a flow step by its key, a top-level object by its key,
    a member of a list ``stream.ops[1]``, a nested marker by its path (``stream.source``), a step inside a subgraph
    ``prep/grey``. A parameter another node is wired into (a stream's ``source``, a subgraph's ``steps``) is none of a
    node's parameters, and neither is the gate a branch sets (:data:`GATE_PARAM`). The top level's nodes come first,
    then its flow's steps, then each subgraph's inside. Nothing is built, and no file is written.

    Args:
        graph: The graph's file.
        texts: Texts held in memory, by resolved path, each read in place of its file (``confluid.load(texts=)``).
    """
    graph = Path(graph)
    doc = confluid.load(graph.resolve(), until="document", texts=dict(texts) if texts else None)
    values = (
        {str(k): v for k, v in doc.items() if not _not_a_node(k) and not _holds_fluid(v)}
        if isinstance(doc, dict)
        else {}
    )
    top = _Nodes(values)
    top.document(doc, graph.stem)
    return top.every()


def declared(graph: Path) -> Declared:
    """The settings the graph at ``graph`` declares (its ``app:`` block), resolved against its nodes
    (:func:`setting_nodes`) — what its settings file may name."""
    graph = Path(graph)
    return declared_settings(graph.read_text(), graph, setting_nodes(graph), gate=GATE_PARAM)


def load_graph(
    graph: Path,
    settings: Optional[Path] = None,
    *,
    until: Literal["raw", "document", "settled", "objects"] = "objects",
    solidify: bool = True,
    text: Optional[str] = None,
) -> Any:  # what confluid.load answers: a mapping of top-level objects, or the root object
    """``confluid.load`` of ``graph`` with its ``settings`` over it — what a host runs (a pane, a model, a source).

    ``settings`` is the settings file, wherever it is (a host keeps a shipped graph's in its own folder); ``None`` is
    the one the graph names in its own ``include:`` line (:func:`included_settings`). The graph that includes its
    settings file is loaded as it is — the file alone is the whole document, as plain confluid reads it; a settings
    file kept elsewhere, which the graph does not name, is laid over it held (:func:`composed`). With no settings, or
    a file that is not there, the graph is loaded as it is. A settings file that cannot be applied — a line that is none
    of the graph's settings, a class two nodes with no name share, a ``flow:`` block — is a :class:`SettingsError`
    whose message starts with the line's ``file:line:col``; a text that does not parse is confluid's own error, naming
    the settings file. Nothing is written.

    ``text`` is the settings as a text held in memory, read in place of the file ``settings`` names (which need not
    be there): the values of one run laid over the file's, a new line tried before it is written.
    """
    graph = Path(graph)
    included = included_settings(graph)
    if settings is None:
        settings = included
    if settings is None or (text is None and not Path(settings).is_file()):
        # the graph alone — one that includes a file not there is refused in confluid's words, naming both
        return confluid.load(graph.resolve(), until=until, solidify=solidify)
    settings = Path(settings).resolve()
    if text is None:
        text = settings.read_text()
    found = declared(graph)
    _entries, refused = read_settings(text, settings, found, graph_name(settings))
    if refused:
        raise SettingsError("\n".join(message for message, _loc in refused))
    if settings == included:  # the graph names it: the graph file is the whole document
        return confluid.load(graph.resolve(), until=until, solidify=solidify, texts={settings: text})
    wrapper, wrapper_text = composed(graph, settings)
    return confluid.load(wrapper, until=until, solidify=solidify, texts={wrapper: wrapper_text, settings: text})
