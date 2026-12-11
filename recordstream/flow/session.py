"""A graph run on ONE record with its settings, and changed by one call — no app, no server.

A graph is a file; the values a person changed sit in its settings file (:mod:`recordstream.flow.settings`); a record
is a file some format reads, or a record handed in. What a script, a command line or an agent's tool does with them::

    describe_graph("sum.yaml")                                   # its nodes, its settings, what the file sets
    run = run_graph("sum.yaml", "capture.npy")                   # one record through it, the settings applied
    run = run_graph("sum.yaml", record, {"flow.then.op.amount": 0.0})   # values for THIS run, never written
    rerun_node(run, "then", {"amount": 4.0})                     # one node again, and what follows it
    set_setting("sum.yaml", "flow.then.op.amount", 10.0)         # a line of sum.settings.yaml, never the graph
    run.to_dict()                                                # the trace as plain JSON

and what changes the graph ITSELF, one edit a call, each written at once (:class:`~recordstream.flow.document.Graph`'s
edits: checked first, refused unchanged when the graph would gain a problem)::

    set_param("sum.yaml", "then", "amount", 5.0)                 # a setting → the settings file, else the graph
    add_step("sum.yaml", "again", "first", "mypackage.Plus", {"amount": 3.0})   # a step after `first`
    remove_step("sum.yaml", "again")
    add_node("sum.yaml", "recordstream.sources.RangeSource", {"stop": 3})       # a top-level object
    add_wire("sum.yaml", "range_source", "stream", "stream", "source")          # written as `source: !ref:…`
    remove_wire("sum.yaml", "range_source", "stream", "stream", "source")
    rename_node("sum.yaml", "first", "double")                   # every reader follows

A run is :class:`~recordstream.flow.trace.Tracer`'s: the same kernel, a snapshot per node. Nodes are named as
:func:`~recordstream.flow.settings.setting_nodes` names them — a step by its key, ``prep/grey`` inside a subgraph,
``stream.ops[1]`` for a member of a stream's list.
"""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import yaml

from recordstream.exceptions import RecordstreamError
from recordstream.flow.document import Graph
from recordstream.flow.graph import FlowGraph
from recordstream.flow.settings import (
    Declared,
    SettingField,
    SettingsError,
    declared,
    included_settings,
    load_graph,
    read_settings,
)
from recordstream.flow.settings import set_setting as _set_line
from recordstream.flow.settings import setting_nodes, settings_path, write_settings
from recordstream.flow.trace import Tracer
from recordstream.items import Record


class SessionError(RecordstreamError, ValueError):
    """A graph that cannot be run on a record as asked — the message names the graph's file."""


class GraphRun:
    """One record's run through a graph: the tracer that ran it, under the graph's own node names.

    Args:
        graph: The graph's file.
        tracer: The tracer holding the run.
        prefix: What the graph puts before the tracer's node names — ``""`` for a ``flow:``, ``stream.`` for the ops
            of the stream under the key ``stream``.
        where: What a refusal names as the run's place; ``""`` is the graph's file.
    """

    def __init__(self, graph: Path, tracer: Tracer, prefix: str = "", *, where: str = "") -> None:
        self.graph = graph
        self.tracer = tracer
        self.prefix = prefix
        self.where = where or str(graph)

    @property
    def names(self) -> List[str]:
        """Every node of the run, as the graph names it."""
        return [self.prefix + name for name in self.tracer.names]

    def engine_name(self, node: str) -> str:
        """The tracer's name of the node the graph calls ``node``; a ``KeyError`` naming the nodes there are."""
        local = node[len(self.prefix) :] if node.startswith(self.prefix) else None
        if local is None or local not in self.tracer.names:
            raise KeyError(f"{self.where}: no node {node!r} — the nodes are: {', '.join(self.names)}")
        return local

    def to_dict(self) -> Dict[str, Any]:
        """The run as plain JSON — :meth:`Tracer.to_dict`, every node under the graph's name for it."""
        answer = self.tracer.to_dict()
        if not self.prefix:
            return answer
        # the tracer hands out rows it keeps (its check report): name copies, never its own
        answer["nodes"] = [dict(row) for row in answer["nodes"]]
        answer["check"] = [dict(row) for row in answer["check"]]
        for row in [*answer["nodes"], *answer["check"]]:
            for key in ("node", "parent"):
                if isinstance(row.get(key), str):
                    row[key] = self.prefix + row[key]
            if isinstance(row.get("inner"), list):
                row["inner"] = [self.prefix + name for name in row["inner"]]
        if answer["paused_at"] is not None:
            answer["paused_at"] = self.prefix + answer["paused_at"]
        return answer


def _files(graph: Union[str, Path], settings: Optional[Union[str, Path]]) -> Tuple[Path, Path]:
    """The graph's file and its settings file — the one named, else the one the graph's ``include:`` line names, else
    ``<graph>.settings.yaml`` beside it (where a first setting puts one, and the line naming it).
    """
    graph = Path(graph)
    if settings is not None:
        return graph, Path(settings)
    return graph, included_settings(graph) or settings_path(graph)


def _applied(graph: Path, settings: Optional[Union[str, Path]]) -> bool:
    """Whether the graph's settings file is READ: one named here, or the one the graph's ``include:`` line names —
    never a file beside the graph that it does not name (:func:`_files` answers that path only as where a first
    setting goes)."""
    return settings is not None or included_settings(graph) is not None


def _field(declared: Declared, key: str, value: Any, graph: Path, file: Path) -> SettingField:  # value: any YAML value
    """The setting ``key`` names, read as a line of the settings file is; a ``SettingsError`` when it names none."""
    entries, refused = read_settings(yaml.safe_dump({str(key): value}), file, declared, graph.stem)
    if refused or not entries:
        raise SettingsError("\n".join(message for message, _loc in refused) or f"{file}: {key} names no setting")
    return entries[0][0]


def _with(text: str, declared: Declared, params: Mapping[str, Any], graph: Path, file: Path) -> str:
    """``text`` with each of ``params`` set as a line of it."""
    for key, value in params.items():
        text = _set_line(text, _field(declared, key, value, graph, file), value)
    return text


def describe_graph(graph: Union[str, Path], settings: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """What a graph is made of, as plain JSON: ``{graph, file, settings_file, mode, nodes, settings, set, problems}``.

    ``nodes`` are ``{node, class, params}`` (:func:`~recordstream.flow.settings.setting_nodes`), ``settings`` the
    ``{key, node, param}`` its ``app:`` block declares, ``set`` the values its settings file sets, by key, and
    ``problems`` the entries of the block that name nothing. Nothing is built. A settings file that cannot be applied
    is a :class:`~recordstream.flow.settings.SettingsError` at its line.

    Args:
        graph: The graph's file.
        settings: Its settings file kept elsewhere; ``None`` is the one the graph's ``include:`` line names (none:
            no setting is read, and ``settings_file`` is where a first one goes).
    """
    graph, file = _files(graph, settings)
    found = declared(graph)
    read = _applied(graph, settings) and file.is_file()
    entries, refused = read_settings(file.read_text(), file, found, graph.stem) if read else ([], [])
    if refused:
        raise SettingsError("\n".join(message for message, _loc in refused))
    return {
        "graph": graph.stem,
        "file": str(graph),
        "settings_file": str(file),
        "mode": found.mode,
        "nodes": [
            {"node": node.name, "class": node.class_path, "params": list(node.params)} for node in setting_nodes(graph)
        ],
        "settings": [{"key": field.key, "node": field.node, "param": field.param} for field in found.fields],
        "set": {field.key: value for field, value in entries},
        "problems": [message for message, _loc in found.problems],
    }


def _record(record: Union[str, Path, Mapping[str, Any]], graph: Path) -> Record:
    """A record handed in, or the record the file at a path is read as by the format that matches it."""
    if isinstance(record, Mapping):
        return dict(record)
    from recordstream.ops.formats import ReadFile  # the format registry, asked only for a file

    read = ReadFile()({"file": str(record)})
    if read is None:
        raise SessionError(f"{graph}: {record} is the companion half of another file — name that file instead")
    return read


def runs_through(built: Any, graph: Path) -> Tuple[Any, str]:  # built: what load_graph answers
    """What a record runs through, and the prefix the graph puts before its node names: the ``flow:`` of a flow
    document, else the document's one ``Stream``."""
    from recordstream.core.stream import Stream  # core.stream reaches flow lazily, and flow reaches it the same way

    if isinstance(built, dict) and isinstance(built.get("flow"), dict):
        outputs = str(built.get("outputs") or "")
        return (
            FlowGraph(flow=built["flow"], outputs=outputs, compute=built.get("compute")),
            "",
        )
    if isinstance(built, Stream):
        return built, f"{graph.stem}."
    streams = (
        [(str(key), value) for key, value in built.items() if isinstance(value, Stream)]
        if isinstance(built, dict)
        else []
    )
    if len(streams) == 1:
        return streams[0][1], f"{streams[0][0]}."
    if streams:
        raise SessionError(
            f"{graph}: several streams ({', '.join(key for key, _ in streams)}) — a record runs through one"
        )
    raise SessionError(f"{graph}: neither a flow: nor a Stream — there is nothing to run a record through")


def plot_of(contract: Any, record: Mapping[str, Any], label: str) -> Dict[str, Any]:  # contract: a GraphContract
    """The ONE plot ``contract`` names in its ``records``, read from ``record`` in its JSON form
    (:func:`~recordstream.payloads.payload_json`): what an app draws of a graph that plots.

    Args:
        contract: The graph's contract.
        record: The record the graph's run made.
        label: What a refusal names the graph by (``view 'psd'``).

    Raises:
        SessionError: a contract naming no plot or several, a record without it, or an entry that is no ``Series``,
            ``Scatter`` or ``Table`` — a plot is drawn by the word it carries, never by the shapes of its arrays.
    """
    from recordstream.payloads import Scatter, Series, Table, payload_json

    plots = list(contract.records)
    if len(plots) != 1:
        named = f" ({', '.join(plots)})" if plots else ""
        raise SessionError(f"{label} names {len(plots)} plots in its records{named} — it draws one")
    name = plots[0]
    if name not in record:
        raise SessionError(f"{label} wrote no {name!r}, the plot its contract names")
    plot = record[name]
    if not isinstance(plot, (Series, Scatter, Table)):
        raise SessionError(
            f"{label}: {name!r} is a {type(plot).__name__}, no Series, Scatter or Table — a plot is drawn by the word "
            "it carries, never by the shapes of its arrays"
        )
    return payload_json(plot)


def run_graph(
    graph: Union[str, Path],
    record: Union[str, Path, Mapping[str, Any]],
    params: Optional[Mapping[str, Any]] = None,
    *,
    settings: Optional[Union[str, Path]] = None,
    until: Optional[str] = None,
) -> GraphRun:
    """Run ONE record through the graph, its settings applied, and keep the run.

    Args:
        graph: The graph's file.
        record: A record, or the path of a file: read by the installed format that matches it
            (:class:`~recordstream.ops.formats.ReadFile`), refused naming the formats when none does.
        params: Values for this run alone, each named as a line of the settings file is (``flow.<step>.op.<param>``,
            ``<key>.<param>``, ``<Class>.<param>``, a bare ``<param>`` one node alone has). They win over the
            settings file and are never written. A name that is none of the graph's settings is a ``SettingsError``.
        settings: The settings file kept elsewhere; ``None`` is the one the graph's ``include:`` line names.
        until: A node to pause BEFORE, named as the graph names it.
    """
    graph, file = _files(graph, settings)
    applied = _applied(graph, settings)
    if params:
        held = file.read_text() if applied and file.is_file() else ""
        text = _with(held, declared(graph), params, graph, file)
        built = load_graph(graph, file, text=text)
    else:
        built = load_graph(graph, file if applied else None)
    through, prefix = runs_through(built, graph)
    run = GraphRun(
        graph,
        Tracer(through, where=str(graph) if not prefix else f"{graph}:{prefix[:-1]}"),
        prefix,
    )
    run.tracer.run(_record(record, graph), until=None if until is None else run.engine_name(until))
    return run


def rerun_node(run: GraphRun, node: str, params: Optional[Mapping[str, Any]] = None) -> GraphRun:
    """Run ``node`` of ``run`` again with ``params`` over its current values, and everything after it; the nodes
    before it keep what they made (:meth:`Tracer.rerun_from`). Nothing is written.

    Args:
        run: A run :func:`run_graph` answered.
        node: The node, as the graph names it (``then``, ``prep/more``, ``stream.ops[0]``).
        params: Constructor parameters of the node's class. A value the constructor refuses raises its own error
            and the run stays as it was.
    """
    run.tracer.rerun_from(run.engine_name(node), **dict(params or {}))
    return run


def set_setting(
    graph: Union[str, Path],
    key: str,
    value: Any,
    *,
    settings: Optional[Union[str, Path]] = None,
) -> Path:  # value: any YAML value
    """Set one setting of the graph in its settings file — its line replaced where it is, else appended — and answer
    the file. The graph's own file is written only to name its settings file in its last line (``include:``,
    ``flow.settings.write_settings``), and only for the file it keeps beside it: a settings file named here, kept
    elsewhere, is written alone.

    The graph is loaded with the new line before the file is written: a name that is none of the graph's settings
    (``SettingsError``) and a value the node's class refuses (confluid's own error) change nothing.

    Args:
        graph: The graph's file.
        key: The setting, named as a line of the settings file is.
        value: Its value.
        settings: The settings file kept elsewhere; ``None`` is the one the graph includes, else
            ``<graph>.settings.yaml`` beside it.
    """
    graph, file = _files(graph, settings)
    text = _with(
        file.read_text() if file.is_file() else "",
        declared(graph),
        {key: value},
        graph,
        file,
    )
    load_graph(graph, file, text=text, solidify=False)
    if settings is None:
        write_settings(graph, text, file)
    else:
        file.write_text(text)
    return file


# ------------------------------------------------------------------------------------------------
# one edit of the graph itself, written at once
# ------------------------------------------------------------------------------------------------


def _written(graph: Graph, node: Optional[str] = None) -> Dict[str, Any]:
    """Write what the edit changed and answer it as plain JSON: the ``files`` written and the ``node`` it names."""
    files = [str(path) for path in graph.write()]
    return {"files": files} if node is None else {"node": node, "files": files}


def set_param(graph: Union[str, Path], node: str, param: str, value: Any) -> Dict[str, Any]:  # value: any YAML value
    """Set one parameter of one node and write it: a parameter the graph declares as a setting goes to the settings
    file beside the graph, any other is patched in the graph's own file.

    Args:
        graph: The graph's file.
        node: The node, named as :func:`describe_graph` names it.
        param: A constructor parameter of the node's class.
        value: Its value.
    """
    held = Graph.open(Path(graph))
    held.set_param(node, param, value)
    return _written(held, node)


def add_step(
    graph: Union[str, Path],
    name: str,
    after: str,
    class_path: str,
    params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Add a node of ``class_path`` after the node ``after`` and answer the name it got: a flow step is ``name``, a
    member of an op list is named by its place (``stream.ops[1]``).

    Args:
        graph: The graph's file.
        name: The new step's name (a list member takes its place's name instead).
        after: The node it follows.
        class_path: The op's class, dotted.
        params: Its constructor parameters; the ones left out keep the class's defaults.
    """
    held = Graph.open(Path(graph))
    return _written(held, held.add_step(name, after, class_path, dict(params or {})))


def remove_step(graph: Union[str, Path], name: str) -> Dict[str, Any]:
    """Remove the step or list member ``name``; what read it reads the one before it.

    Args:
        graph: The graph's file.
        name: The node to remove.
    """
    held = Graph.open(Path(graph))
    held.remove_step(name)
    return _written(held, name)


def add_node(graph: Union[str, Path], class_path: str, params: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Add an object of its own at the top level (a source, a sink, a value — never an op, which is a step) and
    answer the name it got, after its class.

    Args:
        graph: The graph's file.
        class_path: The class, dotted.
        params: Its constructor parameters.
    """
    held = Graph.open(Path(graph))
    return _written(held, held.add_node(class_path, dict(params or {})))


def add_wire(
    graph: Union[str, Path],
    source: str,
    source_socket: str,
    target: str,
    target_socket: str,
) -> Dict[str, Any]:
    """Wire the output ``source_socket`` of ``source`` into the input ``target_socket`` of ``target`` and answer the
    name the source has afterwards (a card moved out of a slot takes a top-level name).

    Args:
        graph: The graph's file.
        source: The node the wire leaves.
        source_socket: Its output.
        target: The node the wire enters.
        target_socket: Its input.
    """
    held = Graph.open(Path(graph))
    return _written(held, held.add_wire(source, source_socket, target, target_socket))


def remove_wire(
    graph: Union[str, Path],
    source: str,
    source_socket: str,
    target: str,
    target_socket: str,
) -> Dict[str, Any]:
    """Remove one wire, named by its four ends as :func:`add_wire` names them. The nodes stay.

    Args:
        graph: The graph's file.
        source: The node the wire leaves.
        source_socket: Its output.
        target: The node the wire enters.
        target_socket: Its input.
    """
    held = Graph.open(Path(graph))
    held.remove_wires([(source, source_socket, target, target_socket)])
    return _written(held)


def move_member(graph: Union[str, Path], node: str, index: int) -> Dict[str, Any]:
    """Move a member of an op list to another place of its list; its lines move with the comment lines written above
    it, every other line stays. Answers its new name (``stream.ops[0]``); a member moved to its own place writes
    nothing. Refused: a node that is no member of a list, a place the list has not, a list written on one line.

    Args:
        graph: The graph's file.
        node: The member, named as :func:`describe_graph` names it (``stream.ops[2]``).
        index: Its place in the list afterwards, from 0.
    """
    held = Graph.open(Path(graph))
    moved = held.move_member(node, index)
    return _written(held, moved)


def rename_node(graph: Union[str, Path], old: str, new: str) -> Dict[str, Any]:
    """Rename a node; every ``from:``, reference and output that names it follows. Refused while a line of the
    settings file names the old node: the rename does not rewrite that file.

    Args:
        graph: The graph's file.
        old: The node's name.
        new: Its new name.
    """
    held = Graph.open(Path(graph))
    held.rename_node(old, new)
    return _written(held, new)
