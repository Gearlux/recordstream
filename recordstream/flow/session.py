"""A graph run on ONE record, with its settings, by four functions — no app, no server.

A graph is a file; the values a person changed sit in its settings file (:mod:`recordstream.flow.settings`); a record
is a file some format reads, or a record handed in. What a script, a command line or an agent's tool does with them::

    describe_graph("sum.yaml")                                   # its nodes, its settings, what the file sets
    run = run_graph("sum.yaml", "capture.npy")                   # one record through it, the settings applied
    run = run_graph("sum.yaml", record, {"flow.then.op.amount": 0.0})   # values for THIS run, never written
    rerun_node(run, "then", {"amount": 4.0})                     # one node again, and what follows it
    set_setting("sum.yaml", "flow.then.op.amount", 10.0)         # a line of sum.settings.yaml, never the graph
    run.to_dict()                                                # the trace as plain JSON

A run is :class:`~recordstream.flow.trace.Tracer`'s: the same kernel, a snapshot per node. Nodes are named as
:func:`~recordstream.flow.settings.setting_nodes` names them — a step by its key, ``prep/grey`` inside a subgraph,
``stream.ops[1]`` for a member of a stream's list.
"""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import yaml

from recordstream.exceptions import RecordstreamError
from recordstream.flow.graph import FlowGraph
from recordstream.flow.settings import (
    GATE_PARAM,
    Declared,
    SettingField,
    SettingsError,
    declared_settings,
    load_graph,
    read_settings,
)
from recordstream.flow.settings import set_setting as _set_line
from recordstream.flow.settings import setting_nodes, settings_path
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
    """

    def __init__(self, graph: Path, tracer: Tracer, prefix: str = "") -> None:
        self.graph = graph
        self.tracer = tracer
        self.prefix = prefix

    @property
    def names(self) -> List[str]:
        """Every node of the run, as the graph names it."""
        return [self.prefix + name for name in self.tracer.names]

    def engine_name(self, node: str) -> str:
        """The tracer's name of the node the graph calls ``node``; a ``KeyError`` naming the nodes there are."""
        local = node[len(self.prefix) :] if node.startswith(self.prefix) else None
        if local is None or local not in self.tracer.names:
            raise KeyError(f"{self.graph}: no node {node!r} — the nodes are: {', '.join(self.names)}")
        return local

    def to_dict(self) -> Dict[str, Any]:
        """The run as plain JSON — :meth:`Tracer.to_dict`, every node under the graph's name for it."""
        answer = self.tracer.to_dict()
        if not self.prefix:
            return answer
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
    """The graph's file and its settings file — the one named, else the one beside the graph."""
    graph = Path(graph)
    return graph, Path(settings) if settings is not None else settings_path(graph)


def _declared(graph: Path) -> Declared:
    return declared_settings(graph.read_text(), graph, setting_nodes(graph), gate=GATE_PARAM)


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
        settings: Its settings file; ``None`` is ``<graph>.settings.yaml`` beside it.
    """
    graph, file = _files(graph, settings)
    declared = _declared(graph)
    entries, refused = read_settings(file.read_text(), file, declared, graph.stem) if file.is_file() else ([], [])
    if refused:
        raise SettingsError("\n".join(message for message, _loc in refused))
    return {
        "graph": graph.stem,
        "file": str(graph),
        "settings_file": str(file),
        "mode": declared.mode,
        "nodes": [
            {"node": node.name, "class": node.class_path, "params": list(node.params)} for node in setting_nodes(graph)
        ],
        "settings": [{"key": field.key, "node": field.node, "param": field.param} for field in declared.fields],
        "set": {field.key: value for field, value in entries},
        "problems": [message for message, _loc in declared.problems],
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


def _runs_through(built: Any, graph: Path) -> Tuple[Any, str]:  # built: what load_graph answers
    """What a record runs through, and the prefix the graph puts before its node names: the ``flow:`` of a flow
    document, else the document's one ``Stream``."""
    from recordstream.core.stream import Stream  # core.stream reaches flow lazily, and flow reaches it the same way

    if isinstance(built, dict) and isinstance(built.get("flow"), dict):
        outputs = str(built.get("outputs") or "")
        return FlowGraph(flow=built["flow"], outputs=outputs, compute=built.get("compute")), ""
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
        settings: The settings file; ``None`` is ``<graph>.settings.yaml`` beside the graph, applied when it is there.
        until: A node to pause BEFORE, named as the graph names it.
    """
    graph, file = _files(graph, settings)
    if params:
        text = _with(file.read_text() if file.is_file() else "", _declared(graph), params, graph, file)
        built = load_graph(graph, file, text=text)
    else:
        built = load_graph(graph, file)
    through, prefix = _runs_through(built, graph)
    run = GraphRun(graph, Tracer(through, where=str(graph) if not prefix else f"{graph}:{prefix[:-1]}"), prefix)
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
    graph: Union[str, Path], key: str, value: Any, *, settings: Optional[Union[str, Path]] = None
) -> Path:  # value: any YAML value
    """Set one setting of the graph in its settings file — its line replaced where it is, else appended — and answer
    the file. The graph itself is never written.

    The graph is loaded with the new line before the file is written: a name that is none of the graph's settings
    (``SettingsError``) and a value the node's class refuses (confluid's own error) change nothing.

    Args:
        graph: The graph's file.
        key: The setting, named as a line of the settings file is.
        value: Its value.
        settings: The settings file; ``None`` is ``<graph>.settings.yaml`` beside the graph.
    """
    graph, file = _files(graph, settings)
    text = _with(file.read_text() if file.is_file() else "", _declared(graph), {key: value}, graph, file)
    load_graph(graph, file, text=text, solidify=False)
    file.write_text(text)
    return file
