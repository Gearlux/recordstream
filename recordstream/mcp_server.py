"""``recordstream-mcp``: the graph session as MCP tools — ``recordstream[mcp]``.

Eleven tools, one per function of :mod:`recordstream.flow.session`. A tool calls its function and answers its JSON;
a refusal is answered in-band (``{"error": ...}``, the function's own words), never raised. No app is involved: the
tools read and write graph files.

A run is kept by an id (:data:`RUNS`): ``run_graph`` answers ``run``, ``rerun_node`` takes it. The last
:data:`RUNS_KEPT` runs are kept, in this process only.

NOTE: no ``from __future__ import annotations`` — the SDK reads the live annotations to build each tool's schema.
"""

import functools
from collections import OrderedDict
from typing import Annotated, Any, Callable, Dict, Optional

from liquifai.mcp import LLMSafeMCPServer
from pydantic import Field

from recordstream.flow import session
from recordstream.flow.session import GraphRun

#: How many runs are kept for ``rerun_node``; the oldest goes first.
RUNS_KEPT = 8


class _Runs(OrderedDict):  # type: ignore[type-arg]
    """The runs kept, by id (``run-1``, ``run-2``, …), oldest first; never more than :data:`RUNS_KEPT`."""

    def __init__(self) -> None:
        super().__init__()
        self._made = 0

    def keep(self, run: GraphRun) -> str:
        """Keep ``run`` under the next id and answer the id; the oldest run goes when there are too many."""
        self._made += 1
        name = f"run-{self._made}"
        self[name] = run
        while len(self) > RUNS_KEPT:
            self.popitem(last=False)
        return name

    def clear(self) -> None:
        """Forget every run; the ids start over."""
        super().clear()
        self._made = 0


#: The runs this process keeps.
RUNS = _Runs()

INSTRUCTIONS = """\
Tools over recordstream graph files (YAML): describe, run on one record, and change them. No app needs to run.
Start with describe_graph: the graph's nodes (by name), its settings and its problems. run_graph sends one record
(or one file) through the graph and answers a trace — per node its status, time and what it changed, arrays
summarised — with a `run` id; rerun_node runs one node of that run again with new parameters, writing nothing.
To change a graph: set_setting / set_param for a value, add_step / remove_step for a step, add_node for a source or
sink of its own, add_wire / remove_wire, move_member, rename_node. Each edit is checked first and written at once;
it answers the files written. Every tool answers {"error": "..."} instead of raising: the message names the file,
line and column, and what to use instead.
"""

server = LLMSafeMCPServer("recordstream", instructions=INSTRUCTIONS)

Graph = Annotated[str, Field(description="Path of the graph's YAML file.")]
Params = Annotated[
    Optional[Dict[str, Any]],
    Field(description="Constructor parameters by name; the ones left out keep their defaults."),
]
_Tool = Callable[..., Dict[str, Any]]


def _in_band(tool: _Tool) -> _Tool:
    """Answer what ``tool`` raises as ``{"error": <its message>}``: a tool never raises."""

    @functools.wraps(tool)
    def answered(*args: Any, **kwargs: Any) -> Dict[str, Any]:  # the tool's own arguments
        try:
            return tool(*args, **kwargs)
        except KeyError as exc:  # str(KeyError) quotes its message
            return {"error": str(exc.args[0]) if exc.args else str(exc)}
        except Exception as exc:  # every refusal is an answer; the words are the function's
            return {"error": str(exc)}

    return answered


@server.tool()
@_in_band
def describe_graph(graph: Graph) -> Dict[str, Any]:
    """Describe a graph file: its nodes (name, class, parameters), its settings, what its settings file sets, and its
    problems. Nothing is built or run. Start here: every other tool names nodes and settings as this one does."""
    return session.describe_graph(graph)


@server.tool()
@_in_band
def run_graph(
    graph: Graph,
    record: Annotated[
        Optional[Dict[str, Any]], Field(description="The record to run, as entries by name. Give this or `file`.")
    ] = None,
    file: Annotated[
        str, Field(description="A file to read as the record (by its format). Give this or `record`.")
    ] = "",
    params: Annotated[
        Optional[Dict[str, Any]],
        Field(description="Settings for THIS run only, by settings key (see describe_graph); never written."),
    ] = None,
    until: Annotated[str, Field(description="Pause before this node; empty runs to the end.")] = "",
) -> Dict[str, Any]:
    """Run one record through a graph with its settings and answer the trace: per node its status, time, parameters
    and what it changed (arrays summarised, never dumped), the result, and a `run` id for rerun_node."""
    if (record is None) == (not file):
        raise ValueError("run_graph needs a record or a file, one of the two")
    run = session.run_graph(graph, file or dict(record or {}), params, until=until or None)
    return {"run": RUNS.keep(run), **run.to_dict()}


@server.tool()
@_in_band
def rerun_node(
    run: Annotated[str, Field(description="The `run` id run_graph answered.")],
    node: Annotated[str, Field(description="The node to run again, named as describe_graph names it.")],
    params: Annotated[
        Optional[Dict[str, Any]], Field(description="New constructor parameters of the node, for this rerun only.")
    ] = None,
) -> Dict[str, Any]:
    """Run one node of a kept run again with new parameters, and every node after it; the nodes before it do not run
    again. Nothing is written. Answers the trace as run_graph does."""
    if run not in RUNS:
        kept = ", ".join(RUNS) or "none"
        raise ValueError(f"no run {run!r} — the runs kept are: {kept} (run_graph makes one)")
    return {"run": run, **session.rerun_node(RUNS[run], node, params).to_dict()}


@server.tool()
@_in_band
def set_setting(
    graph: Graph,
    key: Annotated[str, Field(description="The setting, by its key (see describe_graph's `settings`).")],
    value: Annotated[Any, Field(description="Its value: a number, a text, a list or a mapping.")],
) -> Dict[str, Any]:
    """Set one setting of a graph in its settings file (<graph>.settings.yaml); the graph's own file gains only the
    line naming that file (include:, its last line). Answers the settings file."""
    return {"file": str(session.set_setting(graph, key, value))}


@server.tool()
@_in_band
def set_param(
    graph: Graph,
    node: Annotated[str, Field(description="The node, named as describe_graph names it.")],
    param: Annotated[str, Field(description="A constructor parameter of the node's class.")],
    value: Annotated[Any, Field(description="Its value: a number, a text, a list or a mapping.")],
) -> Dict[str, Any]:
    """Set one parameter of one node and write it: a declared setting goes to the settings file, any other parameter
    into the graph's own file. Answers the node and the files written."""
    return session.set_param(graph, node, param, value)


@server.tool()
@_in_band
def add_step(
    graph: Graph,
    name: Annotated[str, Field(description="The new step's name (a member of an op list is named by its place).")],
    after: Annotated[str, Field(description="The node the new one follows.")],
    class_path: Annotated[str, Field(description="The op's class, dotted (package.module.Class).")],
    params: Params = None,
) -> Dict[str, Any]:
    """Add an op after a node — a flow step, or a member of an op list — and write the graph. What read `after`
    reads the new node. Answers the name the node got and the files written."""
    return session.add_step(graph, name, after, class_path, params)


@server.tool()
@_in_band
def remove_step(
    graph: Graph, name: Annotated[str, Field(description="The step or list member to remove.")]
) -> Dict[str, Any]:
    """Remove a step or a member of an op list and write the graph; what read it reads the node before it."""
    return session.remove_step(graph, name)


@server.tool()
@_in_band
def add_node(
    graph: Graph,
    class_path: Annotated[str, Field(description="The class, dotted (package.module.Class); not an op.")],
    params: Params = None,
) -> Dict[str, Any]:
    """Add an object of its own at the top level of a graph — a source, a sink, a value — and write the graph. An op
    is refused: it is a step (add_step). Answers the name it got, after its class."""
    return session.add_node(graph, class_path, params)


@server.tool()
@_in_band
def add_wire(
    graph: Graph,
    source: Annotated[str, Field(description="The node the wire leaves.")],
    source_socket: Annotated[str, Field(description="The output of `source` the wire leaves.")],
    target: Annotated[str, Field(description="The node the wire enters.")],
    target_socket: Annotated[str, Field(description="The input of `target` the wire enters.")],
) -> Dict[str, Any]:
    """Wire an output of one node into an input of another and write the graph (a reference in the slot the wire
    enters). Answers the name the source has afterwards and the files written."""
    return session.add_wire(graph, source, source_socket, target, target_socket)


@server.tool()
@_in_band
def remove_wire(
    graph: Graph,
    source: Annotated[str, Field(description="The node the wire leaves.")],
    source_socket: Annotated[str, Field(description="The output of `source` the wire leaves.")],
    target: Annotated[str, Field(description="The node the wire enters.")],
    target_socket: Annotated[str, Field(description="The input of `target` the wire enters.")],
) -> Dict[str, Any]:
    """Remove one wire, named by its four ends, and write the graph. The nodes stay."""
    return session.remove_wire(graph, source, source_socket, target, target_socket)


@server.tool()
@_in_band
def move_member(
    graph: Graph,
    node: Annotated[str, Field(description="A member of an op list, named as describe_graph names it.")],
    index: Annotated[int, Field(description="Its place in the list afterwards, from 0.")],
) -> Dict[str, Any]:
    """Move a member of an op list to another place of its list and write the graph; its lines move with the
    comment written above it. Answers its new name and the files written (none when it stays where it is)."""
    return session.move_member(graph, node, index)


@server.tool()
@_in_band
def rename_node(
    graph: Graph,
    old: Annotated[str, Field(description="The node's name.")],
    new: Annotated[str, Field(description="Its new name.")],
) -> Dict[str, Any]:
    """Rename a node and write the graph; every step, reference and output that names it follows. Refused while a
    line of the settings file names the old node."""
    return session.rename_node(graph, old, new)


def main() -> None:
    """Serve the tools over stdio — the console script ``recordstream-mcp``, which an MCP client starts."""
    server.run()


__all__ = ["INSTRUCTIONS", "RUNS", "RUNS_KEPT", "main", "server"]
