# Graph tools for an AI client: `recordstream-mcp`

`recordstream-mcp` is an MCP server. An AI client starts it and gets eleven tools that describe, run and change
graph files. No app has to run: the tools read and write the YAML files themselves.

```bash
pip install "recordstream[mcp]"
```

A client is told to start the console script `recordstream-mcp` over stdio. For a client that reads `.mcp.json`:

```json
{"mcpServers": {"recordstream": {"command": "recordstream-mcp"}}}
```

The server imports the classes a graph names, so start it in the environment that has them installed.

The Rust crate serves these tools with the same
answers, from a program a domain crate builds with its ops: [rust.md](rust.md#the-graph-tools-over-mcp).

## The tools

Each tool is one function of [`recordstream.flow.session`](session.md), with the same arguments and the same answer.

| Tool | What it does |
| --- | --- |
| `describe_graph(graph)` | the graph's nodes, settings, what its settings file sets, its problems |
| `run_graph(graph, record \| file, params, until)` | one record through the graph; answers the trace and a `run` id |
| `rerun_node(run, node, params)` | one node of a kept run again with new parameters, and the nodes after it |
| `set_setting(graph, key, value)` | one line of `<graph>.settings.yaml` |
| `set_param(graph, node, param, value)` | one parameter of one node |
| `add_step(graph, name, after, class_path, params)` | an op after a node |
| `remove_step(graph, name)` | a step or a member of an op list |
| `add_node(graph, class_path, params)` | a source, a sink or a value of its own |
| `add_wire(graph, source, source_socket, target, target_socket)` | a wire |
| `remove_wire(graph, source, source_socket, target, target_socket)` | a wire, the nodes stay |
| `move_member(graph, node, index)` | a member of an op list to another place of its list |
| `rename_node(graph, old, new)` | a node's name, and every reader of it |

`run_graph` takes the record as `record` (its entries by name) or as `file` (a path a registered format reads),
one of the two.

## One exchange

```text
describe_graph(graph="sum.yaml")
  → nodes: first, then · settings: flow.first.op.factor
run_graph(graph="sum.yaml", record={"number": 3.0})
  → run: "run-1" · result: [{"number": {"type": "float", "value": 7.0}}]
rerun_node(run="run-1", node="then", params={"amount": 4.0})
  → result: [{"number": {"type": "float", "value": 10.0}}]        # `first` did not run again; nothing written
add_step(graph="sum.yaml", name="again", after="first", class_path="mypkg.Plus", params={"amount": 3})
  → {"node": "again", "files": ["sum.yaml"]}
```

## What the answers are

- **A trace, never the data.** A run answers each node's status, time, parameters and what it changed. A value is
  summarised — a number as `{"type": "float", "value": 7.0}`, an array as its type, shape, dtype and range.
- **A run id.** `run_graph` keeps the run in the server and answers `run`; `rerun_node` takes it. The server keeps
  the last 8 runs, in memory. An id it no longer has is refused, naming the ids it has.
- **A refusal is an answer.** A tool never fails the call: it answers `{"error": "..."}` with the words the function
  gives — the file, line and column, and what to use instead (the nodes, the settings, the parameters). A refused
  edit writes nothing.

## What it is not

It serves no app and no page, and holds no graph open between two calls: each edit reads the file, changes it and
writes it. A tool per graph or per node is not here.
