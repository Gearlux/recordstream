# Running and changing a graph from a script

Four functions run a graph file on one record, with its [settings file](settings.md), from a script, a command line
or a tool. Seven more [change the graph itself](#change-the-graph-itself). No app or server is involved.

```python
from recordstream.flow.session import describe_graph, rerun_node, run_graph, set_setting
```

The examples use this graph, `sum.yaml`, whose ops multiply and add to a record's `value`:

```yaml
flow:
  first: {op: !class:mypkg.Times {}}                 # value × factor (2.0)
  then:  {op: !class:mypkg.Plus {}, from: first}     # value + amount (1.0)
  last:  {op: !class:mypkg.Times {}, from: then}
outputs: last
app:
  inputs:
    - [Times, factor]
    - [Plus, amount]
```

## Describe a graph

```python
described = describe_graph("sum.yaml")
described["nodes"]      # [{'node': 'first', 'class': 'mypkg.Times', 'params': ['factor', 'note']}, …]
described["settings"]   # [{'key': 'flow.first.op.factor', 'node': 'first', 'param': 'factor'}, …]
described["set"]        # {} — or what sum.settings.yaml sets, by key
```

The answer is plain JSON: `graph`, `file`, `settings_file`, `mode`, `nodes`, `settings`, `set`, `problems`. Nothing
is built.

## Run one record

```python
run = run_graph("sum.yaml", {"value": 3.0})
run.tracer.result                 # [{'value': 14.0}] — (3 × 2 + 1) × 2
run.to_dict()                     # the trace as plain JSON, a row per node
```

The record is a record, or the path of a file. A file is read by the installed
[file format](sources.md) that matches it; a file no format reads is refused, naming the formats installed.

The settings file beside the graph (`sum.settings.yaml`) applies when it is there; `settings=` names one elsewhere.

Values for one run are handed in by name. They win over the settings file and are never written:

```python
run_graph("sum.yaml", {"value": 3.0}, {"flow.then.op.amount": 0.0, "flow.last.op.factor": 5.0})   # 30.0
run_graph("sum.yaml", {"value": 3.0}, {"amount": 0.0})     # a bare name, where one node alone has the parameter
```

A name is spelled as a line of the settings file is. A name that is none of the graph's settings is refused, and the
message lists the settings.

`until="last"` pauses the run before that node.

A document runs through its `flow:`, else through its one `Stream`. A stream's ops are named as the graph names them
(`stream.ops[0]`).

## Run one node again

```python
rerun_node(run, "then", {"amount": 4.0})
run.tracer.result                 # [{'value': 20.0}] — 'first' did not run again
```

The node is named as the graph names it: `then`, `prep/more` inside a subgraph, `stream.ops[0]`. The values are
constructor parameters of the node's class — any of them, not only the graph's settings. A value the constructor
refuses raises its own error, and the run stays as it was. Nothing is written.

A run is a [`Tracer`](trace.md)'s (`run.tracer`): its values, pictures, statuses and pauses are all there.

## Set a setting

```python
set_setting("sum.yaml", "flow.then.op.amount", 10.0)    # writes sum.settings.yaml: 'flow.then.op.amount: 10.0'
```

The line is replaced where it is, else appended; every other line and comment stays. The graph is loaded with the
new line before the file is written, so a name that is no setting, and a value the class refuses, change nothing.
The graph's own file is never written.

## Change the graph itself

```python
from recordstream.flow.session import (
    add_node, add_step, add_wire, move_member, remove_step, remove_wire, rename_node, set_param,
)

set_param("sum.yaml", "then", "amount", 5.0)        # {'node': 'then', 'files': ['sum.settings.yaml']}
add_step("sum.yaml", "again", "first", "mypkg.Plus", {"amount": 3.0})   # {'node': 'again', 'files': ['sum.yaml']}
rename_node("sum.yaml", "again", "more")            # {'node': 'more', 'files': ['sum.yaml']}
remove_step("sum.yaml", "more")                     # {'node': 'more', 'files': ['sum.yaml']}
```

Each call reads the graph, makes one edit, writes the files the edit changed and answers them with the node's
name. The file is patched: comments and the order of the keys stay.

| Call | What it does |
| --- | --- |
| `set_param(graph, node, param, value)` | a declared setting goes to the settings file; any other parameter into the graph |
| `add_step(graph, name, after, class_path, params=None)` | a step after `after`; a member of an op list answers the name of its place (`stream.ops[1]`) |
| `remove_step(graph, name)` | what read the step reads the one before it |
| `add_node(graph, class_path, params=None)` | a top-level object named after its class (`range_source`); an op is refused — it is a step |
| `add_wire(graph, source, source_socket, target, target_socket)` | written as a reference in the slot it enters (`source: !ref:range_source`) |
| `remove_wire(graph, source, source_socket, target, target_socket)` | the wire goes, the nodes stay |
| `move_member(graph, node, index)` | a member of an op list to place `index`, its comment with it; answers its new name, no file when it stays |
| `rename_node(graph, old, new)` | every `from:`, reference and output follows |

An edit that would give the graph a problem raises `ValueError` with the problem and its `file:line:col`, and writes
nothing. A node that is not there raises `KeyError` naming the nodes. A rename is refused while a line of the
settings file names the old node. A graph that offers its settings only (`app: {graph: settings-only}`) refuses
every call but a `set_param` of one of its settings.

Several edits as one, or an edit kept in memory before it is written, is [`Graph`](document.md)'s.
