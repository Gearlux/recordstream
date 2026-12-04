# Running a graph on one record

Four functions run a graph file on one record, with its [settings file](settings.md), from a script, a command line
or a tool. No app or server is involved.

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
