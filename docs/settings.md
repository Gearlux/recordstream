# A graph's settings file

A graph says which of its parameters a person tunes, and the values they change are kept in a file of their own
beside the graph. The graph itself stays as it was written.

## Which parameters are settings

A graph names its settings in an `app:` block, as `[Class, param]` or `[node, param]` pairs:

```yaml
# count.yaml
numbers: !class:recordstream.sources.range.RangeSource {stop: 3}
stream: !class:recordstream.core.stream.Stream
  source: !ref:numbers
app:
  inputs:
    - [RangeSource, stop]
```

A class may be named short (`RangeSource`) or by its dotted path. A class two nodes use gives a setting on each. A
range written as its two halves (`band_hz__lo`, `band_hz__hi`) is one setting, `band_hz`.

A NAMED node — a flow step or a top-level object — may be named instead of its class, and then only that node gets
the setting. Two nodes of one class are so given settings apart:

```yaml
kept: !class:recordstream.sources.filter.FilterSource
  source: !ref:images
  key: class
  values: [cat, dog]
labelled: !class:recordstream.sources.filter.FilterSource
  source: !ref:kept
  key: boxes
  drop_missing: true
app:
  inputs:
    - [kept, values]            # kept.values — not labelled.values
    - [labelled, drop_missing]  # labelled.drop_missing — not kept.drop_missing
```

A word that is both a node's name and a class (a step named `FilterSource`) is refused where it is written; give the
node another name. A word that is neither is refused listing the graph's named nodes and its classes.

## The settings file

The values go into `<graph>.settings.yaml` beside the graph, one line each:

```yaml
# count.settings.yaml
numbers.stop: 5
```

A line names its node, in one of four ways:

| the node | the line |
|---|---|
| a flow step, by its name | `flow.classify.op.line_db: 9.5` |
| a top-level object, by its key | `numbers.stop: 5` |
| a node with no name (a member of an `ops:` list), by its class — only while one node of the graph uses that class | `AcfSlice.max_points: 512` |
| a parameter ONE node of the whole graph has, bare | `stop: 5` |

A class line is headed by the name confluid hands the class a block by: the name it is registered under, which is
its own unless `@configurable(name=…)` gives another. A class registered under a dotted name cannot head a line
(the dots would be read as nested keys): its `app:` input is refused, saying so; give its node a name (a flow step).

A line that names none of the graph's settings is refused where it is written, and so are a class line two nodes
with no name share, a bare parameter two nodes have, and a `flow:` block:

```
count.settings.yaml:1:1: numbers.stopp is not a setting of count — its settings are: numbers.stop (a parameter one node alone has may be written bare: stop)
```

## Loading a graph with its settings

```python
from pathlib import Path
from recordstream.flow.settings import load_graph, settings_path

graph = Path("count.yaml")
settings_path(graph)                              # count.settings.yaml
built = load_graph(graph, settings_path(graph))   # None, or a file that is not there: the graph as it is
built["numbers"].stop                             # 5 — the graph spells 3
```

`load_graph` is `confluid.load` of the two as ONE document: the graph first, the settings over it, by confluid's own
`include:` rule. The settings file may sit anywhere (a program that ships a graph keeps the person's settings in a
folder of its own). Nothing is written. A settings file that cannot be applied is a `SettingsError` whose message
starts with the line's `file:line:col`.

## The nodes of a graph

`setting_nodes(graph)` lists every node of a graph — one per `!class:` marker, the included files' too — with its
name, its class and the parameters a value is typed into:

```python
from recordstream.flow.settings import setting_nodes

for node in setting_nodes(graph):
    print(node.name, node.class_path, node.params)
# numbers recordstream.sources.range.RangeSource ('start', 'stop')
# stream recordstream.core.stream.Stream ('chunk_size', 'class_names')
```

The names are the ones [`Tracer`](trace.md) uses: a flow step by its key, a top-level object by its key, a member
of a list `stream.ops[1]`, a nested marker by its path (`stream.source`), a step inside a
[subgraph](graph.md#subgraphs-a-flow-used-as-one-op) `prep/grey`. A parameter another node is wired into (a stream's
`source`, a subgraph's `steps`) is not listed, and neither is `requires`, the gate a branch sets. Nothing is built.

## Running a graph with its settings

`recordstream run <graph>` runs the graph with the settings file beside it: each line of `<graph>.settings.yaml` is
laid over the loaded document before the runnable is built, so the command runs what a host that loads the two
runs. A line that is none of the graph's settings ends the command with its `file:line:col`, and nothing runs. A
graph with no settings file runs as it is.

## Reading and setting a setting in the text

```python
from recordstream.flow.settings import GATE_PARAM, declared_settings, read_settings, set_setting

declared = declared_settings(graph.read_text(), graph, setting_nodes(graph), gate=GATE_PARAM)
[field.key for field in declared.fields]                              # ['numbers.stop']
set_setting("# mine\nnumbers.stop: 5\n", declared.fields[0], 8)       # '# mine\nnumbers.stop: 8\n'
```

`declared_settings` answers what the `app:` block declares (`Declared`: the settings, the bare names, the entries
that name nothing). `read_settings` answers the settings a text sets, and each line that is none. `set_setting`
replaces a setting's line in place, or appends one, and keeps every other line and comment. `graph_mode` reads
`app: {graph: settings-only}`: a graph that offers its settings and nothing else.

The text is patched through `recordstream.flow.yamltext.YamlText`, which changes a YAML text at the line a value came
from and never writes the document out again — comments and `$VAR` spellings stay.
