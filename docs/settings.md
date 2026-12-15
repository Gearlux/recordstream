# A graph's settings file

A graph says which of its parameters a person tunes, and the values they change are kept in a file of their own
beside the graph, which the graph NAMES in its last line — `include: <graph>.settings.yaml` — so the graph file alone
is the whole document: plain confluid reads it with its settings, and no program has to know where a graph's
settings are kept.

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

A graph whose contract is written as [`takes` / `gives`](graph-contract.md#two-blocks-takes-and-gives) names its
settings there and has no `app: inputs`: its `model`, its `methods` and its `parameters`, each `<node or
Class>.<parameter>`. A value at the top of the graph is named by its bare key and set by it:

```yaml
batch_size: 8
contract: !class:recordstream.ops.contract.GraphContract
  takes:
    parameters: [batch_size, RangeSource.stop]
```

## The settings file

The values go into `<graph>.settings.yaml` beside the graph, one line each, and the graph names that file in its
last line:

```yaml
# count.settings.yaml
numbers.stop: 5
```

```yaml
# count.yaml, its last line
include: count.settings.yaml
```

The line is LAST because confluid pastes an include where it stands and position is its one precedence: each
setting then wins over what the graph spells. `write_settings(graph, text)` writes the settings file and that line
together; `include_settings(text, graph, settings)` adds the line to a graph's text (after the files an `include:`
names already when that include is the graph's last line; else as a line of its own at the end: `include:`, or for
a graph that includes a base first, the named `include-settings: <graph>.settings.yaml`, so the base keeps its
place — confluid reads `include-<name>:` as an include where it stands, and no key is written twice);
`included_settings(graph)` answers the settings file a graph names, or `None`;
`included_renamed(text, graph, old, new)` answers the text naming `new` where an include line named `old`, for a
program that copies or renames a graph together with its settings file. A settings file beside a graph that
does not name it is no part of the graph. The graph editor (`flow.document.Graph`) and `flow.session.set_setting` add
the line with the first setting, keep a settings file holding nothing as an empty file while the graph names it (a
file the graph includes must be there: confluid refuses one that is not), and add a new node above the line.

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
settings_path(graph)                              # count.settings.yaml — where a first setting goes
built = load_graph(graph)                         # the settings file the graph names; none: the graph as it is
built["numbers"].stop                             # 5 — the graph spells 3
```

`load_graph` checks each line of the settings file the graph names, then loads the graph file alone — the
`include:` line brings the settings. A settings file kept ELSEWHERE, which the graph does not name (a program that
ships a graph it must not change keeps the person's settings in a folder of its own), is named to `load_graph(graph,
settings)` and laid over the graph as one held document by the same `include:` rule. Nothing is written. A settings file that cannot be applied is a `SettingsError` whose message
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

`recordstream run <graph>` runs the graph as confluid reads the file — with the settings file the graph names in its
`include:` line, and nothing else: the command knows no naming rule of its own. A line that is none of the graph's
settings is confluid's (a warning); a host that checks the lines first uses `load_graph`.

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
