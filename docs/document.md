# Changing a graph from a script: `Graph`

`recordstream.flow.document.Graph` opens a graph file, derives a model from it and changes it by patching the YAML
text. A comment, a `$VARIABLE` and the order of the keys stay as they were written; the file is never dumped again.

```python
from recordstream.flow.document import Graph

graph = Graph.open("count.yaml")
[node.name for node in graph.model.nodes]      # ['double', 'shift', '<host>']
graph.check()                                  # [] — the located problems of the graph

graph.set_param("double", "factor", 4.0)       # one line of the file changes
graph.add_step("again", "shift", "mypackage.Scale", {"factor": 3.0})   # a new step after `shift`
graph.rename_node("shift", "plus")             # every `from: shift` follows
graph.remove_step("double")
graph.write()                                  # [PosixPath('count.yaml')] — the files written
```

## What an edit does

- It changes the text the `Graph` holds. Nothing is on disk until `write()`.
- It is checked first. The changed text is derived and checked; an edit that adds a problem raises `ValueError` with
  the problem and its `file:line:col`, and changes nothing.
- A parameter the graph declares as a setting (its `app:` block, [settings.md](settings.md)) goes to
  `<graph>.settings.yaml`. Any other parameter is patched in the graph file.
- A graph that offers its settings only (`app: {graph: settings-only}`) refuses every other change.

## The edits

| Call | What changes |
| --- | --- |
| `set_param(node, param, value)` | one parameter of one node |
| `set_map(node, param, entries)`, `set_slot(node, slot, class_path, params)` | a mapping parameter; the object in a slot of a node |
| `set_settings({key: value, …})` | several settings, by their keys (`flow.double.op.factor`), as one edit |
| `reset_settings()` | every setting back to the graph's own value |
| `add_step(name, after, class_path, params)` | a flow step, or a member of an op list, after `after` |
| `remove_step(name)`, `remove_steps(names)` | steps or list members |
| `move_member(name, index)`, `move_members(names, index)` | the order of a list's members |
| `add_node(class_path, params)` | a top-level object of its own |
| `add_wire(source, source_socket, target, target_socket)`, `remove_wires(wires)` | a wire |
| `rename_node(old, new)` | a node's name, and every reference to it |
| `convert_to_subgraph`, `extract_steps`, `include_steps`, `insert_steps` | steps into a subgraph or a steps file |
| `copy_text`, `paste_text`, `template_text`, `replace_text` | steps as YAML text; the whole text |

Node names are the tracer's: a flow step by its key, a list member `stream.ops[1]`, a nested object `stream.source`,
a node inside a subgraph `prep/grey`.

## What a node is drawn as

The model gives every node a kind and typed sockets, read from what its class declares:

- Its kind is its confluid category (`op`, `source`, `engine`, `sink`, `value`, `contract`, `runnable`; a `summary`
  and a `view` are values). A class whose category does not say it, or that has none because no editor's palette
  should offer it, declares `node_kind`: a `Subgraph` and an `Algorithm` do, both of category `op`.
- A slot is wired by its name when the engine's grammar names it (`source`, `ops`, `sink` …). Any other wired slot,
  and each `@output`, is typed by `sockets`:

```python
@configurable(category="value")
class Measure:
    sockets = {"picture": "Image", "level": "number"}   # the slot `picture`, the output `level`
```

A class that declares neither is still drawn, from its shape (a `run()`, a call with a record, iteration) and its
annotations. `guesses(cls)` lists what was guessed; recordstream's own classes guess nothing, so a reader without
Python's introspection draws them the same.

## The two cards of a contract

A contract written as [`takes` / `gives`](graph-contract.md#two-blocks-takes-and-gives) is two nodes: `<host>` with
`side` `"takes"`, whose outputs are what the app hands in, and the contract with `side` `"gives"`, whose inputs are what
it gets back. Each socket says the `section` it stands under (`dataset · train, val`, `record`, `boxes`) and whether it
is `optional`. `rows` are the lines no wire ends at, a `Row(name, section, node, param, value, schema)` each:

- a value a person sets, the parameter `param` of the node `node`; a blank `node` is a value at the top of the graph
  (`batch_size`), which `set_param("", "batch_size", 16)` sets and `top_setting("batch_size")` reads;
- a plain name with a blank `param`: a metric, the file a model is kept in.

`add_wire` and `remove_wires` write names into the blocks: `add_wire("stream", "stream", "contract", "stream")` writes
`from: stream` under `gives: dataset:`. `rename_node` follows the names there. `setting_values()` answers every setting's
value as held now, `{key: value}`.

## What a `Graph` does not keep

No undo history, no saved baseline and no drawing. `write()` compares the held text with the disk at that moment
and writes what differs. An application that needs more subclasses `Graph` and overrides the hooks an accepted edit
calls: `_accepted`, `_renamed`, `_members_shifted`, `_members_reordered`, `_places`, `_fresh_settings`, `_derived`
and `_one_edit`. They do nothing in `Graph`.
