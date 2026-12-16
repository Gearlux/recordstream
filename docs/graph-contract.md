# Graph contracts — what one graph takes from its host and must deliver back

A consuming workspace opens several graphs — one that delivers its records, one that turns
dropped files into records, one that consumes the records it labelled — and each must deliver
something different. `recordstream.ops.contract.GraphContract` states that per graph, as DATA:
a map of named, typed slots. A visual editor draws every graph's boundary from it (a root node
whose input sockets are the `outputs`; an input node whose output sockets are the `inputs`),
its export writes what the author wired into `delivered`, and the host refuses a graph that
delivers less than it promised — in the same words, because `check()` is the ONE verification
both of them call.

[`RecordContract`](../README.md) states what each RECORD carries at one point of a chain; a
`GraphContract` states what a whole GRAPH hands back. The two meet in `records`: the graph
contract appends a `RecordContract` as the delivered stream's last op.

## Two blocks: `takes` and `gives`

A contract says what a person picks or does in the app (`takes`) and what the app shows or keeps (`gives`):

```yaml
scores: !class:curaitor.ops.FlagOutliers {method: iforest, contamination: 0.1}
stream: !class:recordstream.core.stream.Stream
  ops:
    - !ref:scores
contract: !class:recordstream.ops.contract.GraphContract
  name: outliers of a dataset
  takes:
    dataset:
      record: {embedding: Embedding}
    methods:
      outliers: {pick: FlagOutliers.method, parameters: [FlagOutliers.contamination]}
  gives:
    dataset:
      from: stream
      record:
        outlier: bool
        outlier_score: float
        projection: Optional[Any]
```

A type is written as in an algorithm's `compute`: an item type (`Image`), a plain type (`str`, `int`, `float`,
`bool`), `Any`, or `Optional[…]` of one for an entry a record may lack. Write an `Optional[…]` on a line of its own:
inside `{…}` YAML reads its brackets as a list.

| `takes` | meaning | example |
| --- | --- | --- |
| `dataset` | the records the app hands in: what each carries, the parts it must have, and the key its folder is put in | `{to: dataset_dir, parts: [train, val], record: {image: Image, target: Boxes}}` |
| `datasets` | several, by name | `{candidate: {}, reference: {}}` |
| `record` | the one open record, entry by entry | `{input: Image, annotations: Boxes}` |
| `model` | the parameter that holds the model | `ExtractImageEmbedding.model_name` |
| `methods` | each choice of method: what picks it, and the parameters that go with it | `{map: {pick: ProjectEmbeddings.method}}` |
| `parameters` | what else a person sets | `[batch_size, FindSimilarRecords.k]` |
| `selection` | the box drawn on the record: the two parameters each axis fills, how it `grow`s, the `range` read when nothing is drawn | `{y: [top, bottom], grow: {step: 0.05, max: 0.25, stop: cell.refused}}` |
| `values` | anything else the app hands in, by kind | `{files: "List[str]"}` |

| `gives` | meaning | example |
| --- | --- | --- |
| `dataset` | the stream handed back, and what each record carries; without `from`, a graph still to be wired; `{type: Label, from: class}` for an entry kept under another name | `{from: stream, record: {image: Image}}` |
| `record` | what the one record carries when the graph is done | `{psd: Any}` |
| `plot` | the entry that is the plot, or a list of them | `psd` |
| `label` | the path, in the record, of the label the graph found | `cell.annotation.label` |
| `boxes` | entries that are boxes the graph found | `{found: Boxes}` |
| `classes` | the class names: what declares them, or the names | `data`, `[cat, dog]` |
| `view` | the [drawing view](views.md); the app has its own when there is none | `drawing` |
| `sink` | the sink | `kept` |
| `model`, `metrics` | the file a training keeps its model in, and what it measures | `checkpoints/model.safetensors`, `[val/map_50]` |

A graph gives a `dataset`, or answers one record (`record`, `plot`, `label`, `boxes`); never both.

**A dataset handed over as a folder** (`to`) is read by the sources the key is wired into, so an app knows which folders
fit without being told. Two words of the `dataset` block say it where the graph's own sources do not: `read_by`, the
class (or a list) such a folder is read by, as a sink names it in its own `read_by` ([storage](storage.md)); and
`written_as`, what a person calls such a folder (`a YOLO folder`).

**What a person sets is listed here, not in an `app:` block.** The model, the methods and the parameters are the
graph's [settings](settings.md), in that order: `<node or Class>.<parameter>`, or the bare key of a value at the top
of the graph. The `selection` is its box ([`Pane`](architecture.md), `flow/box.py`). A graph that also lists them
under `app: inputs` or `app: box` is told so.

**An axis of a selection** is `y` or `x`. A domain package may register a word for one,
`recordstream.sides.register_axis("time", "y")`, as it registers its item types.

**Names, never references.** `from: stream` names the object at the top of the graph called `stream`. With
`from: !ref:stream` confluid would hold that object inside the block and hand it the block's other keys: a stage with
a parameter `model` would be given the contract's `model`. One function finds a graph's contract and looks the names
up:

```python
from recordstream.ops.contract import contract_in, contract_of

contract = contract_of(confluid.load(text), "outliers")     # refused when the graph has none, or two
contract.taken.methods["outliers"].pick                      # 'FlagOutliers.method'
contract.given.record.types                                  # {'outlier': 'bool', 'outlier_score': 'float', 'projection': '*'}
fed = contract.with_stream(Stream(source=records, ops=contract.delivered["stream"].ops))
for record in fed.stream(): ...                              # each checked for what the contract gives
```

`contract_in` answers `None` for a graph without one.

## The older form: maps

A contract may instead be written as the maps below, which is how a contract of two blocks is read too: `inputs`,
`outputs`, `records`, … are worked out from the blocks, so a program asks the same attributes of either. One contract
is written one way; a map beside the blocks that says something else is refused. The rest of this page describes the
maps.

| key | meaning | example |
| --- | --- | --- |
| `name` | the graph, as a refusal names it | `classification source` |
| `inputs` | `{slot: kind}` the HOST provides when it runs the graph | `{files: "List[str]"}` |
| `outputs` | `{slot: kind}` the graph must deliver — EVERY entry is required | `{stream: Stream, classes: "List[str]"}` |
| `records` | `{entry: item type}` every record of a delivered stream carries | `{input: Image, target: Label}` |
| `optional` | `{slot: kind}` the graph MAY deliver — only where the host has its own answer when it is left unwired | `{classes: "List[str]"}` |
| `optional_records` | `{entry: item type}` a record of a delivered stream MAY carry — only where the host has its own answer for a record without it | `{projection: "*"}` |
| `delivered` | `{slot: value}` — what the drawn graph wired into each output, and into each `records` entry the key it is read from; written by the editor, read by the host | `{stream: !ref:stream, classes: [cat, dog], input: image}` |

A kind is one of the graph slot kinds — `Stream`, `Source`, `Sink`, `Op`, `Record`, `View`, `List[str]`,
`str`, `int`, `float`, `bool` — or any registered item type name (`Image`, `Label`, `Boxes`, …).
Every entry of `outputs` and of `records` is required. What the host can do without is declared apart: a slot
under `optional`, a record entry under `optional_records`. A record entry's type may be `"*"`: any value.

## A source graph: records plus their class vocabulary

The workspace declares the contract; the author wires a Stream and the class names; the saved
document carries the contract with its `delivered` map:

```yaml
data: !class:recordstream.sources.huggingface.HuggingFaceSource {path: ylecun/mnist, split: train}
stream: !class:recordstream.core.stream.Stream
  source: !ref:data
source: !class:recordstream.ops.contract.GraphContract
  name: classification source
  outputs: {stream: Stream, classes: "List[str]"}
  records: {image: Image, class: Label}
  delivered:
    stream: !ref:stream
    classes: !ref:data          # the source declares its own class names — or type them: [cat, dog]
```

The host reads it through three calls:

```python
contract = confluid.load(text)["source"]
contract.check()                 # every refusal below, or nothing
stream = contract.stream()       # a NEW Stream: the delivered one's source and ops, the records contract appended
contract.class_names             # ['0', '1', …, '9'] — read from the wired source's declaration
```

`stream()` never rewrites the delivered Stream (it is the document's object); the returned
Stream carries `class_names` too, so the vocabulary travels with the records.

## Wiring a record entry: the root's names, the source's keys

A host reads records by the root's names (`input`, `target`); a source writes its own (a
HuggingFace source writes `image` and `class`, and declares them in `produces`). A visual editor
draws each `records` entry as an input of the root and each declared entry of a source as an
output; a wire from `image` into `input` is saved as the key it is read from:

```yaml
data: !class:recordstream.sources.huggingface.HuggingFaceSource {path: ylecun/mnist}
stream: !class:recordstream.core.stream.Stream
  source: !ref:data
contract: !class:recordstream.ops.contract.GraphContract
  name: classification source
  outputs: {stream: Stream, classes: "List[str]"}
  records: {input: Image, target: Label}
  delivered:
    stream: !ref:stream
    classes: !ref:data
    input: image                # the root's `input` is the source's `image`
    target: class
```

`stream()` hands every record on with those entries under the root's names — the host sees
`input` and `target`, the other entries ride along — and `wired_entries()` answers
`{"input": "image", "target": "class"}`. No rename step is drawn: the wire says it. An entry
nothing is wired into is read under its own name, so a chain that already writes `input` needs
no wire.

The same refusal the outputs get covers a wired entry: an entry named like an output, or like a
constructor parameter of a delivered object, is refused at declaration time (confluid would push
the key into that parameter).

## A slot the host can do without (`optional`)

Every entry of `outputs` is required. A slot the host has its own answer for is declared apart,
under `optional`: a graph of dropped files may type its own class list, and when it leaves the slot
unwired the host uses its source graph's. Wired, an optional slot is checked like an output (an
empty typed list is refused); unwired, it is never missing.

```yaml
class_list: !class:recordstream.ops.contract.ClassNamesOutput {names: [cat, dog]}
contract: !class:recordstream.ops.contract.GraphContract
  name: classification files
  inputs: {files: "List[str]"}
  outputs: {stream: Stream}
  optional: {classes: "List[str]"}
  records: {input: Image}
  delivered:
    stream: !ref:stream
    classes: !ref:class_list        # leave this line out and the host answers with its own list
    input: image
```

A slot declared both under `outputs` and under `optional` is refused, and so is an optional slot
named like a constructor parameter of a delivered object (the broadcast rule below).

## The view a graph's records are drawn by (`View`)

A graph may state the [drawing view](views.md) its records are drawn by, with the view's settings, as a slot of
kind `View`. It is declared under `optional`: a host that draws records hands the wired view to
[`views_of`](views.md#what-draws-a-record-and-its-plots-views_of) as `own`, and draws a record by it when it draws the
record; when the graph wires none, or the view draws no entry of a record, the rest of `views_of`'s order answers —
the record's picture, the drawing its item types declare, the first view `views_for` offers.

```yaml
drawn_by: !class:recordstream.views.ImageView
  entry: heat                       # the view's settings are written here, as any node's
contract: !class:recordstream.ops.contract.GraphContract
  name: heat maps
  outputs: {stream: Stream}
  optional: {view: View}
  delivered:
    stream: !ref:stream
    view: !ref:drawn_by             # leave this line out and the host draws by views_of's order
```

The host reads the built view from `contract.delivered["view"]`, calls its `render(record, size=…)` and colours
the answer in the view's `colormap` (`raster.rgb(view.colormap)`). Wired, the
slot must hold a drawing view (a subclass of `recordstream.views.View`); anything else is refused. In a graph's
drawing a view's card offers a `View`, and only a view meets the slot.

## A record entry a record may lack (`optional_records`)

Every entry of `records` is required of every record. An entry a step writes for only some records — a map's
coordinates, for the records that have a vector — is declared under `optional_records`, when the host has its own
answer for a record without it. It is wired like a `records` entry, by the key it is read from:

```yaml
stream: !class:recordstream.core.stream.Stream
  source: [{umap_map: [1.0, 2.0]}, {file: x.png}]
contract: !class:recordstream.ops.contract.GraphContract
  name: analysis
  outputs: {stream: Stream}
  optional_records: {projection: "*"}
  delivered:
    stream: !ref:stream
    projection: umap_map        # the root's `projection` is the chain's `umap_map`
```

```python
contract = confluid.load(text)["contract"]
contract.check()
list(contract.stream())          # [{'projection': [1.0, 2.0]}, {'file': 'x.png'}]
contract.wired_entries()         # {'projection': 'umap_map'}
```

A record that carries the entry hands it on under the root's name, and its type is checked like a `records`
entry's. A record without it passes as it is. With no wire the entry is read under its own name. An entry declared
both under `records` and under `optional_records` is refused, and so is one named like an output or like a
constructor parameter of a delivered object.

Declared with a type, the entry is known before any record carries it. A dataset is
[described](views.md#what-a-dataset-holds-describe) from its first record, and a folder of pictures may start with
one that is not labelled yet:

```yaml
contract: !class:recordstream.ops.contract.GraphContract
  name: pictures
  outputs: {stream: Stream}
  records: {image: Image}
  optional_records: {target: Boxes}     # a picture not labelled yet has no `target`
  delivered:
    stream: !ref:stream
```

```python
describe(contract.stream()).fields["target"]                 # Field(type='Boxes'), whatever the first record carries
ClassCounts(entry="target").summarize(contract.stream())     # counts the records that carry it; zeros where none does
```

So the classes of such a dataset are counted from its first labelled picture on, and before that each class the
dataset names counts 0. An entry declared as `"*"` says no type and is not listed.

## A graph with host inputs

An input is something the host has and the graph needs — the files a user dropped, the
records to annotate, a viewer's window. It is declared beside the outputs and is not checked
by `check()` (the host fills it when it runs the graph):

```yaml
files: !class:recordstream.sources.files.FilesSource {}     # the host fills `files` at run time
stream: !class:recordstream.core.stream.Stream
  source: !ref:files
  ops:
    - !class:recordstream.ops.formats.ReadFile {}
source: !class:recordstream.ops.contract.GraphContract
  name: files graph
  inputs: {files: "List[str]"}
  outputs: {stream: Stream}
  delivered:
    stream: !ref:stream
```

## The class vocabulary slot is `classes`

A source graph delivers its class names under the output slot **`classes`** (kind
`List[str]`), which takes either form:

| you wire | the document keeps | `class_names` reads |
| --- | --- | --- |
| a typed list — `classes: [cat, dog]` | the list | `['cat', 'dog']` |
| a producer that declares `class_names` — a HuggingFace source, a `ClassNamesOutput`, a `ClassNamesScan` | the producer, so where the names came from stays visible | its declaration, as strings |

The slot is deliberately NOT named `class_names`, and the contract refuses that name. confluid
resolves `delivered:` as an ordinary mapping: a key in it that a SIBLING's constructor takes as
a parameter is pushed into that sibling, and `class_names` is a constructor parameter of
`Stream`. On the same document, differing in one word:

```yaml
names: !class:recordstream.ops.contract.ClassNamesOutput {names: [cat, dog]}
stream: !class:recordstream.core.stream.Stream
  source: [{a: 1}]
source: !class:recordstream.ops.contract.GraphContract
  name: classification source
  outputs: {stream: Stream, class_names: "List[str]"}     # CON — collides with Stream(class_names=…)
  delivered:
    stream: !ref:stream
    class_names: !ref:names
```

```
ConstructionError: Failed to construct Stream at <unicode string>:2:9: 1 validation error for StreamConfig
```

The `ClassNamesOutput` landed in `Stream(class_names=…)`, which takes a list of strings. With a
LITERAL list under `class_names:` the document loads — and the list is silently pushed into the
Stream (`Stream.class_names == ['cat', 'dog']`, though the Stream never declared them). Renamed:

```yaml
  outputs: {stream: Stream, classes: "List[str]"}         # PRO — no delivered object takes `classes`
  delivered:
    stream: !ref:stream
    classes: !ref:names
```

```
loaded; delivered = {stream: Stream, classes: ClassNamesOutput}; class_names == ['cat', 'dog']; the Stream's own class_names is None
```

The same collision can hit any slot, so the rule is general: an output slot may not share its
name with a constructor parameter of ANY delivered object. `check_declaration()` refuses it
naming the parameter and the object; with nothing delivered yet (the editor's draw-time check)
there is no object to collide with, so the check bites when the graph is applied.

## Refusals

A block that cannot be read is refused where the contract is built, naming the place and what may stand there:

| you did | it says |
| --- | --- |
| misspelled a key | `g: takes has no 'data' — it may say: dataset, datasets, record, model, methods, parameters, selection, values` |
| wrote `"*"` | `g: takes: record: input is '*' — any type is written Any` |
| named an object the graph does not hold | `g: gives stream is read from 'strem', which is nothing at the top of the graph (it holds: scores, stream)` |
| took the contract without `contract_of` | `g: gives stream is read from 'stream', which was not looked up — take the contract with contract_of(document)` |
| named a type nobody registered | `g: takes 'input' of type 'Imag', which is neither a plain type (str, bool, int, float), Any, nor a registered item type` |
| gave a dataset and a plot | `g: gives has both dataset and plot — a graph gives one or the other` |

Every refusal is a `ContractError` and names the graph first. They are checked in this order,
so the first one a reader sees is the one to act on:

| you did | it says |
| --- | --- |
| declared a kind outside the vocabulary | `classification source: output 'x' declares the type 'Widget', which is neither a graph slot type (Stream, Source, Sink, Op, Record, View, List[str], str, int, float, bool) nor a registered item type` |
| named an output like a parameter of a delivered object | `classification source: output 'class_names' shares its name with a parameter of Stream (delivered as 'stream'); confluid would push the slot's value into that parameter — rename the slot (the class vocabulary slot is 'classes')` |
| the same, for any other parameter | `files: output 'source' shares its name with a parameter of Stream (delivered as 'stream'); confluid would push the slot's value into that parameter — rename the slot` |
| left an output unwired | `classification source: 'classes' is not delivered — wire it in the graph (this graph delivers: stream, classes)` |
| wired a Stream nothing feeds | `classification source: the Stream delivered as 'stream' has no source — connect a Source to it` |
| wired a source where a Stream is expected | `classification source: 'stream' is a list, not a Stream — put a Stream between them` |
| typed an empty list of names | `classification source: 'classes' resolved to [] — wire a class_names output (a HuggingFace source has one) or a Value list into it` |
| typed something that is not a list | `classification source: 'classes' is a str, not a list of names` |
| wired a producer that declares no class names | `classification source: 'classes' is delivered by a FilesSource, which declares no class names — wire a source that does (a HuggingFace source has one) or type the names as a list` |
| asked a sink graph for its stream | `sink: this graph delivers no stream (it delivers: sink)` |
| wired what is no view into a `View` slot | `pictures: 'view' is a Stream, not a View — wire a drawing view into it (a class registered under the category 'view')` |
| declared a slot both as an output and as optional | `g: 'classes' is declared both as an output and as an optional slot — give it one place` |
| declared a record entry with an output's name | `g: 'stream' is declared both as an output and as a record entry — they are wired into the same place, so give them different names` |
| declared a record entry both as required and as optional | `g: 'projection' is declared both as a record entry and as an optional one — a record must carry it or may lack it, so give it one place` |
| wired a record entry to something that is not a key | `classification source: the record entry 'input' is wired to 3 — it names the entry it is read from, a word like 'image'` |

One more is raised where the stream is READ, not where the graph is applied — the `records`
contract runs as the delivered stream's last op, so a record missing a declared entry is refused
the moment it is produced:

```
classification source: record #0 has no entry 'input' (expected Image); present: note[str]
```

An optional entry of the wrong type is refused the same way, for the records that carry it:

```
analysis: record #0 entry 'picture' is a int, expected Image; present: picture[int]
```

and, for an entry wired to a key the records lack:

```
classification source: record #0 has no entry 'image' (wired into 'input', expected Image); present: picture[Image], class[Label]
```

## See also

- [graph.md](graph.md) — `flow:` documents and the `FlowGraph` engine the graph itself is written in
- [sources.md](sources.md) — the sources a graph wires, including which declare their own `class_names`
- [architecture.md](architecture.md) — the rationale behind the contract mechanisms
