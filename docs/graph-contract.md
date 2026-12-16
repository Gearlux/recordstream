# Graph contracts — what one graph takes from its host and must deliver back

A consuming workspace opens several graphs — one that delivers its records, one that turns dropped files into records,
one that consumes the records it labelled — and each takes and gives something different.
`recordstream.ops.contract.GraphContract` states that per graph, as data: a block of what it `takes` and a block of
what it `gives`. A visual editor draws the two blocks as two cards and saves a wire into them as a name; the app refuses
a graph that gives less than it says, in the same words, because `check()` is the one verification both of them call.

[`RecordContract`](../README.md) states what each RECORD carries at one point of a chain; a `GraphContract` states what
a whole GRAPH hands back. The two meet in the given records: the graph contract appends a `RecordContract` as the last
step of the stream it gives.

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

## What a program reads of it

`contract.taken` and `contract.given` hold the two blocks. The slots are also worked out from them, for an app that asks
by name; none of these is written:

| attribute | what it holds | from |
| --- | --- | --- |
| `inputs` | `{slot: type}` the app hands in: each dataset (a `Stream`, called `records` when there is one), the open record's entries, the other values | `takes: dataset`, `datasets`, `record`, `values` |
| `outputs` | `{slot: type}` the graph must give | `gives: dataset` (the slot `stream`), `sink`, `classes`, and a `view` marked as required |
| `optional` | `{slot: type}` the app can do without: it has its own answer | `view`, and a slot written `Optional[…]` |
| `records` | `{entry: type}` every given record carries | `gives: dataset: record`, or `record` |
| `optional_records` | `{entry: type}` a given record may lack | its `Optional[…]` entries |
| `delivered` | `{slot: object}`: what the names were looked up to | the names |

A slot of `values` is one of `Stream`, `Source`, `Sink`, `Op`, `Record`, `View`, `List[str]`, `str`, `int`, `float`,
`bool`, or a registered item type (`Image`, `Label`, `Boxes`, …).

## A source graph: records plus their class names

```yaml
data: !class:recordstream.sources.huggingface.HuggingFaceSource {path: ylecun/mnist, split: train}
stream: !class:recordstream.core.stream.Stream
  source: !ref:data
source: !class:recordstream.ops.contract.GraphContract
  name: classification source
  gives:
    dataset:
      from: stream
      record: {image: Image, class: Label}
    classes: data               # the source declares its own class names — or type them: [cat, dog]
```

The app reads it through three calls:

```python
contract = contract_of(confluid.load(text))
contract.check()                 # every refusal below, or nothing
stream = contract.stream()       # a NEW Stream: the given one's source and ops, the record's types checked last
contract.class_names             # ['0', '1', …, '9'] — read from the wired source's declaration
```

`stream()` never rewrites the Stream of the graph (it is the document's object); the returned Stream carries
`class_names` too, so the names travel with the records.

## Wiring a record entry: the root's names, the source's keys

An app reads records by its own names (`input`, `target`); a source writes its own (a HuggingFace source writes `image`
and `class`, and declares them in `produces`). An entry says which key it is read from:

```yaml
contract: !class:recordstream.ops.contract.GraphContract
  name: classification source
  gives:
    dataset:
      from: stream
      record:
        input: {type: Image, from: image}       # the graph's `input` is the source's `image`
        target: {type: Label, from: class}
    classes: data
```

A visual editor draws each entry as an input of the `gives` card and each declared entry of a source as an output; a
wire from `image` into `input` is saved as `from: image`. `stream()` hands every record on with those entries under the
graph's names — the app sees `input` and `target`, the other entries ride along — and `wired_entries()` answers
`{"input": "image", "target": "class"}`. An entry without a `from` is read under its own name, so a chain that already
writes `input` needs no wire.

## A slot the host can do without (`optional`)

A slot the app has its own answer for is written `Optional[…]`: a graph of dropped files may type its own class names,
and when it leaves the slot unwired the app uses its source graph's. Wired, it is checked like any other (an empty typed
list is refused); unwired, it is never missing.

```yaml
class_list: !class:recordstream.ops.contract.ClassNamesOutput {names: [cat, dog]}
contract: !class:recordstream.ops.contract.GraphContract
  name: classification files
  takes:
    values: {files: "List[str]"}
  gives:
    dataset:
      from: stream
      record: {input: Image}
    classes:
      type: Optional[List[str]]
      from: class_list                # leave this line out and the app answers with its own list
```

## The view a graph's records are drawn by (`View`)

A graph may state the [drawing view](views.md) its records are drawn by, with the view's settings. A `view` is optional
as it stands: a host that draws records hands the wired view to
[`views_of`](views.md#what-draws-a-record-and-its-plots-views_of) as `own`, and draws a record by it when it draws the
record; when the graph wires none, or the view draws no entry of a record, the rest of `views_of`'s order answers —
the record's picture, the drawing its item types declare, the first view `views_for` offers.

```yaml
drawn_by: !class:recordstream.views.ImageView
  entry: heat                       # the view's settings are written here, as any node's
contract: !class:recordstream.ops.contract.GraphContract
  name: heat maps
  gives:
    dataset: {from: stream}
    view: drawn_by                  # leave this line out and the host draws by views_of's order
```

The host reads the built view from `contract.delivered["view"]`, calls its `render(record, size=…)` and colours
the answer in the view's `colormap` (`raster.rgb(view.colormap)`). Wired, the
slot must hold a drawing view (a subclass of `recordstream.views.View`); anything else is refused. In a graph's
drawing a view's card offers a `View`, and only a view meets the slot.

## A record entry a record may lack

Every entry of a record is required of every record. An entry a step writes for only some records — a map's
coordinates, for the records that have a vector — is an `Optional[…]`, when the app has its own answer for a record
without it. It is wired like any other entry, by the key it is read from:

```yaml
stream: !class:recordstream.core.stream.Stream
  source: [{umap_map: [1.0, 2.0]}, {file: x.png}]
contract: !class:recordstream.ops.contract.GraphContract
  name: analysis
  gives:
    dataset:
      from: stream
      record:
        projection: {type: "Optional[Any]", from: umap_map}     # read from the chain's `umap_map`
```

```python
contract = contract_of(confluid.load(text))
contract.check()
list(contract.stream())          # [{'projection': [1.0, 2.0]}, {'file': 'x.png'}]
contract.wired_entries()         # {'projection': 'umap_map'}
```

A record that carries the entry hands it on under the graph's name, and its type is checked like a required entry's. A
record without it passes as it is.

Declared with a type, the entry is known before any record carries it. A dataset is
[described](views.md#what-a-dataset-holds-describe) from its first record, and a folder of pictures may start with
one that is not labelled yet:

```yaml
contract: !class:recordstream.ops.contract.GraphContract
  name: pictures
  gives:
    dataset:
      from: stream
      record:
        image: Image
        target: Optional[Boxes]     # a picture not labelled yet has no `target`
```

```python
describe(contract.stream()).fields["target"]                 # Field(type='Boxes'), whatever the first record carries
ClassCounts(entry="target").summarize(contract.stream())     # counts the records that carry it; zeros where none does
```

So the classes of such a dataset are counted from its first labelled picture on, and before that each class the
dataset names counts 0. An entry declared `Optional[Any]` says no type and is not listed.

## A graph the app hands something other than records

The files a person dropped, a viewer's window: such a thing is a slot of `values`, named and typed. The app fills it when
it runs the graph, into the parameter of that name of the source the records come from, so `check()` does not ask for it:

```yaml
files: !class:recordstream.sources.files.FilesSource {}     # the app fills `files` at run time
stream: !class:recordstream.core.stream.Stream
  source: !ref:files
  ops:
    - !class:recordstream.ops.formats.ReadFile {}
source: !class:recordstream.ops.contract.GraphContract
  name: files graph
  takes:
    values: {files: "List[str]"}
  gives:
    dataset: {from: stream}
```

## The class names (`classes`)

| you write | `class_names` reads |
| --- | --- |
| a typed list — `classes: [cat, dog]` | `['cat', 'dog']` |
| the name of an object that declares `class_names` — a HuggingFace source, a `ClassNamesOutput`, a `ClassNamesScan` | its declaration, as strings; the graph still shows where the names came from |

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

A key of the contract itself that is neither `name`, `takes` nor `gives` is a problem of the graph in an editor
(`a GraphContract has no 'outputs' — it says what the graph takes: and what it gives:`); a program that loads the file
does not see it. A contract with neither block is refused by `contract_of`:
`outliers: its GraphContract says neither what the graph takes nor what it gives — write the blocks takes: and gives: under it`.

Every refusal is a `ContractError` and names the graph first. `check()` gives these, in this order, so the first one a
reader sees is the one to act on:

| you did | it says |
| --- | --- |
| named a value's type nobody registered | `g: takes 'files' of type 'Widget', which is neither a graph slot type (Stream, Source, Sink, Op, Record, View, List[str], str, int, float, bool) nor a registered item type` |
| gave a record entry a slot's name | `g: 'stream' is declared both as an output and as a record entry — give them different names` |
| named an axis no box has | `g: takes a selection over 'depth' — an axis of a box is one of: y, x` |
| named one axis by two words | `g: y and time are the same axis of the selection — name it once` |
| left a slot unwired | `classification source: 'classes' is not delivered — wire it in the graph (this graph delivers: stream, classes)` |
| wired a Stream nothing feeds | `classification source: the Stream delivered as 'stream' has no source — connect a Source to it` |
| wired a source where a Stream is expected | `classification source: 'stream' is a list, not a Stream — put a Stream between them` |
| typed an empty list of names | `classification source: 'classes' resolved to [] — wire a class_names output (a HuggingFace source has one) or a Value list into it` |
| wired an object that declares no class names | `classification source: 'classes' is delivered by a FilesSource, which declares no class names — wire a source that does (a HuggingFace source has one) or type the names as a list` |
| asked a sink graph for its stream | `sink: this graph delivers no stream (it delivers: sink)` |
| wired what is no view into `view` | `pictures: 'view' is a Stream, not a View — wire a drawing view into it (a class registered under the category 'view')` |

One more is raised where the stream is READ, not where the graph is applied — the record's
types are checked by the given stream's last op, so a record missing a declared entry is refused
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
