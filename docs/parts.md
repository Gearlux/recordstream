# The parts of a record (`part_records`, `part_graph`, `read_record` at any depth)

A record may hold a set of parts: a picture its boxes, a capture its regions, a region the bursts inside it. Each
part can be a record of its own — a box's own picture, a region's own samples — and a part may hold parts again, to
any depth. Which record a part becomes is decided by the package that owns the set's TYPE, in a graph it ships, never
by whoever shows the part: a viewer, an MCP tool and an app all ask recordstream, and recordstream runs that graph.

- [Taking a set apart](#taking-a-set-apart-part_records)
- [The graph a type names](#the-graph-a-type-names-part_graph)
- [Writing a part graph](#writing-a-part-graph)
- [A part that fails](#a-part-that-fails)
- [Reading a part again, at any depth](#reading-a-part-again-at-any-depth-read_record)
- [Boxes: the picture cut to each box](#boxes-the-picture-cut-to-each-box-cutboxes)
- [What is refused](#what-is-refused)

## Taking a set apart (`part_records`)

```python
import numpy as np
from recordstream import Boxes, Image, part_records

picture = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
record = {
    "record_id": "pictures#3",
    "image": Image(picture),
    "target": Boxes(boxes=[[4, 6, 20, 30], [40, 10, 52, 18]], labels=[1, 0], canvas=(48, 64), classes=["cat", "dog"]),
}

parts = part_records(record, "target")
parts.records[0]["record_id"]          # 'pictures#3@target.0'
parts.records[0]["parent_id"]          # 'pictures#3'
parts.records[0]["image"].shape        # (24, 16, 3) — the picture cut to the box [4, 6, 20, 30]
parts.records[1]["image"].shape        # (8, 12, 3)
parts.records[1]["box"].labels         # [0] — the box itself travels with its record
parts.failed                           # {}
```

`part_records(record, entry)` hands ONE record to the graph the type of `record[entry]` names and answers a
`Parts`:

| member | what it holds |
| --- | --- |
| `records` | the record of each part, by its place in the set — the place its id names, `<record id>@<entry>.<place>` |
| `failed` | the reason of each part the graph failed on, by its place (next sections) |

A part the graph made no record of (a step dropped it) is in neither. The record must carry its id: read the dataset
through `IdentifiedSource`, or give it a `record_id`.

A host that holds its OWN copy of a part graph — a type's graph with a person's settings over it, one graph taking
every set it knows — runs it once with `parts_of(record, graph)`: every part it makes, by the entry of the set each
is a part of (`{"regions": Parts(...), "predictions": Parts(...)}`), a set it made no part of absent. `part_records`
also takes such a graph (`graph=`) for one set. Both run the graph the same way (next sections).

## The graph a type names (`part_graph`)

A set's type says which graph takes it apart with two class attributes, written by the package that owns the type:

```python
# recordstream/items.py — recordstream's own
@dataclass
class Boxes:
    part_graph: ClassVar[str] = "graphs/box.yaml"   # beside this module: recordstream/graphs/box.yaml
    part_graph_reads: ClassVar[str] = "boxes"       # the graph's setting that takes the set's entry
```

- `part_graph` is a path beside the module of the class that sets it — the graph ships with the package that owns the
  type, inside it (`[tool.setuptools.package-data]`) — or an absolute path.
- `part_graph_reads` is the name of a setting of the graph: the graph is loaded with `{<part_graph_reads>: <the
  set's entry>}` laid over it, confluid's own broadcasting, so one graph serves every set of its type whatever entry
  the set is under (`target`, `predictions`, `found`).
- A type that names no graph has no parts: `part_graph(value)` answers `None` and `part_records` refuses in words.
- A subclass inherits its base's graph; one that sets `part_graph` itself names its own.

`part_graph(value)` answers the file a set's parts come from, for a reader that wants to show or check it.

## Writing a part graph

A part graph is an ordinary recordstream graph document: a `Stream` with no source of its own, delivered through a
`GraphContract` that takes records. recordstream's own, for `Boxes`:

```yaml
stream: !class:recordstream.core.stream.Stream
  ops:
    - !class:recordstream.ops.image.CutBoxes
      boxes: target       # the set's entry: replaced by the one asked for (part_graph_reads)
      picture: image
      output: image
contract: !class:recordstream.ops.contract.GraphContract
  name: a box's own picture
  inputs: {records: Stream}
  outputs: {stream: Stream}
  delivered:
    stream: !ref:stream
```

What a part graph must do:

- **Make one record per part, named by it.** The first step that makes several records of one (an `ExpandTransform`:
  `BoxesToRecords`, `CutBoxes`, a domain's own cut) names each `<record id>@<entry>.<place>` —
  `derive(record, box_region(entry, place))`. A record it makes that names no part of the set asked for is refused.
- **Read the set from the setting `part_graph_reads` names.** That setting receives the entry asked for.
- **Take its record as handed.** Its `Stream` has no source: `part_records` feeds it the one record.

The steps after the first expanding one run once per part — draw its picture, measure it — and the graph's
`records:` contract, when it declares one, is checked on every part's record.

## A part that fails

The graph runs in two steps: its ops up to and including the first that makes several records of one make the parts'
records; the remaining ops then run once per part. So a part that cannot be finished fails ALONE:

```python
parts = part_records(capture, "regions")
parts.records.keys()        # dict_keys([0, 2])
parts.failed                # {1: '<the words its step raised>'} — region 1 failed; 0 and 2 were made
```

A failure before the parts have records — the first step itself, on the whole record — is the graph's: a
`PartError` naming the graph and the record.

## Reading a part again, at any depth (`read_record`)

`read_record(stream, record_id)` reads any record of a dataset again by its id, at any depth, one `@` at a time:

1. **The listed record the id begins with** — `listed_root(record_ids(source), record_id)`: the id itself when the
   source lists it, else the longest listed id it begins with followed by `@` (`d#1@target.0` begins with `d#1`,
   never with `d#10`).
2. **The records the dataset's own ops make of it**: that one record is run alone through a copy of the stream. A
   record they make under the id is the answer — a part the dataset cut itself is the dataset's own.
3. **Parts the dataset never cut**: below the deepest record the ops made that the id begins with, each further `@` is
   one level of parts, made by `part_records` with the graph of THAT level's set's type.

```python
from recordstream import read_record

read_record(pictures, "$DATA_ROOT#a/1.png@target.1")                  # a box: Boxes' own graph cuts its picture
read_record(captures, "$DATA_ROOT#a.sigmf-meta@regions.2@bursts.0")   # a region of a capture, then a burst inside it
```

Each level asks the type of the set it meets: a capture's `regions` are taken apart by the graph the regions' type
names, and the region's record's `bursts` by the graph of the bursts' type. A dataset of pictures and boxes is two
levels; nothing limits the depth.

`listed_root` is public: whoever must find which listed record an id comes from (to open it, to pick it from a
source) asks it, so the rule is written once.

## Boxes: the picture cut to each box (`CutBoxes`)

`CutBoxes` (`recordstream.ops.image`) is the one step of `Boxes`' graph: one record per box (the records
`BoxesToRecords` makes — the box, its label and score, the two ids), each given the pixels its box covers.

- **Where the box lies** is `describe_record`'s one rule: a stated `canvas` lies on the first picture of that size,
  else on the default picture (`picture`), stretched over it. A box stated on a 96 x 128 canvas over a 48 x 64
  picture is cut at half its numbers.
- **Which pixels** are the cells the box's place falls in, half-open, as `Raster.outlined` draws it: every pixel it
  touches; a box narrower than a pixel is that one pixel. `[2.5, 1.2, 5.1, 4.0]` cuts columns 2 to 5 and rows 1 to 3.
- **What is cut** is the one renderer's raster of the picture (`describe.raster_of`): a colour picture as
  `(H, W, 3)`, a plane of values as it is (cut, never coloured), kept as an `Image` under `output`.
- **The box lies where it is drawn**: once its picture is cut, the record's `box` is stated on the cut picture — its
  place in the picture's pixels moved by the cut, its `canvas` the cut's size. `[2.5, 1.2, 5.1, 4.0]` on an 8 x 10
  picture becomes `[0.5, 0.2, 3.1, 3.0]` on its 3 x 4 cut, so a drawing view outlines it on the part's own picture.
- A box whose cells all lie outside the picture, or whose place is not a number, keeps its record without a picture
  (and its box as its set stated it).
- `frame` (blank by default) names the frame the cut picture is in: the mapping from the picture as stored,
  `(1, 1, -x0, -y0)`, is then written into the box's record's `frames` entry, so a position on the cut picture
  can be taken back to the stored one.

## What is refused

Each as a `PartError` (a `ValueError`), in words, from `part_records`; `read_record` answers each as `NoSuchRecord`
(a `KeyError`) naming the id:

| what | the words |
| --- | --- |
| a record without its id | `the record carries no 'record_id', so its parts cannot be named — read the dataset through IdentifiedSource` |
| an entry the record does not hold | `the record holds no 'target' (it holds: image, record_id)` |
| a set whose type names no graph | `'class' holds a Label, which names no part graph (part_graph) — its parts cannot be made` |
| a graph with no contract, or two | `…: the graph has no GraphContract root — a part graph says what it delivers through one contract` |
| a graph whose Stream has a source | `…: its Stream has a source of its own — a part graph is handed the one record it takes apart` |
| a record the graph made that names no part of the set | `…: a record the graph made names no part of 'target' pictures#3 holds — its record_id is …` |
| (`read_record`) a place the set does not hold | `'#0' has no part '#0@target.5' — its parts of 'target': #0@target.0, #0@target.1` |
| (`read_record`) a part the graph failed on | `'#0@regions.1' could not be made: <the step's own words>` |
