# Sources — HuggingFace, splits, ranges, concatenation, differences, drawn settings (`recordstream.sources`)

`recordstream.sources` is a package with **one class per module**. Import from the package —
`from recordstream.sources import HuggingFaceSource, DatasetSplit, RangeSource, ConcatSource, DifferenceSource, DrawSource` —
but spell the **submodule** path in a config, because that is what `cls.__module__` says and
what a generated config emits:

| class | module | `!class:` path |
| --- | --- | --- |
| `HuggingFaceSource` | `huggingface.py` | `recordstream.sources.huggingface.HuggingFaceSource` |
| `DatasetSplit` | `split.py` | `recordstream.sources.split.DatasetSplit` |
| `RangeSource` | `range.py` | `recordstream.sources.range.RangeSource` |
| `ConcatSource` | `concat.py` | `recordstream.sources.concat.ConcatSource` |
| `DifferenceSource` | `difference.py` | `recordstream.sources.difference.DifferenceSource` |
| `DrawSource` | `draw.py` | `recordstream.sources.draw.DrawSource` |

The shorter `!class:recordstream.sources.HuggingFaceSource` still resolves (Confluid falls back to
a module-path import, and the package re-exports every name), so an older config keeps loading —
but a generated one will use the submodule spelling. Rationale:
[docs/architecture.md §11](architecture.md#11-sources-are-a-package-one-class-per-module--and-the-module-path-is-the-contract).

## Hugging Face datasets

`HuggingFaceSource` turns any `datasets.Dataset` (a Hub repo id or a local imagefolder path) into plain record dicts of typed values: the `input_feature` column becomes an `Image` under the record key `"image"`, the `target_feature` column a `Label` under `"class"`, and each kept metadata column its own `Label` entry keyed by the column name (plus the source-provenance `hf_path` / `hf_split` entries) — traceability that often goes missing in bare dictionary loading.

- **`produces` (the entries every record carries):** answered from the settings and the dataset's own description — `{"image": "Image", "class": "Label"}` for MNIST, `{"image": "Image", "class": "Label", "coarse_label": "Label"}` for CIFAR-100 with `input_feature: img, target_feature: fine_label`. The image and the label are always `image` and `class`; every kept metadata column follows as a `Label`. See [What a source's records carry](#what-a-sources-records-carry-produces).
- **`metadata_features` (which extra columns become record entries):** the sentinel **`"*"`** (the default, or `["*"]`) keeps **every column except `input_feature` / `target_feature`** — the full-traceability option, resolved against the dataset's real columns at load; an explicit list keeps exactly those columns; `None` / `[]` keep none.

```yaml
hf_train: !class:recordstream.sources.huggingface.HuggingFaceSource()
  path: ylecun/mnist
  input_feature: image
  target_feature: label
  metadata_features: ["*"]   # keep every other column as its own record entry (the default)
```

> **Use the namespaced repo id** (`ylecun/mnist`, never the legacy bare `mnist`): current `huggingface_hub` rejects namespace-less ids (`HfUriError: Repository id must be 'namespace/name'`). Worse than the hard failure is the soft one — with a stale local cache present, `datasets` logs "couldn't be found on the Hugging Face Hub" and silently loads the cached copy, so a bare id can appear to work on one machine and fail on a fresh one.

> **Lazy & zero-arg construction** — `HuggingFaceSource` follows the workspace lazy-init convention: the constructor does no work (no network), so `HuggingFaceSource()` is valid and building one is free. The dataset is downloaded only on first access to the read-only `.dataset` property (cached thereafter; reset `_dataset` to reload), and `.resolved_metadata_features` (the `"*"` expansion) is derived lazily from the loaded columns. `path` is therefore optional at construction and validated lazily — accessing `.dataset` with an empty `path` raises a clear `ValueError`.

### What a source's records carry (`produces`)

A source answers ONE question about its records — which entries each one carries, by item type —
with the same `produces` an op declares. It is a property, answered from the source's CURRENT
settings, so a visual editor offers the entries as outputs and redraws them when a setting changes.
`HuggingFaceSource` answers it without reading a row: the image and the label are `image` and
`class` (its two settings say which columns they are), and the metadata columns `metadata_features`
keeps come from the dataset's description:

```python
HuggingFaceSource(path="ylecun/mnist").produces
# {'image': 'Image', 'class': 'Label'}
HuggingFaceSource(path="uoft-cs/cifar100", input_feature="img", target_feature="fine_label").produces
# {'image': 'Image', 'class': 'Label', 'coarse_label': 'Label'}
HuggingFaceSource(path="uoft-cs/cifar100", metadata_features=[]).produces
# {'image': 'Image', 'class': 'Label'}
```

| setting | what `produces` reads | cost |
| --- | --- | --- |
| `metadata_features: "*"` (the default) | the dataset's description (`described_columns`), or the loaded dataset's columns once loaded | ~1.5–4 s the first time per dataset, then remembered for the process |
| an explicit list | the list | nothing |
| `None` / `[]` | nothing — `image` and `class` only | nothing |

Offline, for a name the Hub does not know, or with no `path`, the answer is `image` and `class`:
what the settings alone vouch for. The provenance entries (`hf_file`, `hf_path`, `hf_split`) are
not declared — they say where a record came from, and nobody wires them. A source of your own
declares `produces` the same way: a class attribute when its entries never change, a property
when they follow its settings — and a property must not load data.

## A plain list of files (`FilesSource`)

When the data is just files — someone handed them over, a tool dropped them in a folder —
`FilesSource` serves each path as one record, and an OP decodes it. The source knows nothing
about what a file means; the chain shows how a file becomes a record:

```yaml
pipeline: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.files.FilesSource
    files: ["/data/incoming/dog3.png", "/data/incoming/IMG_2041.png"]
  ops:
    - !class:recordstream.ops.image.ReadImage {}   # {file} -> {file, image}
```

Each record starts as `{"file": "<path>"}`; `ReadImage` adds the decoded pixels (RGB, HWC
uint8) and leaves the path as provenance. There is deliberately **no label entry**: files
arrive unannotated, and whatever labels them adds that entry downstream. A file the imaging
library cannot open passes through UNCHANGED with a debug log — the record keeps its row and
one stray text file never costs the run around it. Other file kinds get their own read ops.
`ReadImage` declares the entry it writes, `produces == {"image": "Image"}` (it follows `output`:
`ReadImage(output="picture").produces == {"picture": "Image"}`), so an editor offers it as an output to
wire. The path it reads is not declared: a files source writes it without declaring it.

### Pointing it at a folder (`root` + `pattern`)

Instead of listing every path, point `FilesSource` at a folder. `pattern` is an ordinary
[`Path.glob`](https://docs.python.org/3/library/pathlib.html#pathlib.Path.glob) pattern
relative to `root`, and that one concept expresses every scope a review needs:

```yaml
source: !class:recordstream.sources.files.FilesSource
  root: $DATA_ROOT/captures      # ~ and $VAR are expanded
  pattern: "*/*"                 # every file one level down
```

| `pattern` | what it lists |
|---|---|
| `"*"` (default) | the folder's own files |
| `"*/*"` | every immediate subdirectory |
| `"**/*"` | everything below `root` |
| `"*/*.json"` | one file kind, across all subdirectories |
| `"bte_test_1/*"` | **one named subdirectory** — this is the "one directory at a time" scope |

Naming a subdirectory in the pattern *is* the per-directory filter, so there is no second
knob that means the same thing. Pass `files` **or** `root`, never both — two answers to
"which files" is a config bug, not a merge, and it is refused at construction.

Two listing rules keep the result usable. **Directories the glob matches are skipped** — only
files become records. **Dotfiles are never listed**, because a folder glob otherwise picks up
`.DS_Store` and friends, which are not data and fail to decode. And a pattern matching
**nothing raises**, naming the folder and the pattern, rather than handing the chain an empty
listing that surfaces as a confusing failure three ops later:

```
FilesSource: pattern '*' matched no files under '/data/captures' (a pattern is relative to
root: '*' is the folder's own files, '*/*' its subdirectories, '**/*' everything below it)
```

The scan is **lazy** — it happens on first use, never in the constructor — so a folder that
does not exist yet is reported when the source is read, not when the config is built.

It also happens on **every** read of a record: `source[i]` lists the folder again, so a file
that appears in it is served at once. A caller that wants every record's file asks
`source.paths()` instead — the files in record order (`paths()[i]` is record `i`'s `file`),
from one listing; measured on a folder of 1880 captures, 0.03 s where indexing each record took
16 s:

```python
source = FilesSource(root="/data/captures", pattern="*/*/val/*.sigmf-meta")
files = source.paths()          # one scan; a file added to the folder is in the next answer
```

### Holding a folder out (`exclude`)

`exclude` drops files from the listing without reading them. Without a slash it is a name glob —
`exclude: "*.tmp"` drops every temporary file whatever its folder. With a slash it is matched
against the path **relative to `root`**, and `*` crosses folders, so a whole set of captures is
held out by its place in the tree:

```yaml
source: !class:recordstream.sources.files.FilesSource
  root: $DATA_ROOT/Signal Detection/1.0
  pattern: "*/*/train/*.sigmf-meta"   # every set's training captures …
  exclude: "*/dvb*/*"                 # … but the folders dvb and dvb_rcs2, one level down
```

A slashed glob is anchored at the root: `dvb/*` names a folder *at* the root and holds nothing out
one level down, so a set below the family folders is written `*/dvb*/*`. For a `files` list there is
no root, and the glob is matched against the whole path. Changing `exclude` on a built source re-filters
the next listing.

### Asking a file what it says, without opening it

Some questions about a listing are not worth a decode. *Where was each of these recordings
made? How long is each one? Which of them carry annotations?* — for a format that pairs a small
metadata file with a large data file, all of that is in the sidecar, and opening the data file to
reach it is the expensive way round. Measured on one real capture library: **499 ms** to open a
capture against **0.03 ms** to read the sidecar beside it, so a survey of 1430 recordings is
twelve minutes one way and half a second the other.

A format may therefore answer from its metadata alone, and `scan_file` asks it to:

```python
from recordstream.formats import scan_file

for path in listing:
    record = scan_file(path)          # the sidecar or the header — never the payload
    if record is None:                # a companion half, or a format that cannot answer cheaply
        continue
    print(record["signal"].samplerate)
```

What comes back is an ordinary record with the payload left out, so the ops and graphs you
already have read a scan exactly like a decode — the same chain can survey a listing and analyse
one recording.

`None` means nobody could answer cheaply, and it is never a decode in disguise: a format that
cannot read its metadata separately (a raw sample file, where the samples *are* the file) simply
does not offer this, and you ask it for the real thing by name when you need the data.

To offer it from your own format, add one method beside `read`:

```python
class MyFormat:
    name = "mine"

    #: Entries `scan` fills with a PLACEHOLDER rather than the real thing. Optional; omit it
    #: when your cheap answer stands in for nothing.
    scan_stands_in = ("signal",)

    def scan(self, path: Path) -> Record:
        """What <path>'s sidecar says — no payload decode."""
```

`scan_stands_in` exists because a scan often *keeps* the payload's entry rather than dropping
it: the rate, the centre and the position live on that item, so a survey wants it there — with
an empty array behind it. Measured on two shipped formats, `scan` reports **0 samples** where
`read` reports **1,000,001** and **100,000,000**. That makes the entry present but not
*answered*, which a survey may ignore and a filter may not:

```python
from recordstream.formats import answers, scan_answered

record = scan_answered(path)          # the same record, placeholders MARKED
answers(record, ("regions",))         # True  — the sidecar really says this
answers(record, ("signal",))          # False — read the file if you need the samples
```

The marker rides the *value*, not the key, so a chain that renames the entry cannot lose it.

### What else a format may do

Every format reads. Beyond that, a format may have four optional parts, each a protocol you check with
`isinstance`:

| protocol | what it has | what it is for |
|---|---|---|
| `ScansFiles` | `scan(path)` | the metadata alone, as above |
| `WritesFiles` | `write(record, stem) -> [paths]`, `written_last(stem) -> path` | a whole record as new files; `written_last` names the file the write ends with, so a finished write is told from one stopped halfway |
| `WritesAnnotations` | `write_annotations(record, path, *, output_dir="", skip_suffix="_source")` | a record's edited annotations back into the file it was read from |
| `NamesEntries` | `entries = {"signal": "Signal"}` | the entries its records hold, and their item types: a graph that starts with `ReadFile` shows them, and wires them to the steps that read them |

```python
from recordstream.formats import WritesFiles, file_formats

writers = [fmt.name for fmt in file_formats() if isinstance(fmt, WritesFiles)]
```

One format object carries every part it has, and leaves out a part it cannot do. A format that writes files can be
converted into: [`ConvertFiles`](runnable.md#converting-files-convertfiles) reads every file under a folder with
whichever format claims it and writes it through the one you name. An entry your `read` adds for a viewer, and that the
file should not hold a second time, is your `write`'s to leave out.

### A chain that reads files can answer cheaply too

A `Stream` with ops has to run its chain — an op may consume one entry to make another — so a
key-restricted walk through one would decode every record. `ReadFile` offers a cheap
variant of itself, and `Stream.project` runs that chain, checks whether the record carries what
was asked for, and re-runs the real chain per record when it does not:

```python
stream = Stream(source=FilesSource(root=captures, pattern="*/*.json"),
                ops=[ReadFile(), RenameField(src="signal", dst="input")])

for record in project(stream, ("regions",)):   # the sidecars answer; no capture is decoded
    ...
```

Measured on a 1430-recording library, one filter term: **3.4 min → 0.5 s**, with 41 records
falling back because they carry no annotations at all. A chain whose ops offer nothing cheap
behaves exactly as before, and so does one that would run with workers or a chunk size.

To offer it from your own op, return a cheaper version of yourself:

```python
class MyOp:
    def for_projection(self) -> "MyOp":
        """A variant producing the same record minus what it cannot make cheaply."""
```

### A source that knows its records without reading them

A source over an archive often holds an index: each record's name, its place, which records carry annotations.
Opening the archive for a walk that asks only for those is the expensive way round. An indexable source (one with
`source[i]` and `len(source)`) may therefore offer a cheap twin of itself through `for_projection()`: the same
records, in the same order and of the same count, built from the index alone. `Stream.project` runs the chain over
the twin and reads `source[i]` only for a record whose cheap answer falls short.

A twin says three different things about an entry, with values from `recordstream.formats`:

| the twin writes | meaning | the walk |
| --- | --- | --- |
| the real value | the index knows it | answers from it |
| `STAND_IN`, or `StandIn(samplerate=...)` | the full record has this entry; reading it is the expensive part | reads the record in full only when this entry is asked for |
| `ABSENT` | the full record has no such entry | answers at once, and leaves the entry out of the record it yields |

A missing key is none of these: it means "not answered", and sends the record to a full read.

```python
from recordstream import Stream
from recordstream.formats import ABSENT, STAND_IN
from recordstream.ops.structure import RenameField

class Archive:
    def __init__(self, names):
        self.names, self.reads = names, []

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):                    # the expensive read
        self.reads.append(index)
        return {"payload": b"...", "name": self.names[index]}

    def __iter__(self):
        return (self[index] for index in range(len(self)))

    def for_projection(self):                        # the index alone
        return [{"payload": STAND_IN, "name": name, "boxes": ABSENT} for name in self.names]

archive = Archive(["a", "b", "c"])
stream = Stream(source=archive, ops=[RenameField(src="name", dst="label")])
list(stream.project(("label", "boxes")))   # [{'label': 'a'}, {'label': 'b'}, {'label': 'c'}]
archive.reads                              # [] — no record was read
```

`StandIn(...)` takes what the index does know of the value as keywords (`StandIn(samplerate=1e6).samplerate`), so
an op that reads only those attributes works from the stand-in. It is still not an answer:
`answers(record, keys)` is `False` for a stand-in and `True` for `ABSENT`. Both ride the value, so a chain that
renames the entry keeps them.

A [`RecordContract`](graph-contract.md) in the chain lets a stand-in and `ABSENT` through on such a walk, where a
full read's record is checked as always: a missing entry and a value of the wrong type are refused on both.

The free function `recordstream.projection.project` walks a twin too: a source with no `project(keys)` of its own but
with a twin is answered from the twin, and a record the twin falls short on is read as `source[i]`.
`projection.cheap_twin(source)` makes that choice — the twin, or the source itself when it offers none or one of
another length — and a view source answers its own twin through it, so the twin of a view of a view is still the
index ([architecture §61](architecture.md#61-a-filter-is-a-view-decided-from-the-sources-twin-project-walks-a-twin-sourcesfiltersource-projectioncheap_twin)).

### A walk that must answer at once (`full_read_budget`)

A walk reads a record in full wherever the cheap answer falls short, and over a large archive that can be every
record. A caller that cannot wait — a list page applying a filter — puts a limit on it:

```python
from recordstream.projection import FullReadsExceeded, full_read_budget

try:
    with full_read_budget(2):                        # at most 2 records read in full
        rows = list(stream.project(("payload",)))
except FullReadsExceeded:
    ...                                              # hand the question to a background run instead
archive.reads                                        # [0, 1] — the third record was not read
```

Only full reads count: a record the twin or a scan answers costs nothing, so `full_read_budget(0)` allows exactly
the walks that read no record in full. Outside the block nothing is limited, and a nested block keeps its own
budget.

## Choosing the files of several folders (`FileSelection`)

A run over a dataset's files — processing them, drawing them — says WHICH files once, the same way in every config:
`FileSelection` lists each folder of `sets` in turn and limits what it keeps.

```yaml
recordings: !class:recordstream.sources.selection.FileSelection
  sets: [$DATA_ROOT/Captures/1.0, $DATA_ROOT/Captures/2.0]
  pattern: ["**/*.json", "**/*.mat"]   # one glob, or several joined
  exclude: "*/train/*"                 # by name without a slash, by place under the set with one
  max_depth: 2                         # at most 2 folders below a set (0: its own files)
  max_subfolders_per_folder: 5         # each folder's first 5 subfolders, at every level, in name order
  max_folders_per_set: 5               # each set's first 5 folders holding a file, in name order
  max_files_per_folder: 20             # each folder's first 20 files
  max_files: 0                         # 0: no limit on the whole
```

Each record is `{"file", "set", "relative"}`: the path, its set, and its place under `relative_to` (the set's parent
folder by default) less its extension — what a run names its outputs by. The limits apply in that order: depth,
subfolders of each folder, folders of each set (the set's own folder is one of them, first), files of each folder,
then the total. A dotfile and everything in a hidden folder (`.sync/`) are never listed, and a companion half a
registered format consumes is left out, so a pair counts once. A set may be any object naming a folder
(`os.PathLike`): it is asked when the selection is first listed, so a download fills it then. The listing is made once for its settings, and an empty selection is
refused naming the sets and globs:

```
ValueError: FileSelection: ['**/*.mat'] matched no files under ['/data/Captures/1.0'] (exclude '', max_depth None)
```

The two folder limits differ on a dataset of several branches. `max_subfolders_per_folder` keeps a folder's own files
and its first subfolders (those with a selected file below them), then the same inside each one kept, so it reaches
every branch; `max_folders_per_set` counts every folder holding a file, at any depth, in one list, so it stops at the
first branches in name order. With a limit of 3:

| folder of the set | `max_subfolders_per_folder: 3` | `max_folders_per_set: 3` |
|---|---|---|
| `birds/1/` | kept | kept |
| `birds/2/` | kept | kept |
| `birds/3/` | kept | kept |
| `birds/4/` | — | — |
| `cats/1/` | kept | — |
| `cats/2/` | kept | — |
| `dogs/1/` | kept | — |
| `dogs/2/` | kept | — |

The set's own folder is a folder too: of `birds/`, `cats/`, `dogs/` and a fourth, `max_subfolders_per_folder: 3` keeps
the first three.

Named as top-level keys of a config, the settings reach the selection by their names, so a command line writes
`max_subfolders_per_folder=5 max_files_per_folder=20` — a quick run of the same config.

## Groups of files as one record (`GroupedFilesSource`)

Some files stand for each other: near-copies of one picture, several takes of one scene. Put each such group in a
folder of its own and `GroupedFilesSource` serves the FOLDER as one record. A group of 70 files then weighs as much
in an epoch as one lone file.

```
data/
  a.png                  one record
  group_0001/b.png       one record: b, c and d together
  group_0001/c.png
  group_0001/d.png
  cat/1.png              one record
  cat/group_0002/2.png   one record: 2 and 3 together
  cat/group_0002/3.png
```

```yaml
train: !class:recordstream.sources.grouped.GroupedFilesSource
  root: ${env:DATA_ROOT}/data
  pattern: "**/*.png"
  pick: next
```

Each record is `{"file": "<path>", "group_size": <files in the group>}`; an op decodes the file, as after
`FilesSource`. `pick` says which file of a group a read gets:

| `pick` | the file a read gets | for |
| --- | --- | --- |
| `next` (default) | another one at every read: the first, the second, … and round again | training: every epoch sees another file of each group |
| `first` | the group's first file by name, always | a validation run on fixed files |
| `seeded` | one file per group drawn from `seed`, the same at every read, in every worker, in every run | a validation run on fixed files that are not all "the first" |

With the tree above and `pick: next`, the record of `group_0001` is `b.png` in epoch 1, `c.png` in epoch 2, `d.png`
in epoch 3 and `b.png` again in epoch 4.

The count behind `next` is shared by every worker process a loader starts — with workers restarted per epoch, with
workers kept alive, with shuffling. A copy of the source made with `pickle` or `copy.deepcopy` counts on its own from
zero. The folder is listed once, on first use.

[`GroupedFilesSink`](storage.md) writes this layout from records that carry a group entry.

### When the dataset must stay as it is (`GroupedSource`)

A dataset whose labels name its files by their place — a label folder beside the pictures, an annotation file
listing file names — breaks when a file moves into a group folder. `GroupedSource` groups the RECORDS instead: it
wraps any indexable source, and a small groups file says which records stand for each other. Nothing moves.

```json
{"records": 854, "groups": [[28, 30, 54], [59, 78]]}
```

```yaml
train: !class:recordstream.sources.grouped.GroupedSource
  source: !class:my_package.DetectionSource {root: /data/drones, split: train}
  groups: /data/drones/train.groups.json
  pick: next
```

| the source | the view |
| --- | --- |
| 854 records | 87 records: one per group, one per record no group names |
| record 28, 30 and 54, each with its picture and boxes | ONE record: 28 in epoch 1, 30 in epoch 2, 54 in epoch 3, 28 again in epoch 4 |

Each record is exactly what the source gives for the picked index, labels and all. `pick` and the shared count are
those of `GroupedFilesSource`. The file's `records` must be the source's length — a source of another length is
refused, because the numbers would name other records. A key-restricted walk (`project`, class counts) answers with
each group's first record and moves no group on. [`GroupsFileSink`](storage.md) writes the file.

## Train / val / test splitting (`DatasetSplit`)

`DatasetSplit` partitions any indexable source (implementing `__len__` and `__getitem__`) into reproducible **train / val / test** views. It is a `source` (`category="source"`) — it yields records and is wired into a trainer's `source:` slot — and it applies no ops, so it's a source, not an engine.

**Property API (preferred).** Configure **one** `DatasetSplit` with a `seed` and the held-out fraction(s), then read the three cached views off it — `split.train` / `split.val` / `split.test`:

```python
from recordstream import DatasetSplit
split = DatasetSplit(source=src, val_fraction=0.1, test_fraction=0.1, seed=42)
split.train   # ≈80% — the remainder      split.val   # ≈10%      split.test  # ≈10%
```

The views are disjoint and complementary, computed once over a single deterministic shuffle (cached). In a config each view is a `DatasetSplit` with its `split` selector set — write the recipe once (a YAML anchor on the first view) and merge it (`<<:`) into the others. Every view references the *same* `hf_train` (`!ref:` shares the instance), so the upstream source is loaded **exactly once**; a `DatasetSplit`'s own partition is one seeded shuffle over `len(source)`:

```yaml
hf_train: !class:recordstream.sources.huggingface.HuggingFaceSource()
  path: ylecun/mnist
  split: train

train_set: !class:recordstream.core.stream.Stream()
  source: &split_recipe !class:recordstream.sources.split.DatasetSplit()
    source: !ref:hf_train
    val_fraction: 0.1
    test_fraction: 0.1
    seed: 42
    split: train
val_set: !class:recordstream.core.stream.Stream()
  source: !class:recordstream.sources.split.DatasetSplit()
    <<: *split_recipe
    split: val
test_set: !class:recordstream.core.stream.Stream()
  source: !class:recordstream.sources.split.DatasetSplit()
    <<: *split_recipe
    split: test
```

(Reading a view by attribute reference — `!ref:my_split.train` — is not a config spelling; the config engine refuses it and names this rewrite.)

Omit `test_fraction` for a plain two-way train/val split; omit both fractions and `train` is the whole source (`val`/`test` empty).

**Balanced.** `balance` names the record entry that holds a record's classes — a set of boxes, a label. Every part then
gets its share of every class:

```python
split = DatasetSplit(source=src, val_fraction=0.2, test_fraction=0.1, seed=42, balance="target")
# 100 records of class a, 10 of class b  ->  train 70 + 7, val 20 + 2, test 10 + 1
```

- The records are cut class by class, the rarest class first. A record of several classes counts for the rarest one
  it holds; records without a class (no boxes, or no such entry) are a group of their own.
- One record of every class stays in `train`, so a class of a single record is never held out. What rounding leaves a
  part short of is taken from the next class, so the parts together hold the shares asked.
- It reads that entry of every record once, before the first record is given, through the source's own key-restricted
  walk: a source that can read its labels alone decodes no picture for it.
- It balances classes only. Records that belong together (pieces of one recording) may still land in two parts.
- An entry no record holds is refused by name, with what record 0 does hold.

**Grouped.** `group` names the record entry — or a field of one, `entry.field` — that says what a record belongs to:
the windows cut from one recording, the frames of one film. The records of one group stay in ONE part, so a model is
never validated on a piece of what it trained on:

```python
split = DatasetSplit(source=src, val_fraction=0.2, seed=42, group="provenance.pack_id")
# 10 packs of 100 windows  ->  train: 8 whole packs, val: 2 whole packs
```

- The shares are counted in records, not in groups: a group goes to a held-out part while that brings the part nearer
  its share. Ten packs of 10 and one of 100 at 25 % give val about 50 records, in whole packs.
- A part left empty because every group is larger than its share is given the smallest group `train` can spare. Three
  packs of 100 at 10 % give val one whole pack: the parts then miss their shares, and their lengths say by how much.
- A record without the entry is a group of its own.
- Where few groups can be held out, `val` and `test` share them by the shares asked: the part furthest behind its
  share is served first, so neither takes them all.
- With `balance` too, a group counts for the rarest class its records hold; every part gets its share of every class
  in whole groups, and one group of every class stays in `train`.
- Refused, saying why: fewer groups than parts; with `balance`, one group per class (holding one out would take its
  class out of `train`); an entry no record holds; a field the entry does not have; an entry that is no plain value
  (name a field of it).

**By name.** A split goes by the records' PLACES in the source, so a source of fewer records, or of another order, is
split anew: a record trained on before may be validated on after. With `by="name"` a record's part is worked out from
`seed` and the name of the record it was cut from, so nothing done to the source moves it:

```python
split = DatasetSplit(source=src, val_fraction=0.2, seed=42, by="name")
```

- The name is the record's id, and for a window of a recording or a piece of a picture the id of that recording or
  picture ([`whole_ids`](#the-record-a-record-was-cut-from-whole_ids)): all the windows of one recording are in one
  part. With `group` it is the group's value, for every record cut from a recording of which one piece names it.
- Of a file it is the file's place under the folder the source reads, never the folder: the dataset copied or moved
  elsewhere is split alike.
- Another order below changes no part, and each part is listed in that order. A filter below takes records away and
  moves none. Records added are placed beside the old ones. A larger `val_fraction` keeps the records of the smaller.
- The share is the share of the names that land in a part: near the one asked over many, rough over few. 20 % of 40
  recordings may be 13 % or 30 %.
- `exact_share=True` holds on to the share instead: the names are ranked by the same numbers and cut at the share. An
  order still moves nothing; records added or taken away may move a few from one part to another. `balance` counts
  records class by class, so a balanced split always holds on to the share.
- A part no name lands in is given the one nearest to it; fewer names than parts is refused. No record is read
  for it, `balance` and `group` apart: those read their entry.
- Without `by` a split is the one it always was: the same records, in the same parts and order.

**Select-one API.** Passing `split` makes the `DatasetSplit` *itself* iterate that one view (`split=None` ⇒ `train`), so it's directly usable as a single `source:`. `split` is the closed `Literal["train", "val", "test"]`, exported as `recordstream.SplitName`.

```yaml
val_set: !class:recordstream.sources.split.DatasetSplit()
  source: !ref:hf_train
  split: val
  val_fraction: 0.1
  seed: 42
```

## Range & concatenation sources

- **`RangeSource(source, start, stop)`** — a contiguous index slice `[start:stop)` over a source (negatives count from the end; clamped). The plain-slice counterpart to `DatasetSplit`.

    ```yaml
    first_half: !class:recordstream.sources.range.RangeSource()
      source: !ref:hf_train
      start: 0
      stop: 5000
    ```

- **`PickedSource(source, ids)`** — the records of a source named by their ids ([record ids](#identifying-a-record)),
  in the source's order: a part of a dataset chosen by name — the records an app's filter kept, a slice — read as a
  dataset of its own. The source's ids are listed once and no record is read to find one; a key-restricted walk goes
  through the source's own, and each record keeps its id. An id named twice is one record; an id the source holds no
  record of is `NoSuchRecord`, naming it, when the records are first asked for. `as_listed: true` reads the records in
  the order `ids` names them instead.

    ```python
    ids = record_ids(files)
    kept = PickedSource(source=files, ids=[ids[2], ids[0]])   # the first and the third record, in that order
    kept = PickedSource(source=files, ids=[ids[2], ids[0]], as_listed=True)   # the third, then the first
    ```

- **`ConcatSource(sources)`** — joins multiple indexable sources into one longer indexable source (the indexable counterpart to `JointStream`, which is iteration-only). Because it's indexable, a `ConcatSource` can itself be wrapped by `DatasetSplit` / `RangeSource`.

    ```yaml
    combined: !class:recordstream.sources.concat.ConcatSource()
      sources:
        - !ref:train_main
        - !ref:extra_shard
    ```

**HuggingFace native slicing** (alternative, no RecordStream split needed): `split: "train[:90%]"` / `"train[90%:]"` on two `HuggingFaceSource`s.

> **Never mark a nested source `_partial_: true`.** A partial is a *deferred marker*, not an
> instance — a `source:` slot holding one fails at first use with an error naming the slot and
> the fix (the same guidance `Stream` gives), because nothing will flow it for you. A plain
> `_target_:` source is built at load time and is what the slot wants. The examples above use
> `!ref:` to a top-level source instead, which is also what lets several wrappers share one
> loaded source.

## A stream another config defines (`ConfigStreamSource`)

A training config already says what its data is — `train_set: !class:recordstream.Stream` with a source and the
preprocessing a model needs. `ConfigStreamSource` reads that stream from the config file, so another graph (an
analysis, a comparison) walks the same records without copying the dataset's definition:

```yaml
pictures: !class:recordstream.sources.config.ConfigStreamSource
  config: pkg://<project>/examples/train.yaml   # a path, or a config a package ships
  key: train_set                                # train_set, val_set, test_set, stream, …
  scopes: [framework=lightning]                 # as on the config's command line
  apply_ops: false                              # false: the records as stored; true: with the stream's ops
```

By default it reads the stream's source alone — a training stream usually ends in resizing, normalising and
`ToTensor`, which a reader of the records does not want; `apply_ops: true` reads the stream as the config defines it. The
config is loaded on first use, never when the source is built; `len`, `source[i]` and `dataset_uri` answer what the
config's stream answers. A key the config does not hold is refused naming the keys it does.

A dotted `key` goes on inside the stream. A validation set that reads pieces of pictures (`PieceSource`) is read piece
by piece with `key: val_set`; with `key: val_set.source` — the source that cuts them — the whole pictures they were cut
from are read, which is what a detector slid over each picture is scored on.

Only the stream under `key` is built. A config whose top is a class — a training run's `config/final.yaml` is the
trainer it ran, `_target_:` at the top — is read the same way: `key` is one of that class's settings, and neither the
trainer nor its model is built.

Its records have the ids the dataset it reads gives them ([*Identifying a record*](#identifying-a-record)): with the config's
`train_set` reading `$DATA_ROOT/train`, the first record is `$DATA_ROOT#train/a.png`, whichever config or graph reads
it. With `apply_ops: true` a record keeps the id of the record its ops were run on. Ops that make several records of
one (`BoxesToRecords`) leave the stream to be walked only, and it has no ids by place.

## Leaving out another dataset's records (`DifferenceSource`)

`DifferenceSource(source, remove, key, compare)` is `source` without every record whose `key` some record of
`remove` also carries — a set difference. The case it is for: a test set is a dataset of its own, the training pool
is another, and nothing of the test set may reach training.

```yaml
captures: !class:recordstream.sources.difference.DifferenceSource
  source: !class:recordstream.sources.files.FilesSource
    root: ${env:DATA_ROOT}/captures
    pattern: "**/*.json"
  remove: !class:recordstream.sources.files.FilesSource
    root: ${env:DATA_ROOT}/test set
    pattern: "**/*.json"
  key: file          # the entry compared (the default)
  compare: stem      # value (the default) | name | stem
```

| `compare` | two keys agree when … | `/pool/a/x.pickle` vs `/test/x.json` | `/pool/a/x.json` vs `/test/b/x.json` |
| --- | --- | --- | --- |
| `value` | they are equal | kept | kept |
| `name` | their file names are (any folder) | kept | **left out** |
| `stem` | their file names less the last extension are | **left out** | **left out** |

- Records are compared by the ONE key, nothing else; every copy of a removed key goes, and the records kept stay
  in `source`'s order. `removed` says how many went.
- Only the keys are read to decide, through each source's projection (a source of recordings lists its keys without
  decoding a sample), once, on first use; the kept records are then read from `source` on demand. `source` must be
  indexable (`len`, `[i]`); `remove` is only walked.
- When "the same record" is a notion of the domain — every window of one recording, say — let a domain source write
  that name into an entry and compare it: `key: capture`.
- Refused, naming the record: a record without the key (`DifferenceSource: source record 1 has no 'file' entry to
  compare`), a key `name`/`stem` cannot read as a path, an unhashable value. Rationale:
  [architecture §31](architecture.md#31-a-set-difference-compares-one-key-decided-once-differencesource).

## Keeping some records (`FilterSource`)

`FilterSource(source, key, values, drop_missing)` is `source` limited to the records whose `key` holds one of
`values` — a dataset limited to some of its classes — or, with `drop_missing: true`, to the records that carry `key`
at all (the ones a person annotated).

```yaml
pets: !class:recordstream.sources.filter.FilterSource
  source: !ref:animals
  key: class
  values: [cat, dog]     # a name, a number, or a list of them; null keeps every record
annotated: !class:recordstream.sources.filter.FilterSource
  source: !ref:animals
  key: boxes
  drop_missing: true     # only the records holding a `boxes` entry
```

- Only `key` is read to decide, through the source's projection, once, on first use; the kept records are then read
  from `source` on demand, in its order. A source with a twin decides from it (above), so a filter on what an index
  knows reads no record whole.
- `values` empty and `drop_missing: false` is no filter: every record is kept and none is read to decide.
- A record without `key` holds none of the values.
- A set of boxes, or a multi-label, holds a class when one of its labels is it, named through the set's own class
  names as `ClassCounts` names it (`summaries.classes_held`): `key: boxes, values: controller` keeps the pictures
  holding a controller box. Boxes carrying no labels are refused.
- Refused: a value no record holds, naming the values the records hold (`FilterSource: no record's 'class' holds
  'dgo' — they hold 'cat', 'dog'`), so a typo is never an empty dataset; a record value that cannot be compared (a
  list); values with no `key`.
- It is a view: record ids, `produces` and a key-restricted walk pass through to `source`.

The records WITHOUT an entry — the pictures not labelled yet — need no setting of their own: they are the whole less
the ones `drop_missing` keeps, compared by record id.

```yaml
named: !class:recordstream.sources.identified.IdentifiedSource
  source: !ref:animals
not_labelled: !class:recordstream.sources.difference.DifferenceSource
  source: !ref:named
  remove: !class:recordstream.sources.filter.FilterSource
    source: !ref:named
    key: boxes
    drop_missing: true
  key: record_id
```

## Keeping records by conditions (`WhereSource`)

`WhereSource(source, where)` is `source` limited to the records that meet conditions on their entries — several
entries at once, a negation, an "or". A condition tests one entry: `is` one of some values (as `FilterSource` keeps a
record, a set of boxes by its classes), `matches` one of some patterns (the value as text, shell-style, the whole
of it, case by case: a file's path) or `present` (`true`: the records that carry the entry at all, an empty set of
boxes included; `false`: those that do not). Conditions combine as `all`, `any` and `not`, nested as deep as needed.

```yaml
wlan_short: !class:recordstream.sources.where.WhereSource
  source: !ref:recordings
  where:
    all:
      - {entry: class, is: [WLAN]}
      - not: {entry: file, matches: ["*/WLAN_Long/*"]}
lte_or_bte: !class:recordstream.sources.where.WhereSource
  source: !ref:recordings
  where:
    any:
      - {entry: class, is: [LTE, BTE]}
      - {entry: file, matches: ["*_Long/*", "*/Case0.scp"]}
labelled: !class:recordstream.sources.where.WhereSource
  source: !ref:recordings
  where: {entry: boxes, present: true}
```

- Only the entries the conditions name are read, through the source's projection, once, on first use: a source
  whose twin knows each record's file and class decides with no record read whole. The kept records are then read
  from `source` on demand, in its order, each keeping its id.
- `where` empty (or `null`) keeps every record and reads none to decide. One value or pattern may be written alone.
- A record without the entry meets no test of it, so `not` of a test keeps it.
- An item of a package's own that holds classes is compared by them, as a set of boxes is: it says so by a method
  `classes_held()`, its classes as labels, or `None` where it carries none (`summaries.HoldsClasses`). `FilterSource`,
  `InterleavedSource` and a split's `balance` read the same answer.
- Refused, where it is written (`where.all[1].not: …`): a condition with no entry, with none or more than one of `is`,
  `matches` and `present`, with no value; `all` / `any` holding no list or an empty one. `check()` refuses these with no
  record read.
- Refused on first use, so a typo is never an empty dataset: a value no record's entry holds (naming the values held),
  a pattern no record's entry matches (naming one value there), and conditions that together keep no record.
- It is a view: record ids, `produces` and a key-restricted walk pass through to `source`. `FilterSource` is its
  one-entry case and stays.

**As a step of a pipeline: `KeepWhere(where)`.** The same conditions, asked of each record as it passes, so of what the
steps before it wrote too: a score, the boxes a crop left. It sees one record at a time: a value no record holds keeps
nothing instead of being refused. A walk of a pipeline's ids reads a record in full where the cheap listing does not
answer an entry the conditions name. Choose by what a dataset's records already carry with `WhereSource`, which reads no
record whole to decide.

```yaml
ops:
  - !class:recordstream.ops.crop.RandomCropDetection {height: 640, width: 640}
  - !class:recordstream.ops.keep_where.KeepWhere
    where: {entry: target, is: [person]}     # only the crops that still hold one
```

## Classes taking turns (`InterleavedSource`)

`InterleavedSource(source, key, per_class)` lists every record of `source` with its classes taking turns:
`per_class` records of the first class, then as many of the second, and so on, round after round. Annotate the first
rows and every class has been seen — what a dataset is annotated through when its first annotations must cover every
class.

```yaml
by_class: !class:recordstream.sources.interleaved.InterleavedSource
  source: !ref:animals
  key: class        # the entry holding a record's class; `boxes` for pictures with boxes
  per_class: 3      # records of one class before the next class's turn
```

`per_class: 2` over seven records whose `class` is `cat dog cat bird cat dog cat` (places 0 to 6):

| turn | bird | cat | dog |
|---|---|---|---|
| 1 | 3 | 0, 2 | 1, 5 |
| 2 | — | 4, 6 | — |

The records are listed `3 0 2 1 5 4 6`.

- The classes take turns in order: class ids ascending (a numpy or torch id is the same class as the plain number),
  then class names alphabetically.
- A record holding several classes (a set of boxes, a multi-label) is listed once, at the first turn that reaches it;
  a later turn takes its class's next record instead.
- A record holding no class — no `key` entry, `None`, an empty set of boxes — comes after every class's records, in
  the source's order.
- Every record is listed once; none is dropped. Only `key` is read to decide, through the source's projection, once,
  on first use; the order is then kept, so an annotation made later never reshuffles the list.
- It is a view: record ids, `produces`, `class_names` and a key-restricted walk pass through to `source`. A row keeps
  its record's id, so an annotation app that keeps its edits by record id writes them on the dataset's own record, and
  offers the dataset's own classes.
- Refused: a `key` no record holds a class in (`InterleavedSource: no record's 'clas' holds a class — check the key
  (every record would keep its place)`), so a typo never leaves the order as it was; a `per_class` below 1
  (`InterleavedSource: per_class must be a whole number of at least 1, got 0`); a class value that is not hashable
  (a list); boxes carrying no labels.

## A random order (`RandomOrderSource`)

`RandomOrderSource(source, seed)` lists every record of `source` once, in a random order; one `seed` always gives the
same order. A dataset listed by file name, a folder per class, is mixed by it. Under `InterleavedSource` the turns then
take random records of each class instead of its first ones:

```yaml
mixed: !class:recordstream.sources.random_order.RandomOrderSource
  source: !ref:animals
  seed: 42
by_class: !class:recordstream.sources.interleaved.InterleavedSource
  source: !ref:mixed
  key: class
  per_class: 3
```

Only the number of records is asked to decide, no record is read. A dataset that gains or loses a record gets another
order; keep an order that must not move with `OrderedSource`.

## An order kept in a file (`OrderedSource`)

`OrderedSource(source, file)` lists every record of `source`: the ones `file` names first, in its order, then the others
in the source's. `file` is a JSON list of [record ids](#identifying-a-record), which `record_ids` gives of any view:

```python
import json
from pathlib import Path

from recordstream.record_id import record_ids
from recordstream.sources import InterleavedSource, OrderedSource

Path("order.json").write_text(json.dumps(record_ids(InterleavedSource(source=animals, key="class"))))
kept = OrderedSource(source=animals, file="order.json")   # that order, also after a record's class is changed
```

It only orders: an id the source holds no record of is passed over, a record the file does not name is still listed. The
ids are read as written, so one naming its root by a variable (`$DATA_ROOT#a.txt`) keeps it — a list of ids in a graph's
own text would have the variable filled in. `rest="left_out"` lists the named records alone: a kept list of a SELECTION, where
a record added to the source since is none of it. `PickedSource` keeps some records by their ids too, and refuses an id
the source no longer holds.

## Sources offered as links of a chain (`role="chain"`)

A source that reads one other source and that a person may put into a chain says so: `FilterSource`, `WhereSource`,
`RangeSource`, `RandomOrderSource` and `InterleavedSource` are registered `@configurable(category="source",
role="chain")`. A program that offers them finds these, and any other package's, in the registry, and tells the two
kinds apart by the base class:

```python
from confluid.registry import get_registry
from recordstream.sources.base import KeptSource

registry = get_registry()
for key in registry.list_classes(category="source", role="chain"):
    link = registry.get_class(key)
    only_selects = issubclass(link, KeptSource)     # the same records: fewer, or in another order
```

A link that is no `KeptSource` makes other records: windows cut from a recording, say. Links chain in any order, the
first applied first. Put a split after them, and let it go `by="name"`: it then keeps the order they made, and no link
added, moved or removed puts a record in another part. A split by place shuffles its parts, which undoes an order before
it and lets that order decide which record lands in which part.

## Reading a source several times (`RepeatSource`)

`RepeatSource` hands on every record of an indexable source, the whole of it `times` times, one time after the
other. It is what an augmented dataset is written from: a stream whose ops draw at random makes another record of
each copy, so 100 records read 3 times are written as 300.

```yaml
parent: !class:recordstream.storage.yolo.YoloSource
  root: /data/boxes
  split: train

copies: !class:recordstream.sources.repeat.RepeatSource
  source: !ref:parent
  times: 3

stream: !class:recordstream.core.stream.Stream
  source: !ref:copies
  ops:
    - !class:recordstream.ops.random_apply.RandomApply
      probability: 0.5
      op: !class:mypackage.ops.Jitter {}
```

- The first time's records keep their ids. A record of time `k` (counted from 0) has the id `<id>~<k>`, so a sink
  that names what it writes by the record's id writes every copy and overwrites none.
- A record read again says which copy it is: the entry `copy`, `1` the second time, `2` the third; the first
  time's records carry none. An op that draws its values from the record itself (a seed and the record's file)
  reads it, so each copy is drawn on its own, and the same copy the same way every run.
- Nothing is copied: a record is read from the source each time it is asked for.
- `times: 1` is the source as it is. A `times` below 1, or a source that cannot be indexed, is refused at first
  use.

## An example record (`role="example"`)

An example is a source that holds ONE small record of round numbers, so a host can run a step on it and show what the
step does. A host lists the examples from the registry and picks the one whose entries fit the dataset in front of it.

```python
from confluid import get_registry

registry = get_registry()
examples = [registry.get_class(key) for key in registry.list_classes(category="source", role="example")]
```

A package registers its own the same way, with `@configurable(category="source", role="example")`:

- It holds one record: `len(source) == 1`, and any other index raises `IndexError`.
- It builds the record anew on each read, so a step that changes the arrays in place leaves the next read as shipped.
- It declares its entries with `produces`, as any source does.
- Its first item is what it is an example of (the picture, then its boxes): a host may leave a later one out for a
  dataset whose records hold none, never the first.
- The values are round, so a result can be read off a picture.

`ExamplePicture` is the one here. Its record is a 640 × 480 mid-grey picture under `image` and three boxes under
`target`, `a`, `b` and `c` (classes 0, 1 and 2), each filled one flat colour in the picture:

| box | `[x0, y0, x1, y1]` |
|---|---|
| a | `[64, 48, 224, 208]` |
| b | `[320, 96, 448, 160]` |
| c | `[480, 288, 608, 432]` |

```python
from recordstream.sources import ExamplePicture

record = ExamplePicture()[0]
record["target"].canvas  # (480, 640)
```

## Drawing a generator's settings (`DrawSource`)

A generator — an `Algorithm` with no record inputs whose settings describe one example — gives the
same record every time. `DrawSource` draws its settings anew for every record, so a pipeline over
it is a training set of different examples. Every example is a valid one: each draw picks only among
the values the generator itself accepts.

**The one rule.** The draws run top to bottom. Each picks from its own distribution, but only among
the values the generator accepts given every draw above it. Settings not drawn yet keep the
generator's own values. "Accepts" means the object holding the setting, and every object above it,
rebuild through their constructors and pass their `check()` when they have one. The generator's
rules are not restated anywhere — it judges every value itself.

A class whose constructor already runs its `check()` says so, and is then checked once per value
tried instead of twice — worth it when the check is the slow part of a draw:

```python
@configurable
@dataclass(kw_only=True)
class Road:
    checked_on_construction: ClassVar[bool] = True  # __post_init__ runs check(): a draw does not run it again
    width: Literal[2, 4] = 2

    def __post_init__(self) -> None:
        self.check()
```

A check that depends on nothing but the object's settings may also remember its answers: decorated with
`remembered`, a check asked again about the same settings — field for field, exactly — answers from memory, with
the same verdict or the same refusal. A record's draws ask the same question often (a third of one radio
generator's 6 900 checks a record were repeats), and the records stay the same:

```python
from recordstream.draws import remembered

@configurable
@dataclass(kw_only=True)
class Road:
    checked_on_construction: ClassVar[bool] = True
    width: Literal[2, 4] = 2
    lanes: Optional[List[Lane]] = None

    def __post_init__(self) -> None:
        self.check()

    @remembered                      # the same settings, the same answer
    def check(self) -> None:
        self._check_width()
        ...

    @remembered(ignore=("lanes",))   # a part that never reads the lanes: asked once for every set of lanes
    def _check_width(self) -> None:
        ...
```

The method must read nothing but the object's fields (and its arguments, which are part of the question), and a
setting in `ignore` must never be read by it. A returned value is shared by every caller — return values nobody
changes (tuples, read-only arrays). A `ValueError` or `TypeError` is remembered and raised again as a fresh copy;
any other error is raised each time. At most `REMEMBERED` (1024) answers are kept per method and process;
`method.forget()` clears them and `with remembering(False):` asks every time, to measure or to compare.

| draw (`recordstream.draws`) | given no values | what it does |
| --- | --- | --- |
| `Choice(field, values, weights)` | every value the setting's type allows: a `Literal`'s values, both bools, `None` for an optional setting, every integer of a range of at most 1024 | picks a value by weight and asks the generator about it; a refused value is dropped and another picked among the rest — each accepted value with its weight's share of the accepted ones |
| `Uniform(field, low, high)` | the setting's own range | a number from the range, tried up to 100 times until one is accepted |
| `Grid(field, low, high, step, spacing, count, ratio)` | the setting's own range (`step` is required) | a number on a grid, every point a whole multiple of `step`: `linear` every multiple in the range, `log` `count` points even on a log scale, `power` `low`, `low × ratio`, `low × ratio²` … — each point rounded to the step and kept in the range; tries the points in random order, up to 100 |
| `Span(field, share)` | — | for a list of bounded integers: a run of consecutive values covering a share of those accepted one at a time |
| `Repeat(field, count, each)` | — | grows a list one element at a time, each from its class's defaults with its own draws `each` (a `Repeat` among them grows a list inside the element); the list ends early when an element's first draw finds no room |

A `Grid` keeps a number on values another part of the pipeline handles well — a sample rate that is a whole
multiple of a source's, a size in whole blocks. `low`, `high` and `step` are numbers, or numbers written with
their unit (an SI prefix and `Hz`, `Sa/s`, `S/s` or `s`; the unit is read, never converted):

```yaml
- !class:recordstream.draws.Grid {field: sample_rate_hz, low: 1MHz, high: 2.5MHz, step: 100kHz}
#   → 1, 1.1, 1.2 … 2.5 MSa/s (16 points)
- !class:recordstream.draws.Grid {field: sample_rate_hz, low: 1MHz, high: 2.5MHz, step: 100kHz, spacing: log, count: 6}
#   → 1, 1.2, 1.4, 1.7, 2.1, 2.5 MSa/s
- !class:recordstream.draws.Grid {field: sample_rate_hz, low: 1MSa/s, high: 8MSa/s, step: 100kHz, spacing: power, ratio: 2}
#   → 1, 2, 4, 8 MSa/s
```

A grid with no multiple of its step in the range, a log grid without `count`, a power grid without a
`ratio` above 1, a `count` or `ratio` on a spacing that does not use it, or a number that cannot be read
(`1 mhz`) is a spec error; `parse_quantity("2 MSa/s")` reads a number the same way (`2000000.0`).

A `field` is the setting's dotted path from the generator (`road.width`), or from the element inside
a `Repeat` (`position`). A path through a setting that is `None` is skipped. A step `name[i]` is the
i-th element (from 0) of a list the setting already holds — it must be there, since only a `Repeat`
adds elements:

```python
import random
from recordstream.draws import draw_settings

two = Traffic(road=Road(lanes=[Lane(position=0), Lane(position=1)]))
draw_settings(two, [Choice(field="road.lanes[1].position")], random.Random(7)).settings.road
# Road(width=8, closed=None, lanes=[Lane(position=0), Lane(position=2)])
draw_settings(two, [Choice(field="road.lanes[2].position")], random.Random(7))
# DrawSpecError: road.lanes[2].position: lanes has 2 elements; [2] is past its end — only a Repeat adds elements
```

With `lanes` unset (`None`) the same draw is skipped, like any path through `None`; an element that is
itself `None` (in a list such as `Optional[List[Optional[Lane]]]`) is drawn like any value.

**A list inside each element.** A `Repeat` among a `Repeat`'s `each` grows a list inside the element
being added, as far as that element allows:

```python
@configurable
@dataclass(kw_only=True)
class Town:
    roads: Optional[List[Road]] = None


drawn = draw_settings(Town(), [
    Repeat(field="roads", count=(2, 2), each=[
        Choice(field="width", values=[2, 4]),
        Repeat(field="lanes", count=(8, 8), each=[Choice(field="position")]),
    ]),
], random.Random(7))
[(road.width, len(road.lanes)) for road in drawn.settings.roads]  # [(4, 4), (4, 4)]
dict(drawn.log)["roads[0].lanes"]                                  # '4 of 8'
```

Eight lanes were asked of each road; each got as many as its own width holds.

```python
from dataclasses import dataclass
from typing import List, Literal, Optional

from confluid import configurable

from recordstream import Algorithm, returns
from recordstream.draws import Choice, Repeat, Uniform
from recordstream.sources import DrawSource


@configurable
@dataclass(kw_only=True)
class Lane:
    position: Literal[0, 1, 2, 3, 4, 5, 6, 7] = 0


@configurable
@dataclass(kw_only=True)
class Road:
    width: Literal[2, 4, 8] = 8
    closed: Optional[Literal[0, 1]] = None  # a closed lane, or None
    lanes: Optional[List[Lane]] = None

    def __post_init__(self) -> None:
        taken = [lane.position for lane in self.lanes or ()]
        if len(set(taken)) != len(taken):
            raise ValueError("Road: two lanes on one position")
        if any(p >= self.width or p == self.closed for p in taken):
            raise ValueError("Road: a lane off the road or on the closed position")


@configurable
class Traffic(Algorithm):
    road: Road = Road()
    speed: float = 50.0  # km/h

    @returns("load")
    def compute(self) -> int:  # lanes in use
        return len(self.road.lanes or [])


source = DrawSource(
    generator=Traffic(),
    count=1000,
    seed=7,
    draws=[
        Choice(field="road.width"),
        Choice(field="road.closed", values=[None, 0], weights=[3, 1]),
        Repeat(field="road.lanes", count=(0, 8), each=[Choice(field="position")]),
        Uniform(field="speed", low=30, high=120),
    ],
)
source[0]["load"]       # 1
source.draw(0).log      # [('road.width', 8), ('road.closed', None), ('road.lanes[0].position', 7),
                        #  ('road.lanes', '1 of 1'), ('speed', 91.46952050974008)]
```

The same in a config:

```yaml
runnable: !class:recordstream.processing.DatasetProcessor
  stream: !class:recordstream.core.stream.Stream
    source: !class:recordstream.sources.draw.DrawSource
      count: 1000
      seed: 7
      generator: !class:my_package.Traffic {}
      draws:
        - !class:recordstream.draws.Choice {field: road.width}
        - !class:recordstream.draws.Choice {field: road.closed, values: [null, 0], weights: [3, 1]}
        - !class:recordstream.draws.Repeat
          field: road.lanes
          count: [0, 8]
          each:
            - !class:recordstream.draws.Choice {field: position}
        - !class:recordstream.draws.Uniform {field: speed, low: 30, high: 120}
  sink: ...
```

**Every record carries its settings file.** Beside the generator's outputs the record holds
`settings`: `confluid.dump(..., qualified=True)` of the drawn generator, so `confluid.load(record["settings"])`
rebuilds that one example. Every class is named by its importable path (`traffic.Road`), not by its registry name:
a bare name is unambiguous only among the classes registered when the record was written, so a reader with one
more package installed — a second class called `Road` — could not load it back. A class defined in the running
script itself (`__main__`, as `Traffic` and `Road` are here) keeps its registry name. Record `i` depends only on
`seed`, `i` and the draws, so any slice, worker split or machine produces the same records.

**The records are named by what draws them.** `source.dataset_uri` is `draw:<generator class>/<hash>`, the hash of
the generator, the draws and the seed — not `count` — so record 5 is `draw:Traffic/3e27f1dc5a139549#5` on any
machine. Another seed, draw or generator setting names other records, so a value kept by record id (a `Derive`
step, a viewer's kept rows) is never handed to another draw's record; more records keep the names of those already
drawn.

```yaml
_target_: Traffic
road:
  _target_: Road
  width: 8
  lanes:
  - _target_: Lane
    position: 7
speed: 91.46952050974008
```

**Lists grow while there is room.** Over the 1000 records the most lanes drawn per width are
`{2: 2, 4: 4, 8: 8}`: a `Repeat` asked for up to 8 adds what fits and stops.

**The order is the one thing to learn.** A value can be refused because a setting drawn LATER still
has its default — a setting that copies its parent until it is set, for instance. Draw first what
opens up the choices after it.

**A list that cannot be met stops with the generator's own reason:**

```python
import random
from recordstream.draws import draw_settings

draw_settings(Traffic(road=Road(lanes=[Lane(position=6)])), [Choice(field="road.width", values=[2, 4])], random.Random(0))
# DrawRefused: road.width: none of [2, 4] is accepted after nothing drawn —
#              Road: a lane off the road or on the closed position
```

A spec that cannot be read raises `DrawSpecError` instead: a setting that does not exist (the
message lists the ones there are), a `Choice` with no values on a setting that is not a closed set,
a `Uniform` on a setting with no range, a range written backwards.

**What the draws do not know.** Only refusals the generator makes before it computes count: a rule
checked inside `compute()` is invisible to them — give the generator a `check()` holding it. A
valid example is not necessarily a realistic one; realism comes from the ranges you write.
Why the generator is the judge, and the approaches rejected:
[architecture.md §24](architecture.md#24-a-generators-settings-are-drawn-one-setting-at-a-time-with-the-generator-as-the-judge).

## A view forwards a key-restricted walk

A walk that names only some record keys (`recordstream.projection.project`) takes a source's own
cheap path — the one that skips building what nobody asked for — only when the object it is handed
implements `project(keys)`. Every view source here does, so a slice, a split or a concatenation
costs what the source underneath it costs and nothing more:

```python
from recordstream.projection import project
from recordstream.sources.range import RangeSource

# reads each record's labels; never decodes an image or a waveform
for record in project(RangeSource(source=big, start=0, stop=1000), ("class",)):
    ...
```

Measured on a source whose records carry ~15 MB of samples, for the same records and the same
keys: **0.006 s** per record straight from the source, **0.423 s** through a wrapper that did not
forward — a wrapper that only slices has no business making a walk more expensive than the one it
wraps.

Two things follow from a projected walk being an ITERATOR rather than an index:

- **A `RangeSource` still walks the records before `start`**, at the projected cost rather than a
  full read, and stops at `stop`.
- **A shuffled `DatasetSplit` view holds records until their turn comes** — projected records, the
  entries you asked for, never the payloads the projection exists to skip. An unshuffled view (a
  split with no fraction set) streams straight through.

`ConcatSource` and `JointStream` chain each part's own projection, so a part that projects cheaply
does, and one that does not keeps the ordinary fallback for itself alone.

## Identifying a dataset

A source can name the data it reads, so a run record, a report, or a log line can point at it.
Two handles, because they answer different questions:

| property | what it is | when it is `None` |
| --- | --- | --- |
| `dataset_uri` | the **canonical** identifier — machine-parseable and stable, the string two runs are compared on | the source has no dataset configured |
| `dataset_url` | a link a **person** can open | the data has no web page (anything local) |

```python
from recordstream import HuggingFaceSource, dataset_uri, dataset_url

source = HuggingFaceSource(path="ylecun/mnist", split="train")
source.dataset_uri   # 'hf://datasets/ylecun/mnist?split=train'
source.dataset_url   # 'https://huggingface.co/datasets/ylecun/mnist/viewer/default/train'
```

What `HuggingFaceSource` produces, for each way it can be configured:

| configuration | `dataset_uri` | `dataset_url` |
| --- | --- | --- |
| `path="ylecun/mnist", split="train"` | `hf://datasets/ylecun/mnist?split=train` | `…/ylecun/mnist/viewer/default/train` |
| `+ name="fashion", revision="abc123"` | `hf://datasets/ylecun/mnist?name=fashion&revision=abc123&split=train` | `…/ylecun/mnist/viewer/fashion/train` |
| `path="/data/imagefolder"` | `file:///data/imagefolder?split=train` | `None` |
| `path=""` | `None` | `None` |

Both read **stored configuration only** — asking never loads, downloads or opens anything, so a
source that is never iterated still names itself. Whether a `path` is a Hub repo id or a local
directory is decided by whether it exists on disk, the same question `load_dataset` answers. The
query parameters are sorted, so one configuration has exactly one URI.

**Use the free functions rather than the attributes when the source may be wrapped or deferred.**
`dataset_uri(x)` / `dataset_url(x)` materialize a `!class:` marker straight out of a config, and
follow a view's `.source` to the dataset underneath:

```python
from recordstream import RangeSource, Stream, dataset_uri

# a view reports the same DATASET — the slice it takes is its own configuration, not identity
dataset_uri(Stream(source=RangeSource(source=source, stop=100)))
# 'hf://datasets/ylecun/mnist?split=train'
```

That verbatim propagation is deliberate: one dataset reached two ways must compare equal. How
much of it a run consumed is recorded by the wrapper's own settings (`start` / `stop`, the split
fractions), not by mangling the handle.

A source holding **several** datasets declines to be one of them — `ConcatSource` answers `None`,
and `dataset_uris` is the plural form:

```python
from recordstream import ConcatSource, dataset_uri, dataset_uris

dataset_uri(ConcatSource(sources=[a, b]))    # None — a concatenation is not one dataset
dataset_uris(ConcatSource(sources=[a, b]))   # ['hf://datasets/…', 'file:///…']
```

**Adding identity to your own source** is defining the two properties — `SupportsDatasetIdentity`
is a `Protocol`, so there is nothing to register:

```python
@configurable(category="source")
class MyStoreSource:
    def __init__(self, bucket: str = "", prefix: str = "") -> None:
        self.bucket, self.prefix = bucket, prefix

    @property
    def dataset_uri(self) -> Optional[str]:
        return f"s3://{self.bucket}/{self.prefix}" if self.bucket else None

    @property
    def dataset_url(self) -> Optional[str]:
        return None   # no web page: honest, and never an error
```

Rationale: [docs/architecture.md §13](architecture.md#13-dataset-identity-is-a-protocol-and-a-view-propagates-it-verbatim-recordstreamuri).

> **Note on `!ref:`** — Confluid `!ref:` resolves to the same live object as the referenced key, so a single `HuggingFaceSource` is loaded once and shared. Write the marker again when you want an independent instance instead.

The one name a dataset is kept under — its tags ([docs/tags.md](tags.md)) — is `dataset_id(source)`
(`recordstream.record_id`): the `dataset_uri`, else the folder the source reads named by its root
(`$DATA_ROOT#captures`, one id on every machine), else that folder's `file://` place.

## Identifying a record

A record's place in a source says nothing once the source is split, sliced or filtered. `record_ids(source)` names
every record so that the same record has the same id through any view of its dataset:

```python
from recordstream import DatasetSplit, IdentifiedSource, record_ids
from recordstream.sources import FilesSource

files = FilesSource(root="/data/captures", pattern="**/*.png")
record_ids(files)                    # ['file:///data/captures#a/1.png', 'file:///data/captures#a/2.png', …]
record_ids(DatasetSplit(files, val_fraction=0.3, seed=7, split="val"))    # some of the same ids
```

An id is `<dataset>#<key>`:

- **the dataset** is the source's `dataset_uri` (a drawn dataset's is made from its settings: `draw:Traffic/…`);
  else, for a source that reads a folder (`root`), that folder as a `file://` URI; else its `name`; else nothing.
  The folder comes before the name, so two sources left at one default name never share an id;
- **the key** is the source's own name for the record — a source that has one implements `record_keys()`
  (`SupportsRecordKeys`; `FilesSource` answers each file's path under its `root`) — or the record's place in the
  ROOT source when it has none.

`has_record_keys(source)` says which: `False` means the ids are places, and hold only while the source's records
and their order stay as they are. Asking for ids reads no record.

### A file under a named root has one id

The folder a source reads is how a file was reached, and its absolute path is where the data lies on one machine.
Neither is the file: the same capture read from its folder, from a folder inside it and from a list of files would
be three records, and three more on the next machine. So a file that lies under a **named root** is named by the
root and its path under it, whichever source lists it:

```python
# DATA_ROOT=/Volumes/store/data
record_ids(FilesSource(root="$DATA_ROOT/captures", pattern="**/*.iq"))   # ['$DATA_ROOT#captures/site_a/one.iq', …]
record_ids(FilesSource(root="$DATA_ROOT/captures/site_a"))               # ['$DATA_ROOT#captures/site_a/one.iq', …]
record_ids(FilesSource(files=["/Volumes/store/data/captures/site_a/one.iq"]))   # ['$DATA_ROOT#captures/site_a/one.iq']
```

The roots are the environment variables `PROJECT_ROOT`, `DATA_ROOT` and `MODEL_ROOT` (`recordstream.record_id.ROOT_VARS`),
each naming a folder when it is set. A file under two of them is named by the nearer one (the longest path). The id
holds the variable's NAME, never its value, so every machine that sets the variable gives the file the same id,
wherever its data lies; a machine that does not set it names the file as above, by the folder read. A root given
through a link is followed. A file under no set root keeps the id above. `rooted_id(path)` answers one file's id
under a root, or `None`. Sources that number their records by place are not changed by a root.

A view keeps the ids of what it reads: a `RangeSource`, a `DatasetSplit` and each of its views, a
`DifferenceSource` and a `MetadataFilterSource` are followed through their indices; a `ConcatSource` gives each
member's ids end to end; a `Stream` without ops is its source. A stream WITH ops may drop or add records, so the
walk cannot follow it — put the id in the record first:

```yaml
source: !class:recordstream.sources.identified.IdentifiedSource
  source: !class:recordstream.sources.files.FilesSource
    root: $DATA_ROOT/captures
    name: captures
```

`IdentifiedSource` writes each record's id under `record_id` (`RECORD_ID`) and changes nothing else. An op, a sink
or a [derived store](storage.md#what-was-computed-from-records-derivedstore) further on then names the record
without knowing where it was read.

A view over an `IdentifiedSource`, or a key-restricted walk through one, still asks the source's own index: naming the
records reads none of them.

### The record a record was cut from (`whole_ids`)

A source may hand on parts of another source's records: pieces of a picture, windows of a recording. Each part has an id
of its own; `whole_ids(source)` answers, for every record, the id of the record it was cut from:

```python
from recordstream import record_ids, whole_ids

record_ids(windows)   # ['$DATA_ROOT#a.wav@0:16000', '$DATA_ROOT#a.wav@16000:32000', '$DATA_ROOT#b.wav@0:16000', …]
whole_ids(windows)    # ['$DATA_ROOT#a.wav', '$DATA_ROOT#a.wav', '$DATA_ROOT#b.wav', …]
whole_ids(files)      # the records' own ids: nothing was cut
```

It follows views as `record_ids` does, reads nothing that listing the source does not, and takes no id apart, so a file whose name happens to look like
a part's stays whole. A source that cuts says so itself, by a method `whole_ids()` beside its `record_ids()`: the
whole ids of the source it reads, one per record it makes. Where the ids are files under a folder, each is a text that
also holds `key`, its place under that folder: what a split by name goes by.

A record made FROM another — one box of an image — is named by its parent and a region:

```python
from recordstream import derive

crop = derive(record, "box3", {"image": pixels}, by=self)
# {'image': …, 'record_id': 'file:///data/captures#a/1.png@box3', 'parent_id': 'file:///data/captures#a/1.png',
#  'lineage': Lineage(steps=(LineageStep(made='…@box3', parents=('file:///data/captures#a/1.png',),
#                                        region='box3', by='mypackage.ops.Crop'),))}
```

The new record carries its whole trail under `lineage` (a `Lineage`): every step from the listed record it began as,
oldest first, each naming the record it made, the records it was made of, the region and what made it (`by`: an op,
whose class's dotted name is kept, or a name). A record cut from a cut record carries both steps, so the trail stays
whole when the records between were never written. A record made of several names the others in `also=`: its step
lists every parent, and their trails are joined, a step two of them share kept once. `Lineage.roots` are the listed
records the trail begins at. A record a source lists carries none. Every storage keeps the entry as it keeps any item.
A step made in a run names it (`run`), and a dataset sink adds a step of its own to each record it writes
([storage](storage.md#the-runs-that-wrote-a-dataset)); read a record's trail with `lineage_of(record)`, which names
that step by the record's own id. A file format that keeps JSON writes the trail as `Lineage.as_json()` and reads it
with `Lineage.from_json(rows)`, which leaves out a field a later version adds. A step may say where in its parent
the record lies, `derive(..., place={"y": (0.012, 0.018)})` — per axis, in the parent's own axes, `y` / `x` or a word a
domain registered (`register_axis`) — read back as `step.box()`, so an app can show the place in the parent.

#### A file made outside recordstream

A file another program made declares what it was made of in the file, where its format keeps a trail (a SigMF
recording's global `recordstream:lineage`), else in a hidden sidecar beside it, `.<its name>.lineage.json` — hidden so
no source lists it as a record. `ReadFile` and `ReadImage` give the record the file's own trail, else the sidecar's.
Both hold the rows `Lineage.as_json()` writes, oldest first, one object per step:

```json
[
  {"made": "", "parents": ["$DATA_ROOT#captures/c.iq"], "region": "0:8000", "by": "my_tool.cut",
   "run": null, "place": {"y": [0.0, 0.008]}}
]
```

`made` is the record the step made, `""` for the file's own record; `parents` the records it was made of — a file
under a named root as `$NAME#<path under it>`, any other file by its whole path, a record by its id; `region`, `by`,
`run` and `place` may be left out. A Python script writes one with `declare_origin(file, parents, region=, by=, place=,
earlier=)`; `declared_lineage(file)` reads it back.

Where the parent carries a `made_from` entry — a [keeping step](storage.md#what-was-computed-from-records-derivedstore)
wrote what its kept values were made from — the new record carries it too, so a step that keeps something computed
from the new record follows the step that made its parent's values.

### A record per box (`BoxesToRecords`)

A record that carries a set of boxes — a picture's labelled objects, a detector's answer — is one record per
picture. `recordstream.ops.structure.BoxesToRecords` makes one per box, each derived from its picture's:

```yaml
ops:
  - !class:recordstream.ops.structure.BoxesToRecords
    boxes: target                  # the entry holding the Boxes
    rows: {box_latent: latent}     # an entry holding one row per box -> its name in a box's record
    keep: [file]                   # entries of the picture every box's record is handed as they are
```

A picture `file:///data/captures#a/1.png` with two boxes under `target` gives two records:

```
{'box': Boxes(1 row), 'latent': …, 'file': …, 'record_id': 'file:///data/captures#a/1.png@target.0', 'parent_id': 'file:///data/captures#a/1.png'}
{'box': Boxes(1 row), 'latent': …, 'file': …, 'record_id': 'file:///data/captures#a/1.png@target.1', 'parent_id': 'file:///data/captures#a/1.png'}
```

- **A box is named `<its record's id>@<entry>.<place>`**: the entry its set of boxes is under and its place in
  that set. Two sets of one picture (`target`, `predictions`) therefore never share an id. The id holds while
  the picture's boxes and their order stay as they are. Code that names a box itself writes the part after the
  `@` with `box_region(entry, place)` and reads it back with `split_box_region(region)`
  (`recordstream.record_id`), so every program gives one box one id:

  ```python
  from recordstream import box_region, derived_id, split_box_region

  derived_id("file:///data/captures#a/1.png", box_region("target", 1))  # 'file:///data/captures#a/1.png@target.1'
  split_box_region("target.1")                                          # ('target', 1)
  split_box_region("crop")                                              # None: names no box
  ```
- **Which box a record is** is `box_of(record)`: the entry its set was under and its place, or `None` for a
  picture and for a record made of another part. It reads the part after the `@` by the record's `parent_id`,
  never by looking for an `@` in the id alone, since a file's own name may hold one:

  ```python
  from recordstream import box_of

  boxes = BoxesToRecords(boxes="target")(picture)     # the picture above
  box_of(boxes[1])                                    # ('target', 1)
  box_of(picture)                                     # None
  ```
- A box's record holds its box under `box` (`output` renames it) — a one-row `Boxes` with its label, its score
  and its row of every per-box `extras` value — its row of each `rows` entry, each `keep` entry, and the two
  ids. Nothing else of the picture comes along: the picture is reached through `parent_id`.
- The boxes alone, without records, are `box_rows(boxes)` (`recordstream.ops.structure`): each box of a set as the
  one-row `Boxes` its record holds, in the set's order. It is for code that needs one box of a set (the one that
  scores highest) and makes no records, so it needs no id:

  ```python
  from recordstream.ops.structure import box_rows

  first, second = box_rows(Boxes(boxes=[[0, 0, 2, 2], [1, 1, 3, 3]], labels=[3, 5], canvas=(4, 4)))
  second.boxes, second.labels, second.canvas    # ([[1, 1, 3, 3]], [5], (4, 4))
  ```
- A picture without boxes gives no record. A record without a `record_id`, an entry that is not a `Boxes`, and
  a `rows` entry that does not hold one row per box are refused, each naming the entry.
- It is a step that makes several records from one: the steps after it run once per box, and a pipeline
  holding it can only be iterated (it has no length and no index).
- A box's record is read again by its id with `read_record` (`recordstream.record_id`) — the same for any record
  `derive` made, a level deeper too (`…@target.1@symbols.0`). It reads the one picture the id begins with and runs
  it through the stream's ops; the stream itself is left as it was:

  ```python
  from recordstream import read_record

  box = read_record(stream, "file:///data/captures#a/1.png@target.1")   # one picture read
  read_record(stream, "file:///data/captures#a/1.png@target.7")         # NoSuchRecord: it holds target.0, target.1
  ```

  A part the stream's ops never cut is read too: each `@` past the records they make is one level of parts, made by
  the graph the set's type names — [docs/parts.md](parts.md). Which listed record an id starts from is
  `listed_root(record_ids(source), record_id)`.

## A record's tags (`TaggedSource`)

`TaggedSource(source, store=...)` gives each record its own tags — words a person or a step keeps for its id, beside
the data — under `tags`, and with `having` / `without` keeps only the records that have (or lack) some tags, picked by
id without reading a record. A source whose ids are places is refused: a tag kept for a place would move to another
record. A Hugging Face dataset pinned to a commit (`revision: <its 40-character hash>`) names its records by place
for good, and can be tagged. Full guide: [docs/tags.md](tags.md).
