# Storage — sinks, sources and queryable metadata (`recordstream.storage`)

> Runnable tour: [`examples/storage_roundtrip.py`](../examples/storage_roundtrip.py) — the same
> records through all three sink/source pairs (typed values + a plain scalar, byte-identical
> round-trips) plus a `MetadataFilterSource` query that never loads an array.

RecordStream makes it easy to move data between different formats:

```python
from recordstream.storage.hdf5 import HDF5Source
from recordstream.storage.zarr import ZarrGroupSink

# Stream from HDF5 to Zarr in parallel
Stream.from_source(HDF5Source("input.h5")) \
    .parallel(workers=8) \
    .map(heavy_op, key="image") \
    .to_sink(ZarrGroupSink("output.zarr"))
```

## Sinks and their matching sources

Every sink has a source that reads its layout back into record dicts of typed values:

| Backend | Sink | Source | Round-trips |
|---|---|---|---|
| HDF5 (sequential) | `HDF5Sink` | `HDF5Source` | all keys + item types + attrs |
| Zarr group (one group / record) | `ZarrGroupSink` | `ZarrGroupSource` | all keys + item types + attrs |
| Zarr batch (one stacked array) | `ZarrBatchSink` | `ZarrBatchSource` | first record entry only (uniform shape) |
| Directory (one dir / record) | `DirectorySink` | `DirectorySource` | all keys + item types + attrs |
| Ids of the records kept (one file) | `SelectedRecordsSink` | `SelectedRecordsSource` | the records named, read from the source named |

```python
from recordstream.storage.zarr import ZarrGroupSink, ZarrGroupSource

Stream(records).to_sink(ZarrGroupSink("ds.zarr", overwrite=True))
for record in ZarrGroupSource("ds.zarr"):   # exact keys, item types and attrs reconstructed
    ...
```

`GroupedFilesSink` is not one of these: it stores no record, it COPIES each record's file into a folder per group.

```yaml
sink: !class:recordstream.storage.grouped_files.GroupedFilesSink
  path: ${env:DATA_ROOT}/grouped     # where the copies go
  root: ${env:DATA_ROOT}/pictures    # keeps each file's place under it (class folders stay)
  file: file                         # the entry naming the file
  group: group                       # the entry naming its group; a record without it is in no group
```

| record | lands in |
|---|---|
| `{file: pictures/cat/1.png, group: 3}` | `grouped/cat/group_0003/1.png` |
| `{file: pictures/dog/9.png, group: 3}` | `grouped/dog/group_0003/9.png` |
| `{file: pictures/cat/2.png}` | `grouped/cat/2.png` |

The dataset read from is left as it is. A file that would land on an existing one is refused: two files of one name
need `root`, a second run needs an empty `path`. Only the named file is copied — a label file beside it is not.
[`GroupedFilesSource`](sources.md) reads the folder back, one record per group.

`GroupsFileSink` writes the groups down WITHOUT touching the dataset: one JSON file naming, by their place in the
run, the records that share a group entry.

```yaml
sink: !class:recordstream.storage.grouped_files.GroupsFileSink
  path: ${env:DATA_ROOT}/drones/train.groups.json
  group: group
```

| records written, in order | the file |
|---|---|
| `{group: 7}`, `{}`, `{group: 7}`, `{group: 2}`, `{group: 2}`, `{group: 9}` | `{"records": 6, "groups": [[0, 2], [3, 4]]}` |

A group of one is no group. The numbers are the source's indices only when the run reads the whole source in order
and drops no record. [`GroupedSource`](sources.md) reads the file over the same source.

All four backends share ONE logical schema — the **record key-group layout**, stamped
`recordstream_format = "typedrecord-v1"`: per record, one group per KEY carrying the value's
registered type name, the payload as a `data` dataset, and its attrs (scalars natively; structured
values JSON-tagged so tuples survive); a plain (non-item) value rides the `"plain"` type tag — an
array payload as `data`, a scalar under the `value` attr. Everything serializes through the item
codec (`recordstream/io.py`), so an externally-registered item type round-trips with zero storage
edits (see [record-model.md](record-model.md#storage--the-record-key-group-layout)).

> **No backward compatibility.** A store whose format tag is missing or pre-record
> (`typedsample-v1`) raises a `ValueError` telling you to re-generate it with a current sink —
> there is no legacy read path.

> Domain-specific storage formats implement the same `DataSink`/`DataSource` protocols in their own
> package — e.g. a waveform-recording format pair lives in the signal-domain package, not here. The
> engine never couples to a specific format.

## Which records a run kept (`SelectedRecordsSink`)

A version of a dataset that only chooses records — a filter, a range, a split — holds records already on disk.
`SelectedRecordsSink(path, source, split)` writes which ones, never the records: one file, `<path>/selected.yaml`, holding
`source` (the source the records are of, as confluid dumps it, less the filters in it: they change no id) and `ids` (each kept record's id, in the order
written). `SelectedRecordsSource(folder)` reads the folder back as those records of that source.

```yaml
kept: !class:recordstream.sources.where.WhereSource
  source: !ref:recordings
  where: {entry: class, is: [WLAN]}
write: !class:recordstream.processing.DatasetProcessor
  stream: !class:recordstream.core.stream.Stream
    source: !ref:kept
  sink: !class:recordstream.storage.selected.SelectedRecordsSink
    path: ${env:DATA_ROOT}/recordings-wlan
    source: !ref:recordings
```

```python
from recordstream.sources.selected import SelectedRecordsSource

wlan = SelectedRecordsSource(folder="$DATA_ROOT/recordings-wlan")  # the WLAN records of `recordings`, read where they lie
```

- The sink reads one entry of a record, its id (`SelectedRecordsSink.reads`, `DatasetStorage.reads`): `DatasetProcessor`
  hands it the records walked for that entry, in the running process, so a run over a listing reads no record whole.
- A stream running no op, or filter steps alone (`KeepWhere`), gives each record its id through every view; under any
  other op, read the stream through `IdentifiedSource`, or a record without `record_id` is refused naming it.
- `split: train` writes `<path>/train/selected.yaml`: a run in the parts of a split writes a folder per part.
  `SelectedRecordsSource(folder)` reads every part end to end, the parts by name; `split: val` reads one.
- The records are read back in the source's order, whatever order the run wrote them in: a split shuffles its parts.
  `ordered: true` says that the order written is the result (the classes taking turns, a random order): the file then
  holds `ordered: true` and its records are read back in the order of `ids`.
- A reader that does not know which it is given, ids or records, names both:
  `SelectedRecordsSource(folder, otherwise=<the source that reads the records>)`.
- `SelectedRecordsSource.class_names` are the class names of the source the records are of, so a training on the folder
  saves them beside its model.
- It says what it reads (`dataset_uri`): its folder, and the part with `?split=`, so a run's manifest names the
  version it trained on rather than nothing.
- A run again replaces the file. An id the source no longer holds is refused when the records are first asked for.

## What a sink writes: its type

Every sink is exactly one of five subclasses of `Storage` (`storage/base.py`). The type says what lands on disk:

| type | what the sink writes | here |
|---|---|---|
| `DatasetStorage` | every record it is given, as a dataset a source reads back | `HDF5Sink`, `ZarrGroupSink`, `ZarrBatchSink`, `DirectorySink` |
| `AnnotationStorage` | the records' annotations, back into the recordings they came from | — |
| `ReportStorage` | one summary of the run, not its records | `GroupsFileSink` |
| `FileStorage` | copies of the files the records name | `GroupedFilesSink` |
| `ToolOutputStorage` | what ONE source or tool makes, named from that producer's own entries | — |

A program that needs "a sink that writes this dataset" asks the type, not a sink's settings:

```python
from recordstream.storage.base import DatasetStorage

issubclass(ZarrGroupSink, DatasetStorage)    # True: writes every record, read back by ZarrGroupSource
issubclass(GroupsFileSink, DatasetStorage)   # False: it writes one JSON file of groups
ZarrGroupSink.read_by                        # "recordstream.storage.zarr.ZarrGroupSource": what reads its folder back
```

A domain package's sink takes one of the five too. Each type is a `Storage`, so a run opens and closes the sink as
before. Sources stay a plain `Storage`.

## A sink that writes only what changed

A run that writes a dataset IN PLACE, into a clone of what it read, need not write each record whole. A sink that
says `DatasetStorage.as_read` — the entry it reads the record as read from — writes only what the steps changed:
`KeepAsRead` keeps the record as read under that entry, as the first step after the record is read, and the sink asks
`as_read_changes(record, entry)` what changed since.

```yaml
ops:
  - !class:recordstream.ops.structure.KeepAsRead {}   # record["as_read"]: the record as read
  - !class:my_package.SomeStep {}                      # replaces some entries, adds others
```

```python
from recordstream.ops.structure import as_read_changes

said = as_read_changes(record)   # said.changed: made or replaced since; said.gone: taken away; said.record: without the copy
```

The copy is shallow — no value's data is copied — and an op answers a new value rather than changing one, so an entry
is changed when it is no longer the object kept. One object held twice in a record is one object again after the
record is pickled whole, so the answer is the same on workers. A record without the copy is refused, naming the step.

## What a run deletes

A sink that replaces what it holds says so before a run, through `planned_changes()`: a line for each thing that is
gone once the run opens the sink. `recordstream run --dry_run` prints the lines as the plan's actions and changes
nothing (see [workflow](workflow.md)).

| Sink | With `overwrite: true` over existing data |
|---|---|
| `HDF5Sink` | `delete /data/train.h5 (1.2G)` |
| `ZarrBatchSink` | `delete /data/train.zarr/data (12 files, 310.0K)` |

A sink that appends, or whose file is not there yet, has no line. A sink of your own answers the same method, by
shape; `recordstream.storage.base.size_text` writes the size.

## The runs that wrote a dataset

A run names itself (`recordstream.runs`): `recordstream run` by its config file and the keys typed after it, a
`DatasetProcessor` run from a program by nothing but its id. A dataset sink keeps the run's manifest beside what it
writes, `<the folder it lies in>/.recordstream/runs/<run>.yaml`, at the start (`status: running`) and when the run ends (`done`,
`stopped` or `failed`, with the records written):

```yaml
run: 2026-12-17T114403-3f9a2c
config: /data/graphs/halves.yaml
settings: [runnable.show_progress=False]
within: null               # the run it was started in (a workflow's)
started: 2026-12-17T11:44:03+0100
status: done
records: 412
python: 3.13.14
packages:                  # every distribution the run loaded; one installed from a git checkout with its commit
  numpy: {version: 2.3.1}
  recordstream: {version: 0.1.0a5, commit: ea84b6e, changed: true}
config_dump: {path: 2026-12-17T114403-3f9a2c/config.yaml, sha256: 9be1…}
```

Beside it, `<run>/config.yaml` keeps the complete config the run ran, every setting of every object as confluid
dumps it — defaults and the keys typed included —, a path under a named root as `$DATA_ROOT/…`. `recordstream run`
runs it again:

```yaml
_target_: recordstream.processing.DatasetProcessor
stream:
  _target_: recordstream.core.stream.Stream
  source:
    _target_: recordstream.storage.directory.DirectorySource
    path: $DATA_ROOT/halves
  ops: []
sink:
  _target_: recordstream.storage.directory.DirectorySink
  path: $DATA_ROOT/copied
  overwrite: false
  use_npz: true
show_progress: false
workers: auto
start: 0
checked_first: true
```

| Sink | Its manifests | Each record's trail |
|---|---|---|
| `DirectorySink` | in the folder its folder lies in | a `written` step |
| `HDF5Sink` | in the folder its file lies in | a `written` step |
| `ZarrGroupSink` | in the folder its store lies in | a `written` step |
| `ZarrBatchSink`, `SelectedRecordsSink` | none | none: they keep no record's entries |

Every record a sink keeps the entries of carries one step more on its trail (`lineage`, see
[sources](sources.md)): the record it was, the sink and the run. The step's `made` is empty, the record holding the
trail; `lineage_of(record)` names it by the id the record is read back with. A record without an id is written as it
is. `manifests_in(folder)` reads a folder's manifests, oldest first; `manifest_near(run, file)` finds the one run's
manifest from a file it wrote, asking each folder above it (at most four). A sink of your own keeps runs by answering
`run_folder()` and writes each record through `as_written(record)`.

## Array-valued item attributes

Each key is stored as its own group: the item's payload as a `data` dataset and its scalar
attributes as HDF5 **attributes**. HDF5 caps attribute size, so any **array-valued attribute**
(`np.ndarray` / `torch.Tensor`, e.g. a per-record weight map riding an item's attrs) is written as
its own sub-dataset under `attrs/` instead — a large array never overflows the attribute limit, and
`HDF5Source` restores every attribute on read. A segmentation mask is not an attribute at all: it
is a first-class `Mask` value under its own key with its own payload.

```python
from recordstream import Image, Mask, item_data

record = {"image": Image(data), "mask": Mask(mask_2d)}
Stream([record]).to_sink(HDF5Sink("ds.h5", overwrite=True))
loaded = next(iter(HDF5Source("ds.h5")))
item_data(loaded["mask"])   # the full mask array, byte-exact (not a truncated repr)
loaded["image"].layout      # item attrs round-trip too
```

## Mapped payloads (`HDF5Source`)

`HDF5Source` maps its file once when it opens. A payload stored **uncompressed** (`HDF5Sink(compression=None)`) is a
read-only view of that mapping (an `np.memmap`): nothing is read until it is used, so a consumer cutting a window out
of a long stored row — a whole capture archived once, re-windowed onto many grids at read time — reads only the
window's bytes, and learning a row's length reads none. A **compressed** payload (the sink's default, `gzip`) is
stored in chunks and is read whole when its record is. Every payload of a file is a view of the ONE mapping, so
holding many records keeps one file open. `source[i]` reads the `i`-th record:

```python
from recordstream.storage.hdf5 import HDF5Sink, HDF5Source

with HDF5Sink("captures.h5", overwrite=True, compression=None) as sink:   # uncompressed: mapped on read
    ...
rows = HDF5Source("captures.h5")
window = rows[3]["signal"].data[1000:2000]   # reads these 1000 samples, not the row
```

`recordstream.storage.hdf5.read_record_group(group, mapped=...)` is the row decoder `HDF5Source` reads through;
`mapped` is the file's mapping (none: every payload is read).

## Queryable metadata (`recordstream.storage.query`)

Filter stored records by metadata predicates *without loading arrays*: sources implementing the
`SupportsMetadataScan` protocol (`iter_metadata()`) scan only attrs / `.zattrs` / sidecar JSON —
`HDF5Source` and `ZarrGroupSource` both do (and external storage sources can implement the
structural protocol without importing this module), so **record-layout HDF5/Zarr files are
queryable with no extra index**:

```python
from recordstream.storage.query import MetadataFilterSource

view = MetadataFilterSource(source=HDF5Source(path="d.h5"), where="signal.samplerate > 1e6")
len(view)          # matches counted from a metadata-only scan
stream = Stream(source=view, ops=[...])   # arrays load ONLY for matching records
```

The scans yield the nested `{key: {attr: value}}` shape, and a `where` expression addresses it as
`<key>.<attr>` (a plain scalar entry appears under its `value` attr — `"snr_db.value > 10"`).
`where` uses the FormulaOp restricted namespace with metadata keys as variables (a missing key =
non-matching, a malformed expression fails loudly); a programmatic `predicate=` composes with AND;
sources without the protocol fall back to full-iteration filtering via `record_metadata(record)` —
the same nested shape derived from a live record. Array-valued attrs appear in the scan as
shape/dtype stub strings (`"<array shape=(2, 2) dtype=float64>"`), so queries can test presence
without a single array read. A key named like a Python keyword (e.g. `class`) can't be addressed
in an expression — use the programmatic `predicate` or a non-keyword key name.

## What was computed from records (`DerivedStore`)

A prediction, an embedding or a score is computed from a record by a chain of ops with its settings and weights.
`DerivedStore` keeps such values by three names: the **producer** (a hash of what computed them), the **output**'s
name, and the [record id](sources.md#identifying-a-record).

The usual way in is the `Derive` op. It wraps the ops whose outputs are worth keeping; for each record the ops run
once, and from then on the kept values are written onto the record without running them:

```yaml
stream: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.identified.IdentifiedSource
    source: !class:recordstream.sources.files.FilesSource {root: $DATA_ROOT/captures, name: captures}
  ops:
    - !class:recordstream.ops.formats.ReadFile {}
    - !class:recordstream.ops.derive.Derive
      store: !class:recordstream.storage.derived.DerivedStore {root: $RUN_DIR/derived}
      outputs: [embedding]
      files: [weights/encoder.pt]
      ops:
        - !class:mypackage.Embed {weights: weights/encoder.pt}
```

The producer is `producer_hash(ops, files)`: the inner ops written as the YAML they build from, every setting
listed, plus the content of each file in `files`. Another op, another setting or another weights file is another
producer, kept beside the old one — so a kept value never outlives a change to the ops that computed it, and no
file time is compared. A setting left at
its default and the same value written out are the same producer. An op whose settings cannot be written as a
document (a class that is not `@configurable` and was not built from a config) is refused: two of them with
different settings would be kept under one name.

Which files a producer reads is in its text: `named_files(text)` lists every word of it that is a path to a file on
this machine (`$VAR` and `~` read as the shell reads them), each once, in the order written — a model's weights named
by a setting. A folder names nothing unless the caller says which file stands for it:
`named_files(text, folder_files=["package.yaml"])` lists a model package's folder as its `package.yaml`. Nothing is
read; hand the files to `producer_hash`, or compare their size and time where hashing them whole on every question
would cost too much.

```python
from recordstream.storage.derived import named_files, producer_hash, producer_text

text = producer_text(ops)
producer = producer_hash(ops, files=named_files(text))
```

**A row kept from another kept row follows it.** The ops inside a `Derive` often read what an EARLIER `Derive`
wrote: a step later in the list, or a step on the boxes made of a record.

```yaml
ops:
  - !class:recordstream.ops.derive.Derive          # kept per picture
      store: *store
      outputs: [box_latent]
      ops: [!class:mypackage.Embed {scale: 1.0}]
  - !class:recordstream.ops.structure.BoxesToRecords {boxes: target, rows: {box_latent: latent}}
  - !class:recordstream.ops.derive.Derive          # kept per box
      store: *store
      outputs: [length]
      ops: [!class:mypackage.Length {field: latent}]
```

Every record a `Derive` hands on carries the name its values are kept under, in the entry `made_from` (a
`MadeFrom` object: no text, so a program listing a record's values does not take it for one). A record made from
another carries its parent's (`derive`, so each box above), and a `Derive` adds the name the arriving record
carries to its own. The per-box rows above are therefore kept under the per-box op AND the per-picture one: change
`scale` and both steps compute again; put it back and both read their first rows. The store's listing says what a
producer was made from (`# made from <name>` at the end of its description).

What that does not see, and what it costs:

- A step before a `Derive` that is in no `Derive` itself. Its settings are part of no name: keep it inside one.
- A step that builds a new record without `derive` leaves the name behind, so a `Derive` after it is named by its
  own ops alone.
- Two `Derive`s in a row are named in a row whether or not the second reads the first: change the first and the
  second computes again. Two programs therefore share a step's rows only where the kept steps before it are the
  same. A step that should not follow another goes before it, or into a graph of its own.
- A record whose own data has an entry called `made_from` is refused, in words that say so.
- A step that makes several records of one (`BoxesToRecords`) cannot be inside a `Derive`, which keeps one
  record's values under that record's id; it is refused by name. Put it after, as above.

`Derive` asks its ops what they are before every record. A setting changed on a built op between two records of one
run is therefore noticed at the next record: its values are computed and kept under the new settings' name, and the
values of the earlier settings stay where they are, read again when the setting is put back. The question is asked
through the key of the ops' document (`confluid.dump_key`: what their text is written from, so two equal keys mean
the same text), and the text is written only when that key changed. Asking costs on every record, also one whose
values are read from the store, and more with every op wrapped.

That holds for an op whose class is `@configurable`: it is written from what it is now. An op of a plain class
built from a config (`!class:`) is written as the arguments it was built with, whatever its attributes are now, so
a setting changed on it afterwards is **not** noticed: with `channel` set from 1 to 2 on such an op the name stays
the same, a record already kept still reads channel 1's value, and a new record's value goes under channel 1's
name. Change such an op's settings in the config, never on the built op — or make its class `@configurable`.

Reading without the op:

```python
from recordstream.storage.derived import DerivedStore

store = DerivedStore(root="$RUN_DIR/derived")
table = store.table(op.producer, "embedding")
todo = table.missing(ids)                 # the ids with no value yet
vectors = table.array(ids)                # one row per id, in the order asked
store.producers()                         # [{producer, outputs: {name: records}, bytes, description}, …]
store.remove(producer)                    # delete one producer's values
```

On disk a producer is a folder and each output a folder inside it, holding an `index.json` and numbered `.npz`
shards that are written once and never changed; `producer.yaml` says what the producer is. Values go through the
item codec, so a `Boxes` or an `Image` comes back as its type. A value that holds arrays inside a mapping is
refused — keep each array as an output of its own. One process writes a table at a time; any number read it.

**A value is on disk the moment it is kept.** Nothing tells a table that a run ended — a stream walked to its end
and a `DatasetProcessor` run close no op — so a value never waits for a flush: `put` appends it to the writer's
pending file (`pending.<…>.bin`, beside the shards), and another process reads it from there. Every 256 pending
values, and on `flush()` or `close()`, they are packed into one shard and the pending file is removed; the next
writer also packs what an earlier one left pending. A run that is killed loses nothing it had kept: an entry cut
short by the kill is skipped, every whole one before it is read. Appending costs 16 µs for a number, 26 µs for a
vector of 1,024 floats and 0.4 ms for a feature map of 0.8 MB (measured).

Where the store lives is the caller's choice: recordstream names no default folder. One root serves any number of
datasets and producers, because a record id names its dataset.

## Words kept for an id (`TagStore`)

`TagStore(folder=...)` keeps tags — `hard`, `ambiguous` — for any id: a dataset's, a record's, a part's. One file
per machine in the folder, each change one line added, never a file rewritten, so two programs and two synced
machines lose nothing. Full guide: [docs/tags.md](tags.md).
