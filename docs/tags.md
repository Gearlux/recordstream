# Tags — words kept beside the data

A tag is a word a person or a step says ABOUT a thing: `hard`, `ambiguous`, `suspect`, `split:holdout`. It is no part
of the thing, so it is never written into the data — a Hugging Face dataset cannot be written to, and a file is the
original. Tags are kept in a folder of their own, under the id the thing already has. That makes them the same for
every kind of source: a folder of files, a Hub dataset, a store.

The reasons behind each choice are in [architecture.md §49](architecture.md#49-tags-are-kept-beside-the-data-by-id-one-file-per-machine-lines-only-added).

## What a tag is said about

Three things, each named by the id [record ids](sources.md#identifying-a-record) already give it:

| a tag of | is kept under | example |
|---|---|---|
| a dataset | its `dataset_id` | `hf://datasets/ylecun/mnist?split=train`, `$DATA_ROOT#captures` |
| a record | `<dataset>#<key>` | `$DATA_ROOT#captures/a/1.png` |
| a part of a record (a box, a region) | `<record id>@<entry>.<place>` | `$DATA_ROOT#captures/a/1.png@target.2` |

The three never meet: tagging a record tags neither its boxes nor its dataset.

A dataset's id is `dataset_id(source)` (`recordstream.record_id`): its `dataset_uri` when it has one (a Hub dataset);
else the folder it reads, named by its root as a file is — `$DATA_ROOT#captures`, `$DATA_ROOT#` for the root itself —
so the folder has one id on every machine; else that folder's place, a `file://` URI that holds on this machine only.
Something that reads no folder and has no URI (several datasets end to end) names no dataset and is refused. A record's
id does not change: a folder named this way is no record.

A tag is one word of lowercase letters, digits, `-`, `_` and `:`, starting with a letter or a digit. A filter reads
`tags has hard, ambiguous` as two words, so a comma or a space inside a tag could never be searched for. `Hard`,
`two words` and `a,b` are refused, naming the word (`TagError`). `checked_tags(words)` is that one check, for a program
that takes tags from a person.

## Keeping tags: `TagStore`

```python
from recordstream.storage.tags import TagStore

store = TagStore(folder="$DATA_ROOT/tags", by="review")
store.add(["$DATA_ROOT#captures/a/1.png", "$DATA_ROOT#captures/a/2.png"], "suspect")
store.add("$DATA_ROOT#captures/a/1.png@target.2", ["ambiguous"])

store.tags("$DATA_ROOT#captures/a/1.png")   # ['suspect']
store.ids("suspect")                        # ['$DATA_ROOT#captures/a/1.png', '$DATA_ROOT#captures/a/2.png']
store.tagged()                              # {id: its tags} for every id that has one

store.remove("$DATA_ROOT#captures/a/2.png", "suspect")
```

- `add` and `remove` take one id or several, and one tag or several. A tag an id already has, or a tag it does not
  have, is left as it is and writes nothing.
- `by` names who makes the changes (a program's name); it is written with each change.
- `folder` has `~` and `$VAR` expanded. There is no default: `TagStore()` builds, and using it without a folder is
  refused. A folder that does not exist holds no tags; the first change makes it.
- A folder naming a variable that is not set is refused, naming the variable — never a folder called `$DATA_ROOT`
  made where the program happens to run.
- Programs that share their tags keep them in ONE folder, `SHARED_FOLDER` (`$DATA_ROOT/tags`), through
  `shared_store(by)`: one store per `DATA_ROOT` and writer, kept for the process — never a copy of the text or a
  store of their own.
- A store sees what another wrote: every read compares the files' sizes and times with the ones it read last.

### On disk

The folder holds one file per machine, `<machine>.jsonl`, and each change of one id is one line:

```
{"at": "2026-12-01T10:12:03.000000Z", "by": "review", "id": "$DATA_ROOT#captures/a/1.png", "add": ["suspect"]}
{"at": "2026-12-01T10:40:11.000000Z", "by": "annotate", "id": "$DATA_ROOT#captures/a/1.png", "remove": ["suspect"]}
```

The tags an id has are every file's lines replayed in time order. Because each id's change is its own line, the
history of one record is one search: `grep 'captures/a/1.png' tags/*.jsonl`.

- **Lines are only added.** Two programs open on the same data both write tags; a program that rewrote the file
  would lose the tag the other wrote since it read. Each change is added under a lock on the file.
- **One file per machine.** A data folder synced between machines by a tool that compares sizes would copy one
  machine's file over the other's if both added to one file. Each file grows on its own machine only.
- **A line without its end is skipped** — a program is writing it, or died while it did. The next change on that
  machine drops it before adding its own line.
- **A whole line that is no change is refused**, naming the file and the line: someone edited the file by hand, and
  a guess at what they meant would be worse than the question.

## Records with their tags: `TaggedSource`

```yaml
source: !class:recordstream.sources.tagged.TaggedSource
  store: $DATA_ROOT/tags
  without: [junk]
  source: !class:recordstream.sources.files.FilesSource
    root: $DATA_ROOT/captures
```

Each record gets its own tags under `tags` (`key` renames the entry), a list of words, empty when it has none:

```python
{"file": ..., "tags": ["suspect", "hard"]}
```

- `having: [a, b]` keeps the records that have ANY of the tags; `without: [c]` drops the records that have any of
  them. Both pick records by id: no record is read to choose them.
- The ids, the dataset and a walk of some entries come through the source, as through every view of it
  ([projection.md](projection.md)); `project(tagged, ["tags"])` reads no record at all.
- The ids and the tags are read once, on first use, so a source's records do not change while it is read.
  `reset()` reads them again.
- A dataset's tags and a part's are kept under their own ids and are no record's. A part made into a record of its
  own (`BoxesToRecords`, [`part_records`](parts.md)) carries its own `record_id`: `store.tags(record["record_id"])`
  answers its tags.

## Which records can be tagged

A tag is kept for an id, so an id must keep naming the same record. A source whose ids are its records' PLACES
(`has_record_keys(source)` is false — `hf://datasets/stub/set?split=train#17`) would hand a tag to another record once
the dataset's records or their order change. `TaggedSource` refuses such a source on first use, saying which and why.

- A folder of files (`FilesSource`) names each record by its path: it can always be tagged.
- A Hugging Face Hub dataset is named by its places, and those places are its records' names only when the dataset
  cannot change: `revision` set to a commit's 40-character hash. A branch or a tag name (`main`, `v1.0`) moves, and a
  local folder read as a Hugging Face dataset can change, so their records are named by a place only.

```yaml
source: !class:recordstream.sources.huggingface.HuggingFaceSource
  path: ylecun/mnist
  revision: 0123456789abcdef0123456789abcdef01234567   # a commit's full hash (this one is made up): taggable
```

## What is not here

- A value beside a word (`quality = 3`).
- A step that gives the parts made inside a pipeline their tags.
- A list of the tags whose record is gone (a file renamed or removed): they stay in the store, named by their old id.
