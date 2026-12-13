# Workflows — composing runnables

The workflow combinators (`recordstream.workflow`) are the RUNNABLE-level analogue of the
composing ops: they HOLD other runnables and orchestrate them, so a multi-stage pipeline
(prepare → train → evaluate) is ONE Confluid document executed by the same
`recordstream run workflow.yaml` as any single runnable.

| Combinator | Runs |
|---|---|
| `Sequence(steps=[...], only=[...], name, title)` | every step in order — the workflow itself (`None` steps skip), each checked before the first runs; a named inner `Sequence` is ONE step an outer `only` picks (an option made of several runs) |
| `Conditional(condition, if_true, if_false)` | one of two branches, by a condition (`None` branch = do nothing, the sequence continues) |
| `Switch(select, cases, default)` | one of several branches, keyed by the select's value (coerced to `str`) |

Conditions are `@configurable` predicates — a no-arg `__call__() -> bool`: `PathExists(path)`
(the canonical cache check), `Not(condition)`, `AllOf(conditions)`, `AnyOf(conditions)` — or any
zero-arg callable, a plain `bool`, or a deferred marker resolving to one.

## The compelling case: a resume-safe pipeline

Re-run the SAME document after a crash (or just again tomorrow) and it skips the work whose
artifact already exists — *memoise and continue*:

```yaml
runnable: !class:recordstream.workflow.Sequence
  steps:
    # Train ONLY when the checkpoint is missing. On a cache hit the !lazy: branch is
    # not just skipped — it is never even BUILT (no model / dataset materialised).
    - !class:recordstream.workflow.Conditional
      condition: !class:recordstream.workflow.PathExists
        path: $MODEL_ROOT/run1/model.ckpt
      if_true: null                     # cache hit -> skip, Sequence continues
      if_false: !lazy:TrainModel        # @configurable classes resolve by registered NAME
        ckpt: $MODEL_ROOT/run1/model.ckpt

    # Always runs; the report FORMAT is a Switch on a plain config value — one key a
    # CLI override can flip (--select text) without touching the workflow shape.
    - !class:recordstream.workflow.Switch
      select: json
      cases:
        json: !lazy:Evaluate { report: $MODEL_ROOT/run1/report.json, fmt: json }
        text: !lazy:Evaluate { report: $MODEL_ROOT/run1/report.txt,  fmt: text }
```

**The guarantee:** only the selected branch's `run()` is ever called, and a branch wired
`!lazy:` is only *constructed* when selected. [`examples/workflow_pipeline.py`](../examples/workflow_pipeline.py)
runs this exact shape twice and asserts both: pass 2 re-evaluates without retraining, and the
trainer class records exactly ONE construction across both passes.

## The steps around the runs: `Require`, `ReplaceFolder`, `RunConfig`

What a shell script does around its runs — refuse early, empty an output folder once, run configs in turn — are
steps of the document too:

| Step | Does |
|---|---|
| `Require(condition, message)` | refuses unless `condition` holds; `message` says what to do |
| `ReplaceFolder(path, marker, parents)` | a folder without `marker` is deleted and made again with the marker in it; a folder holding it is kept, so a re-run after an interruption resumes into it. A filesystem root, the home folder and a folder whose parent is missing are refused — `parents: true` makes the missing parents instead |
| `RunConfig(config, scopes, settings, name, hint, checked_first, environment, forward)` | runs `recordstream run <config> --scope <s> key=value` in its own process; a failed run stops the workflow with its exit status. `environment: {NAME: value}` sets a variable for that process where the machine leaves it unset (a machine's own value wins); the dry run names what it sets. `forward: false` keeps the keys typed on the workflow's command line (below) from reaching it |

## A run that writes a dataset in place: `CloneFolder`, `SkipDone`

A run that adds what it derives to a dataset — the records and the metadata made from them — need not write the
dataset again. `CloneFolder` clones the dataset before the run, the run's source reads the clone, `SkipDone` drops the
records whose output is already there, and the sink rewrites only what it makes; the source dataset stays as it was:

```yaml
dataset: $DATA_ROOT/captures
clone: $DATA_ROOT/captures-derived
sink: !class:mypackage.MetadataSink { path: "${clone}" }   # writes in place

runnable: !class:recordstream.workflow.Sequence
  steps:
    - !class:recordstream.workflow.CloneFolder { source: "${dataset}", path: "${clone}" }
    - !class:recordstream.processing.DatasetProcessor
      checked_first: false                                 # its source is the clone the step before makes
      sink: !ref:sink
      stream: !class:recordstream.core.stream.Stream
        source: !class:recordstream.sources.files.FilesSource { root: "${clone}", pattern: "**/*.h5" }
        ops:
          - !class:recordstream.ops.sink.SkipDone
            check: !class:mypackage.AnalysedAlready {}       # answers done(record)
          - !class:mypackage.Analyse {}
```

| Step | Does |
|---|---|
| `CloneFolder(source, path, marker, fallback, parents)` | clones `source` into `path` once: copy-on-write where the file system can (APFS on macOS, a reflink on btrfs/XFS), else `fallback` — `symlink` (default) makes the folders and links each file to the source's, `copy` copies it whole, `none` fails. The clone is made beside `path` and moved in whole with its marker, which names its source; a re-run keeps it, and anything else at `path` is refused, never deleted |
| `SkipDone(check)` | drops a record when `check.done(record)` says its output is written — put it before the steps that cost; with no `check` every record passes |

- **The sink replaces a file, never writes into one:** a linked file is the source's. `storage.base.replaced(path)`
  yields a file to write that then replaces `path` whole — the link, not what it points to. A run stopped in the
  middle so leaves the file that was there; one killed outright also leaves what it was writing, a hidden
  `.<name>.<random>.writing` no source reads. `DirectorySink` writes so.
- **What "done" means is the check's, independent of the sink** (`storage.base.DoneCheck`). A check run on workers
  is a copy in each worker, so it must pickle; one that does not makes the run build its records here.
- **What reads the clone is checked when its turn comes:** a workflow checks every step before its first, and the
  clone is not there yet — the `DatasetProcessor` reading it says `checked_first: false`.
- **A clone is not kept up to date:** a source changed after the clone was made is not read again. Delete the clone
  to start over.

## A run that says how it went: `RunStatus`

A run started in a terminal is invisible to the program that offered it. `RunStatus(step, path)` runs one runnable
and keeps a JSON file that says how the run goes, for a reader that did not start it:

```yaml
write: !class:recordstream.processing.DatasetProcessor
  stream: !ref:stream
  sink: !ref:sink
runnable: !class:recordstream.workflow.RunStatus
  step: !ref:write
  path: /data/derived/drones-v1.run.json
```

| When | `status` | With |
|---|---|---|
| the run starts | `running` | `started`, `pid`, `host` |
| while it goes, about once a second | `running` | `records` done, `total` |
| the step waits for the machine (free memory) | `running` | `paused`: the free bytes, the reserve, the record not started, the seconds so far; gone once it goes on |
| while the step builds records | `running` | `workers`: how many may build at once, how many do, what decided it, the processes started and the machine's cores; at once when the count changes, gone once the last record is built |
| a record is left out because a step does not fit it | `running` | `left_out`: how many were, here and once the run ended |
| the step returns | `success` | `records`, `ended` |
| the step raises | `failed` | `reason`; the error is raised again |
| the run is asked to stop, or interrupted from the keyboard | `stopped` | `records` so far |

`counts` holds the records of each step of a `Sequence`, in order (`records` is their sum); a step that reports no
progress — a source with no length — counts nothing. Keep the file beside the folder the run writes, not in it: a
sink may empty its folder when it opens.

A run that is killed cannot write, so its file still says `running`. Read the file with `run_status(path)`: it
answers `interrupted`, with a `reason`, when the process that wrote `running` no longer runs on this machine (`{}`
for no file). A second run on the same file is refused while the first one's process lives.

### The list of what a run left out

A `DatasetProcessor` carries on past a record a step does not fit
([runnable.md](runnable.md#what-a-run-leaves-out)). `RunStatus` keeps which ones, beside its file:

```
/data/derived/drones-v1.run.json                    the status: "left_out": 2
/data/derived/drones-v1.left-out/left_out.jsonl     a line per record, or part of one
/data/derived/drones-v1.left-out/1/selected.yaml    those records, as a dataset
```

```
{"step": "AtMostFour", "why": "the part lasts 5 s", "part": [2], "record": "$DATA_ROOT#day1/b.wav", "place": 1}
{"step": "CutInThree", "why": "it makes no record of this one", "part": [], "record": "$DATA_ROOT#day1/c.wav", "place": 2}
```

```python
from recordstream.left_out import left_out_folder, read_left_out, record_said
from recordstream.sources import SelectedRecordsSource

folder = left_out_folder("/data/derived/drones-v1.run.json")
[record_said(row) for row in read_left_out(folder)]         # ['day1/b.wav, part 2', 'day1/c.wav']
len(SelectedRecordsSource(folder=str(folder)))              # 2: b.wav and c.wav, whole, read from the run's source
```

- A line is on disk as soon as the record is left out, so a run that fails, is stopped or is killed leaves its list.
  The `selected.yaml` files are written when the run ends, failed and stopped runs included.
- A record is in the dataset once, however many of its parts, or copies of it, were left out.
- `selected.yaml` names the dataset itself, not the split or the selection the run read it through: labelling a record
  may move it out of those, never out of the list.
- A run that reads several sources (a `Sequence` writing the parts of a split) writes a folder per source, `1`, `2`, …;
  `SelectedRecordsSource` reads them end to end.
- The next run on the same status file replaces the list, and removes it when it leaves nothing out. Any other file
  in the folder stays. `forget_left_out(folder)` deletes the list the same way.
- A list that cannot be written is one warning; the run goes on.

Pins: `tests/test_run_status_left_out.py`.

The conditions say what they check: `EnvSet(name)` (an environment variable is set), `FreeSpace(path, gigabytes)`
(measured on the nearest folder that exists, so `path` may be the folder a run will make), `HasFiles(path,
pattern)`, `PathExists(path)`, and `Not` / `AllOf` / `AnyOf` over them.

```yaml
# make_store.yaml
store:
  root: ${env:DATA_ROOT}/Store/2.0
  min_free_gb: 170
  sets: []                          # empty = every named step

quick: !scope:quick
  store:
    root: ${env:DATA_ROOT}/Store/quick
    min_free_gb: 5

runnable: !class:recordstream.workflow.Sequence
  only: !ref:store.sets
  steps:
    - !class:recordstream.workflow.Require
      condition: !class:recordstream.workflow.EnvSet { name: DATA_ROOT }
      message: source project.bashrc
    - !class:recordstream.workflow.Require
      condition: !class:recordstream.workflow.FreeSpace { path: "${store.root}", gigabytes: "${store.min_free_gb}" }
    - !class:recordstream.workflow.ReplaceFolder { path: "${store.root}", marker: .store_v2 }
    - !class:recordstream.workflow.RunConfig
      name: images
      config: convert_images.yaml
      settings: { output: "${store.root}/images" }
      hint: recordstream run download_images.yaml
    - !class:recordstream.workflow.RunConfig
      name: labels
      config: convert_labels.yaml
      settings: { output: "${store.root}/labels" }
```

```bash
recordstream run make_store.yaml                          # the whole store
recordstream run make_store.yaml --scope quick            # the quick store
recordstream run make_store.yaml store.sets=[labels]      # the checks, then the labels step only
recordstream run make_store.yaml store.root=/elsewhere --dry_run
```

- **A config key read inside a string is dotted:** `"${store.root}/images"` reads the config's `store.root`; a
  plain `${root}` reads the ENVIRONMENT variable `root`. A value given on the command line (`store.root=/elsewhere`)
  reaches every `${store.root}`, and beats a scope's.
- **`config:` is handed to `recordstream run` as written:** a relative path is the run folder's;
  `pkg://<distribution>/<path>` is the file a package ships.
- **`only`** runs the steps it names and every step without a name; a name no step has is refused, listing the
  names there are.

### A key typed on the workflow's command line reaches its runs

`recordstream run make_store.yaml --show_progress` types a setting of the processor each run builds, not of the
workflow: the workflow's own objects take no `show_progress`. A key the workflow does not use is **handed to every run
it starts**, after that run's `settings` (so the typed key wins), in the order typed:

```text
$ recordstream run make_store.yaml --show_progress --workers 3 --dry_run
[4/5] images
      recordstream run convert_images.yaml output=/data/Store/2.0/images show_progress=true workers=3
```

"Does not use" is the question `recordstream run` asks confluid after it builds the workflow: a key a workflow object
takes (`--only`, `--name`), a key the workflow's document declares (`--store.root` — the workflow's own knob, which its
`settings` pass on as they choose) and the command's own options (`--dry_run`) stay the workflow's; everything else goes
on. The run applies it by its own rule, so a typo reaches every run, and each run warns about it as `recordstream run`
does for any key nothing takes (`Override 'zzz' matched nothing and was ignored`). Limits: `--scope` stays explicit (the workflow's `scopes:` knob);
`+key` and `~key` are not handed on; a list item cannot be addressed (`runnable.steps[2]…`); a dotted key under
`runnable` addresses the workflow's own runnable, so a run's setting is typed bare (`--workers`, not
`--runnable.workers`). `RunConfig(forward: false)` keeps a run to its `settings`. `--help` and TAB list the runs'
options after the workflow's own (liquifai `docs/shell-completion.md`), registered by `recordstream`'s
`liquifai.config_refs` entry point.

### Every step is checked before the first runs

A `Sequence` plans every step before it runs one, and a failed check stops it there — a long first step never runs
ahead of a refusal a later step would make:

```text
Error: [5/5] labels: FilesSource: pattern '*.json' matched no files under 'labels' (…) — run: recordstream run download_labels.yaml
```

A `RunConfig` is planned by its own process's dry run, so its config's own checks count (an empty input folder, a
sink that cannot say where it stopped). A step whose inputs an EARLIER step writes — the check after a
conversion — says `checked_first: false`, and is checked when its turn comes.

### The dry run: `--dry_run`

`recordstream run <config> --dry_run` runs nothing: it prints what each step would check, delete, create and run,
goes on past a step that would stop, and exits 1 when a real run would stop:

```text
DRY RUN: nothing is changed
[1/5] DATA_ROOT is set
      ok: DATA_ROOT is set
[2/5] 170 GB free at /data/Store (331 GB free)
      ok: 170 GB free at /data/Store (331 GB free)
[3/5] replace /data/Store/2.0
      delete /data/Store/2.0 (88.4G)
      create /data/Store/2.0 and its marker .store_v2
[4/5] images
      recordstream run convert_images.yaml output=/data/Store/2.0/images
      DatasetProcessor:
        ok: the source can be read
        records: 1000, start: 0, to_build: 1000, sink: ImageSink
[5/5] labels
      …
DRY RUN: every step would run
```

`--plan_format json` prints the same plan as one JSON line — what a `RunConfig` reads from its process, and what a
tool returns as is (`recordstream.workflow.Plan.from_dict`). A runnable says what it would do through a `plan()`
method returning a `Plan`; one without it is planned as `run <Class>`. A `DatasetProcessor`'s plan also lists what
its sink says a run changes on disk: a sink that deletes or replaces what it holds when a run opens it answers
`planned_changes()` with a line each (`delete /data/train/images (807 files, 1.2G)`), and those lines are the plan's
actions. A sink without the method adds nothing; one that cannot answer is a failed check.

A dry run fetches nothing either. A source that would first have to — a dataset this machine lacks — asks
`recordstream.workflow.is_planning()` and raises `FetchNeeded("download <what> into <folder>")` instead; the plan lists
that line among its actions and counts no records (`records: None`). The checks a `Sequence` makes before a real run's
first step are plans too, so the download happens in the step that reads, never in the checks.

```python
class Download:  # a set of a FileSelection
    def __fspath__(self) -> str:
        if not self.folder.is_dir():
            if is_planning():
                raise FetchNeeded(f"download {self.name} into {self.folder}")
            self.fetch()
        return str(self.folder)
```

`--plan_format` only applies to a dry run. Without `--dry_run` it is refused and nothing runs, so asking for the plan
never starts a real run; a format other than `text` or `json` is refused too:

```text
$ recordstream run make_store.yaml --plan_format json
Error: --plan_format only applies with --dry_run; add --dry_run to print the plan (--plan_format json alone ran nothing)
$ recordstream run make_store.yaml --dry_run --plan_format xml
Error: recordstream run: --plan_format must be one of text, json; got 'xml'
```

A refusal is one `Error:` line and exit 1, a failed step's own exit status; `--debug` keeps the traceback.
[`examples/workflow_steps.py`](../examples/workflow_steps.py) runs a two-step workflow, its dry run and a refusal.

## Semantics worth knowing

- **Branches are lazy twice over**: unchosen `!lazy:` branches are never built; chosen ones are
  flowed inside `run()` (zero-arg construction of the combinators themselves does no work).
- **`Conditional` with a `None` branch is "skip and continue"** — the enclosing `Sequence`
  proceeds to the next step; nothing blocks.
- **`Switch` select** may be a plain value (`select: json` — overridable from a CLI), a
  predicate, or any zero-arg callable; an unmatched key (or `None`) runs `default` (`None` =
  no-op).
- **GUI cooperation is inherited**: the combinators mix in `TorchRunner` (a wrapped trainer's
  `loss.backward()` survives an inference-mode executor) and `ProgressReporting` (the injected
  progress callback is FORWARDED to whichever branch is running).

Runnables and the `task`/`role` entry-point markers: [runnable.md](runnable.md).
