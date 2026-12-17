# Runnables and entry points

A **runnable** is any object exposing a no-arg `run()` — a trainer, an evaluator, a dataset
processor, a workflow. It is the unit `recordstream run` executes:

```yaml
# config.yaml — the ONE runner shape for every kind of run
runnable: !class:mypkg.Classifier
  task: fit                # ← the one knob: fit / evaluate / test / predict
  train_set: !ref:train_split          # a DatasetSplit with `split: train`
```

```bash
recordstream config.yaml                       # builds `runnable:`, calls .run()
recordstream run config.yaml                   # the same: `run` is the default command
python -m recordstream.cli run config.yaml     # the same, without the console script
```

Every flag and setting is the same with or without `run` (`recordstream config.yaml --dry_run`,
`recordstream config.yaml max_epochs=3`). The command name wins over a config of the same name: a
config called `run.yaml` is written with its suffix (`recordstream run.yaml`).

### Every setting a run would use: `--dump-config`

`--dump-config` prints the configuration the run resolves to and runs nothing: every object of the document built
(without `solidify()`, so no data or model loads) and listed with each constructor parameter, the defaults the file
leaves out included, after its includes, scopes and command-line keys. `--dump-config=resolved.yaml` writes it to a
file; `--save-config resolved.yaml` writes it and then runs. Classes are named by their importable path, so the file
runs again as written (`recordstream resolved.yaml`).

```bash
recordstream config.yaml --max_epochs 2 --dump-config
```

```yaml
runnable:
  _target_: mypkg.Classifier
  task: fit
  max_epochs: 2          # the command-line key
  batch_size: 32         # a default the file leaves out
  num_workers: 0
  ...
```

The flags are liquifai's global flags
([global flags](https://github.com/Gearlux/liquifai/blob/main/docs/global-flags.md)).

### Top-level keys reach the runnable

The runnable is built **against the whole document**, so a *flat* config works: a top-level
key broadcasts into the same-named constructor parameter, with no nesting and no `!ref:`.

```yaml
runnable: !class:mypkg.Classifier
  model: !lazy:mypkg.Backbone { name: resnet18 }

train_set: !class:recordstream.sources.huggingface.HuggingFaceSource { path: mnist, split: train }
max_epochs: 3          # -> Classifier(max_epochs=3)
batch_size: 32         # -> Classifier(batch_size=32)
```

If you write your own runner CLI, build the bound node with
`recordstream.cli.materialize_runnable(node)` rather than a bare `flow()`. A bare flow builds
the node in isolation, so every top-level key above is dropped — and dropped *silently*:
`train_set` becomes `None` and `max_epochs` quietly falls back to its default, leaving a run
that looks configured and is not.

```python
from recordstream.cli import materialize_runnable

@app.script_command(flow_mode="manual")      # "auto" is the bare flow this replaces
def run(runnable: Any) -> None:
    materialize_runnable(runnable).run()
```

## The problem entry points solve

A merged train+eval class exposes SEVERAL capabilities from one class, dispatched off its
`task` knob. Without extra information, a discovery consumer (a config generator, a visual
editor) would have to *assume* one class per capability — it cannot know that `Classifier`
both trains and evaluates, nor which `task` value means "evaluate". The `@entrypoint` marker
declares exactly that, per method.

## A straightforward example

```python
from recordstream import ProgressReporting, TorchRunner, entrypoint, run_entrypoint

class Classifier(TorchRunner, ProgressReporting):
    """One class, four capabilities — run() dispatches off the ``task`` knob."""

    def __init__(self, task: str = "fit"):
        self.task = task

    def run(self) -> None:
        run_entrypoint(self, self.task)      # the markers below ARE the dispatch table

    @entrypoint("fit", role="trainer", primary=True)
    def fit(self) -> None: ...                      # gradient training

    @entrypoint("evaluate", role="evaluator")
    def evaluate(self) -> None: ...                 # metrics over the VALIDATION split

    @entrypoint("test", role="evaluator", primary=True)
    def test(self) -> None: ...                     # metrics over the held-out TEST split

    @entrypoint("predict", role="predictor", primary=True)
    def predict(self) -> None: ...                  # stream predictions
```

Each marker states three things: the **`task` value** that reaches this method through
`run()`, the **`role`** capability label (conventionally `"trainer"` / `"evaluator"` /
`"predictor"`; free-form for new capabilities), and — when several methods share a role —
which one is the **`primary`** (here `test` is the default evaluator; `evaluate` is the
secondary, validation-split variant).

## What the introspectors return

Real output for the class above (these are executed facts, not sketches):

```python
>>> from recordstream import runnable_entrypoints, entrypoint_tasks
>>> runnable_entrypoints(Classifier)
{'fit':      {'task': 'fit',      'role': 'trainer',   'primary': True},
 'evaluate': {'task': 'evaluate', 'role': 'evaluator', 'primary': False},
 'test':     {'task': 'test',     'role': 'evaluator', 'primary': True},
 'predict':  {'task': 'predict',  'role': 'predictor', 'primary': True}}

>>> entrypoint_tasks(Classifier, "trainer")
['fit']
>>> entrypoint_tasks(Classifier, "evaluator")
['test', 'evaluate']            # PRIMARY FIRST — "run this as an evaluator" means task: test
>>> entrypoint_tasks(Classifier, "exporter")
[]                              # unknown role: empty, never an error
```

`runnable_entrypoints` walks the MRO (an inherited entry point is found; a subclass override
wins) and reads the marker off the raw function object, so property getters never fire.

## Dispatching: `run_entrypoint`

`run()` above dispatches *through* the markers rather than restating them:

```python
>>> Classifier(task="test").run()      # calls Classifier.test()
>>> Classifier(task="export").run()
ValueError: Unknown task 'export'; expected one of ['fit', 'evaluate', 'test', 'predict'].
```

The declared tasks are listed in **declaration order**, so the error reads as the class's
capability list. The return value of the entry-point method is passed through.

Write the `run()` body this way rather than as a hand-written `{task: method}` dict. The dict
states the same mapping a second time, and the copies drift in one direction that bites: a
config generator pins `task:` from `entrypoint_tasks` — the markers — so a capability added to
the markers and forgotten in the dict produces a *generated* config that dies at dispatch with
"unknown task" while discovery advertises it as supported. With `run_entrypoint` there is one
table, and adding a fifth `@entrypoint` method is all that adding a fifth capability takes.

## How a consumer uses this

A config generator asked for "an evaluator config for `Classifier`" calls
`entrypoint_tasks(Classifier, "evaluator")[0]` → `"test"` and pins `task: test` in the YAML
it emits — one `recordstream run` then dispatches correctly with no human editing. The same
walk over every discovered class tells a visual editor which classes to offer in a
"trainer" picker versus an "evaluator" picker, even when both answers are the same class.

## The two marker mixins

Orthogonal to entry points, a runnable may inherit two stateless mixins:

- **`TorchRunner`** — declares "my `run()` needs autograd" (`__needs_autograd__ = True`,
  duck-typed). A GUI executor that evaluates nodes under `torch.inference_mode()` re-enables
  autograd for the duration of `run()`. Inference-only runnables deliberately do NOT inherit
  it. A merged class can even make it dynamic — a property returning `self.task == "fit"`,
  so the same class trains under autograd and predicts under inference mode. The class and
  the flag are named for different things on purpose: the *class* for the framework whose
  execution mode is at stake (autograd is a torch concept), the *flag* for what it decides —
  which is what makes the dynamic property above read correctly.
- **`ProgressReporting`** — a framework-free progress sink: the executor injects
  `(value, total, desc) -> None` via `set_progress_callback()`, the runnable drains it via
  `self._report_progress(step, total, "epoch 3")` from its loop. With no sink injected
  (a plain CLI run) every call is a silent no-op.
  It also takes the question a caller asks to **stop** the run: `set_stop_request(lambda: asked)`. A
  `DatasetProcessor` asks it after each record (`self._stop_requested()`); on yes it finishes the record in hand,
  flushes its sink as at a normal end and returns, so what was written is kept. A `Sequence`, `Conditional` and
  `Switch` hand the question to the step they run, and a `Sequence` starts no further step. A question that raises is
  read as no; with none handed in, a run goes to its end.
  A run that waits for the machine says so to who listens: `set_pause_listener(told)` is called with a mapping
  of plain numbers while a `DatasetProcessor` on workers is paused for memory (`reason: "memory"`, `available`,
  `reserve` and `own_reserve` in bytes, `record`, `seconds`), about twice a second, and with `None` once it goes
  on. `set_reserve_request(lambda: bytes)` is the question the run asks about the reserve it keeps: an answer
  LOWERS the machine's own (`None`, or one that is not lower, keeps it), so a caller lets a paused run go on by
  answering a lower one; `how=` beside it is a mapping saying how the caller resumes a paused run, told with the
  pause as its `resume`. A paused run still asks the stop question, and ends there on yes. The workflow classes
  hand both to the step they run.
  A run that builds records says in how many processes: `set_workers_listener(told)` is called with a mapping —
  `asked` (the `workers` setting), `workers` (how many records may build at once now), `building` (how many do),
  `limit` (what decided `workers`: `measuring`, `ceiling`, `memory`, `cores`, `gpu`, or `in_process` with its
  `reason` for a run built in its own process), `processes` (the worker processes started), `cores` (the
  machine's) and, once a record was measured, `record_cores` — whenever one of them changes, and with `None` once
  the last record is built. The workflow classes hand it to the step they run too.
  A run that leaves records out because a step does not fit them says which: `set_left_out_listener(told)` is called
  with a `LeftOut` per record, or per part of one, and the source the record is of
  ([What a run leaves out](#what-a-run-leaves-out)). The workflow classes hand it to the step they run too.

Pins: `tests/test_runnable.py` / `tests/test_entrypoint.py` / `tests/test_stop_request.py`.

## A dataset run on several processes: `DatasetProcessor(workers=N)`

`DatasetProcessor` — the source → ops → sink runnable — chooses by itself how many records it builds
at once (`workers: auto`, the default, below). With `workers: 1` it builds them one at a time, in the
running process. With `workers: N` it builds them in N spawn worker processes: record `i` is
`source[i]` run through the stream's ops in one of them, and the sink, which stays in the running
process, receives the records in index order. So the sink writes the files a sequential run
writes, name for name and byte for byte.

```yaml
runnable: !class:recordstream.processing.DatasetProcessor
  workers: 8
  stream: !class:recordstream.core.stream.Stream
    source: !class:my_package.TrafficSource {count: 1000, seed: 7}   # record i drawn from (seed, i)
    ops:
      - !class:my_package.Render {}
  sink: !class:recordstream.storage.hdf5.HDF5Sink {path: ./runs/traffic.h5}
```

Measured with a signal generator whose record `i` is drawn from `(seed, i)` (32 records of about
5.8 s each, a 16-core machine): 184.5 s one at a time, 32.4 s on 8 workers, 26.4 s on 16 —
every record the same, byte for byte.

What a run with `workers: N` needs, and what it refuses before the first record (`workers: auto`
builds such a stream in the running process instead):

- **A source that can be indexed** — `len()` and `[i]`, with `source[i]` the record iteration
  gives at position `i`. An iterable-only source is refused:
  `DatasetProcessor: workers=3 builds each record in a worker from its index, and the source
  (OnlyIterable) cannot be indexed — give it len() and [i], or set workers: 1`.
- **A source and ops that pickle**, as every spawn route asks; the source is pickled once into each
  worker. A class defined in a function, a lambda or an open file does not, and is refused naming
  it: `DatasetProcessor: workers=2 sends op 0 of the stream (Local) to each worker, and it does
  not pickle (…) — make it a class or a function of a module (…), or set workers: 1`.
- **No stream-level op**: one takes the whole stream (a `JoinTransform`), and a worker builds one record
  at a time; a `Parallel` starts workers of its own, and a worker cannot start workers — refused, naming
  the op, its position and which of the two it is.
- **No `chunk_size`** on the stream (a stream that hands out lists of records) — refused.

A fixed N is chosen by a record's peak memory, not only by the core count: every worker holds the
record it builds, and at most `2 × N` records are being built or waiting for the sink at once (the
next index is handed out only when there is room). Each worker imports the packages afresh when it
starts — a few seconds — so a run of a handful of records gains nothing. A record that fails stops
the run with its own error; the indices not started are cancelled.

### Letting the run choose: `workers: auto`

```yaml
runnable: !class:recordstream.processing.DatasetProcessor
  workers: auto
```

The run builds record 0 in one worker and measures it there: the worker's peak memory above what it
held before the record (on a machine whose GPU shares the memory, what the GPU took is added), the
cores the record kept busy, the CUDA memory it used. From then on, before each record starts, it
reads the machine's free memory and starts the record only when all of it fits:

- every building record's planned peak — the largest peak measured, times 1.25 — and the
  footprint of every worker not started yet, within the free memory less the reserve the run
  leaves the machine: 2 GB, or a tenth of the machine's memory when that is more (what the started
  workers hold is already missing from the free memory, and counted once);
- the cores: a record that keeps 4 cores busy counts as 4;
- when the records use CUDA, 90 % of the GPU's free memory.

`auto` is the default: a config that names no `workers` runs so. A stream that cannot be built on
workers — a source that cannot be indexed, a `Parallel` op, a `chunk_size`, a source or an op that
does not pickle — is built in the running
process, as `workers: 1` builds it, and the log says why (`workers: auto → the running process (…)`).
An op that keeps state from record to record (a counter, a generator it draws from in turn) gives
other values on workers: say `workers: 1` for such a stream.

The count follows the free memory while the run goes, and the log says what decided it:

```text
Building 10 record(s), workers: auto — 1 worker builds record 0 to measure it.
workers: auto → 2 (memory: 4.2 GB free − 2.0 GB reserve, 1.0 GB a record + 0.3 GB a worker; cores: 12 at 1.0 each)
```

A record larger than the free memory still builds, alone, with a warning ending `— not even one
record fits the free memory; building one at a time`. The planner is `recordstream.resources`
(`WorkerGovernor`); its plan is a `WorkerPlan` of plain numbers.

### The memory guard

Every run on workers — a fixed count or `auto` — keeps the reserve: a fixed count is a ceiling that
the measured records may lower (`workers: 8 → 2 (memory: …)` in the log), and while free memory is
under the reserve no record starts:

```text
Memory: 1.7 GB free, under the 2.0 GB reserve — holding record 57 until a worker finishes (3 building).
```

Low memory never stops a run. A record building under the reserve is left to finish. With no record
building, the run pauses: it reads the memory every 0.5 s, says every minute that it is still
paused, and goes on by itself when the free memory is back over the reserve:

```text
Memory: 1.5 GB free, under the 2.0 GB reserve — paused before record 57: no record is building, so the run waits for free memory and goes on when it is back.
Memory: 1.5 GB free, under the 2.0 GB reserve — still paused before record 57, for 12 min.
Memory: 6.3 GB free — the run goes on after a pause of 14 min.
```

A run paused for good is the person's to move: free memory on the machine, stop it, or lower its
reserve. A program that started the run does the last two through the run's hooks (`set_stop_request`,
`set_reserve_request`, above), and is told of the pause through `set_pause_listener`. A run kept by a
`RunStatus` says its pause in its status file too (`paused`, what the step told, gone once it goes on), so a
reader that did not start the run — it runs in a terminal — sees it. It says its workers there the same way
(`workers`, what the step told `set_workers_listener`, gone once the last record is built).

A run started with `recordstream run` in a terminal is resumed there (`recordstream.terminal`). When it pauses,
one line says what Enter does; Enter halves the reserve the run is paused under, and a run still under the
lowered reserve says so again and takes another Enter. Enter while the run goes is nothing, and Ctrl-C stops the
run as before. Only a run whose input is a terminal is listened to — a pipe, a scheduler or a program that
started the run keeps its input:

```text
Paused: 1.5 GB free, under the 2.0 GB reserve. Press Enter to go on with half the reserve (1.0 GB); Ctrl-C stops the run.
```

Such a run tells with its pause how it is resumed — `resume: {by: terminal, key: Enter, share: 0.5}`, the `how`
of `set_reserve_request(request, how=...)` — so its status file says it and a page reading the file can send the
person to the terminal. A lowered reserve is logged:

```text
Memory: the reserve is 1.0 GB, as asked — the machine's own is 2.0 GB.
```

`workers: 1` builds in the running process, without the guard.

`Stream.parallel(n)` and the `Parallel` op differ: they read the source in the running process and
send each record to a worker for the ops — right when the ops are the work. `workers` sends the
INDEX, so a source whose records are the expensive part (a generator, a decoder) runs in the
workers too. Rationale: `docs/architecture.md` §28.

Pins: `tests/test_processing_workers.py`, `tests/test_resources.py`.

### Resuming a run: `start`

A run stopped part way resumes where its sink stopped with `start: N`: it builds only `source[N:]`, the records a
whole run gives at those indices, one at a time or on workers, and never builds the first N again. The sink must
number its output from N too:

```yaml
runnable: !class:recordstream.processing.DatasetProcessor
  start: 7248                         # records 0-7247 are written
  workers: 2
  stream: !class:recordstream.core.stream.Stream
    source: !class:my_package.TrafficSource {count: 7812, seed: 7}   # record i drawn from (seed, i)
  sink: !class:my_package.NumberedSink {path: ./runs/traffic, start: 7248}
```

The source must be indexable; otherwise the run is refused before the first record:
`DatasetProcessor: start=2 builds the records source[2:], and the source (OnlyIterable) cannot be indexed — give it
len() and [i], or set start: 0 and no stop`. A `start` past the end builds nothing. Pins: `tests/test_processing_start.py`.

`start: resume` asks the sink instead: its `resume_index()` says how many records, from record 0, it already holds
whole, and the run builds the rest — so the config resumes on its own, whoever runs it. The sink is asked when the
run starts, never when the config is loaded:

```python
class NumberedSink:
    def resume_index(self) -> int:
        """How many records from record 0 are written whole (the last file of each is written last)."""
        count = 0
        while (self.folder / f"sample_{count:06d}.json").is_file():
            count += 1
        return count
```

A sink without `resume_index()`, or no sink, is refused before the first record: `DatasetProcessor: start: resume
asks the sink where it stopped, and ListSink has no resume_index() — give it one (how many records from index 0 it
holds whole) or set start: N`. Pins: `tests/test_processing_resume.py`.

### Building part of a run: `stop`

`stop: N` builds the records before index N only — `source[start:N]`, the records a whole run gives at those indices,
in their order, one at a time or on workers. It is how a config offers a quick run of its first records:

```yaml
runnable: !class:recordstream.processing.DatasetProcessor
  stop: 20                            # records 0-19 only
  stream: !class:recordstream.core.stream.Stream
    source: !class:my_package.TrafficSource {count: 7812, seed: 7}
  sink: !class:my_package.NumberedSink {path: ./runs/traffic_quick}
```

`stop` with `start: resume` builds what the sink lacks up to N; a `stop` at or before the start builds nothing, and
one past the end builds to the end. `null` (the default) builds to the source's end. The source must be indexable, as
for `start`. The plan says it: `stop` beside `start`, and `to_build` counts only the records before it. Pins:
`tests/test_processing_stop.py`.

### What a run leaves out

A step that cannot handle a record refuses it, by raising `ValueError` or `KeyError` with the reason. Iterating a
`Stream`, `stream[i]`, a training and a preview stop there. A `DatasetProcessor` carries on: it leaves that record
out, writes the others and says what it left out.

```python
from recordstream import ExpandTransform, Stream
from recordstream.processing import DatasetProcessor

class CutInThree(ExpandTransform):                  # one recording -> its parts
    def expand(self, record):
        return [{"seconds": seconds} for seconds in record["parts"]]

class AtMostFour:
    def __call__(self, record):
        if record["seconds"] > 4:
            raise ValueError(f"AtMostFour: the part lasts {record['seconds']} s")
        return record

recordings = [{"parts": [1]}, {"parts": [1, 5, 2]}, {"parts": []}]
run = DatasetProcessor(stream=Stream(source=recordings, ops=[CutInThree(), AtMostFour()]), sink=sink)
run.set_left_out_listener(lambda row, source: print(row))
run.run()
# written: 1 s, 1 s, 2 s
# LeftOut(step='AtMostFour', why='the part lasts 5 s', part=(2,), record='#1', place=1)
# LeftOut(step='CutInThree', why='it makes no record of this one', part=(), record='#2', place=2)
```

- **Only the part that does not fit is left out.** Part 2 of the second recording is missing; its parts 1 and 3 are
  written. `part` counts from 1, a number per step that made several.
- **A step that makes nothing of a record is listed too** — unless a filter dropped it. `FilterOp`, or any
  `FilterTransform`, keeps or drops on purpose: what it drops is no row.
- `record` is the record's id in the source of the run (its place, where the source names none), `place` where it
  lies in it, from 0. Both are empty where they cannot be told: a source whose own stream filters its records hands on
  fewer than it names. `recordstream.left_out.record_said(row)` is the record as a person reads it:
  `captures/a.png, part 2`.
- The log says the first 20 rows as warnings, and at the end how many there were:
  `Left out 2 (of 2 record(s)); 3 written.`
- With workers the rows are the same, in the same order.
- The stop question is asked after a record that made nothing too, so a run that only leaves records out can be stopped.

**The run still stops** for anything that is no refusal:

| What happens | The run |
|---|---|
| a step raises another error (`TypeError`, `OSError`, `MemoryError`, …) | stops with that error |
| the source cannot read a record, the sink cannot write one | stops with that error |
| an op that sees the whole stream (`Parallel`) raises | stops: its own loop over the records has ended |
| the first 100 records are all left out and none was made | `NothingFits: none of the first 100 records fits …` |
| the run ends, left records out and wrote nothing | `NothingFits` — not when `SkipDone` skipped some as written already, nor when a person stopped the run, nor in a `Sequence` whose steps before it wrote records |

`NothingFits` names the first record left out, its step and its words: a setting is wrong then, not a record.

No step needs a setting for this, and none should get one: a step says what it cannot do, the run decides what that
means. A run under a `RunStatus` keeps the list in files
([workflow.md](workflow.md#the-list-of-what-a-run-left-out)). Pins: `tests/test_left_out.py`,
`tests/test_processing_left_out.py`. Rationale: [architecture.md](architecture.md) §78.

### What a run would do: `plan()`

`DatasetProcessor.plan()` builds no record: it answers the source's records, the first one built, how many it
builds and the sink (`records: 1000, start: 312, to_build: 688, sink: NumberedSink`), or — when the source cannot be
read, an empty folder say — why, as a failed check. `recordstream run <config> --dry_run` prints it
([workflow.md](workflow.md#the-dry-run---dry_run)).

### Which run it was: `recordstream.runs`

A `DatasetProcessor` runs in the run its process is in (`recordstream run` starts one named by the config file and
the keys typed), else in one of its own. While a run lasts it is `current_run()` where it was started — its thread,
so a host running several jobs at once keeps them apart — and `$RECORDSTREAM_RUN` in the processes it starts: the
workers, and the runs a workflow step starts, which name it as the run they ran `within`. Every step of a record's trail made in it names it, and a dataset sink keeps its manifest
beside what it writes ([storage](storage.md#the-runs-that-wrote-a-dataset)). A program names a run of its own with
`with started(config, settings) as run:`.

## Converting files: `ConvertFiles`

`recordstream.convert.ConvertFiles` converts every readable file under one or more folders into another format and keeps
the folder layout. Each file is read by whichever installed format claims it
([file formats](sources.md#what-else-a-format-may-do)) and written by the format you name. recordstream ships no format
of its own: the packages you install bring them.

```yaml
# convert.yaml
inputs: []            # the folders to convert
output: ""            # where the converted files go
to: table             # the format to write, by its name
pattern: "**/*"       # which files under each input
overwrite: false      # true: every file again, also those already converted
runnable: !class:recordstream.convert.ConvertFiles {}
```

```bash
recordstream run convert.yaml --inputs "[$DATA_ROOT/day1, $DATA_ROOT/day2]" --output "$DATA_ROOT/tables"
```

Each input folder becomes a folder of the same name under `output`; below it every file keeps its sub-folder and its
name, with the written format's extension: `day1/site a/x.csv` becomes `tables/day1/site a/x.table`.

| setting | default | what it does |
|---|---|---|
| `inputs` | — | the folders to convert; two may not share a folder name |
| `output` | — | where the files go; it may not lie inside an input, nor an input inside it |
| `to` | — | the format to write: an installed format that writes files (`WritesFiles`) |
| `pattern` | `**/*` | which files under each input: `*` is the folder's own files, `**/*.csv` only the `.csv` files |
| `formats` | every installed one | the formats to read and write with, in the order they are asked |
| `overwrite` | `false` | `true` converts every file again |

**Running it again converts only what changed.** A file counts as converted when the file its conversion writes last
exists and is at least as new as it. So a run stopped halfway does the file it was writing again, and a run where
nothing changed reads nothing. Only the time of the file the listing names counts: after replacing a data file that
another file describes, or after a reader was fixed, pass `--overwrite true`.

What happens to each file:

- A file **no format reads** is skipped, listed in the log and in the answer's `skipped`.
- The **second half of a pair** is never converted on its own: its content comes with the file it belongs to.
- A file a format claims but **cannot read** stops the run, naming the file.
- Two files that would get **the same name** are refused, like every other mistake in the settings, before anything is
  written.

`run()` answers plain JSON: `output`, `to`, and the paths `converted`, `written`, `up_to_date` and `skipped`. A terminal
shows a progress bar; a program that runs it hears `callback(done, total, file)` as each file's read starts
(`set_progress_callback`).

To make a format of your own one that can be written, give it `write` and `written_last`
([what else a format may do](sources.md#what-else-a-format-may-do)).
