# RecordStream Mandates

Rules only. The reasons are in [`docs/architecture.md`](docs/architecture.md) (cited as §N; the
two eights are §8a, autograd, and §8b, model boundary), usage is in the
[README](README.md) and `docs/*.md`, and most mechanisms explain themselves in their docstring.
Root `AGENTS.md` rules are not repeated here.

## Current state

The dataset engine, on PyPI as pre-release `0.1.0aN` from a public repo. A record is a plain
`dict` of typed values. Sources yield records; ONE per-record step-graph kernel runs ops over them
behind two facades, `Stream`/`JointStream` (the dataset surface) and `FlowGraph` (a `flow:`
document); storage sinks write them. On top sits the runnable layer: `recordstream run`,
`@entrypoint`, `Sequence`/`Conditional`/`Switch`, `DatasetProcessor`. The core is numpy; `torch`,
`keras`, `vision` and `notebook` are extras.

| area | modules |
|---|---|
| data model | `items.py`, `io.py` (codec), `dispatch.py`, `transform.py` (`Transform`, `Pipeline`), `algorithm.py` |
| compute | `compute.py` (kernels, backends, tracks, the timing table; `recordstream compute calibrate` / `status`) |
| engine | `core/` (`families` → `mapstyle` → `wrappers` → `stream`), `flow/` (`steps` → `parse` → `execute` → `graph`, plus `subgraph`, `trace`) |
| ops | `ops/`: `numpy`, `image`, `torch`, `target`, `structure`, `formula`, `formats` (`ReadFile`), `contract`, `predict`, `sink`, `debug`, the compose ops |
| sources | `sources/`: `huggingface`, `files`, `selection`, `split`, `range`, `concat`, `config`, `difference`, `draw`, `identified`, `picked`, `tagged`; `draws.py`; `formats.py` (file-format registry) |
| storage | `storage/`: `hdf5`, `zarr`, `directory`, `query`, `cache`, `derived`, `tags` |
| batching | `collate.py`, `batch.py` (read-back), `keras.py`, `loaders.py` |
| boundaries | `projection.py`, `uri.py`, `record_id.py`, `frames.py`, `labels.py`, `outputs.py`, `predictions.py` |
| drawing | `describe.py` (`describe`, `describe_record`), `payloads.py` (`Raster`, `Overlay`, `Axis`; `Series`, `Scatter`, `Table`, `payload_json`), `views.py` (`View`, `ImageView`, `views_for`), `summaries.py` (`Summary`, `ClassCounts`, `Histogram`, `BoxSizes`, `summaries_for`) |
| runnables | `runnable.py`, `workflow.py`, `processing.py`, `cli.py`; `discovery.py` |

Executed examples: `examples/*.py`; notebook: `notebooks/01 - cat_exploration.ipynb`.

*Sample* is not a record. It keeps its other meanings only: a signal sample (`samplerate`,
`window_samples`), a random draw (a `Transform` samples its params once per record), an external
key (LabelStudio's `sample_id`). Do not rename those.

Gotchas:
- `ToTensor` emits a live CHW `torch.Tensor` as a PLAIN record value; an `NDArrayItem` cannot hold one.
- `FormulaOp`'s sandbox adds `amax`/`amin`/`mean`/`std`/`median`, function style. `Switch`'s knob is `select`.
- `HuggingFaceSource` yields `image`/`class` plus every other column (`metadata_features="*"`, the
  default and the ONE sentinel; add no other magic string).
- A `flow:` step carrying `bind:` uses the plain-mapping `op:` form; confluid consumes a mapping
  under a `!class:` marker as addressed config.

## Scope

- Modality-neutral: an op, source or sink here must make sense for an image, a waveform AND a
  tabular dataset. Otherwise it belongs in a domain package, which registers its items, formats
  and op families into the same registries. Ship only generic items and no native augmentation.
- Framework-neutral: `import recordstream` imports no ML framework (`tests/test_optional_torch.py`).
  Code that needs torch or keras sits behind its extra with a lazy import. Recognise a tensor with
  `_compat.is_torch_tensor` (`sys.modules`), never by importing. Helpers return numpy; only
  `ops.torch`, `batch_tensor`, the `outputs` builders and `loaders` are torch. Annotate with the
  real `MapStyle` class, never the string. §9.

## Record model

- No container, no roles, no type field: key names carry meaning, a value's type is its class,
  metadata lives on the value (`_item_attrs` / dataclass fields) or as a plain key. §1.
- Inside a kernel read a payload with `item_data`; at a boundary that reads a configured key use
  `item_value` (a source may have wrapped the value in a `Label`). Resolve a `field=` entry with
  `resolve_item` / `resolve_entry`, never a hand-written find loop.
- An `NDArrayItem` subclass overriding `__reduce__` / `__setstate__` extends the base ones
  (`tests/test_items.py::TestPickle`). §1 amendment.
- `Boxes` is pixel-only: half-open `[x0, y0, x1, y1]` on the `(H, W)` `canvas`. Another coordinate
  system is a new item in its domain package. §14.
- Every op that makes or re-frames a `Boxes` fills `canvas`, also for an empty target. The frame
  lookup stays narrow: `"image"`, then the first `Image`, else `None`
  (`tests/test_convert_to_mask.py::TestBoxesKnowTheirFrame`).
- Frames (§37, `tests/test_frames.py`): a step that resizes, crops or pads a raster writes its mapping into the record's
  `frames` entry with `frames.add_step` (a scale and an offset per axis, from the record as stored into the named
  frame); a frame without a mapping is a `FrameError`, never a mapping guessed from two rasters' sizes.
- Serialize only through `io.py` (`register_io` per exact type).

## Ops

- Three shapes. `Transform` + `@Op.kernel(ItemType)` for "every value of a type" (params drawn
  once per record). `Algorithm` for a NEW op that reads and writes named entries (§21). A bare
  library transform, as-is. Existing hand-written type-changing ops keep working and migrate one
  at a time.
- `Algorithm` (`tests/test_algorithm.py`): never write `__init__`; outputs are read-only and
  `compute()` returns them; inputs are found by NAME only (user decision 2026-09-27), so a pipeline
  with another name sets `keys` or adds a `RenameField`; `replaces` is declared in the class (user
  decision 2026-09-27); `run()` works on a shallow copy; slots are field specifiers, not
  annotation markers.
- Libraries run as-is through `core.families._apply_op`. Never write an adapter class. A new
  library is one `register_op_family(name, matcher, invoker)` with module-level functions (spawn
  workers re-register them) that match by MRO name without importing (`tests/test_op_families.py`).
- Every composing op (`Pipeline`, `RandomApply`, `Enable`, `Parallel`, `ConfigureOp`) applies its
  inner ops through `_apply_op`, never `op(record)`, and returns `Optional[Record]`
  (`tests/test_pipeline.py`).
- A geometry-changing albumentations or torchvision-v2 transform warns once per type when a
  `Boxes` sat out the call. Classify by the library's own taxonomy, never by applying the
  transform to probe boxes (that draws from the RNG). The v2 check reads a private module and
  fails open (`::test_the_geometry_signal_still_matches_this_torchvision`).
- `cv2.setNumThreads(0)` fires on the first albumentations USE, never at import
  (`tests/test_fork_safety.py`). It and `ensure_materialized` guard different fork crashes; a
  forking consumer needs both.
- `ToTensor` converts only (user instruction 2026-09-27). Range, layout and type are `Scale`,
  `ConvertMode`, `ToType` placed before it; `ops.numpy.entries_to_change` picks their entries
  (blank `field` = every `Image`, never a `Mask`). `Scale` gets no data-driven default. §20.
  (`tests/test_scale_and_to_type.py`, `tests/test_convert_mode.py`,
  `tests/test_typed_target_ops.py::TestToTensor`)
- `ConvertToMask` converts only, to an `int64 [H, W] Mask` under `output="mask"` (the albumentations
  key, so a joint transform moves it with the image). No `offset`/`mapping`/`dtype` knobs:
  `FormulaOp`, `EncodeTarget` and `batch_tensor(dtype=)` do those. An RGB mask raises
  (`tests/test_convert_to_mask.py`).
- The `ops.image` helpers (`value_to_image`, `normalize_to_uint8`, `array_histogram`,
  `draw_text`, …) are functions, not ops. `normalize_to_uint8` is the one quantizer.
  `array_histogram` passes explicit `np.linspace` edges, never `bins=<int>` (numpy 2.2 fails above
  65 536 elements). matplotlib stays a lazy import. Domain rendering stays in its domain package.
- `ConfigureOp` is the per-record-parameter op. Wiring between steps is step grammar (below), never
  an op. One step sets SEVERAL parameters of its target when `param` and `source` are lists of one length (user
  approval 2026-11-30): a step applies its target, so two steps can never configure one op — never a second op or a
  parameter on the target for it. (`tests/test_configure_op.py`)

## Configuration surface

- A knob a front end must set is a declared, defaulted, `Args:`-documented constructor parameter,
  never an undeclared setattr attribute; a derived value is declared too (`None` derives). `Enable`
  is the reference. §6. (`tests/test_enable.py::TestIntrospectionContract`)
- Every node-facing class documents each `__init__` param on one line of an `Args:` block; an
  `Algorithm` gets it from `doc=` (`tests/test_node_docs.py`).
- Stricter than the root rule: every `@configurable` here must build as `Cls()`
  (`tests/test_lazy_construction.py`). An op validates in `__call__`, a view source in a cached
  property, storage in `.open()`.
- A `source:` slot holding a deferred marker (`_partial_: true`, a hand-built `PartialClass`)
  raises with guidance and is never flowed (user decision 2026-08-10). The free functions
  (`project`, `dataset_uri`, `LabelMap.encode`) and the `ops:` list do flow one
  (`tests/test_view_sources_deferred.py`).
- A pipeline config round-trips through confluid YAML and gives identical output after loading.

## Discovery

- Categories name a role (§25, `tests/test_categories.py`): `engine`, `source` (views included),
  `op` (every canvas op; the palette is a positive allowlist, so an untagged op vanishes), `sink`
  (storage sinks only), `value`, `contract`, `view` (a drawing view: `ImageView`; never in a canvas's palette). A YAML-only class gets none (`FilterOp`, `WrappedOp`,
  `LabelMap`, the storage sources, the draws, `RecordSequence`). Every op also gets a `group=`. A
  predictions sink is never `category="sink"`.
- `__all__` is load-bearing in `sources`, `core` and `flow`: `scan_module` finds nothing in a
  package `__init__`, so a missing name drops from the palette. A new source = one module + a
  re-export + an `__all__` entry. One entry point per package; a new `ops.*` or `storage.*`
  module gets its own, then `aisland setup`.
- Generators write the SUBMODULE `!class:` path (`recordstream.core.stream.Stream`). Never pin
  `__module__` back; it breaks `confluid.registry.key_for` and `inspect.getsource`. §11, §12.

## Execution

- One kernel, `flow.execute.run_steps_multi`; an `ops:` list compiles to positional steps.
  Fan-out, fan-in and cross-step values are step grammar (`from:` / `merge_from:` / `bind:`),
  never ops. `from:` names an earlier step. The linear fast path must match the general path. A
  branchy graph has no flat spelling (`to_stream()` raises). Never reintroduce a lowering pass or
  a context/cell plane. §3. (`tests/test_typed_flow.py`)
- An `EXPANDS = True` op forks the remaining steps per child, depth-first; the pipeline is then
  iterable-only (`__len__`/`__getitem__` raise) and `run_steps` raises rather than drop siblings
  (`::TestExpandingSteps`).
- Layering (§12, `tests/test_module_layout.py`): imports run one way inside `core/` and `flow/`;
  `flow.execute` imports `core.families` at module level, `core.stream` imports `flow` only inside
  function bodies. Private names re-exported by `core/__init__.py` stay out of `__all__`.
  Monkeypatch the module that USES a symbol, not the one defining it.
- Parallel routes use the `spawn` context; every op must pickle. `Stream.parallel`,
  `FlowGraph.parallel` and the `Parallel` op read at most `window × workers` source records ahead
  and drop each result once yielded; never collect the futures of the whole source
  (`tests/test_parallel.py`).
- A worker gets its ops ONCE, when it starts, and keeps them from record to record (user go-ahead 2026-12-01):
  every parallel route — the three above and `DatasetProcessor`'s — hands its pool `flow.execute._start_graph_worker`
  as the `initializer`, and each submit carries the record alone (`_run_on_graph_worker`, the `Parallel` op's 1→1
  `_run_one_on_graph_worker`). Never ship the ops with every record again: an op that loads something on its first
  record loads it once per worker, and a stateful op is no longer reset per record. Measured 2026-12-01 on 8 workers:
  an op holding 20 MB over 200 records 1.3 s that way, 1.1 s so; 123 SigMF recordings 4.8 s either way.
  Which worker runs which record follows the timing, so an op that keeps something between records (a seeded draw)
  gives other values than one process — say so wherever workers are offered, and keep a consumer's default at one
  (`tests/test_parallel.py::test_a_worker_keeps_its_ops_from_record_to_record`).
- `Tracer` (§22, `tests/test_trace.py`) is a probe around the SAME kernel: when the kernel touches
  an op in a new way, extend the probe, never special-case the tracer in the kernel. Its
  constructor stores only; snapshots are references (`copy_snapshots=True` is opt-in);
  `rerun_from` rebuilds through the constructor from the op's current values; `check()` checks
  each node over its record lineage and raises a located `ChainContractError` before any node runs.
  A summary marks an entry that has a PICTURE (`picture: true`: an image, a mask, a 2-D array of numbers —
  `flow.picture.pictured`) and `Tracer.picture(node, entry, side, width=)` answers it as a PNG, the snapshot's `Boxes`
  outlined when their `canvas` is the raster's frame. The drawing is `ops.image.value_to_image`'s, never a second
  renderer or quantizer; an `Image` is read in its declared layout. (`tests/test_trace_picture.py`)
- `ModelPredict(model_frame=)` writes a self-resizing model's own `last_frames()` into the record's frames: the model
  says where its network saw the picture, the op never works it out from sizes (`::TestAModelThatResizesInsideItselfSaysWhere`).
- `ModelPredict(raw=, taps=)` writes the model's raw output and the outputs of modules inside it as record entries; the
  hooks are set once, when the model is made ready, and found by `get_submodule` (duck-typed: no torch import). Its
  parameters are only ever APPENDED (`tests/test_ops_predict.py::TestTheRawOutputAndTheTaps`, `::test_frame_is_appended_last`).
  A tap holds its module's LAST call, and a batch's rows are matched to its records: a module the model ran
  several times for one batch, each on part of it (a call per picture size), is refused for that batch, naming
  the tap and `batch_size: 1` — never a row guessed for a record. One call per batch, and several calls that each
  see the whole batch, are read as before (`::TestATapGivesOneRowPerRecord`).
- `CutScores` (`ops/predict.py`) is the score cut as a step AFTER the model's: it keeps the rows of a `Boxes` that
  score at least `threshold` (boxes, labels, scores, every `extras` value with one row per box), each in the form it
  came in, and leaves the prediction handed in untouched. It is not a `ModelPredict` setting on purpose: a setting of
  the model's step is part of everything that step writes (`tests/test_ops_predict.py::TestCutScoresKeepsTheBoxesThatScoreEnough`).
- `ModelPredict.forward(batch, gradients=)` is the ONE place the model is called: `predict_batch` goes through it, so
  a prediction and an analysis's forward cannot drift. It converts nothing and sets the gradient mode itself
  (`torch.set_grad_enabled`), off unless asked (`::test_a_forward_alone_gives_the_models_tensors_and_keeps_its_graph_when_asked`).
- `Subgraph` (§23, `tests/test_subgraph.py`, `tests/test_trace_subgraph.py`): the inside runs on
  the same kernel, never flattened, never on its own executor.
  - The parameter is `result`, never `outputs` (confluid broadcasts a document's `outputs:`).
  - `consumes` / `produces` / `flags` are derived, on the lineage of `result`.
  - Every structural mistake is refused before the first record, naming the outer step and
    `file:line:col`: an inner reference to an outer step, an outer `bind:` into an inner step
    (user decision), an expanding inner op, a `from:` inside an inner `!class:` marker.
  - Inner nodes are `<step>/<inner>`, so a step name may not contain `/`.
  - Never import `subgraph.py` from `parse.py` or `core`; duck-type on `FLOW_SUBGRAPH`.
  - Reuse is by copy, never YAML anchors or `!ref:`.
- Compute backends (§50, `tests/test_compute.py`, [`docs/compute.md`](docs/compute.md)): a numeric function with more
  than one implementation is a `compute.kernel`, its first implementation the reference on `cpu` — host memory in
  and out, and every other implementation returns host memory too. Never a second op class per framework, and
  never a backend named by the code that calls a kernel. A track is step grammar (`compute:` on a step and on its
  graph) or `$RECORDSTREAM_COMPUTE`; the nearest replaces the others whole — never merge two, never add an op
  parameter that picks a backend. A backend that cannot run a call (no implementation, not on the machine, no
  double precision, below `min_size`) is passed over; an input is never narrowed to fit one. `measured` reads only
  the table `recordstream compute calibrate` wrote — never timings taken during a run (user choice 2026-12-04) —
  and stores none for a backend that disagrees with the reference. A framework is imported inside an
  implementation or a probe, never at module level. A package's kernels are found by the entry-point group
  `recordstream.kernels`.
- A pipeline's interface is the pass-through op `RecordContract`; its position is its role, so
  it gets no `role` knob. §15, §16.

## Projection and file formats

- `project` / `iter_key` / `first_value` take a source's cheap path only through
  `SupportsProjection`, and materialize a deferred source first. `num_classes`, `class_names` and
  `first_value` stay free functions, never `Stream` methods (`tests/test_projection.py`).
- `Stream.project` forwards to its source only when `ops` is empty. With ops it runs each op's
  `for_projection()` variant and re-runs the real chain for any record `formats.answers` says fell
  short (§19): a scan placeholder is MARKED (`STAND_IN`) on the value, never removed; a cheap
  chain that raises counts as falling short; a dropped record is not re-run; no cheap path with
  workers, a `chunk_size` or a stream-level op (`::TestAChainWithOpsCanAnswerCheaply`).
- An INDEXABLE source may offer `for_projection()` too (a twin: the same records, order and count, the payload
  `STAND_IN`): the cheap chain then runs over the twin and a record falling short is read as `source[i]`, never by
  walking the source; a twin of another length is not used (`::TestASourceCanOfferACheapTwin`). A stand-in may carry
  what the twin knows of the value (`StandIn(samplerate=…)`) and is still never an answer; an entry the full record
  does NOT carry is `ABSENT` in the twin — an answer, left out of what the walk yields — never a missing key, which
  sends the record to a full read. `RecordContract.for_projection()` lets both through, nothing else. A caller that
  must answer at once walks under `projection.full_read_budget(n)`: the cheap walk's fallback spends it
  (`spend_full_read`, never a cheap answer) and raises `FullReadsExceeded` past it (`::TestAFullReadBudget`).
- Every view source forwards a key-restricted walk through `project_indices`; never "simplify"
  it to a `list()` of the view. §18. (`::TestTheViewSourcesForwardProjection`)
- `HuggingFaceSource.project` narrows with `select_columns`; never `select_columns([])` (zero
  rows); any narrowing failure falls back to the full walk
  (`tests/test_huggingface_source.py::TestProjectionNarrowsTheDataset`).
- `scan_file` never falls back to `read`, and a format that cannot answer cheaply does not
  implement `scan`. §17. (`tests/test_formats.py::TestScanningAFileWithoutDecodingIt`)

## Sources

- `FilesSource` takes a `files` list OR `root` + `pattern` (both is refused). The pattern is the
  scope control, so add no `<group>_filter` knob. Directories and dotfiles are never listed; an
  empty match raises; listing is lazy (`tests/test_files_source_root.py`). The served listing is
  memoised on the listing it filtered plus exclude and formats, never on a flag or on `files` alone
  (`tests/test_files_source_formats.py::TestTheServedListingIsResolvedOncePerFileList`). `source[i]` re-lists a
  `root` folder per access (a new file appears at once); `paths()` is the one-listing answer for every record's file —
  never cache the folder listing to make the index fast (`tests/test_files_source_root.py::TestEveryPathAtOnce`).
- `FileSelection` is THE way a run limits a dataset's files (§33, user request 2026-10-30): `sets` (any `os.PathLike`,
  asked when listed), `pattern` (one glob or several), `exclude`, then `max_depth`, `max_subfolders_per_folder`
  (each folder's first subfolders, at every level), `max_folders_per_set`, `max_files_per_folder`, `max_files` in that
  order; hidden folders and consumed companions never listed; the listing memoised on its settings and the sets'
  folders; an empty selection or an empty set refused. A domain runnable takes
  the selection (or its `select(sets)` pairs), never a limit knob of its own (`tests/test_file_selection.py`).
- `GroupedFilesSource` (§34, user request 2026-11-25, `tests/test_grouped_files.py`): a folder named `<prefix>…` is ONE
  record; `pick` is `next` / `first` / `seeded`. The count behind `next` is a `spawn`-context `multiprocessing.Array`
  handed to a worker only when the worker is started (`__getstate__`) — never a count kept in the object (measured:
  workers restarted per epoch then read the first file every epoch) and never an epoch read from a trainer.
  `GroupedFilesSink` copies, never moves, and refuses a file that would land on an existing one.
  `GroupedSource` is the same pick over ANY indexable source, the groups read from a groups file of indices
  (`GroupsFileSink`), for a dataset whose labels name its files by their place; a source of another length than the
  file's `records` is refused, and `project` answers with each group's first record. The pick lives once, in
  `_PickOfGroup`.
- `DifferenceSource` compares ONE entry (`key`) by a closed `compare` (`value`/`name`/`stem`); a domain's notion of
  "the same record" is an entry a domain source writes, never a new `compare` spelling or a per-key predicate. It
  reads both sides' keys through `project` once (§31, `tests/test_difference_source.py`).
- Identity (§13, `tests/test_dataset_uri.py`): `dataset_uri` is the canonical handle,
  `dataset_url` a link for a person or `None`. Both read stored config only. The free functions
  follow `.source`; a wrapper never decorates the URI; `ConcatSource` answers `None`. The name a dataset is KEPT under
  (its tags) is `dataset_id(source)` (`record_id.py`, user approval 2026-12-01): `dataset_uri`, else the folder it
  reads through its wrappers named by its root as a file is (`$DATA_ROOT#captures`, `$DATA_ROOT#` for the root), else
  the folder's `file://` place; a source that reads no folder and has no URI names none (`TypeError`). It changes no record id — never give
  `FilesSource` a `dataset_uri` for it (record ids would change) (`tests/test_record_id.py::TestADatasetsId`).
- Record ids (§35, `tests/test_record_id.py`): an id is `<dataset>#<key>` — `dataset_uri`, else the folder the source reads (`root`), else its `name`;
  the source's `record_keys()` (`SupportsRecordKeys`, one cheap listing, no record read), else the record's place in the
  ROOT source. `record_ids` follows a view through its `indices` / `matches`, so a new view exposes `indices` and
  writes no id code. The id rides in the record as the plain entry `record_id` (`IdentifiedSource`), a derived record's
  parent as `parent_id`; an id is never parsed and never computed from a record's content. A source that reads
  ANOTHER definition of a dataset (`ConfigStreamSource`) answers `record_ids()` with that dataset's ids — with its
  ops, the source's under them while no op expands — never `#<n>`, which every unnamed source shares
  (`tests/test_config_stream_source.py::TestItsRecordsAreNamedAsTheDatasetItReadsNamesThem`).
  A `DrawSource` is named by what draws its records (user choice 2026-12-01): `dataset_uri` is
  `draw:<generator class>/<hash of the dumped generator, draws and seed>` — never `count`, which changes no record —
  so two draws never share an id (measured before: two seeds were both `#0` … `#4` and a `Derive` handed the second
  the first's kept values) (`tests/test_draw_source.py::TestARecordIsNamedByWhatDrawsIt`).
- A FILE under a named root is `$NAME#<its path under the root>` (§41; `record_id.ROOT_VARS`: `PROJECT_ROOT`,
  `DATA_ROOT`, `MODEL_ROOT`, the longest path first) whichever source lists it — `FilesSource.record_ids()` asks
  `rooted_ids`, and a new source that names records by file does the same, never an id built from the folder it
  happens to read or from an absolute path. The id holds the variable's NAME, never its value; folders are resolved
  (a link followed), each once, and no file is opened; a file under no set root keeps `<dataset>#<key>`. A test that
  pins an id clears the variables (`tests/test_record_id.py::no_ambient_roots`).
  (`tests/test_record_id.py::TestAFileUnderANamedRootHasOneId`)
- A BOX is named `<its record's id>@<entry>.<place>` — the entry its set of boxes is under, a dot, its place in the
  set — everywhere, or one box gets two ids in one store. The part after the `@` is WRITTEN by `box_region` and READ
  by `split_box_region` (`record_id.py`), nowhere else: `BoxesToRecords` (`ops/structure.py`) calls it, and so does
  a consumer that names a box itself — never an f-string or a `rpartition` of its own
  (`tests/test_record_id.py::TestABoxIsNamedWithinItsRecord`). Which box a RECORD is, is `box_of(record)` (§47):
  the region read off its id by its own `parent_id`, never by an `@` found in the id alone; no parent, or a region
  that names no box, is `None` (`::test_a_boxs_record_says_which_box_of_its_parent_it_is`,
  `::test_a_record_that_is_no_box_says_none`). `BoxesToRecords` is the one-record-per-box step (an
  `EXPANDS` op built on `derive`): a box's record holds its one-row `Boxes`, its row of each `rows` entry, each
  `keep` entry and the two ids, nothing else of its parent; no boxes = no record; it never copies the parent's
  payload into every child unasked (`tests/test_structure_ops.py::TestBoxesToRecordsMakesARecordPerBox`). A box's
  one-row `Boxes` is cut by `box_rows` alone: the step builds its records from it, and code that needs one box of a
  set and no record calls it — never a slice of a set's rows of its own
  (`::test_the_rows_alone_are_what_each_boxs_record_holds`).
- The records of a source named by their ids are `PickedSource(source, ids)` (`sources/picked.py`): the source's
  `record_ids` listed once, the places kept as `indices` (so ids and a key-restricted walk come through the source,
  as for every view), in the source's order; an id it holds no record of is `NoSuchRecord` naming it. A reader that
  keeps a dataset's records by id uses it — never a loop matching ids of its own (`tests/test_picked_source.py`).
- A record's tags are `TaggedSource(source, store, key="tags", having=, without=)` (`sources/tagged.py`, §49, user
  choice 2026-12-01): the record's OWN tags under `key`, a list, empty when none — never its dataset's or its parts';
  `having` keeps a record with ANY of its tags, `without` drops one with any; records picked by id through `indices`
  (no record read), the tags alone projected without reading one; ids and tags read once, `reset()` again. A source
  whose ids are places (`has_record_keys` false) is refused on first use, naming why — never a tag kept for a place
  (`tests/test_tagged_source.py`). `HuggingFaceSource` answers `record_ids_are_keys` only for a Hub dataset whose
  `revision` is a 40-character commit hash, with the SAME id texts as before; a branch, a tag name or a local folder
  stays places (`tests/test_huggingface_source.py::TestAPinnedCommitNamesItsRecords`).
- A record made from another is READ AGAIN by `read_record(stream, record_id)` (`record_id.py`, user approval
  2026-11-29), never by a reader of its own: a record the source lists is `stream[i]`; any other is found from the
  listed id it begins with, then `@` (the longest), that one record run through a COPY of the stream over a
  one-record `RangeSource` (the stream asked keeps its source), the record of that id kept — at any depth. An id no
  record begins, or one its root's records do not hold, is `NoSuchRecord` (also a `KeyError`), naming what they
  hold; an op's own error stays its own. (`tests/test_read_record.py`) Which listed record an id comes from is
  `listed_root(listed_ids, record_id)` (user approval 2026-11-30), the one spelling of that rule — whoever finds it
  asks it, never a match of its own.
- **A record's parts are made by the graph their SET'S TYPE names** (§48, user approval 2026-11-30: "the graph
  belongs to the project … only a mechanism to include it", "any hierarchical representation"; `recordstream/parts.py`):
  a type sets `part_graph` (a path beside the module that sets it, or absolute) and `part_graph_reads` (the graph's
  setting that takes the set's entry); `part_records(record, entry)` loads that graph with `{<reads>: entry}` laid
  over it (confluid's broadcasting), feeds it the ONE record, runs its ops up to and including the first `EXPANDS`
  one, then the rest once per part — a part that fails there fails alone (`Parts.failed`), a failure before is a
  `PartError` — and keeps each record under the place its id names (`<record id>@<entry>.<place>`), refusing one that
  names no part of the set; `parts_of(record, graph)` runs a host's OWN loaded graph once over every set it takes
  (the same run, by entry). `read_record` goes one `@` at a time: a level the stream's own ops make is theirs, a
  level they never made is `part_records` with THAT level's set's type's graph — any depth. Never a rule of a box, a
  region or a burst in a reader (a viewer, an MCP tool, an app), never a second reader of "the record of this id",
  never a list of part graphs kept anywhere: the type names its own. `Boxes` names `graphs/box.yaml` (shipped as
  package data): `CutBoxes` — `BoxesToRecords`' records, each given the pixels its box covers, placed by
  `describe_record`'s rule and cut by `Raster.outlined`'s cell rule from `describe.raster_of`'s raster, a box outside
  the picture keeping its record without one. (`tests/test_parts.py`)
- A number a graph's setting takes WITH its unit is a `Quantity` node wired into it (`recordstream.quantity`, user
  request 2026-10-09): a `float` subclass reading `parse_quantity`, `kind` (`rate`/`frequency`/`time`/`any`) refusing
  another kind's unit — the unit itself stays in the value (the `Grid` ruling below); never a unit reading inside a step, never a confluid spelling for it, never a builder
  function (a visual editor's model resolves classes only). Own entry point `recordstream-quantity`. §29.
  (`tests/test_quantity.py`)
- A `Grid`'s numbers carry their unit IN the value (`low: 1MHz`, `high: 2 MSa/s`), read by `parse_quantity`;
  never a separate `unit` knob (user correction 2026-10-07). The units are a closed `Unit` Literal; prefixes only
  convert (`tests/test_draws.py::test_a_number_is_read_with_its_unit`).
- Draws (§24, `tests/test_draws.py`, `tests/test_draw_source.py`): the generator is the only
  judge. Never restate its rules in a draw or a sampler, and never filter whole draws. Only a
  `Repeat` adds elements (one inside `each` grows a list inside the element); a `name[i]` step reaches one that exists.
  A `DrawSpecError` is never caught as "no room". A rule a generator
  checks only in `compute()` needs a `check()`. Never reorder draws silently: order decides what
  a later default allows. A rebuilt object is checked once: its `check()` runs after its
  constructor unless its class declares `checked_on_construction = True` — only a class whose
  constructor itself runs `check()` may (`tests/test_draws.py::test_a_class_whose_constructor_checks_it_is_checked_once_for_each_value_tried`).
  A `Choice` picks by weight and asks only about the value it picks, a refused one dropped and the pick
  repeated: the odds stay each accepted value's weight share — never go back to checking every value first
  (`tests/test_draws.py::TestAChoiceChecksOnlyTheValueItPicks`). `remembered` goes only on a method that reads
  nothing but the object's fields and its arguments, and an `ignore`d setting is never read by it; records drawn
  with and without memory are the same (`tests/test_remembered.py`). §24 amendment.
- `DrawSource`'s settings file is `confluid.dump(settings, qualified=True)`: every class by its importable path, never
  the bare registry name, which holds only among the classes registered when the file was written (§24 amendment
  2026-10-12; `tests/test_draw_source.py::test_the_settings_file_reloads_beside_another_class_of_the_same_name`).
- A source declares the entries its records carry with `produces` (§26, the source API): a class
  attribute when fixed, a property answered from the CURRENT settings when they follow them — and a
  property never loads data. `HuggingFaceSource.produces` keeps `image` / `class` whatever the
  dataset calls its columns (user decision 2026-10-04 — do not re-litigate) and reads metadata
  columns from `described_columns`, which remembers only successful answers
  (`tests/test_huggingface_source.py::TestItDeclaresTheEntriesItWrites`,
  `::TestTheDescriptionIsReadOncePerDataset`).
- A `GraphContract` record entry is wired by the key it is read from, `delivered: {input: image}`;
  an unwired entry keeps its own name (§26, `tests/test_graph_contract.py::TestARecordEntryWiredIntoTheRoot`).
- `outputs` stay REQUIRED; a slot the host has its own answer for goes under `optional` — never
  missing, checked like an output when wired (§27, `tests/test_graph_contract.py::TestAnOptionalSlot`).
  Declare nothing optional without naming the host's answer for it. A RECORD ENTRY the host can do without goes
  under `optional_records` (user approval 2026-12-01: a map's coordinates an op writes only for the records with a
  vector): wired like a `records` entry, checked for its type by the `WiredEntries` step when a record carries it, a
  record without it passing — built only when there is a wire or a type to check. `RecordContract` keeps its two
  settings (the card every pane carries); never an `optional` on it. An entry in both is refused.
  (`tests/test_graph_contract.py::TestAnOptionalRecordEntry`)
- Fork safety: `ensure_materialized` reads one whole record in the parent (`len()` is not
  enough); `prepare_record_dataset` composes it with `ensure_record_dataset`
  (`tests/test_record_source.py`).

## Batching and the model boundary

- Two collates differ only in stacking: `"record"` (default) and `"list"`; every read-back helper
  accepts both. A stack failure names the key, the shapes and the `"list"` way out. Only
  shape-generic, parameter-free collates register (decided 2026-08-06): a task's batch shape is a
  callable passed to `collate_fn=` / `transform=`, never registered. (`tests/test_batch.py`)
- The read-back helpers are the collate read backwards, with no task shaping; only
  `batch_tensor` is torch, and `dtype`/`device` are the caller's parameters.
- Import keras THROUGH `recordstream.keras` (it sets `KERAS_BACKEND`). `RecordSequence` stays out
  of the package root, is not `@configurable`, and computes its row order lazily. Its test file
  stays task-free. §10. (`tests/test_keras_sequence.py`)
- `recordstream.loaders` is torch-only and not root-exported; `loader_slots` refuses `shuffle` as
  a shared kwarg and `persistent_workers=True` with zero workers (`tests/test_loaders.py`).
- What a model gives at a stage is an array item (`Embedding`, `FeatureMap(stride)`, `Logits(classes)`,
  `Probabilities(classes)`, `items.py`): the names a package's `stages:` write. `ModelPredict(kind="embedding")` writes
  one vector per record as an `Embedding` and refuses any other shape in words — never a flatten of a feature map
  (`tests/test_items.py::TestWhatAModelGivesHasATypeOfItsOwn`, `tests/test_ops_predict.py::TestModelPredict`).
- Model boundary (§8b): the `outputs` contracts are generic in the array type;
  detection has no builder; `RestorationOutput` is the one key `image`, with no `residual` key and
  no clamping in the builder. `DataSink.write(record)` and `PredictionsSink.write(prediction,
  metadata)` stay two protocols; collapsing them is a TASKS.md decision.
- Labels (`tests/test_labels.py`): `is_class_id` is the one "id or name?" rule and `bool` is not an
  id; `LabelMap.to_ids` passes ids through; a `LabelMap` is fitted once at train time, then pinned
  and saved as `class_names.json`. `Stream.class_names` is a declared slot, read with
  `class_names(*sources)`. Say `class_names`, never `label_names` (in HF transformers that means
  the input keys holding labels). No scikit-learn.
- `class_counts` / `inverse_frequency_weights` take already-walked targets, return numpy (`None`
  when nothing was counted) and ignore out-of-range ids. How a loss takes weights stays in the
  consuming runnable.

## Runnables

- A merged runnable's `run()` dispatches through `run_entrypoint(self, self.task)`, never a
  hand-written dict. A new capability = decorate the method + extend the task Literal; the
  standard set is `RunnableTask`. §7. (`tests/test_entrypoint.py`)
- The autograd flag is `__needs_autograd__`; its one reader fails open, so the flag and its reader
  change together or not at all. §8a.
- `run` is the CLI's default command (`@app.script_command(default=True)`): `recordstream <config>` is
  `recordstream run <config>`. Keep `run` — `RunConfig`, navigaitor and the domain steps spawn `recordstream run`
  (`tests/test_cli_default_command.py`).
- A runner builds the bound node with `cli.materialize_runnable()` (`flow_mode="manual"`), never a
  bare `flow()`, and a consumer's own CLI calls the same helper (`tests/test_cli_materialize.py`).
- `DatasetProcessor`'s loop waits only on the records still building (`processing._records_from_workers`): a wait
  handed a record already done returns at once, and the records built ahead of the first made the loop spin and hold
  the pool's own thread off the workers' results — measured 2026-12-01, 729 407 plans asked in 9.6 s and 1.2 records
  building at a time on 8 workers (123 SigMF recordings: 48.3 s, 5.2 s fixed; 16.1 s on one process).
  (`tests/test_processing_workers.py::TestTheLoopWaitsForTheRecordsStillBuilding`)
- `DatasetProcessor(workers=N)` sends each record's INDEX to a spawn worker (`source[i]` through the
  ops there), keeps the sink in the running process fed in index order, and holds at most `2 × N`
  records; `workers: 1` stays the untouched sequential route. An unindexable source, a stream-level op
  and a `chunk_size` are refused before the first record, never run on one core silently. §28.
  (`tests/test_processing_workers.py`)
- `DatasetProcessor(workers=auto)` measures record 0 in one worker, then hands out records while
  `recordstream.resources.WorkerGovernor` says they fit (memory, cores, CUDA); every multi-worker run
  keeps the reserve — none starts under it, and under it with at most one building the run ends its
  workers and raises `OutOfMemory`. The count is enforced by when records are handed out, never by
  resizing the pool; a fixed count is a ceiling only memory may lower. A worker reads torch from
  `sys.modules` and never imports it. Default stays `workers: 1` (user decision 2026-10-22). §28
  amendment 2026-10-22. (`tests/test_resources.py`, `tests/test_processing_workers.py::TestTheMemoryGuard`)
- `DatasetProcessor(start=N)` resumes a run by building `source[N:]` through a `RangeSource` over a COPY of the
  stream (the processor's own stream keeps its source); never by skipping records after building them. An
  unindexable source is refused. §28 amendment (`tests/test_processing_start.py`). `start: resume` reads the sink's
  `resume_index()` when the run starts, never when the processor is built; no sink or no `resume_index()` is
  refused before the first record (`tests/test_processing_resume.py`).
- **What a run changes on disk is the SINK's to say** (`planned_changes() -> List[str]`, by shape; user approval
  2026-11-26): `DatasetProcessor.plan()` puts the lines in `Plan.actions` (`processing._planned_changes`), a sink
  that raises is a failed check, and `run()` never asks. The processor knows no sink's folders — never compute a
  sink's deletions here. (`tests/test_processing_plan_sink.py`)
- **A run is stopped by a QUESTION, never by an error** (`ProgressReporting.set_stop_request`, user approval
  2026-11-26): the processor asks `_stop_requested()` after each record and, on yes, leaves its loop, closes the
  record iterator (a run on workers ends them), flushes the sink and returns — the ending of a short run. Never stop
  a run through the progress callback: `_report_progress` swallows what it raises, on purpose. A question that raises
  is read as no. `workflow._run` forwards the question beside the progress callback; a `Sequence` starts no further
  step. `stop=` (an index) is another thing. (`tests/test_stop_request.py`)
- `DatasetProcessor(stop=N)` ends the same slice (`source[start:stop]`, one `RangeSource` over the copy; `None` builds to
  the end) — never a count of records to skip or to stop after once built; a plan carries `stop` only when it is set,
  so a run to the end plans byte for byte as before (`tests/test_processing_stop.py`).
- A workflow is planned before it runs (§32): a step that can say what it would do answers `plan() -> Plan`
  (JSON-safe, round-trips); `Sequence` makes every step's checks before its first step runs, except a plan with
  `checked_first: false`; `recordstream run --dry_run` changes nothing and exits 1 exactly when a real run would
  stop. `RunConfig` runs `config` as written in its own process and is planned by that process's
  `--dry-run --plan-format json` — never in-process. Never add a loop or template step: one `RunConfig` per run,
  written out. `ReplaceFolder` never empties a root, the home folder, a path holding an unfilled `${…}` or a folder
  whose parent is missing. A workflow refusal is one `Error:` line, exit 1 (a failed step: its own status).
  Several runs that make one choice (an option's train and val runs, then its check) are a NAMED inner `Sequence`
  that an outer `only` picks — never a name prefix the user types per run. `RunConfig.environment` sets a variable
  for its process only where the running environment leaves it unset (a machine's own value wins), and plans in the
  same environment it runs in. (`tests/test_workflow_steps.py`, `tests/test_cli_dry_run.py`)

## Storage

- Every backend implements `DataSource`/`DataSink` (`storage/base.py`), and a new sink ships its
  matching source in the same change.
- The layout is `typedrecord-v1` with NO legacy read path (user decision 2026-07-25): an old store
  raises via `require_record_format`. `docs/storage.md`.
- Array sinks convert through `to_numpy`; zarr uses `create_array(..., overwrite=True)`, never
  `create_dataset`. `read_record_group(group, slices=…)` is the one HDF5 row decoder
  (`tests/test_typed_storage.py::TestReadRecordGroupSlices`).
- A metadata scan never loads an array; `SupportsMetadataScan` is structural.
- **Tags are kept beside the data, by id** (`storage/tags.py`, §49, user choice 2026-12-01: ONE store shared by every
  program, never one per app): `TagStore(folder, by)` keeps words for any id — a dataset's `dataset_uri`, a record's,
  a part's `<record id>@<entry>.<place>` — and never a level of its own. A change is one JSON line per id ADDED to
  `<folder>/<machine>.jsonl` under `flock` with one `write`, never a file rewritten (two programs write; a sync by
  size copies a file whole); the tags are every file's lines replayed by `at`; every read compares the files' sizes
  and times, never a cache past another writer. A line without its end is skipped and dropped by the next change on
  that machine; a whole line that is no change is a `TagError` naming file and line. A tag is `TAG_WORD`, checked by
  `checked_tags` alone; no default folder, and a folder naming an unset variable is refused naming it (never a folder
  called `$DATA_ROOT` made in the working directory). Programs sharing tags name `SHARED_FOLDER` (`$DATA_ROOT/tags`),
  never a copy of the text (`tests/test_tags.py`).
- `DerivedStore` (§36, `tests/test_derived_store.py`) keeps what was computed from records by producer, output name and
  record id. The producer is `producer_hash(ops, files)`: never a file's time, never a record's content. A producer
  whose settings cannot be dumped is refused, never hashed as a placeholder. Shards are written once; values go through
  `io.py`. The store has no default root. `Derive` is the composing op over it (inner ops through `_apply_op`).
  The files a producer's text names are `named_files(text, folder_files=)` — every word that is a path to a file, a
  folder only as the file the caller says stands for it — the one rule whoever finds a producer's weights asks; it
  reads nothing and knows no package (`tests/test_derived_store.py::TestTheFilesAProducerNames`).
- **A value kept is on disk when `put` returns** (§43): appended to the writer's own pending file
  (`pending.<pid>.<token>.bin`), packed into a shard every `FLUSH_EVERY` values or on `flush()`, with what earlier
  writers left pending. Never a value held in memory until someone closes the table: nothing tells an op that a run
  ended (measured: 44 of 300 rows never written), and no caller is asked to. A pending file is only appended to; an
  entry cut short ends its reading; it is removed only after the shard and the index hold its values.
  (`tests/test_derived_store.py::TestAValuePutIsOnDiskAtOnce`)
- **`Derive` asks its ops what they are before EVERY record** (`_named`: the key of their document,
  `confluid.dump_key`; `producer_text` is written only when that key changed, the name made again only when the text
  did): a setting changed on a built op is another producer from the next record on, never rows of two settings
  under one name. Never cache the producer for the op's life to save the question, and never ask with a walk of the
  ops' attributes instead of the key (it misses what only the dump knows: a registered spelling, one value in two
  slots). (`…::test_the_ops_are_written_as_text_only_when_they_changed`) Holds for a
  `@configurable` op ONLY: a plain class built from a config is written as the arguments it was built with (measured
  2026-11-29: `channel` 1 → 2 on the built op, the name unchanged), so an op whose settings change after it is built
  must be `@configurable`.
  (`tests/test_derived_store.py::TestDeriveRunsItsOpsOncePerRecord::test_a_setting_changed_on_a_built_op_is_computed_under_its_own_name`)
- **A kept row carries the name of what it was made from** (§45, user choice 2026-11-29): every record a `Derive`
  hands on — computed or read — carries `MADE_FROM: MadeFrom(<the name it kept under>)` (`record_id.py`),
  `derive()` hands a parent's to the record it makes, and a `Derive` adds the name the arriving record carries to
  its own (`_ready(carried)`: one set of tables per name met, the chained name `producer_hash("<own> made from
  <carried>")` so no file is read again). A record carrying none is named as before. Never name a `Derive` by its
  own ops alone again (measured: a per-box step read 5 and 10 where the truth was 50 and 100), never write the
  entry as a text (both apps would show it as a value of the record; an object is skipped like `frames`), and a
  new op that makes records of a record builds them with `derive()`, or the name is lost there. A one-to-many op
  inside a `Derive`, and a record whose own data has a `made_from` entry, are refused in words.
  (`tests/test_derived_store.py::TestAKeptRowFollowsWhatItWasMadeFrom`,
  `tests/test_record_id.py::TestARecordMadeFromAnother::test_it_carries_what_its_parents_kept_values_were_made_from`)
- A sink whose `open()` replaces what it holds answers `planned_changes()` with one `delete …` line per thing gone
  (`HDF5Sink`, `ZarrBatchSink` under `overwrite`), sized by `storage.base.size_text`; the condition is the same one
  `open()` reads, and asking touches nothing (`tests/test_storage_planned_changes.py`).

## Describing and drawing a record

Usage: [`docs/views.md`](docs/views.md); reasons: §38.

- **A record is drawn in two steps** (§38): a drawing view answers a payload (`ImageView.render` → `Raster`: the
  pixels or values BEFORE any colour, their axes, the plane's range, its `Overlay`s) and the payload is coloured
  afterwards (`Raster.rgb`). A view never takes a colormap or a range, and a payload never goes back to the record.
  Outlining the boxes over the colours is a third step on the payload alone (`Raster.outlined(rgb)`, user approval
  2026-11-30): each box one cell wide on the cells its `placed()` falls in through the raster's axes, half-open — on
  an axis that falls (a negative `step`, a domain view's waterfall frequency) from its higher edge's cell
  (`::test_on_an_axis_that_falls_a_box_is_outlined_on_the_cells_it_covers`); a side outside the raster is not
  drawn; each set in `box_colours()` (`BOX_COLOURS` by its place among the sets of boxes); a mask not drawn; the
  array handed in never drawn on. A reader that outlines boxes calls it — never a box-to-cell reading of its own. (`tests/test_payloads.py::TestTheBoxesAreOutlinedOverTheColouredRaster`)
  Tinting the masks is the step before it (`Raster.tinted(rgb)`, user approval 2026-11-30): a cell of class `id`
  half its colour and half `MASK_COLOURS[id]` (round again past the last), `(colour + class colour + 1) // 2`, a
  negative id untouched, the masks in the record's order, on their own `cells` (the raster's grid, so no axis is
  read); `mask_colours()` names the colour of every class the WHOLE mask holds (its rows). A reader that shows a
  mask's classes on the picture calls it — never a palette or a blend of its own.
  (`tests/test_payloads.py::TestTheMasksAreTintedOverTheColouredRaster`)
- **The pixels are the one renderer's.** `render(record).rgb(colormap)` is byte for byte
  `value_to_image(value, colormap=colormap, max_size=0)`; the colours come from `normalize_to_uint8` and
  `ops.image`'s colormap table, never a second quantizer or table. Exactly three things differ, each on purpose: an
  `Image` declaring `CHW` is read planes first; a plane larger than `size` is made smaller before it is coloured (its
  `low`/`high` stay the whole plane's); a value with no raster is a `ViewError`, never its `repr` drawn as text.
  (`tests/test_views.py::TestTheTwoStepsDrawWhatTheOneRendererDraws`, `::TestAtMostASize`,
  `::TestAnImageDeclaringPlanesFirstIsReadAsDeclared`, `::TestWhatCannotBeDrawnIsRefused`)
- **Which way an array's planes run is asked in `describe.py` alone** (`raster_size` for a shape, `raster_of` for the
  array): a declared `CHW`, else the one renderer's own reading of the shape. A change to `ops.image._render_rgb`'s
  reading is a change to both; the size described, the size drawn and the renderer's are held equal for every kind
  of value (`tests/test_describe.py::TestWhichValuesHaveARaster`,
  `tests/test_views.py::test_the_record_is_described_with_the_size_that_is_drawn`). Never a new guess beside it.
- **Describing reads no pixel**: `describe_record` answers from shapes, types and attributes; a tensor is never
  copied to be described (`tests/test_describe.py::TestARecordsFields::test_describing_reads_no_pixel`).
- **Where a set of boxes lies is one rule** (`describe_record`'s `frame` / `canvas`): a stated `canvas` → the first
  picture of that size; a canvas of no picture → the default picture, stretched (`Overlay.into`); no canvas → the
  default picture, pixel for pixel. The pictures are the default one (the entry named, `image`, when it has a raster,
  else the first `Image`) and every other `Image` — never a mask or a bare array of the same size. An `Overlay` keeps
  its boxes as the set states them; `placed()` maps them (`frames.map_boxes`).
  (`tests/test_describe.py::TestWhichPictureASetOfBoxesLiesOn`, `tests/test_views.py::TestTheBoxesOnAPicture`)
- **"View" has two meanings; say which.** A view SOURCE shows part of a dataset (`sources/`, category `source`); a
  DRAWING view (`views.py`, category `view`) shows one record.
- **A part of a picture is the WHOLE picture resampled over it** (§44; `ImageView.render(extent=, size=)`): one
  resize of the whole array with the part as its box, so a part's edge cells read the pixels beyond it and two
  neighbouring parts meet without a seam — never a crop resized. `extent` is `(x0, y0, x1, y1)` in the stored
  picture's pixels, y downward (as `Boxes`); `size` a number (the longest side, never enlarged) or `(width, height)`
  (exactly that many cells); an extent with no area or reaching outside the picture is a `ViewError`. A part of
  values keeps the WHOLE plane's `low` / `high`. `render(record)` and `render(record, size=<number>)` keep their own
  path (`_bounded`), byte for byte. (`tests/test_views.py::TestAPartOfAPicture`) A caller drawing many parts HOLDS
  the picture (§44 amendment 2026-12-01): `ImageView.held(record)` reads the raster, the plane's range and where its
  overlays lie once, and `HeldPicture.render(size=, extent=)` makes the resize's copy on the first part and keeps
  it. `ImageView.render` IS `held(record).render(...)`: one path — never a second part code beside it, and never a
  cache inside the view (a view keeps no state; the caller keeps the held picture).
  (`tests/test_views.py::TestAHeldPicture`)
- **A mask lies on a picture as a set of boxes does, and its cells are the raster's** (§44): one plane of class ids
  (whole numbers or yes/no cells; never several planes, never numbers that are no ids) gets `frame` / `canvas` from
  `describe_record` by the boxes' rule, and is an `Overlay(kind="mask")` whose `cells` have the raster's own shape —
  each raster cell takes the mask cell under its CENTRE, nearest, a centre on a boundary the cell starting there;
  never interpolated. Its `rows()` are the classes the WHOLE mask holds with their share, whatever part is drawn. A
  mask drawn as the picture is not laid over itself. (`tests/test_views.py::TestAMaskOnAPicture`,
  `tests/test_describe.py::TestWhichPictureAMaskLiesOn`)
- **A drawing view is found by its category, never by a registry of its own** (§42): a view is
  `@configurable(category="view")` on a `View` — `draws(field)` says which entries it draws, asked of the entry's
  `Field` and never of the record; `render(record, size=)` answers a payload; its settings are its constructor
  parameters. `views_for(fields)` asks the classes registered under `view` so far, in the order of their names, and
  refuses by name one that has no `draws`. A module holding views gets its own entry point (`recordstream-views`).
  No `register_view`, no list of views kept anywhere. (`tests/test_views.py::TestWhichViewsADatasetAllows`,
  `tests/test_categories.py::test_drawing_view_classes_tagged`)
- **What is no picture says what it is** (§46): `Series`, `Scatter` and `Table` (`payloads.py`) are checked where
  they are built (`PayloadError`: a line of another length than `x`, an id used twice, columns of different
  lengths, a matrix that does not match its labels), and `payload_json` writes each as ONE JSON form naming its kind
  under `payload`, read back by `payload_from_json`. Never hand a reader bare arrays to tell apart by shape —
  measured, the rule "the rising array is the axis" drew a spectrum with falling frequencies as points and four
  constellation points as a line — and never a second JSON form for one of the three. Lines and columns are LISTS in
  the form (a reader may sort keys); a number that is not finite is `null`. A `Raster` has no JSON form.
  (`tests/test_payloads.py::TestASeriesIsLinesOverOneAxis`, `::TestAScatterIsPointsWithAnId`,
  `::TestATableIsColumnsOrAMatrix`, `::TestAPayloadsJsonForm`)
- **A summary is found by its category and answers a payload** (§46): `@configurable(category="summary")` on a
  `Summary` — `reads(field)` says which entries it reads, `summarize(source)` folds a dataset into a `Series`, a
  `Scatter` or a `Table`. It reads through `projection.project` with the ONE entry it names (plus `record_id` where
  it names points), so a source's own projection is used, and it runs on whatever it is handed — a part of a
  dataset is summarized as that part. A point of `BoxSizes` is named `derived_id(record id, box_region(entry,
  place))`, the id `BoxesToRecords` gives that box: never a spelling of its own. A box's class is read through
  `views._columns`, as an overlay's is. `summaries_for(fields)` mirrors `views_for`. The module has its own entry
  point (`recordstream-summaries`). (`tests/test_summaries.py`, `tests/test_categories.py::test_summary_classes_tagged`)
- **A dataset is described from ONE record** (`describe(source)` → `DatasetSpec`, §42): the first, by its index
  where the source has one, else by walking to it — never a second record, never a walk of the source. Identity is
  `dataset_uri`, the length `len()` (`None` for a dataset that can only be walked), the class names the first the
  chain of `.source` carries; a dataset without records answers its `produces`, as types alone. An iterator is
  refused (reading it would lose the record). (`tests/test_describe.py::TestADataset`)
- The tracer's picture (`flow/picture.py`) keeps its own, stricter question — does this value have a picture a
  debugger may show without guessing — and still draws through `value_to_image`; it is not routed through
  `ImageView`.

## Errors

- Every exception recordstream defines derives from `recordstream.exceptions.RecordstreamError` (a leaf module) AND
  from the builtin it stands for (`class DrawSpecError(RecordstreamError, ValueError)`); a private control-flow signal
  that never leaves its module (`draws._NoFingerprint`, `flow.trace._Breakpoint`) is not an error and stays outside.
  The classes are found by walking the package, never listed (`tests/test_exceptions.py`).

## Testing

- To assert on a warning: loggair is loguru, so `caplog` stays empty and `capfd` races the
  enqueued sink. Add a sink and call `logger.complete()`.

## Packaging and release

- This project's own mypy config must be self-sufficient: CI runs `mypy .` here with only
  `[[tool.mypy.overrides]]`, so every optional or lazily imported third party needs an entry there
  even when the root `mypy.ini` has one. Routine runs stay at the root.
- The notebook runs with no workspace `.env`: an unset `DATA_ROOT` falls back to the HF cache, a
  set-but-missing one raises. Reproduce by executing a copy outside the workspace.
- README links to repo files are absolute GitHub URLs; `docs/*.md` keep relative links
  (`tests/test_docs_links.py`).
- Floors state what is tested: each release raises its workspace floors to the newest releases and runs the suite
  there, and a dependent's next release raises its `recordstream>=` the same way (user choice 2026-11-26). The release metadata,
  the `Development Status` classifier matching the version, `CHANGELOG.md` and every `docs/` page the README links in the sdist
  (`MANIFEST.in`) and no direct-URL requirement are pinned by `tests/test_packaging.py`.
