# RecordStream Mandates

Rules only. The reasons, measurements and worked examples are the records of
[`docs/architecture.md`](docs/architecture.md) (cited as §N; the two eights are §8a, autograd, and §8b, model
boundary); usage is the [README](README.md) and the `docs/` pages; open work is [`TASKS.md`](TASKS.md). Workspace
rules are not repeated here.

## What it is

The dataset engine, package `recordstream`, on PyPI as a pre-release (`0.1.0aN`) from a public repository. A record
is a plain `dict` of typed values: sources yield records, ONE per-record step-graph kernel runs ops over them behind
`Stream` / `JointStream` and `FlowGraph` (a `flow:` document), storage sinks write them. Entry point: the
`recordstream` command (`run`, the default; `compute status` / `calibrate`). Depends on confluid, loggair, liquifai,
numpy, Pillow, h5py, zarr, datasets, albumentations, psutil; `torch`, `keras`, `vision`, `notebook` are extras.
A Rust crate lives in `rust/` (crate `recordstream`, Rust >= 1.80): the record model, the step kernel, a graph file
(`flow:` or a `Stream`) loaded with its settings, its trace, and the MCP server's tools as a library.

## Structure

| area | modules (`recordstream/`) |
|---|---|
| data model | `items.py`, `io.py` (the codec), `dispatch.py`, `transform.py` (`Transform`, `Pipeline`), `algorithm.py`, `matching.py` (which entry an input reads), `sides.py` (what a contract `takes` and `gives`), `frames.py`, `quantity.py`, `exceptions.py`, `_compat.py` |
| engine | `core/` (`families` → `mapstyle` → `wrappers` → `stream`), `flow/` (`steps` → `parse` → `execute` → `graph`; `subgraph`, `trace`, `picture`; a graph's settings file: `settings`, `yamltext`, `classes`; its model and edits: `document`, a contract's cards: `side_cards`; a graph on one record: `session`), `compute.py` (kernels, backends, tracks) |
| ops | `ops/`: `numpy`, `image`, `torch`, `target`, `structure`, `formula`, `formats` (`ReadFile`), `contract`, `predict`, `sink`, `debug`, `crop` (`RandomCropDetection`), `flip` (`FlipDetection`), `keep_where` (`KeepWhere`), `augmentations` (the albumentations transforms registered as augmentation steps); composing: `configure`, `enable`, `random_apply`, `parallel`, `derive` |
| sources | `sources/`: `base`, `huggingface`, `files`, `selection`, `grouped`, `split`, `range`, `concat`, `config`, `difference`, `draw`, `filter`, `where`, `interleaved`, `random_order`, `ordered`, `repeat`, `identified`, `picked`, `piece` (`PieceSource`), `selected`, `tagged`, `example` (`ExamplePicture`); `draws.py`; `formats.py` (the file-format registry) |
| storage | `storage/`: `base`, `hdf5`, `zarr`, `directory`, `selected`, `grouped_files`, `query`, `cache`, `derived`, `tags` |
| batching | `collate.py`, `batch.py` (read-back), `keras.py`, `loaders.py` |
| boundaries | `projection.py`, `uri.py`, `record_id.py`, `parts.py` (+ `graphs/box.yaml`), `labels.py`, `outputs.py`, `predictions.py`, `sliding.py` (`SlidingDetector`: a detector trained on pieces, over whole pictures; §80) |
| drawing | `describe.py`, `payloads.py` (`Raster`, `Overlay`, `Series`, `Scatter`, `Table`), `views.py` (`ImageView`, `schematic_svg`), `summaries.py` |
| runnables | `runnable.py`, `workflow.py`, `processing.py`, `runs.py` (a run's id and manifest), `left_out.py` (the records a run leaves out), `convert.py` (`ConvertFiles`), `resources.py`, `cli.py`; `discovery.py`; `mcp_server.py` (`recordstream-mcp`, needs the `mcp` extra) |

`examples/*.py` are executed examples; `notebooks/01 - cat_exploration.ipynb` is the notebook. Docs pages (`docs/`),
by topic: the record — `record-model`, `algorithm`, `kinds`, `image`, `augmentation`, `configure`; graphs — `graph`,
`graph-contract`, `trace`, `settings`, `session`, `compute`; data — `sources`, `storage`, `tags`, `projection`, `parts`; models —
`predictions`; drawing — `views`; running — `runnable`, `workflow`; the Rust crate — `rust`; reasons —
`architecture`.

`rust/Cargo.toml` joins `rust/recordstream` (`src/`: `value`, `resolve`, `flow`, `error`, `graph`, `settings`,
`yamltext`, `trace`, `contract`, `stream`, `subgraph`, `session`, `document`, `wiring`, `model`, `mcp`, `boxfill`; `examples/`; integration suites in `tests/`, the
Python server's answers in `tests/references/`).

## Architecture decisions

Each is a record of `docs/architecture.md`, by number.

- Record model: §1 a plain dict of typed values, a type-dispatched engine · §14 `Boxes` is pixel-only · §37 frames
  · §21 `Algorithm` · §20 `ToTensor` converts only · §6 every knob is a declared parameter.
- Engine: §3 the graph is the execution model · §5 callable wrappers live in `core` · §12 `core` and `flow` are
  layered · §23 subgraphs · §22 `Tracer` · §15 `RecordContract` · §16 `check_chain` · §50 compute backends · §52 a graph's
  settings file · §71 the graph names it.
- Discovery: §4 callable ↔ string, passive introspection · §11 the module path is the contract · §25 categories.
- Batching and models: §2 the collate registry · §10 `recordstream.keras` · §9 torch is an extra · §8b the model
  boundary · §30 a missing device falls back · §39 the score cut is its own step · §51 raw output, taps, `forward`.
- Sources: §13 dataset identity · §17 a format answers from metadata · §74 a format's optional parts are protocols ·
  §18 view sources forward a key-restricted walk · §19 cheap chains and twins · §61 `FilterSource`, a walk over a twin · §68 `WhereSource`, conditions combined · §75 `InterleavedSource`, classes taking turns · §77 an order is a view, a kept one a file of ids · §79 links of a chain, a split by name · §24 draws · §29 `Quantity` · §31
  `DifferenceSource` · §33 `FileSelection` · §34 grouped files · §26, §27, §63 a graph root's record entries, optional
  slots and view · §81 a contract is two blocks that hold names.
- Ids, parts, stores: §35 record ids · §82 a record's trail · §83 a run names itself · §41 a file under a named
  root · §40 a box's id · §47 `box_of` · §48 parts
  · §36 `DerivedStore` · §69 `SelectedRecordsSink`, a run that keeps records writes their ids · §43 a kept value is on disk when put · §45 `MadeFrom` · §49 tags.
- Runnables: §7 `@entrypoint` is the dispatch table · §8a the autograd flag · §28 a dataset run on workers · §32
  a workflow is planned before it runs · §70 a run writes a dataset in place · §76 a converter that mirrors folders · §78 a run leaves out what a step does not fit · §64 a run keeps its own status, a graph runs with its settings · §65 `RepeatSource`,
  an op's `role` · §66 library transforms registered as steps · §67 `PipelineFile`: a flow document on disk as one
  op, a setting read only by `!ref:`; a graph DRAWS its file's steps inside the step with the use's settings
  (`Model.read_only`: that file) and refuses every edit there — the pipeline is changed where it is kept
  (`tests/test_pipeline_file.py::TestItsInsideInAGraph`).
- Rust: §54 the crate follows the Python kernel, name by name and word by word · §55 a graph file, its ops built by
  confluid's registry · §56 the graph tools serve from Rust, the program a domain crate's · §57 a node is drawn
  from what its class declares · §58 a graph's model in Rust, kinds from categories and sockets from Rust types ·
  §59 cards, wires and op-list members edited in Rust · §60 a subgraph runs in Rust.
- Drawing: §38 a payload, then its colours · §42 `describe`, a view is a role · §44 a part of a picture, a mask's
  cells · §46 `Series` / `Scatter` / `Table`, summaries.

## Rules

### Scope

- **Modality-neutral:** an op, source or sink here makes sense for an image, a waveform AND a tabular dataset;
  otherwise it belongs in a domain package, which registers its items, formats and op families into the same
  registries. Only generic items, no native augmentation, no domain rendering.
- **Framework-neutral (§9):** `import recordstream` imports no ML framework (`tests/test_optional_torch.py`). Code
  that needs torch or keras sits behind its extra with a lazy import; a tensor is recognised with
  `_compat.is_torch_tensor` (`sys.modules`), never by importing. Helpers return numpy; only `ops.torch`,
  `batch_tensor`, the `outputs` builders and `loaders` are torch. Annotate with the real `MapStyle` class.
- A record is never called a sample; *sample* keeps its other meanings (a signal sample, a random draw).

### Record model

- **No container, no roles, no type field (§1):** key names carry meaning, a value's type is its class, metadata lives
  on the value (`_item_attrs` / dataclass fields) or as a plain key. Serialize only through `io.py` (`register_io` per
  exact type); an `NDArrayItem` subclass overriding `__reduce__` / `__setstate__` extends the base ones
  (`tests/test_items.py::TestPickle`).
- Inside a kernel read a payload with `item_data`; at a boundary that reads a configured key use `item_value` (a
  source may have wrapped the value in a `Label`). Resolve a `field=` entry with `resolve_item` / `resolve_entry`,
  never a find loop.
- **`Boxes` is pixel-only (§14):** half-open `[x0, y0, x1, y1]` on the `(H, W)` `canvas`; another coordinate system
  is a new item in its domain package. Every op that makes or re-frames a `Boxes` fills `canvas`, also for an empty
  target; the frame lookup stays `"image"`, then the first `Image`, else `None`
  (`tests/test_convert_to_mask.py::TestBoxesKnowTheirFrame`).
- **Frames (§37, `tests/test_frames.py`):** a step that resizes, crops or pads a raster writes its mapping with
  `frames.add_step`; a frame without a mapping is a `FrameError`, never a mapping guessed from two rasters' sizes.
- **Errors (`tests/test_exceptions.py`):** every exception defined here derives from `exceptions.RecordstreamError`
  AND the builtin it stands for; a private control-flow signal that never leaves its module
  (`draws._NoFingerprint`, `flow.trace._Breakpoint`) stays outside. The test walks the package, it lists none.

### Ops

- **Three shapes:** `Transform` + `@Op.kernel(ItemType)` for "every value of a type" (params drawn once per
  record); `Algorithm` for a new op that reads and writes named entries (§21); a bare library transform, as-is.
- **`Algorithm` (`tests/test_algorithm.py`):** settings are typed fields, inputs the arguments of `compute`, outputs
  its return value, named by `@returns(...)` (a tuple for several); never write `__init__`; outputs are read-only. `keys` pins an
  entry where the name or the type would find another. A setting the class does not declare is refused where the
  graph is loaded, never ignored. An input whose default entry another step writes has that entry's name (`CutScores`
  reads `predict`, what `ModelPredict` writes): found by type alone it would take the first `Boxes`, the truth.
- **A step whose entry names are settings** (`RenameField`, `PutField`, `StitchImages`, `ModelPredict`) says what it
  writes in a `produces` property (`tests/test_declared_entries.py`); it declares no read a source may not have said.
- **Libraries run as-is through `core.families._apply_op`**, never an adapter class. A new library is one
  `register_op_family(name, matcher, invoker)` with module-level functions (spawn workers re-register them) that
  match by MRO name without importing (`tests/test_op_families.py`).
- **Every composing op** (`Pipeline`, `RandomApply`, `Enable`, `Parallel`, `ConfigureOp`, `Derive`) applies its
  inner ops through `_apply_op`, never `op(record)`, and returns `Optional[Record]` (`tests/test_pipeline.py`).
- **A library transform is offered as an augmentation step by registering it, `ops/augmentations.py`**
  (`PICTURE_AUGMENTATIONS`, `confluid.register(cls, category="op", role="augment")`): the library's own class,
  never a wrapper. Only a transform that changes VALUES is listed (an `ImageOnlyTransform`): one that moves
  pixels leaves a `Boxes` entry behind, so it is an op of ours that moves both, never an entry of this list
  (`tests/test_picture_augmentations.py`).
- A geometry-changing albumentations or torchvision-v2 transform warns once per type when a `Boxes` sat out the call,
  classified by the library's own taxonomy, never by probing with boxes (that draws from the RNG); the v2 check reads
  a private module and fails open (`tests/test_op_families.py`).
- `cv2.setNumThreads(0)` fires on the first albumentations USE, never at import (`tests/test_fork_safety.py`). It
  and `ensure_materialized` guard different fork crashes; a forking consumer needs both.
- **Conversions convert only (§20):** `ToTensor` changes neither range, layout nor type — `Scale`, `ConvertMode`,
  `ToType` before it do, on the entries `ops.numpy.entries_to_change` picks (blank `field` = every `Image`, never a
  `Mask`); `Scale` gets no data-driven default. `ConvertToMask` writes an `int64 [H, W] Mask` as `mask`,
  has no `offset` / `mapping` / `dtype` knob (`FormulaOp`, `EncodeTarget`, `batch_tensor(dtype=)` do those) and
  refuses an RGB mask (`tests/test_scale_and_to_type.py`, `tests/test_convert_mode.py`,
  `tests/test_typed_target_ops.py::TestToTensor`, `tests/test_convert_to_mask.py`).
- The `ops.image` helpers (`value_to_image`, `normalize_to_uint8`, `array_histogram`, `draw_text`, …) are functions,
  not ops. `normalize_to_uint8` is the one quantizer. `array_histogram` passes explicit `np.linspace` edges, never
  `bins=<int>` (numpy 2.2 fails above 65 536 elements). matplotlib stays a lazy import.
- **`ConfigureOp` is the per-record-parameter op** (`tests/test_configure_op.py`); wiring between steps is step
  grammar, never an op. One step sets several parameters when `param` and `source` are lists of one length: a step
  applies its target, so two steps can never configure one op.

### Configuration surface

- **A knob a front end must set is a declared, defaulted, `Args:`-documented constructor parameter (§6)**, never an
  undeclared attribute; a derived value is declared too (`None` derives). `Enable` is the reference
  (`tests/test_enable.py::TestIntrospectionContract`). Every node-facing class documents each `__init__` param on
  one line of an `Args:` block; an `Algorithm`'s inputs have it in `compute`'s `Args:` (`tests/test_node_docs.py`).
- **Every `@configurable` here builds as `Cls()`**, stricter than the workspace rule: an op validates in `__call__`,
  a view source in a cached property, storage in `.open()` (`tests/test_lazy_construction.py`).
- A `source:` slot holding a deferred marker (`_partial_: true`, a hand-built `PartialClass`) raises with guidance
  and is never flowed; the free functions (`project`, `dataset_uri`, `LabelMap.encode`) and the `ops:` list do flow
  one (`tests/test_view_sources_deferred.py`).
- A pipeline config round-trips through confluid YAML and gives identical output after loading.

### Discovery

- **Categories name a role (§25, `tests/test_categories.py`):** `engine`, `source` (view sources included), `op`
  (every canvas op; a palette is a positive allowlist, so an untagged op vanishes), `sink` (storage sinks only,
  never a predictions sink), `value`, `contract`, `view` (a drawing view; never in a canvas's palette), `summary`. A
  YAML-only class gets none (`FilterOp`, `WrappedOp`, `LabelMap`, the storage sources, the draws,
  `RecordSequence`). Every op also gets a `group=`.
- **`__all__` is load-bearing in `sources`, `core` and `flow`:** `scan_module` finds nothing in a package
  `__init__`, so a missing name drops from the palette. A new source = one module + a re-export + an `__all__`
  entry. One entry point per package; a new `ops.*` or `storage.*` module, and a module holding views, summaries or
  `Quantity`, gets its own (`pyproject.toml`), then `aisland setup`.
- Generators write the SUBMODULE `!class:` path (`recordstream.core.stream.Stream`). Never pin `__module__` back; it
  breaks `confluid.registry.key_for` and `inspect.getsource` (§11, §12).

### Execution

- **One kernel, `flow.execute.run_steps_multi` (§3, `tests/test_typed_flow.py`):** an `ops:` list compiles to
  positional steps. Fan-out, fan-in and cross-step values are step grammar (`from:` / `merge_from:` / `bind:`),
  never ops; `from:` names an earlier step. The linear fast path must match the general path. A branchy graph has
  no flat spelling (`to_stream()` raises). Never reintroduce a lowering pass or a context/cell plane.
- **What kind of op it is, is its base class, never a class attribute the engine or a host looks for**
  (`tests/test_filter_expand_transforms.py`). An op that makes several records of one is an `ExpandTransform`: its
  `expand(record)` answers them, its `expands` whether it does — per instance where its settings decide (`Subgraph`,
  a model stage read `per` sample) — and a stand-in for an op (the tracer's probe) is asked as the op it names as
  `__wrapped__`. It forks the remaining steps per child, depth-first; the pipeline is then iterable-only and
  `run_steps` raises rather than drop siblings (`tests/test_typed_flow.py::TestExpandingSteps`). An op that keeps
  or drops a record and changes none is a `FilterTransform` (its `keep(record)`; `FilterOp` is one), which a host
  shows as filtering. An op that makes one record of several is a `JoinTransform` (its `stream(records)`): its
  pipeline is iterable-only and names its own records; an op that takes the whole stream and hands every record on is
  none, and keeps the length. The engine drops a `None` whatever op answers it
  (`tests/test_op_families.py::TestFilterDropRoutes`).
- **Layering (§12, `tests/test_module_layout.py`):** imports run one way inside `core/` and `flow/`; `flow.execute`
  imports `core.families` at module level, `core.stream` imports `flow` only inside function bodies. Private names
  re-exported by `core/__init__.py` stay out of `__all__`. Monkeypatch the module that USES a symbol.
- **Parallel routes (`tests/test_parallel.py`):** `Stream.parallel`, `FlowGraph.parallel`, the `Parallel` op and
  `DatasetProcessor` use the `spawn` context, so every op pickles. The first three read at most `window × workers`
  source records ahead and drop each result once yielded. A worker gets its ops ONCE, from the pool's `initializer`
  (`flow.execute._start_graph_worker`); a submit carries the record alone (§28). A stateful op then gives other
  values than one process: say so wherever workers are offered, and keep a consumer's default at one worker.
- **`Tracer` (§22, `tests/test_trace.py`) is a probe around the SAME kernel:** when the kernel touches an op in a
  new way, extend the probe, never special-case the tracer in the kernel. Its constructor stores only; snapshots
  are references; `rerun_from` rebuilds through the constructor; `check()` raises a located `ChainContractError`
  before any node runs. Its picture (`flow/picture.py`, `tests/test_trace_picture.py`) asks `describe.raster_of`
  and draws through `ImageView` and `Raster.outlined` — never a second raster rule or renderer of its own.
- **`Subgraph` (§23, `tests/test_subgraph.py`, `tests/test_trace_subgraph.py`):** the inside runs on the same
  kernel, never flattened, never on its own executor. An expanding inner op makes it expand (it is an
  `ExpandTransform`, its `expands` read off the inner ops); a subclass needing one record back says `ONE_RECORD`,
  calls `run_one` and refuses one. The parameter is `result`, never `outputs` (confluid broadcasts a document's `outputs:`); `consumes` / `produces` /
  `flags` are derived on the lineage of `result`.
  Every structural mistake the record lists is refused before the first record, naming the outer step and
  `file:line:col`. Inner nodes are `<step>/<inner>`, so a step name holds no `/`. Reuse is by copy, never YAML
  anchors or `!ref:`. Never import `subgraph.py` from `parse.py` or `core`; duck-type on `FLOW_SUBGRAPH`.
- **Compute backends (§50, `tests/test_compute.py`, [`docs/compute.md`](docs/compute.md)):** a numeric function
  with several implementations is a `compute.kernel`, its first the reference on `cpu`; every implementation takes
  and returns host memory. Never a second op class per framework, a backend named by a kernel's caller, or an op
  parameter that picks one: a track is step grammar (`compute:`) or `$RECORDSTREAM_COMPUTE`, the nearest replacing
  the others whole. A backend that cannot run a call is passed over; an input is never narrowed to fit one.
  `measured` reads only the table `recordstream compute calibrate` wrote. A framework is imported inside an
  implementation or a probe; a package's kernels come by the entry-point group `recordstream.kernels`.
- **A graph's settings file (§52, `flow/settings.py`, `tests/test_flow_settings.py`, [`docs/settings.md`](docs/settings.md)):**
  the values a person changed live in `<graph>.settings.yaml`, and the graph NAMES that file in its own last line,
  `include: <graph>.settings.yaml` (§71: `include_settings`, `included_settings`, `write_settings`) — nothing finds a
  settings file by its name; a file kept elsewhere is named to `load_graph(graph, settings)` and laid over held
  (`composed`) — no second precedence rule, no new spelling. A line that names none of the graph's settings is refused at its `file:line:col` (`read_settings`),
  never left to confluid's warn-and-ignore. `setting_nodes` names a graph's nodes as `Tracer` does and builds
  nothing; a visual editor's own node list must equal it, so a change to the naming, to `WIRED_SLOTS` or to which
  parameters are typed changes both. `requires` (`GATE_PARAM`) is never a setting. The YAML text is patched in
  place (`flow/yamltext.py`), never dumped again.
- **A graph on one record (`flow/session.py`, `tests/test_flow_session.py`, [`docs/session.md`](docs/session.md)):**
  `describe_graph`, `run_graph`, `rerun_node`, `set_setting` are what a script or a tool calls; they hold no rule of
  their own. A run is a `Tracer`'s; a value for one run is a settings line laid over the file in memory
  (`load_graph(text=)`), never written and never set on a built op; `set_setting` loads the graph with the new line
  before it writes. Node names are `setting_nodes`'. Its eight edit functions (`set_param`, `add_step`,
  `remove_step`, `add_node`, `add_wire`, `remove_wire`, `move_member`, `rename_node`;
  `tests/test_flow_session_edits.py`) each open a `Graph`, make ONE of its edits, `write()` and answer
  `{node, files}` as plain JSON — no rule of their own, `Graph`'s errors unchanged.
- **What an app asks of the ops it ran (`folds.py`, `tests/test_folds.py`):** `folded(ops, records)` folds the
  numbers of every op that `Folds` (`produces` + `fold(rows)`) over the records the app keeps, running nothing;
  `kept_readers(ops)` names the ops reading their `truth` entry inside a `Derive`, which a truth edit does not rerun.
- **A pane over one box (§72, `flow/box.py`, `tests/test_flow_box.py`):** the graph states where the box goes,
  `app: box: {y: [low, high], x: [low, high]}`, and how far an identifying pane grows it,
  `app: grow: {step, max, named, refused}`. `box_fill` reads the block and `fill` writes the pairs into every node
  holding both names, a `Subgraph` step's nodes included (`flow_nodes`). `over_box` runs the box as drawn, then
  widens the band by `step` of its width about its centre up to `max`. It stops at the first run whose `named` entry
  is non-empty, at a truthy `refused`, or at an answer that is no map; with nothing named the answer is the as-drawn
  run's. `Pane(graph, settings)` is the same rule for a program that holds no app. An annotation app passes its own
  runner. No op attribute name is a rule here: a y pair no node takes is refused, and a graph stating no `app: box`
  is refused where it is opened.
- **A graph's model and its edits (`flow/document.py`, `tests/test_flow_graph.py`, `tests/test_flow_document_*.py`,
  [`docs/document.md`](docs/document.md)):** `Graph` holds the texts of a graph's files and the model derived from
  them. Every edit goes through `_commit`: derive the candidate, check it, refuse it unchanged when it gains a
  problem, then call the hooks (`_accepted`, `_members_shifted`, `_members_reordered`; `_renamed` after a rename)
  and replace the texts. The hooks do nothing here: no history, no saved baseline, no layout and no web import in
  this module (`TestNoEditorState`). An edit patches text through `flow/yamltext.py`, never dumps.
- **A node is drawn from what its class declares (§57, `tests/test_flow_document_declarations.py`):** its kind is
  its category or `node_kind`, a wired slot and an `@output` are typed by `sockets`. A class of this package that
  the drawing would guess for (`guesses`) fails the test: declare it, never widen the guessing. A category is also
  a palette's membership: a class kept out of palettes declares `node_kind`, never a category.
- **The MCP server (`mcp_server.py`, `tests/test_mcp_server.py`, [`docs/mcp.md`](docs/mcp.md)):** one tool per
  function of `flow/session.py`, with that function's arguments and answer and no rule of its own. A tool is wrapped
  by `_in_band`: what the function raises is answered as `{"error": <its words>}`. Every argument carries a
  `Field(description=…)`; an argument has ONE type (a union needs `anyOf`, which a strict client refuses — hence
  `record` and `file`). A run is kept in `RUNS` by id, the last `RUNS_KEPT`. The module is the only one that imports
  `liquifai.mcp` / `mcp`, and has no `from __future__ import annotations` (the SDK reads live annotations).
- **A short class name is looked up one entry point at a time** (`flow/classes.py::resolve_target`,
  `tests/test_short_name_lookup.py`): never `load_configurables()` on a document path, never skip an entry point
  because its module is in `sys.modules` (another thread may be half-way through importing it). The list of entry
  points still to import is kept once per process, in that module; a test that counts imports resets it.
- A pipeline's interface is the pass-through op `RecordContract`; its position is its role: no `role` knob (§15, §16).

### The model's step

- **`ModelPredict` (§51, `tests/test_ops_predict.py`):** `forward(batch, gradients=)` is the ONE place the model is
  called. `raw=` / `taps=` write the model's raw output and its inner modules' outputs, hooked once through
  `get_submodule` (no torch import); a tap whose module ran on part of a batch is refused — never a row guessed for
  a record. `model_frame=` writes the model's own `last_frames()`. Parameters are only ever appended.
- **The score cut is `CutScores`, a step after the model's (§39)**, never a `ModelPredict` setting: a setting of the
  model's step is part of everything that step writes (`::TestCutScoresKeepsTheBoxesThatScoreEnough`).
- What a model gives at a stage is an array item (`Embedding`, `FeatureMap`, `Logits`, `Probabilities`);
  `kind="embedding"` writes one vector per record, never a flatten of a feature map (`tests/test_items.py`).
- **Only what knows the model states an `Embedding`'s `space`**: `None` is "not stated", never a
  guess (`tests/test_items.py::TestWhatAModelGivesHasATypeOfItsOwn`).
- **Model boundary (§8b):** the `outputs` contracts are generic in the array type; detection has no builder;
  `RestorationOutput` is the one key `image`, with no `residual` key and no clamping in the builder.
  `DataSink.write(record)` and `PredictionsSink.write(prediction, metadata)` stay two protocols (`TASKS.md`).

### Projection and file formats

- `project` / `iter_key` / `first_value` take a source's cheap path through `SupportsProjection`, else its twin
  (`cheap_twin`, §61), and materialize a deferred source first. `num_classes`, `class_names` and `first_value` stay
  free functions, never `Stream` methods (`tests/test_projection.py`).
- **A chain answers cheaply, verified per record (§19, `::TestAChainWithOpsCanAnswerCheaply`):** `Stream.project`
  forwards to its source only when `ops` is empty; with ops it runs each op's `for_projection()` variant and
  re-runs the real chain for any record `formats.answers` says fell short. A placeholder is MARKED (`STAND_IN`) on
  the value, never removed; a cheap chain that raises counts as falling short; a dropped record is not re-run; no
  cheap path with workers, a `chunk_size` or a stream-level op.
- **An indexable source may offer a twin (§19, `::TestASourceCanOfferACheapTwin`):** the same records,
  order and count; a record falling short is read as `source[i]`. A `StandIn` is never an answer; an entry the full
  record lacks is `ABSENT`, never a missing key. A caller that must answer at once walks under
  `projection.full_read_budget(n)` (`::TestAFullReadBudget`).
- Every view source forwards a key-restricted walk through `project_indices`; never "simplify" it to a `list()` of
  the view (§18, `::TestTheViewSourcesForwardProjection`).
- `HuggingFaceSource.project` narrows with `select_columns`, never `select_columns([])` (zero rows); a narrowing
  failure falls back to the full walk (`tests/test_huggingface_source.py::TestProjectionNarrowsTheDataset`).
- `scan_file` never falls back to `read`, and a format that cannot answer cheaply does not implement `scan` (§17,
  `tests/test_formats.py::TestScanningAFileWithoutDecodingIt`).
- **A format is ONE object; what it may do beyond reading is a declared protocol (§74):** `ScansFiles`, `WritesFiles`
  (`write` + `written_last`), `WritesAnnotations`, `NamesEntries` (`entries`, read by `ReadFile.match_entries`, which
  declares no `produces`), each asked with `isinstance`, never a method found by `getattr`;
  `scan_stands_in` stays an optional attribute outside `ScansFiles`
  (`tests/test_formats.py::TestTheOptionalPartsAreDeclared`).

### Sources

- **`FilesSource`** takes a `files` list OR `root` + `pattern` (both is refused). The pattern is the scope control:
  no `<group>_filter` knob. Directories and dotfiles are never listed; an empty match raises; listing is lazy.
  `source[i]` re-lists a `root` folder per access and `paths()` is the one-listing answer — never cache the folder
  listing to make the index fast (`tests/test_files_source_root.py`, `tests/test_files_source_formats.py`).
- **Every source that lists a folder, here or in a domain package, lists through `sources.files.glob_files`**
  (`**/<glob>` when it walks the folders below): never a hidden name at any depth, never into a linked folder; never
  an `os.walk` or `rglob` of its own (`tests/test_files_source_root.py`).
- **`FileSelection` is the way a run limits a dataset's files (§33, `tests/test_file_selection.py`):** a domain
  runnable takes the selection (or its `select(sets)` pairs), never a limit knob of its own.
- **Grouped files (§34, `tests/test_grouped_files.py`):** the count behind `pick: next` is a `spawn`-context
  `multiprocessing.Array` handed to a worker only when it is started — never a count kept in the object or an epoch
  read from a trainer. `GroupedFilesSink` copies, never moves. The pick lives once, in `_PickOfGroup`.
- **`RepeatSource` (§65, `tests/test_repeat_source.py`)** reads an indexable source `times` times over; the first
  time's records keep their ids, a record of time `k` is `<id>~<k>` — it writes its own `record_ids()`, since a
  repeated place must not repeat an id — and a record read again carries `copy` (the time, from 1), which an op
  seeded from the record adds to its seed so each copy is drawn on its own. AN OP MAY SAY WHAT KIND OF STEP IT IS: `@configurable(category="op",
  role="preprocess"|"augment")` — `preprocess` for an op that makes every record alike (a resize), `augment`
  for one that draws at random per record. The mark changes nothing in how the op runs; a host lists the ops of a
  role from the registry (`get_registry().list_classes(category="op", role=...)`).
- **`FilterSource` (§61, `tests/test_filter_source.py`)** keeps records by ONE entry, decided once from the source's
  projection; a value no record holds is refused, never an empty dataset. A domain's own filter setting on a source
  (a class, "annotated only") is this source over it, never a knob of the domain source. The records WITHOUT an
  entry are the whole less the ones `drop_missing` keeps (`DifferenceSource` by record id), never a setting of
  their own (`::TestTheRecordsWithoutTheEntry`).
- **`WhereSource` (§68, `tests/test_where_source.py`)** keeps records by conditions on several entries — `{entry,
  is|matches|present}` combined by `all`, `any`, `not` — decided once from the projection of the entries named, refused as
  `FilterSource` refuses (a value no record holds, a pattern none matches, conditions keeping none) and where a
  condition is written wrong (`where.all[1]: …`; `check()` with no record read). A selection of several entries is
  this tree, never filters stacked; `FilterSource` stays the one-entry case. `KeepWhere` (`ops/keep_where.py`,
  `tests/test_keep_where.py`) asks the same tree of a running pipeline's records: one reader of it
  (`where.checked`, `where.meets`), never a second; over a cheap twin it decides on no entry the twin leaves open
  (`STAND_IN`, or not mentioned: the record is read in full). AN ITEM SAYS ITS OWN CLASSES (`summaries.HoldsClasses`,
  `tests/test_classes_of_an_item.py`): never an item of a package named here.
- **`InterleavedSource` (§75, `tests/test_interleaved_source.py`)** lists EVERY record of a source, its classes taking
  turns `per_class` records at a time (class ids ascending, told by `is_class_id`, then names by text; a record of
  several classes once, at its first turn; one of none last), decided once from the projection of `key` and then
  kept. A row keeps its source's id, so what is kept by id is the source record's; a key no record holds a class in
  is refused.
- **An order is a view of EVERY record (§77, `tests/test_random_order_source.py`, `tests/test_ordered_source.py`):** a
  source that lists all its source's records in another order derives from `ReorderedSource` and is a link of a chain.
  An order that must not move is `OrderedSource` over a JSON file of ids (`rest: left_out`: a selection kept so), never
  ids in a graph's text (confluid fills in `$NAME`). An order stands after a split by place, per part; a split by name
  keeps the order of its source.
- **A source a person may chain is registered `role="chain"` (§79, `tests/test_chain_sources.py`)** and reads one
  `source`. ITS KIND IS ITS BASE CLASS: `KeptSource` hands on the same records, fewer or reordered; any other link makes
  records — never a `kind=` beside it, never a third kind.
- **A split by name (§79, `tests/test_dataset_split_by_name.py`):** the part comes from the seed and the name of the
  record a record was CUT FROM (`whole_ids`), so nothing below the split moves a record; `exact_share` holds on to the
  share instead. The number goes by the record's KEY (`WholeId.key`), never the folder the dataset lies in; pieces of
  one recording are one unit whichever of them name the `group`. The numbers never change: splits written before go by
  them. A source that cuts records answers
  `whole_ids()` beside `record_ids()`, from its listing — never an id taken apart at its `@`.
- **`DistinctSource` (`tests/test_distinct_source.py`)** keeps the first record of every value of `by`, all its entries
  together; an entry no record carries is refused, never one record kept.
- **`DifferenceSource` (§31, `tests/test_difference_source.py`)** compares ONE entry by a closed `compare`; a
  domain's notion of "the same record" is an entry a domain source writes, never a new `compare` spelling.
- **Draws (§24, `tests/test_draws.py`, `tests/test_draw_source.py`, `tests/test_remembered.py`):** the generator is
  the only judge — never restate its rules in a draw, filter whole draws, catch a `DrawSpecError` as "no room" or
  reorder draws silently. A rule a generator checks only in `compute()` needs a `check()`. Only a `Repeat` adds
  elements. A rebuilt object is checked once (`checked_on_construction` only where the constructor runs `check()`).
  A `Choice` asks only about the value it picks. `remembered` goes only on a method reading nothing but the
  object's fields and its arguments. `DrawSource`'s settings file is `confluid.dump(settings, qualified=True)`.
- **An EXAMPLE is a source registered `@configurable(category="source", role="example")`** (`sources/example.py`,
  `tests/test_example_picture.py`): ONE small record of round numbers, built anew on each read, that a host runs a
  step on to show what it does. Here `ExamplePicture` (a picture and its boxes); a domain package ships its own kind.
- **A number with its unit:** a `Grid`'s numbers carry the unit IN the value (`low: 1MHz`), read by
  `parse_quantity`; the units are a closed `Unit` Literal. A graph setting takes one through a `Quantity` node
  (§29, `tests/test_quantity.py`) — never a unit reading inside a step, a confluid spelling or a builder function.
- **A source declares its entries with `produces` (§26):** a class attribute when fixed, else a property answered
  from the current settings that never loads data. `HuggingFaceSource.produces` keeps `image` / `class` and reads
  metadata columns from `described_columns` (`tests/test_huggingface_source.py`).
- **Graph contracts (`tests/test_graph_contract.py`):** a `GraphContract` record entry is wired by the key it is
  read from (§26). What a graph gives stays REQUIRED; a slot the host has its own answer for, and a record entry it
  can do without, is written `Optional[…]` (§27) — each checked like its required type when wired. Declare nothing
  optional without naming the host's answer. `RecordContract` gets no `optional`.
  The view a graph's records are drawn by is the slot `view`, optional as it stands (§63): the host hands it to
  `views_of` as `own`, whose order is the host's answer where it wires none or it draws no record. A drawing view's
  card offers a `View` (`View.sockets`); the contract takes no view setting of its own.
- **A contract is written as `takes` / `gives` (§81, `sides.py`, `tests/test_graph_sides.py`):** the blocks hold names,
  never a `!ref:` or an object. A graph's contract is found by `contract_of` / `contract_in`, never by a loop of a
  reader's own, and fed by `with_stream`. The contract's `inputs`, `outputs`, `records`, … are
  properties worked out from the two blocks, never written. An axis word of a domain is
  registered (`register_axis`), never named here. An editor's two cards are `flow/side_cards.py`'s, and an edit of them
  writes names into the blocks (`tests/test_flow_document_sides.py`).
- Fork safety: `ensure_materialized` reads one whole record in the parent (`len()` is not enough);
  `prepare_record_dataset` composes it with `ensure_record_dataset` (`tests/test_record_source.py`).

### Identity: datasets, records, parts

- **Dataset identity (§13, `tests/test_dataset_uri.py`):** `dataset_uri` is the canonical handle, `dataset_url` a
  link for a person or `None`; both read stored config only. The free functions follow `.source`; a wrapper never
  decorates the URI; `ConcatSource` answers `None`. The name a dataset is KEPT under is `dataset_id(source)` (§49);
  it changes no record id — never give `FilesSource` a `dataset_uri` for it.
- **Record ids (§35, `tests/test_record_id.py`):** `<dataset>#<key>`, the key from `record_keys()` else the place
  in the ROOT source. A new view exposes `indices` and writes no id code. The id rides as the plain entry
  `record_id` (`IdentifiedSource`), a parent's as `parent_id`; an id is never parsed and never computed from a
  record's content — the one exception a `$NAME#path` id (§41), read back to its file by `rooted_path` alone. A
  record made from others carries its whole trail as `lineage` (§82): written by `derive()` alone (`by=` what made
  it, `also=` the other parents, `place=` where it lies in the parent, by axis words), never by a step of its own;
  read it with `lineage_of`. A file made elsewhere declares it in the file, else in its hidden sidecar: every op
  that reads a file into a record hands it back through `with_declared_lineage`. A source reading another definition of a dataset answers that dataset's ids, and a
  `DrawSource` is named by what draws its records — never `#<n>`, which every unnamed source shares.
- **A file under a named root is `$NAME#<path under the root>` (§41)** whichever source lists it: a source that
  names records by file asks `rooted_ids`. The id holds the variable's NAME, never its value or an absolute path.
- **A box is `<record id>@<entry>.<place>` (§40, §47):** written by `box_region`, read by `split_box_region` and
  `box_of(record)`, nowhere else — never an f-string or `rpartition`. `BoxesToRecords` is the one-record-per-box step;
  a box's one-row `Boxes` is cut by `box_rows` alone (`tests/test_structure_ops.py`).
- **One reader per question:** records by id are `PickedSource` (`tests/test_picked_source.py`), in the source's order
  unless `as_listed`; a record made from
  another is read again by `read_record` (`tests/test_read_record.py`); the listed record an id comes from is
  `listed_root`. Never a loop or a match of a consumer's own.
- **A record's parts are made by the graph their set's TYPE names (§48, `tests/test_parts.py`):** `part_graph` /
  `part_graph_reads` on the type, run by `part_records` / `parts_of`. Never a rule of a box, a region or a burst in
  a reader, and never a list of part graphs kept anywhere.
- **Tags (§49, `tests/test_tags.py`, `tests/test_tagged_source.py`):** one store by id (`storage/tags.py`); a
  change is one line ADDED to `<folder>/<machine>.jsonl`, never a file rewritten or a cache kept past another
  writer. No default folder; programs sharing tags name `SHARED_FOLDER`. `TaggedSource` gives a record its OWN tags
  and refuses a source whose ids are places.

### Batching and labels

- **Two collates, `"record"` (default) and `"list"`, differing only in stacking (`tests/test_batch.py`):** every
  read-back helper accepts both and does no task shaping; a stack failure names the key, the shapes and the
  `"list"` way out. Only shape-generic, parameter-free collates register: a task's batch shape is a callable passed
  to `collate_fn=` / `transform=`. Only `batch_tensor` is torch; `dtype` / `device` are the caller's parameters.
- Import keras THROUGH `recordstream.keras` (it sets `KERAS_BACKEND`). `RecordSequence` stays out of the package root,
  is not `@configurable`, and computes its row order lazily (§10, `tests/test_keras_sequence.py`, task-free).
- `recordstream.loaders` is torch-only and not root-exported; `loader_slots` refuses `shuffle` as a shared kwarg and
  `persistent_workers=True` with zero workers (`tests/test_loaders.py`).
- **Labels (`tests/test_labels.py`):** `is_class_id` is the one "id or name?" rule and `bool` is not an id;
  `LabelMap.to_ids` passes ids through; a `LabelMap` is fitted once at train time, then pinned. Say `class_names` (a
  declared `Stream` slot, read with `class_names(*sources)`), never `label_names`. No scikit-learn. `class_counts` /
  `inverse_frequency_weights` take already-walked targets, return numpy and ignore out-of-range ids.

### Runnables and workflows

- A merged runnable's `run()` dispatches through `run_entrypoint(self, self.task)`, never a hand-written dict (§7,
  `tests/test_entrypoint.py`). The autograd flag `__needs_autograd__` and its one reader, which fails open, change
  together or not at all (§8a).
- `run` is the CLI's default command and stays: `RunConfig` and consuming projects spawn `recordstream run`
  (`tests/test_cli_default_command.py`). A runner builds the bound node with `cli.materialize_runnable()`, never a
  bare `flow()` (`tests/test_cli_materialize.py`).
- **`DatasetProcessor` on workers (§28, `tests/test_processing_workers.py`, `tests/test_resources.py`):** each
  record's INDEX goes to a spawn worker; the sink stays in the running process, fed in index order; `workers: 1` is
  the untouched sequential route. What cannot run so is refused before the first record. The count is enforced by when
  records are handed out (`resources.WorkerGovernor`), never by resizing the pool.
- **A slice is `source[start:stop]`** through one `RangeSource` over a COPY of the stream — never records skipped
  after building them. `start: resume` reads the sink's `resume_index()` when the run starts
  (`tests/test_processing_start.py`, `tests/test_processing_stop.py`, `tests/test_processing_resume.py`).
- **A run names itself and a dataset sink keeps it (§83, `recordstream/runs.py`, `tests/test_runs.py`):** a run is
  `started()` once — by `recordstream run`, else by a `DatasetProcessor` with none running — and is `current_run()`
  where it was started (a context variable, never the process's environment); a process it starts is handed its id
  as `$RECORDSTREAM_RUN` by what starts it (a pool's initializer, `RunConfig`'s environment). The processor asks a
  `DatasetStorage` sink to `keep_run` (its manifest in `run_folder()`, read near a file it wrote by
  `manifest_near`), and beside it the complete config of what the run runs (`started(runs=)`, `<run>/config.yaml`,
  confluid's dump, roots as `$NAME`); a sink that keeps a record's entries writes each through `as_written`. The
  processor names no folder and no step is written without the run's id.
- **What a run changes on disk is the sink's to say:** `planned_changes()`, put in `Plan.actions` by
  `DatasetProcessor.plan()`; the processor knows no sink's folders. A sink whose `open()` replaces what it holds
  answers one `delete …` line per thing gone, on the same condition `open()` reads
  (`tests/test_processing_plan_sink.py`, `tests/test_storage_planned_changes.py`).
- **A run is stopped by a question, never by an error:** `ProgressReporting.set_stop_request`, asked after each
  record. Never stop a run through the progress callback — `_report_progress` swallows what it raises, on purpose.
  `stop=` (an index) is another thing (`tests/test_stop_request.py`).
- **Low memory pauses a run on workers, never stops it (§28):** the run tells its caller
  (`ProgressReporting.set_pause_listener`) and asks it which reserve to keep (`set_reserve_request`), and an
  answer only lowers the machine's own. How far a caller lowers it is the caller's rule: no factor or floor of
  it here. A paused run still asks the stop question (`tests/test_processing_workers.py::TestTheMemoryGuard`).
  `recordstream run` in a terminal is one such caller (`recordstream/terminal.py`: Enter halves the reserve of a
  paused run; only a terminal's input is read; the pause carries `resume`, the `how` of `set_reserve_request` —
  `tests/test_terminal_resume.py`).
- **A run leaves out what a step does not fit, and says so (§78, `left_out.py`):** a step that raises `ValueError` or
  `KeyError`, or makes nothing of a record no filter dropped, ends that branch alone; any other error stops the run,
  and so does a run nothing fits (`NothingFits`). Only `DatasetProcessor` hands the kernel an `Account`, as an
  argument — never a global: an op that runs a graph of its own catches its refusals itself. An op never gets a
  setting that skips a refused record. `RunStatus` keeps the list beside its status file
  (`tests/test_left_out.py`, `tests/test_processing_left_out.py`, `tests/test_run_status_left_out.py`).
- **`ConvertFiles` owns only the folder layout and which files a re-run converts (§76, `tests/test_convert.py`):** the
  registry reads, the format named `to` writes (a `WritesFiles`; no default). A re-run skips by the time of the writer's
  `written_last(stem)` against the LISTED file's. Never a case for one format or one domain's entry here: what a format's
  `read` adds and its file must not hold is left out by that format's `write`.
- **A workflow is planned before it runs (§32, `tests/test_workflow_steps.py`, `tests/test_cli_dry_run.py`):**
  `plan() -> Plan` is JSON-safe; every step's checks are made before the first step runs (except
  `checked_first: false`); a dry run changes nothing and exits 1 exactly when a real run would stop. `RunConfig`
  runs and plans `config` in its own process, never in-process, and never replaces a variable the machine sets.
  Never add a loop or template step. `ReplaceFolder` keeps the refusals §32 lists.
- **A run writes a dataset in place (§70, `tests/test_in_place_runs.py`):** `CloneFolder` clones before the run and
  refuses — never deletes — a folder it did not make; a sink in a clone replaces a file (`storage.base.replaced`),
  never writes into one; whether a record is done is its own check's to say (`DoneCheck`), independent of the sink, asked by the `SkipDone` node.
- **A run's status is the run's own file (§64, `tests/test_run_status.py`):** `RunStatus` writes it — `running`,
  then `success`, `failed` or `stopped` — and re-raises what its step raises; it never judges a run by what the
  sink's folder holds. A reader asks `run_status`, the one place a `running` whose process is gone becomes
  `interrupted`; a reader never checks a process itself. A step that waits for the machine is `paused` in the
  file — what the step told its listener, as told — only while it waits. Steps are counted apart through `Sequence`'s step listener,
  never through the progress callback (`tests/test_workflow.py` pins what that forwards).
- **`recordstream run` runs a graph as confluid reads the file (§71, `tests/test_cli_settings.py`):** its settings
  come by the graph's own `include:` line; the command lays nothing over it by a file's name.

### Storage and derived values

- Every backend implements `DataSource` / `DataSink` (`storage/base.py`); a new sink ships its matching source in the
  same change. The layout is `typedrecord-v1` with no legacy read path: an old store raises via
  `require_record_format`. A metadata scan never loads an array; `SupportsMetadataScan` is structural.
- **What a sink writes is its type:** every `category="sink"` class is exactly ONE of `DatasetStorage`,
  `AnnotationStorage`, `ReportStorage`, `FileStorage`, `ToolOutputStorage` (`storage/base.py`); a host asks
  `issubclass(sink, DatasetStorage)`, never a sink's settings. A new sink picks its type in the same change; sources
  stay a plain `Storage` (`tests/test_sink_kinds.py`, [`docs/storage.md`](docs/storage.md)).
- **A sink that reads some entries only says so: `DatasetStorage.reads`** — and `DatasetProcessor` hands it the
  records walked for them, in the running process, never built in full or on workers; under steps that only filter
  (`FilterTransform`) a record keeps its source's id there. `SelectedRecordsSink` (§69,
  `tests/test_selected_records.py`) reads `record_id` and writes the kept ids and the source they name — less the filters in it,
  which change no id and may keep others when read anew —, never a record;
  `SelectedRecordsSource` reads it back through `PickedSource`, a split's parts as a folder each — in the order written
  only where the sink was told it is the result (`ordered`); a folder without ids is read by its `otherwise`, refused
  where none is named.
- **A sink that writes only what changed says so: `DatasetStorage.as_read`,** the entry `KeepAsRead` keeps the
  record as read under; what changed is `as_read_changes` alone — an entry that is another object, or gone — never a
  comparison of values or a rule of the sink's own (`tests/test_structure_ops.py::TestKeepAsRead`).
- **A dataset sink says what reads its folder back:** `DatasetStorage.read_by`, the dotted name of the class a graph
  builds to read it — a source, or the format a file source reads it through. A host handed a folder a sink wrote
  asks the sink's class, never a person and never a table of its own. A new `DatasetStorage` sink names its reader
  in the same change (`::test_every_dataset_sink_here_says_what_reads_its_folder_back`).
- Array sinks convert through `to_numpy`; zarr uses `create_array(..., overwrite=True)`, never `create_dataset`.
  `read_record_group(group, mapped=…)` is the one HDF5 row decoder; `HDF5Source` maps its file ONCE and an
  uncompressed payload is a read-only view of it, never one mapping per payload (each holds a file descriptor)
  (§62, `tests/test_typed_storage.py`).
- **`DerivedStore` and `Derive` (§36, §43, §45, `tests/test_derived_store.py`):** values are kept by producer, output
  name and record id, with no default root. The producer is `producer_hash(ops, files)` — never a file's time or a
  record's content; one that cannot be dumped is refused; the files its text names are `named_files`. A value is on
  disk when `put` returns. `Derive` asks its ops what they are before EVERY record (`confluid.dump_key`), so an op
  whose settings change after it is built must be `@configurable`. Every record a `Derive` hands on carries
  `MADE_FROM`, an object, never a text; an op that makes records of a record builds them with `derive()`.

### Describing and drawing a record

Usage: [`docs/views.md`](docs/views.md). Say which "view" is meant: a view SOURCE shows part of a dataset
(`sources/`), a DRAWING view (`views.py`) one record.

- **A record is drawn in steps (§38, `tests/test_payloads.py`, `tests/test_views.py`):** a view answers a payload
  (`ImageView.render` → `Raster`), coloured afterwards (`Raster.rgb`), its masks tinted (`Raster.tinted`), its boxes
  outlined (`Raster.outlined`). A view's `render` never applies a colormap or a range: the view STATES the colormap its planes are
  meant for (`View.colormap`) and the reader colours with it (`rgb(view.colormap)`); a reader that tints or outlines
  calls these — never a palette, a blend or a box-to-cell reading of its own.
- **A schematic is drawn from the payload, never from the record (`views.schematic_svg`, `tests/test_schematic.py`):**
  a frame is what the view's `Raster` spans (`Raster.extent`), a box is where its `Overlay.placed()` puts it, coloured
  by `Raster.box_colours`; frames share one scale per unit and say their spans (`span_text`). A host draws no frame
  or box of its own.
- **The pixels are the one renderer's:** `render(record).rgb(colormap)` is byte for byte `value_to_image(...)`,
  but for the three differences §38 names. Which way an array's planes run is asked in `describe.py` alone
  (`raster_size`, `raster_of`); a change to `ops.image._render_rgb`'s reading is a change to both
  (`tests/test_describe.py::TestWhichValuesHaveARaster`).
- **Describing reads no pixel**, and a dataset is described from ONE record (`describe` → `DatasetSpec`, §42):
  never a second record or a walk; an iterator is refused (`tests/test_describe.py`). What that record may lack is
  said by the GRAPH: an entry its contract gives as `Optional[<type>]` is a field as its type
  alone, read off the `WiredEntries` step `GraphContract.stream()` appends (`describe._contract_entries`) —
  never a parameter of `describe`, never a source's `produces` merged into a dataset that has records
  (`::TestWhatAGraphsContractDeclares`).
- **Where a set of boxes or a mask lies is one rule** (`describe_record`'s `frame` / `canvas`, §38, §44). A mask's
  cells are the raster's, taken nearest, never interpolated; its rows are the classes the WHOLE mask holds.
- **A part of a picture is the WHOLE picture resampled over it (§44):** never a crop resized, and a part of values
  keeps the whole plane's range. `ImageView.render` IS `held(record).render(...)`: one path, no cache inside the
  view — the caller keeps the `HeldPicture`.
- **Views and summaries are found by category (§42, §46, `tests/test_summaries.py`):** `category="view"` on a
  `View`, `category="summary"` on a `Summary`; `views_for` / `summaries_for` ask the registered classes. No
  `register_view`, no list kept anywhere. A summary reads through `projection.project` with the one entry it names,
  and leaves out a record without it: only an entry NO record holds is refused
  (`::TestARecordWithoutTheEntryIsLeftOut`) — unless the graph's contract declares it, which is then counted as
  none, a row of zeros per class the dataset names (`::TestAnEntryTheGraphsContractDeclares`).
- **What draws a record is `views_of`'s order (`tests/test_views.py::TestWhatDrawsARecord`,
  `::TestThePlotsOfARecord`):** the graph's own view when it draws the record, the record's picture, the view of the
  dataset a version reads when it draws the record, the `drawing` its item types declare, the first view offered. An
  item type declares its drawing and plots on itself (`drawing`, `plots`; a plot read beside the module that sets it,
  through `parts._defining` as `part_graph`); a program asks `views_of`, never an order or a plot list of its own.
- **What is no picture says what it is (§46):** `Series`, `Scatter` and `Table` are checked where they are built
  (`PayloadError`) and written by `payload_json` as ONE JSON form each. Never hand a reader bare arrays to tell
  apart by shape, never a second JSON form; a `Raster` has none.

### Python and Rust

- **The Rust crate follows the Python kernel (§54, [`docs/rust.md`](docs/rust.md)):** the step grammar (`from`,
  `merge_from`, `bind`, `outputs`), the rule of `resolve_entry` and every refusal Python words are the same in
  `rust/recordstream`, the message word for word (`error::repr` writes a name as Python's `repr()` does). A change
  to one of them here is a change to both, with the test of each side (`tests/test_typed_flow.py`,
  `rust/recordstream/tests/test_flow.rs`, which names its Python twin above each test).
- **Where the crate differs is listed, never silent:** the table "Where it differs from Python" of `docs/rust.md`.
  An op names the parameters it takes (`Op::set_param`) and the entries it reads and writes (`Op::consumes`,
  `Op::produces`, checked as `check_chain` checks them); a copy of a record shares its arrays and items.
- **A graph file is `Graph` (§55, `rust/recordstream/tests/test_graph.rs`):** its settings rules are
  `flow/settings.py`'s and its refusals `flow/session.py`'s, word for word; a change to either is a change to both.
  Each step's op is built by confluid's registry under the Python class's dotted name (`#[configurable(name = …,
  implements(recordstream::Op))]` in the op's crate) — never a name table in this crate. A `Stream` document's ops
  are its steps and every object at its top is built; an object beside a flow, and a contract anywhere, is read,
  never built. An edit checks what a contract declares (`contract.rs`), its kinds against the item types a domain
  crate registers (`register_item`).
- **A graph's model is `model.rs` (§58):** a node's kind is its class's confluid `category` — a Rust twin carries
  its Python class's — and its sockets the engine grammar's slots, else its slots' Rust types (a shared trait object
  is a socket); held to the `models` of the reference file. An edit is refused when the model gains a problem.
- **The graph tools are `mcp.rs` (§56):** their answers are the Python server's, held to
  `rust/recordstream/tests/references/mcp_answers.json`, which `tests/mcp_rust_references.py` writes
  (`python tests/mcp_rust_references.py`) and `tests/test_mcp_rust_references.py` keeps current. A change to
  `mcp_server.py`, `flow/session.py`, `flow/document.py` or `flow/trace.py` that changes an answer is a change to
  both: write the file again, then make the crate agree. An edit (`document.rs`) patches the text where it changes
  (`yamltext.rs`) and writes nothing until the edited graph loads; cards, wires and op-list members are
  `wiring.rs` (§59), a wire saved only when the edited model draws it. The crate serves from no program of its own: a
  domain crate's program names its op crates and calls `mcp::serve()`.
- **Where a pane's box goes is `boxfill.rs`** (`rust/recordstream/tests/test_boxfill.rs`): `box_fill` and `fill`
  are `flow/box.py`'s, the refusals word for word; a domain crate fills its pane through them, never by parameter
  names of its own. Nothing in the crate grows a box.
- The crate imports no Python and the package does not load it. It names no domain, like the package.
- Gates of a change under `rust/`, from `rust/`: `cargo fmt --all -- --check`, `cargo clippy --all-targets
  --all-features -- -D warnings`, `cargo test --all-features`, `cargo test`, `RUSTDOCFLAGS="-D warnings" cargo doc
  --no-deps --all-features`, and every `examples/*.rs`.

## Standing user rulings

- The layout is `typedrecord-v1` with no legacy read path. Only shape-generic, parameter-free collates register. A
  `source:` slot holding a deferred marker raises and is never flowed.
- An `Algorithm`'s input is found by its name, else — a required number or item — by its type, by ONE function for the
  run and every check (`matching.match_inputs`); an output named like an input replaces it. `ToTensor` converts only.
- `HuggingFaceSource.produces` keeps `image` / `class` whatever the dataset calls its columns.
- A graph root's slot the host answers itself, and a record entry a record may lack, is written `Optional[…]`.
- A `Grid`'s unit is in the value, never a `unit` knob; a graph takes one as a `Quantity`.
- No file here names a signal-domain project or a private bridge (`tests/test_no_private_names.py`).
- `DatasetProcessor`'s default is `workers: auto`, and `auto` never refuses a stream: one that cannot be built on
  workers is built in the running process, with the reason in the log; only a count that was asked for is refused
  (`tests/test_processing_workers.py`). A test that counts what is built in its own process says `workers=1`.
  `FileSelection` is the one place a run's files are limited. A group
  folder is one record, another file of it per epoch.
- A sink says what a run changes on disk; a run is stopped by a question; floors state what is tested — each release
  raises its workspace floors to the newest releases and runs the suite there, and a dependent's next release raises its
  `recordstream>=` the same way.
- A kept row carries the name of what it was made from; `read_record` is the one reader of a derived record.
- A record's parts are made by a graph of the project that owns the data, for any hierarchy; readers only include it.
  `listed_root` is the one spelling of an id's root. `ConfigureOp` sets several parameters in one step. Masks are tinted
  and boxes outlined on the payload.
- Tags are ONE store shared by every program; a dataset is kept under `dataset_id`; a `DrawSource` is named by what
  draws it; a worker gets its ops once.
- `measured` reads only the table `recordstream compute calibrate` wrote, never timings of a run.

## Working on it

- **Docs and release metadata** are held by `tests/test_docs_links.py`, `tests/test_no_private_names.py` and
  `tests/test_packaging.py`. README links to repo files are absolute GitHub URLs; `docs/*.md` keep relative links.
- **This project's own mypy config must be self-sufficient:** CI runs `mypy .` here with only
  `[[tool.mypy.overrides]]`, so every optional or lazily imported third party needs an entry there even when the
  workspace `mypy.ini` has one. Routine runs stay at the workspace root.
- **Asserting on a warning:** loggair is loguru, so `caplog` stays empty and `capfd` races the enqueued sink. Add a
  sink and call `logger.complete()`.
- **A test that pins a record id clears the root variables** (`tests/test_record_id.py::no_ambient_roots`).
- **The notebook runs with no workspace `.env`:** an unset `DATA_ROOT` falls back to the HF cache, a set-but-missing
  one raises. Reproduce by executing a copy outside the workspace.
- **Traps:** `ToTensor` emits a live CHW `torch.Tensor` as a PLAIN record value (an `NDArrayItem` cannot hold one).
  `FormulaOp`'s sandbox adds `amax` / `amin` / `mean` / `std` / `median`, function style. `Switch`'s knob is
  `select`. `HuggingFaceSource` yields `image` / `class` plus every other column (`metadata_features="*"`, the ONE
  sentinel; add no other magic string). A `flow:` step carrying `bind:` uses the plain-mapping `op:` form: confluid
  consumes a mapping under a `!class:` marker as addressed config.
