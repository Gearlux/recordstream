# recordstream — backlog

Open work for this project. Cross-cutting / multi-project initiatives live in the workspace root `TASKS.md`.
Completed items are not archived here — git history is the record.

## Bugs

- [ ] **`check_chain` reads a tuple `consumes` / `produces` as record-entry names** @bug — `check_chain`
  (`recordstream/ops/contract.py`) does `str(key)` on each element of the declaration, so for the tuple-of-types
  form (`consumes = (NDArrayItem,)`) the type object becomes the "key" and a one-op chain is refused for needing the
  entry `"<class 'recordstream.items.NDArrayItem'>"`. `Tracer.check` therefore marks such a node `unverifiable`, and
  a flag, gate or report it declares is not seen by the check. Done: a types-only declaration is checked by type or
  skipped by `check_chain` itself, with a test of a one-op chain; or every op here declares by name.
- [ ] **A `from:` / `merge_from:` inside a `!class:` marker is ignored at the top level of a built flow** @medium —
  `flow/subgraph.py::_refuse_swallowed_keys` (reading `__confluid_extra__`) covers a subgraph's inside only. A
  `FlowGraph` built by `confluid.load` whose step is `!class:… {…, from: grey}` reads the previous step instead,
  with only a warning; `FlowGraph.from_yaml` of the same `flow:` honours the key. Done: `parse_flow` applies the
  check to every live op, a test compares the two routes, and `docs/graph.md` states the rule for both.
- [ ] **A `bind:` mapping inside a `!class:` marker vanishes** @low — confluid reads a mapping under a marker as
  addressed configuration, so the op holds no `bind` and `__confluid_extra__` is empty; the step runs unbound and
  nothing here can refuse it. Needs confluid to record or refuse an addressed key that names nothing. Done: such a
  step is refused when the flow is parsed.
- [ ] **`copy.deepcopy` of an array item shares its attribute values** @low — `NDArrayItem` (`recordstream/items.py`)
  has no `__deepcopy__`, so numpy copies the array and `__array_finalize__` hands the attributes over by reference;
  the kernel's fan-out deep-copies a step result per branch (`recordstream/flow/execute.py`), so two branches share
  one `params` dict. Done: `__deepcopy__` deep-copies the `_item_attrs` values, pinned by a fan-out test where one
  branch edits `params`.
- [ ] **A torch-less install warns on every discovery scan** @low — with no `torch` extra,
  `confluid.registry.load_configurables` logs a WARNING that the entry point `recordstream-ops-torch` failed to
  import, on the supported default install. Decide the owner first: confluid demotes a missing optional import to
  `debug`, or `recordstream.ops.torch` imports without torch. Done: a clean install scans without a warning.

## Graphs and tracing

- [ ] **`FlowGraph.to_stream` refuses a chain spelled with `from:`** @low — `is_linear`
  (`recordstream/flow/execute.py`) answers False for any explicit `from:`, even when each names the step before.
  Done: `from_` equal to the previous step counts as linear (forks, merges and binds still refused), with a test.
- [ ] **`Tracer` keeps only the last branch of a 1→N expanding node** @low — `flow/trace.py::Tracer._visit` records
  one entry per node name, so `rerun_from` a node after an expanding one is refused. Done: entries keyed by branch
  path, when a consumer needs it.
- [ ] **A `bind:` / `merge_from:` failure is not attributed to a `Tracer` node** @low — the kernel resolves both
  before it calls the step's op (`flow/execute.py::_run_from`), so the error leaves `Tracer.run` with the node
  `not reached`. Done: the probe sees the step, and the node's status is `error`.
- [ ] **A `Subgraph` does not derive `reports`** @low — an outer op and an inner op reporting under one name are not
  refused by `check_chain`. Done: `reports` is derived like `flags` in `flow/subgraph.py`, or the reporters are
  passed down beside `raised`.
- [ ] **A subgraph held in another op's slot is opened only at the first record** @low —
  `Enable(ops=[Subgraph(…)])`, `RandomApply(op=…)`, `Pipeline(transforms=[…])`: a wrong `result` raises at the
  first record, naming no outer step. Done: `parse_flow` / `linear_steps` walk the composing ops' slots (`ops`,
  `op`, `transforms`) and refuse with a located message.
- [ ] **The `Tracer` does not descend into `Pipeline`, `Enable` or `RandomApply`** @low — such a step stays one
  node. Done when a consumer needs member nodes: a naming of members (`transforms[0]`) agreed with the editor.
- [ ] **Give `Stream`'s streamed route a graph shape** @low — a stream-level op sees the whole stream, so
  `Stream._iter_streamed` splits the chain at each one: a second iteration strategy. Done: a stream-level stage is
  a step kind of the one kernel.
- [ ] **"inputs" names two things** @low — `GraphContract.inputs` are a host's slots (worked out from `takes`); the `app: inputs:` block
  lists the settings a person tunes (`flow/settings.py`, `Declared`). Rename the block `app: settings:` so "inputs"
  means the contract's only, and fold `FLOW_SUBGRAPH` into `node_kind = "subgraph"` (two marks of one thing). Both
  touch every shipped graph and the Rust crate. Done: one word per meaning, the graphs and the Rust reader moved
  with it.
- [ ] **One graph folder for every host** @medium — annotaide, curaitor and rederai each write the same graph-folder
  methods (`shipped_graphs`, `graph_file`, `settings_file`, `run_settings`, `load_graph`) and four rules of "is this
  file a graph"; annotaide also edits the `include:` line itself (`_include_renamed`) and builds a hidden include
  wrapper (`_load_extending`) beside `include_settings` and `composed`. Done: one class in `recordstream.flow`
  (folder + shipped map → `graph_file`, `settings_file`, `run_settings`, `load`, `is_graph`, `rename`) the three
  workspaces hold, the include rename and the extending load in `flow/settings.py`.

## Parallel runs and compute

- [ ] **`workers: auto` and the memory guard for the other parallel routes** @medium — `Stream.parallel`,
  `FlowGraph.parallel` and the `Parallel` op run a fixed pool with no guard; only `DatasetProcessor` uses
  `recordstream.resources.WorkerGovernor` (§28). Done: the three routes govern their hand-outs the same way.
- [ ] **Compute backends: what the first slice left** @medium @performance — `recordstream.compute` (§50). Open:
  (1) a `Stream` has no `compute` setting, so an `ops:` list follows only the machine's track; (2) a graph's
  settings file cannot carry a step's track (`<step>.compute`) and no editor shows one; (3) a step's report in a
  host app does not name the backend its kernels ran on (`compute.usage()` has it); (4) no MCP tool for
  `compute status` / `calibrate`; (5) an expanding (1→N) step's op is not run on its step's track; (6) prefetching
  to a device.

## Model boundary

- [ ] **Decide whether `PredictionsSink` collapses into `DataSink`** @medium @refactor — two sink protocols:
  `storage.base.DataSink.write(record)` and `predictions.PredictionsSink.write(prediction, metadata)` (§8b). The
  alternative: the consuming runnable builds the record and writes through `DataSink`, and prediction sinks become
  `category="sink"` nodes. It touches the predict path of every consuming runnable. Decide; do not let the two blur.
- [ ] **An image-writing predictions sink** @medium — `recordstream/predictions.py` holds the protocol and
  `ClassificationPredictionsSink` only. Done: a generic sink writes each `RestorationOutput` to a PNG.
- [ ] **A torch-`Tensor`-subclass item base** @low @ml — array items are `np.ndarray` subclasses only. Done: a
  `TensorItem` base (attributes kept through `__torch_function__`) holds a torch payload as an item.
- [ ] **An inverse-transform path** @low @ml — `recordstream.transform.Transform` has no hook to project a result
  back (a prediction onto the stored record). Done: a designed hook with one op using it.

## API and discovery

- [ ] **`materialize_runnable` can shrink away** @low @refactor — `recordstream/cli.py::materialize_runnable` and
  the two `flow_mode="manual"` commands work around a liquifai defect its current floor no longer has. The
  matrainer, deltaid and distilaide CLIs call the same helper (pinned by their tests). Done: the commands use
  `flow_mode="auto"`, the helper and its callers go together.
- [ ] **`Stream.source`'s annotation is narrower than its contract** @low @refactor — annotated
  `Optional[Iterable[Any]]` while an indexable dataset is accepted, so `ensure_record_dataset` carries a `cast`. A
  bare `Protocol` in the union breaks `confluid.to_pydantic` for every `Stream`. Done: a spelling pydantic can
  schema, or an entry in confluid's opaque-type coercion, and the `cast` removed.
- [ ] **Decide whether callable resolution delegates to confluid** @low @refactor —
  `recordstream.discovery.resolve_callable` (`"module:qualname"`, `.py` files, `__main__`) overlaps confluid's
  module-path / `!ref:` grammar for plain importable functions. Its one caller outside `discovery.py` is
  `core/wrappers.py`. Done: one grammar resolves, or the reason for two is in `docs/architecture.md` §4.
- [ ] **Item types discovered through confluid** @low @tooling — item types register in the local `register_item`
  registry (`recordstream/items.py`). Done: they are `@configurable(category="itemtype")` and entry-pointed, so a
  discovery service lists them as socket types.

## Sources and storage

- [ ] **S3 storage backend** @feature — a `DataSource` / `DataSink` pair for S3 beside HDF5, Zarr and Directory.
- [ ] **Stratified splits** @feature — per-class balanced train/val/test on `DatasetSplit` (`sources/split.py`).
- [ ] **K-fold cross-validation** @feature — a `KFoldSplit` companion yielding fold views.
- [ ] **Grouped splits** @feature — a `group_by` metadata key on `DatasetSplit`, so records of one group never
  fall on both sides.
- [ ] **Split manifests** @low @feature — export the train/val index lists and seed as a Confluid artifact.
- [ ] **Auto-split when `val_set` is missing** @low — an implicit fraction split when only `train_set` is wired;
  deferred in favour of explicit YAML.

## Drawing

- [ ] **Not drawn on a picture: a mask of several planes, uneven mask rows, cells centred on their positions**
  @low — `ImageView` (§44) draws a mask of one plane, its rows even, its cells starting at their positions. Add one
  to the view when a second consumer needs it.
- [ ] **`views_of` works out the plots on every call** @small @perf — a plot file read costs about 1.8 ms a plot, paid
  by a reader that wants only the drawing; and a missing plot file raises `ViewError`, which costs the record its
  drawing. Make the plots lazy or optional, and cache the plot reads by (path, mtime). Done: `views_of(...).drawing`
  reads no plot file, and a missing plot file leaves the drawing.
- [ ] **`DrawView` at a recording's own size peaks at about 1.62 GB** @low @perf — at 1e7 samples (the picture itself
  30 MB) on the embedding fallback path. Add a cap or a refusal if a long-recording source lands there. Done: a
  recording of 1e7 samples is drawn within a stated bound, or refused in words.

## Tests

- [ ] **The image-array helpers have no test** @small @tests — `select_channel`, `array_histogram`,
  `confusion_matrix_payload` and `draw_text` (`recordstream/ops/image.py`) are named in no test, so
  `array_histogram`'s explicit bin edges (numpy 2.2 fails on `bins=<int>` above 65 536 elements) are pinned
  nowhere. Done: a test per helper, one with an array above that size.
- [ ] **The category pins leave out the `value`, `contract`, `source` and `formats` classes** @low @tests —
  `tests/test_categories.py` pins no `value` class (`ClassNamesOutput`, `ClassNamesScan`, `RandomNumber`), no
  `contract` class (`GraphContract`), no `FilesSource` / `MetadataFilterSource` source tag and no `formats` group
  (`ReadFile`). Done: dropping one of those tags fails a test.
