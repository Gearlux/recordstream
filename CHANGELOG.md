# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versioning is
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **A record made from others carries its whole trail.** `derive()` writes `lineage`, a `Lineage` of `LineageStep`s:
  each record made, the records it was made of, the region and what made it (`by=`), oldest first, so a record cut
  from a cut record still names the record it began as. A record made of several names the others in `also=`.
  `BoxesToRecords` names itself. Every storage keeps the entry ([docs/sources.md](docs/sources.md)).
- **A run names itself, and a dataset sink keeps it beside what it wrote.** `recordstream run` and a
  `DatasetProcessor` run in a run (`recordstream.runs`): its id names every step of a trail made in it, on workers
  too. `DirectorySink`, `HDF5Sink` and `ZarrGroupSink` keep its manifest beside what they wrote, in `.recordstream/runs/<run>.yaml` — the
  config, the keys typed, how it ended, the records written and the packages it ran on with their commits, and
  beside it `<run>/config.yaml`, the complete config the run ran (every setting, defaults included, roots as
  `$NAME`) — and add a `written` step to each record's trail; `lineage_of(record)` reads it ([docs/storage.md](docs/storage.md#the-runs-that-wrote-a-dataset)).
  A file format keeps the trail as JSON through `Lineage.as_json()` / `Lineage.from_json()`; a reader holding a file
  a run wrote finds its manifest with `manifest_near(run, file)`.
- **A file made outside recordstream declares where it came from**: in the file where its format keeps a trail, else
  in a hidden sidecar `.<name>.lineage.json` holding the same rows; `ReadFile` and `ReadImage` read it
  (`with_declared_lineage`). `declare_origin(file, parents, …)` writes one, `declared_lineage(file)` reads it.
- **A step of a trail says where its record lies in the parent**: `derive(..., place={axis: (low, high)})`, in the
  parent's own axes (`y` / `x`, or a word a domain registered), kept as `LineageStep.place` and read as
  `LineageStep.box()`.
- **`rooted_path(id)`** names the file a `$NAME#<path>` record id stands for on this machine — the one id read back
  (an app opening a record of a trail finds its file so); every other id is still never taken apart.
- **A scatter names the order its classes take their colours** (`Scatter.value_classes`, the JSON form's
  `value.classes`), so its points can be put in another order to change which lie on top.
- **A run on workers says how a worker that died ended.** When a worker process ends abruptly, the error names each
  worker and its exit: killed by a signal (`SIGKILL` where the machine took its memory back, `SIGTERM` for the ones the
  pool stopped after it), or exited with its code.
- **`ClassCounts` keeps the records it left out and tells how far it is.** After a count, `left_out` holds the places
  of the records without the entry, so finding the records not labelled yet needs no second walk. `summarize(source,
  told=…)` is handed how many records were read, after each.
- **A file format says which entries its records hold.** `entries = {"signal": "Signal"}` on a format
  (`formats.NamesEntries`): a graph that starts with `ReadFile` shows them as outputs and wires them to the steps that
  read them ([docs/sources.md](docs/sources.md#what-else-a-format-may-do)).
- **The Rust crate draws a shared list of steps and an op's outcomes.** `ops: !ref:prepare` wires the list's steps into
  each Stream that reads it. An op names the outcomes it raises with `Op::flags` and the one it runs on with
  `Op::requires`; the check before a run refuses one that no earlier step raises
  ([docs/rust.md](docs/rust.md)).
- **The Rust crate makes several edits as one:** `session::move_members`, `session::remove_steps` and
  `session::set_settings`, all of them or none.
- **A package can draw values of its own.** Subclass `recordstream.draws.SampledDraw` and write `sample(root, current,
  rng)`: it stands in any list of draws, and the generator judges each value as it does a `Uniform`'s.
- **A graph says what it takes and what it gives.** A `GraphContract` is written as two blocks: `takes` (a dataset, a
  model, methods with their parameters, the box drawn on the open record) and `gives` (a dataset, or a plot, a label and
  boxes). Types are written as in an algorithm (`Any`, `Optional[Boxes]`), and the graph's settings and box are listed
  there instead of in an `app:` block. A dataset handed over as a folder may say `read_by` and `written_as`: the class
  that reads it and what to call it. `contract_of(document)` finds a graph's contract
  ([docs/graph-contract.md](docs/graph-contract.md)).
- **A graph's model draws what it takes and gives as two cards.** `Node.side`, `Node.rows`, `Socket.section` and
  `Socket.optional` describe them; a wire into one is saved as a name, and a value at the top of the graph is set with
  `set_param("", key, value)` ([docs/document.md](docs/document.md)).
- **A record entry may be declared a plain type.** `RecordContract({"outlier": "bool"})` checks a `str`, `int`, `float` or
  `bool`; before, only item types could be named.
- **The wheel on PyPI tells a coding agent how to use recordstream.** It carries the README and the docs pages as an agent
  skill, at `recordstream/.agents/skills/recordstream/` in the installed package.
- **An `Embedding` says which space it is in.** `Embedding(vector, space="resnet18:1f3a")` names the model the vector is
  from, so two embeddings of the same length from different models can be told apart. `None`: not stated.
- **A dataset's class names are found through what reads it.** `class_names(stream)` asks the stream's source, and the
  source that one reads, so a training on a version, resized or scaled on the way, saves its class names. It stops at a
  step that writes a `Label`, `MultiLabel` or `Boxes`, which may have numbered the classes anew.
  `SelectedRecordsSource` and `ConcatSource` carry `class_names`; before, a version named no classes.
- **A scatter holds lines and marked stretches.** `Scatter(lines={"p50": (x, y)}, bands=[(low, high, "no data")])` draws a
  model's curve over its points and shades a stretch of the x axis; a NaN breaks a line.
- **A version written as its kept records says what it is.** `SelectedRecordsSource.dataset_uri` is its folder (and the
  split part), so a run trained on one names it in its manifest; before, the manifest named no dataset.
- **A folder of records is read by position.** `DirectorySource` answers `source[i]`, reading that record alone; a
  training over one no longer holds the whole folder in memory.
- **The same thing read twice counts once.** `DistinctSource(source, by=[...])` keeps the first record of every value
  of the entries named, so two datasets read end to end that overlap are merged without the repeats. It is offered
  wherever a chain of sources is.
- **One source reads a version whatever it holds.** `SelectedRecordsSource(folder, otherwise=...)` reads the ids a
  folder holds, and where it holds none the source given reads the folder's own records.

### Changed
- **A `GraphContract` is written only as `takes` and `gives`.** The maps `inputs`, `outputs`, `records`, `optional`,
  `optional_records` and `delivered` are no longer read from a graph; a contract with neither block is refused, saying
  which to write. A program still reads them as properties of the contract, worked out from the two blocks.
- **The Rust crate reads the two blocks**, draws them as two cards and saves the wires into them as names. A program with
  axis words of its own registers them (`sides::register_axis`).
- **A list of steps written once is drawn in every stream that reads it.** `ops: !ref:prepare` wires the steps of the
  top-level list `prepare` into the Stream, as one chain, and its check covers them; before, the steps stood apart and
  each such stream was a problem (`!ref:prepare names no node and no top-level value`).
- **A setting called `source` that takes another object is no record source.** A slot with one of the engine's names
  (`source`, `sink`, `op`, …) follows its annotation when that names a class of another sort; before, the wire was refused
  (`the types do not meet`).
- **A graph with an albumentations or torchvision step opens.** Such a step is drawn as a step; before, one written in a
  Stream's `ops` raised `ValueError` when the graph was opened.
- **A subgraph's card leaves out the outcomes only its own steps are gated on.** One a step outside is gated on is drawn.
- **An algorithm's entry is never drawn as a `Source`**: an array is an `object`. An input that takes anything beside its
  item type (`Union[NDArrayItem, Any]`) is wired whatever the entry holds, as it is at a run.
- **An op with a `match_entries` of its own shows the entries it picks in this graph**, as inputs and outputs of its card.
- **A key at the top of a graph no longer reaches its contract.** A flow's own `outputs: verdict` was handed to a
  `GraphContract` that wrote no `outputs` of its own, and the graph did not load.
- **An algorithm is written as a typed function.** Settings are fields (`percentile: float = 25.0`), inputs the arguments
  of `compute`, outputs its return value, named by `@returns(...)` above it: `@returns("total")` over `-> float`, or
  `@returns("floor", "level")` over `-> Tuple[float, float]` with the values returned as a tuple. A single item needs no
  name (`-> Image` writes `image`); any other result without one, a `TypedDict` included, is refused. `Param`, `Input`
  and `Output` are gone: a class of the old style must be rewritten ([docs/algorithm.md](docs/algorithm.md)).
- **An algorithm's input is found by its type where the record has no entry of its name.** The first number or item of
  the right type that no other input takes, in record order; an optional input, and any other type, by name only. An
  output named like an input replaces it, in whichever entry it was read from. `check_chain(provided=...)` takes
  `{entry: type}` and finds the entries the same way; where a type is not known it leaves the question to the run.
- **A graph draws one record output per outcome an algorithm declares in `flags`**, as it does for any other op.
- **A `@configurable` algorithm below an undecorated base gets its settings validated**, also when it adds none of its
  own: `1.0e6`, text in YAML, arrives as the number.
- **`OpenMask` and `ConnectedComponents` are algorithms.** They read a `mask` and write `opened` and `boxes`; their
  `field`, `output` and `dropped_output` settings are gone: `keys: {mask: lit, boxes: groups}` names the entries.
  `OpenMask` keeps the mask it read unless `keys` gives `opened` the same entry; the cells `ConnectedComponents` dropped
  are `small_component_cells(mask, min_area_bins, connectivity)`. A record without a mask is refused by both.
- **More steps are algorithms, so a graph draws what each reads and gives, and the check before a run follows it.**
  Their settings naming entries are gone; `keys` names one where it is not found by its name or type:

  | step | reads → writes | instead of |
  |---|---|---|
  | `ConvertToImage` | `array` → `image` | `field`, `output` |
  | `ConvertToMask`, `Threshold` | `array` → `mask` | `field`, `output` |
  | `ConvertToBoxes` | `objects`, `image` → `target` | `field`, `output` |
  | `ConvertFromBoxes` | `target`, `image` → `objects` (was `class`) | `field`, `output` |
  | `CocoToTorchVisionDetection` | `objects`, `image` → `target` | `field`, `output` |
  | `MasksToDetectionBoxes` | `mask` → `target` | `field`, `output` |
  | `PadImage`, `RandomCropDetection`, `FlipDetection`, `ResizeDetection` | `image`, `target` → both | `input_key`, `target_key` |
  | `EncodeTarget`, `DecodeTarget` | `label`, in place | `field`, `output` |
  | `RelabelBoxes` | `target`, in place | `field` |
  | `CutScores` | `predict`, in place | `field` |

  So `ConvertToMask {field: seg, output: target}` is `ConvertToMask {keys: {array: seg, mask: target}}`. The values
  are the same. `EncodeTarget` / `DecodeTarget` write no second entry: copy it first (`CopyField`). `ConvertToBoxes`
  finds a `Boxes` or a `Label` by its type, a bare dict or array only where `keys` names it. A wrong size or range is
  refused when the step runs, no longer when it is built. `RandomCropDetection.cut_at` is `cut(image, target, top, left)`.
- **A setting an algorithm does not have is refused.** A graph writing `field: mask` on one stops at its
  `file:line:col`, with the settings the class has; it was ignored with a warning.
- **`RenameField`, `CopyField`, `PutField`, `StitchImages` and `ModelPredict` say which entries they write**, so a graph
  draws them as outputs.
- **A stream's source is wired to the ops that read its entries**, as one op is to the next, in the graph document.
- **A dataset and what was made of it can be moved together.** `SelectedRecordsSource` reads a `selected.yaml` that
  names its source from the file's own folder (confluid's `${here:../data}`), and `CloneFolder` keeps a clone whose
  source lies where it lay seen from the clone: its marker holds that path too (`from_here`). Before, a run over the
  moved clone was refused as a clone of another folder.
- **An edit of a graph is checked faster.** The graph's text is parsed once for all its readers, where one setting
  parsed it a dozen times, and the graph is loaded a second time only when a top-level key can reach a card by its
  name. The drawing and its problems are the same.
- **A dataset run carries on past a record a step does not fit.** `DatasetProcessor` leaves out the record, or the
  part of one, a step refuses (`ValueError`, `KeyError`) or makes nothing of, and writes the others; it stopped
  before. The log says what was left out; it stops when nothing fits (`NothingFits`). Iterating a `Stream`,
  `stream[i]` and a training raise as before ([docs/runnable.md](docs/runnable.md#what-a-run-leaves-out)).
- **A pipeline file means as a step what it means alone.** `PipelineFile` hands the whole file, with the use's
  settings in place of its values, to confluid: a setting now reaches every step with a parameter of its name, as
  under `recordstream run`, not only the steps that read it by `!ref:` ([docs/graph.md](docs/graph.md)).
- **The trace picture follows the one raster rule.** `flow.picture` asks `describe.raster_of` what has a picture
  (an array with its planes first, or seven planes, now has one, as every view draws it) and draws through
  `ImageView` and `Raster.outlined`.
- **One rule for which parameters are a graph's settings.** `flow.settings` reads a class that declares its
  `sockets` as the graph document does: a parameter typed as a configurable class is a setting of it unless it is a
  socket. The document's node list is pinned equal to the settings' (`tests/test_flow_settings.py`).
- **A graph names its settings file in its own last line: `include: <graph>.settings.yaml`.** The graph file alone
  is the whole document — plain confluid reads it with its settings. `write_settings`, `include_settings` and
  `included_settings` (`flow.settings`) write and read the line; `load_graph(graph)` follows it; the graph editor
  and `session.set_setting` add it with the first setting and keep an empty settings file while it is named; a node
  added goes above it. A settings file beside a graph that does not name it is no longer read, and `recordstream
  run` no longer lays `<graph>.settings.yaml` over the graph by its name ([docs/settings.md](docs/settings.md)).
- **A graph that includes a base first names its settings file under `include-settings:`.** A key is written once
  in a YAML mapping, so the settings line of such a graph is a named include (confluid reads every `include-<name>:`
  key as an include, pasted where it stands) and no longer a second `include:`. A graph with no include of its own
  still gets `include: <graph>.settings.yaml`. The Rust crate writes and reads the same.

### Added
- **A detector trained on pieces answers whole pictures: `recordstream.sliding`.** `SlidingDetector` stands in the
  model's place of a predict step (`ModelPredict`, `kind: detection`): it cuts each picture into overlapping pieces,
  runs them in one call and merges the finds of neighbouring pieces that are the same thing. `piece_starts` and
  `merge_piece_predictions` are its two halves ([README](README.md#inference-as-an-op-modelpredict)).
- **`ConfigStreamSource` reads inside a stream.** `key: val_set.source` reads the whole pictures a validation set of
  pieces is cut from ([docs/sources.md](docs/sources.md#a-stream-another-config-defines-configstreamsource)).
- **`Graph.set_settings({key: value, …})`: several settings as one edit.** The graph is derived and checked once for
  all of them, so a set of 36 settings takes 0.2 s where `set_param` in a loop took 4 s, and two settings that hold
  only together are taken ([docs/document.md](docs/document.md)).
- **`JoinTransform`: an op that makes one record of several.** Its `stream(records)` is handed the whole stream. A
  `Stream` holding one has no length and no index: `len(stream)` answered the source's count, twelve for twelve records
  joined into one. Its records are not named by the source's, and `read_record` walks the stream for one
  ([docs/kinds.md](docs/kinds.md#n1-joining-ops)).
- **The list of what a run left out.** `recordstream.left_out`: a `LeftOut` per record or part of one — its id, the
  step and the step's words. `ProgressReporting.set_left_out_listener` tells who listens; a `RunStatus` keeps the list
  beside its status file, in `<name>.left-out/`, where `SelectedRecordsSource` reads those records as a dataset
  ([docs/workflow.md](docs/workflow.md#the-list-of-what-a-run-left-out)).
- **An example record, and a schematic of records.** A source registered `role="example"` holds one small record of
  round numbers that a host runs a step on to show what it does; `ExamplePicture` is the picture with boxes
  ([docs/sources.md](docs/sources.md)). `views.schematic_svg` draws the frames and boxes of records to one scale
  with their spans written under them, and `views.same_frame_and_boxes` says whether a step changed either
  ([docs/views.md](docs/views.md)).
- **`flow.settings.included_renamed(text, graph, old, new)`**: the graph text naming `new` where an include line of
  it named `old`, for a program that copies or renames a graph together with its settings file. The line may be
  `include:` or a named `include-<name>:`, one name or a list, and stays written as it was.
- **`InterleavedSource`: every record, its classes taking turns.** `per_class` records of each class, round after
  round, so the first rows an annotator sees cover every class; a record of several classes is listed once, one of
  none last. A row keeps its source's record id, so what is kept by id — an annotation, a tag — is the source
  record's, and the source's `class_names` are the view's ([docs/sources.md](docs/sources.md)).
- **A split by the records' names: `DatasetSplit(by="name")`.** A record's part comes from the seed and the name of the
  record it was cut from, so an order, a filter or records added below the split move no record from one part to
  another, the windows of one recording stay together, and each part keeps the source's order. A dataset copied to
  another folder is split alike. `exact_share=True` holds on to the share asked instead. A split without `by` is unchanged ([docs/sources.md](docs/sources.md)).
- **`whole_ids(source)`**: for every record, the id of the record it was cut from; a source that cuts answers it by a
  method of that name ([docs/sources.md](docs/sources.md#the-record-a-record-was-cut-from-whole_ids)).
- **Sources a program can offer as links of a chain are registered `role="chain"`**: `FilterSource`, `WhereSource`,
  `RangeSource`, `RandomOrderSource`, `InterleavedSource`. One that only selects or reorders records derives from
  `KeptSource` ([docs/sources.md](docs/sources.md#sources-offered-as-links-of-a-chain-rolechain)).
- **`KeepWhere`: `WhereSource`'s conditions as a step**, asked of each record a pipeline makes; and the condition
  `{entry, present: true|false}`, the records that carry an entry or do not ([docs/sources.md](docs/sources.md)).
  `SelectedRecordsSink` is handed the ids of what filter steps keep, with no `IdentifiedSource` in the stream.
- **The ids kept of a cut over a filter are read back after a label changed.** `SelectedRecordsSink` leaves the filters
  out of the source it writes ([docs/storage.md](docs/storage.md)).
- **An item of a package's own can hold classes**: one with a method `classes_held()` (`summaries.HoldsClasses`) is
  selected, balanced and taken in turns by its classes, as a set of boxes is ([docs/sources.md](docs/sources.md)).
- **`RandomOrderSource` and `OrderedSource`.** Every record of a source in a random order that one seed always gives
  again, and every record with the ones a JSON file of ids names first, in its order — or those alone (`rest`)
  ([docs/sources.md](docs/sources.md#a-random-order-randomordersource)).
- **A list of record ids can be read in its own order.** `PickedSource(as_listed=True)`, and
  `SelectedRecordsSink(ordered=True)` for a run whose order is its result: its folder is read back in that order. Without
  it both keep the source's order, as before ([docs/storage.md](docs/storage.md)).
- **`ConvertFiles`: every readable file under one or more folders, written in another format.** Each input folder becomes
  a folder of the same name, every file at its own depth under its own name; the file is read by whichever installed
  format claims it and written by the one named `to` (a `WritesFiles`). A re-run converts only what changed
  ([docs/runnable.md](docs/runnable.md#converting-files-convertfiles)).
- **A format's optional parts are declared protocols.** `ScansFiles` (`scan`), `WritesFiles` (`write`,
  `written_last`) and `WritesAnnotations` (`write_annotations`) beside `FileFormat` in `recordstream.formats`, also
  exported at the package root; `scan_file` and `scan_answered` ask `isinstance(fmt, ScansFiles)`
  ([docs/sources.md](docs/sources.md)).
- **The Rust crate reads where a pane's box goes.** `box_fill` and `fill` (`rust/recordstream/src/boxfill.rs`)
  read a graph's `app: box` and set the pairs it names on the nodes handed over, with Python's refusals word for
  word; the `grow` block is read, nothing grows a box ([docs/rust.md](docs/rust.md)).
- **`ClassCounts(first=True)` names each class's first record.** A `first` column, the place of the first record
  holding each class (`None` for a class no record holds), found in the walk that counts them; the table is
  unchanged without it ([docs/views.md](docs/views.md)).
- **An app asks a graph what its metrics come to and which read the truth where it is kept: `recordstream.folds`**
  (`Folds`, `folded(ops, records)`, `kept_readers(ops)`).
- **Shared names the apps used to spell for themselves.** `record_id.named_by(records)` (what names a stream's
  records), `views.default_view(record)` and `views.layer_shown(overlay, switched)`, `flow.settings.declared(graph)`
  (a graph's app block over its own nodes), `flow.session.runs_through(built, graph)` and
  `flow.session.plot_of(contract, record, label)` (the one plot a plot graph's contract names, as JSON);
  `describe.offered(category, asked, fields, refused)` lists the registered views and summaries of each entry.
- **`sources.base.KeptSource` and `entry_values`.** `FilterSource` and `WhereSource` share one indexable "kept
  records" source and one reading of an entry's values (a set of boxes gives its classes).
- **`GraphRun(where=...)`** names the run's place in its refusals.
- **A picture cut or mirrored with its boxes and mask outlines: `ops.crop.RandomCropDetection`,
  `ops.flip.FlipDetection`, `sources.piece.PieceSource`**, and `items.POLYGONS`, the `Boxes.extras` key of each box's
  outlines. A piece of one size (random, the middle, or the one keeping the most boxes), every piece side by side, a
  flip: the boxes move with the pixels, a box the cut leaves too small is dropped.
- **`ops.structure.SetRange(field, low, high)`**: states an item's range in a graph, each end a number or a record
  entry's value (a measured floor).
- **`Image.low` / `Image.high`**: the range a picture's values are meant to be read over; `ImageView` carries a
  stated end into `Raster.low` / `Raster.high`, an unset one stays the plane's own ([docs/views.md](docs/views.md)).
- **`views.describe_views(fields)`**: each entry's views with their settings as JSON-schema properties, one answer
  for every program that offers views ([docs/views.md](docs/views.md)).
- **`views.plots_for(fields, graphs)`**: which plot graphs draw which entry, off each graph's contract input type,
  nothing built ([docs/views.md](docs/views.md)).
- **`workflow.RunState`**: the type of a status a run's file says, its five words.
- **`storage.tags.shared_store(by)`**: the one shared tag store, kept per `DATA_ROOT` and writer for the process.
- **`payloads.as_json(value)` and `uri.target_class(marker)`**: a value as JSON holds it, and the class a marker
  builds, resolved without building.
- **Scarce groups are shared between `val` and `test`.** A balanced or grouped `DatasetSplit` serves first the
  part furthest behind its share; `val` no longer takes every unit that can be held out and leaves `test` none.
- **A grouped split.** `DatasetSplit(group="provenance.pack_id")` keeps the records of one group — an entry, or a
  field of one — in ONE part: the windows of one recording never land in train and val both. Shares are counted
  in records; with `balance` every class is shared out in whole groups (`docs/sources.md`).
- **A sink may write only what changed: `KeepAsRead` and `DatasetStorage.as_read`.** `KeepAsRead(entry="as_read")`
  keeps the record as read, a shallow copy, under its entry; `as_read_changes(record, entry)` answers the entries
  made or replaced since (another object) and those taken away. A sink that writes only what changed names the entry
  in `DatasetStorage.as_read`, so a host puts the step before the ones that change records
  ([docs/storage.md](docs/storage.md)).
- **An op's kind is its base class: `FilterTransform` and `ExpandTransform`.** A `FilterTransform` keeps a record or
  drops it and changes none (its `keep(record)`; `FilterOp` is one), so a host shows such a step as filtering. An
  `ExpandTransform` makes several records of one (its `expand(record)`; `expands` per instance where its settings
  decide: `Subgraph`, `PipelineFile`); `BoxesToRecords` and `CutBoxes` are ones.

### Changed
- **The engine asks `isinstance(op, ExpandTransform)`, never `EXPANDS`.** A class attribute `EXPANDS = True` marks
  nothing any more: an expanding op subclasses `ExpandTransform` and answers `expand` in place of `__call__`.
- **A pipeline may split a record.** A `Subgraph` — and so a `PipelineFile` — holding a 1→N expanding step expands
  itself (`expands`): it hands on every record its result step ends with, and the steps after it run once per part.
  A subclass that needs one record back from its inside (`ONE_RECORD = True`) still refuses such a step and calls
  `run_one` ([docs/graph.md](docs/graph.md)).
- **Records kept by conditions on several entries.** `WhereSource(source, where)` keeps the records meeting a tree of
  conditions — `{entry, is: [values]}`, `{entry, matches: [patterns]}` (a file's path, shell-style) — combined by
  `all`, `any` and `not`. It reads only the entries named, through the source's listing where it has one; a value or
  pattern no record holds, conditions keeping nothing and a condition written wrong are refused, the last by `check()`
  with no record read ([docs/sources.md](docs/sources.md)).
- **A run that keeps records but changes none writes their ids.** `SelectedRecordsSink(path, source, split)` writes
  `selected.yaml` — the source the records are of and the kept records' ids, a folder per part of a split — and
  `SelectedRecordsSource(folder, split)` reads it back as those records, where the source reads them. A sink may say it
  reads some entries only (`DatasetStorage.reads`); `DatasetProcessor` then walks the stream for them, so writing a
  filter or a split of a listed dataset reads no record whole ([docs/storage.md](docs/storage.md)).
- **A traced node's whole snapshot, and a record drawn by a view as a PNG.** `Tracer.snapshot(node, side)` answers the
  record a node received or handed on (`value` reads one entry of it); `views.drawn_png(view, record, size=, shown=, picture=)`
  draws it by a drawing view in the reader's steps and answers the PNG with the payload (`picture=False`: its
  overlays on black)
  ([docs/trace.md](docs/trace.md), [docs/views.md](docs/views.md)).
- **A run says how many processes build its records.** `ProgressReporting.set_workers_listener` is told, whenever
  it changes, how many records a `DatasetProcessor` may build at once (`workers`), how many build now
  (`building`), what decided the count (`limit`: measuring, the ceiling, memory, cores, the GPU, or `in_process`
  with its `reason`), the worker processes started and the machine's cores — and `None` once the last record is
  built. A `RunStatus` keeps it in its status file as `workers` while the step builds, so a reader that did not
  start the run sees it; the workflow classes hand the listener to their step
  ([docs/runnable.md](docs/runnable.md)).
- **A paused run tells its caller, and takes a lower reserve from it.** `ProgressReporting.set_pause_listener`
  is told what a run waits for while a `DatasetProcessor` on workers is paused for memory (the free memory, the
  reserve, the record not started, the seconds so far) and `None` once it goes on;
  `set_reserve_request` is the question the run asks about its reserve, and an answer lowers the machine's own,
  so a program that started the run can let it go on. A paused run now also answers a stop request. `Sequence`,
  `Conditional`, `Switch` and `RunStatus` hand both to the step they run ([docs/runnable.md](docs/runnable.md)).
- **A run paused for low memory is resumed from its terminal.** `recordstream run` in a terminal says, when the
  run pauses, that Enter goes on with half the reserve, and Enter does so — again for a run still under the
  lowered reserve. A run whose input is no terminal is left alone. The pause a run tells now carries `resume`
  (how it is resumed, the new `how=` of `set_reserve_request`), so a `RunStatus` file says that the terminal
  takes Enter (`recordstream.terminal`, [docs/runnable.md](docs/runnable.md)).
- **A run's status file says a pause.** While the step of a `RunStatus` waits for the machine, the file holds
  `paused` — what the step told its listener — and `run_status` answers it, so a reader that did not start the
  run sees why it stands still; it is gone once the run goes on or ends.
- **A balanced split.** `DatasetSplit(balance="target")` gives every part its share of every class: the records
  are cut class by class, the rarest first, a record of several classes counted for its rarest, and one record of
  every class kept in `train`. `balance` is the record entry holding the classes (a set of boxes, a label); it is
  read once per record through the source's key-restricted walk (`docs/sources.md`).
- **A dataset sink says what reads its folder back.** `DatasetStorage.read_by` is the dotted name of the class a
  graph builds to read a folder the sink wrote (`DirectorySink` → `DirectorySource`, `HDF5Sink`, `ZarrGroupSink`
  and `ZarrBatchSink` their sources), so a host that is handed such a folder asks the sink's class what reads it.
  `""` for a sink that declares none.
- **Picture augmentations are offered as steps** ([docs/augmentation.md](docs/augmentation.md)): nine
  albumentations transforms that change a picture's values only — `GaussianBlur`, `MotionBlur`, `GaussNoise`,
  `RandomBrightnessContrast`, `RandomGamma`, `HueSaturationValue`, `CLAHE`, `ToGray`, `ImageCompression` — are
  registered `role="augment"` (`recordstream.ops.augmentations`), so a host lists them beside the other steps.
- **`RepeatSource` reads a source several times** ([docs/sources.md](docs/sources.md)): every record of an
  indexable source `times` times over, each copy under an id of its own (`<id>~<k>`), so a stream of random ops
  writes an augmented dataset of `times` × the records. A record read again carries `copy` (which time it is),
  for an op that seeds its draws from the record.
- **An op may say what kind of step it is**: `@configurable(category="op", role="preprocess")` or
  `role="augment"`, so a host can offer the ops of a role from the registry. `ResizeDetection` is marked
  `preprocess`.
- **A graph may state the view its records are drawn by** ([docs/graph-contract.md](docs/graph-contract.md)):
  `View` is a graph slot kind, so a contract declares `optional: {view: View}` and the graph wires a drawing view
  into it, with its settings. A host draws the graph's records through `contract.delivered["view"]`; a graph that
  wires none leaves the choice to the host. What is no drawing view is refused there, and a view's card offers a
  `View` in a graph's drawing (`View.sockets`). The Rust crate knows the kind.
- **A graph says what its first record may lack** ([docs/views.md](docs/views.md),
  [docs/graph-contract.md](docs/graph-contract.md)): `describe` lists an entry the graph's contract declares with a
  type (`optional_records: {target: Boxes}`) also where the first record does not carry it, as its type alone, so
  the views and summaries of that entry are offered for a dataset whose first picture is not labelled yet. A
  summary of a declared entry no record holds yet answers an empty count — `ClassCounts` a row of zeros per class —
  instead of refusing it; an entry the graph does not declare is refused as before.
- **A view states the colormap its planes are drawn in** ([docs/views.md](docs/views.md)): `View(colormap=)`,
  `viridis` by default, carried by every view — `ImageView(colormap="plasma")`. What draws a view's payload asks
  `render(record).rgb(view.colormap)`, so the colours are a setting of the view, written in a graph beside its others.
- **An `app:` input may name a node** ([docs/settings.md](docs/settings.md)): `[kept, values]` is a setting of the
  flow step or top-level object `kept` alone, so two nodes of one class are given settings apart; `[Class, param]`
  still gives one on every node of the class. A word that is both a node's name and a class is a located problem, and
  a word that is neither lists the graph's named nodes beside its classes. The Rust crate reads the same entries.
- **`FilterSource`** (`recordstream.sources.filter`, [docs/sources.md](docs/sources.md)): the records of a source
  whose `key` holds one of `values`, or, with `drop_missing`, that carry `key` at all. It decides once, from the
  source's projection, so a source with a cheap twin reads no record whole to decide; a value no record holds is
  refused, naming the values the records hold. A set of boxes, or a multi-label, holds a class when one of its labels
  is it, read by the new `summaries.classes_held` — the reading `ClassCounts` counts by.
- **`projection.cheap_twin(source)`**: the twin a walk reads in a source's place, or the source itself when it offers
  none or one of another length. `project()` now walks a source's twin when the source has no `project` of its own;
  before, such a source was read whole.
- **A Rust crate** (`rust/recordstream`, [docs/rust.md](docs/rust.md)): the record model (`Record`, `Value`, `Array`,
  `Item`), `resolve_item` / `resolve_entry`, the `Op` trait and the step kernel (`FlowStep`, `Flow`) with `from`,
  `merge_from`, `bind` and `outputs` — the same grammar and the same refusals, in the same words, as the Python
  kernel. It reads no YAML yet and the Python package does not use it.
- **`recordstream-mcp`** (extra `recordstream[mcp]`, [docs/mcp.md](docs/mcp.md)): an MCP server offering the graph
  session as eleven tools — `describe_graph`, `run_graph`, `rerun_node`, `set_setting`, `set_param`, `add_step`,
  `remove_step`, `add_node`, `add_wire`, `remove_wire`, `rename_node`. A run is kept by an id, a refusal is answered
  as `{"error": ...}`, and no app has to run. `import recordstream` does not import the MCP SDK.
- **A graph's model and its edits** (`recordstream.flow.document`, [docs/document.md](docs/document.md)): `Graph.open`
  reads a graph file and its settings file, `graph.model` and `graph.check()` give its nodes, wires and located
  problems, and `set_param`, `add_step`, `remove_step`, `add_node`, `add_wire`, `remove_wires`, `rename_node` and the
  subgraph edits patch the YAML text in place — each checked first and refused, unchanged, when it adds a problem.
  `write()` puts the held texts on disk. A `Graph` keeps no history and no drawing; a subclass overrides the hooks an
  accepted edit calls.
- **Compute backends** (`recordstream.compute`, [docs/compute.md](docs/compute.md)): a numeric function is a
  `@kernel` with a reference implementation on the CPU and further ones per backend (`.on("torch")`, `"cupy"`,
  `"numba:cuda"`); a `Transform` kernel takes `backend=` the same way. Which one runs is a track — a list of
  backends or `measured` — set by a flow step's `compute:` key, its graph's `compute:` key
  (`FlowGraph(compute=…)`) or `$RECORDSTREAM_COMPUTE`, the nearest replacing the others. `recordstream compute
  calibrate` times every kernel on every backend of the machine and writes the table `measured` picks from;
  `recordstream compute status` says what each kernel would run on and why. Unset and uncalibrated, everything
  runs on the reference as before. `compute` is now a reserved step key.

- **A graph's settings file** (`recordstream.flow.settings`, [docs/settings.md](docs/settings.md)): the values a
  person changed are kept in `<graph>.settings.yaml` beside the graph. `load_graph(graph, settings)` loads the two as
  one document and refuses, at its `file:line:col`, a line that names none of the graph's settings;
  `setting_nodes(graph)` lists the graph's nodes by name with the parameters a value is typed into;
  `declared_settings`, `read_settings` and `set_setting` read and set a setting in the YAML text
  (`recordstream.flow.yamltext`). `recordstream.flow.classes.resolve_target` finds the class a short name stands for,
  importing one entry point at a time. PyYAML is now a declared dependency.

- **A graph changed by one call** (`recordstream.flow.session`, [docs/session.md](docs/session.md)): `set_param`,
  `add_step`, `remove_step`, `add_node`, `add_wire`, `remove_wire` and `rename_node` open a graph file, make one
  edit, write it and answer the files written and the node's name as plain JSON.
- **A graph run on one record without an app** (`recordstream.flow.session`, [docs/session.md](docs/session.md)):
  `describe_graph(graph)` answers a graph's nodes and settings as JSON; `run_graph(graph, record, params)` runs one
  record — a record or a file an installed format reads — with the settings file applied and `params` laid over it
  for that run alone; `rerun_node(run, node, params)` runs one node again and what follows it;
  `set_setting(graph, key, value)` writes one line of the settings file. `load_graph` takes `text=`, the settings as
  a text held in memory.

- `ConfigOps` (`ops/configure.py`, compose group): the ops another config holds under a dotted key, applied in order
  — a run's own validation chain read from its `config/final.yaml`, the rest of that config never built; `settings`
  lay values over the chain first (`0.steps.boxes.op.label_to_index`).
- `RelabelBoxes` (`ops/target.py`): a box set's classes renamed by name or shell pattern, a class mapped to nothing
  dropped with its rows; the result's `classes` are the mapping's names, then those kept.
- A detection's `Boxes` carry the model's `class_names` as their `classes` when the model gives them.
- `ModelPredict.resolved_device`: the device the step moved its model to, once it ran (`""` before, and for a model
  with no `.to`) — what an evaluation records as the device its times were measured on.
- **What a sink writes is its type** ([docs/storage.md](docs/storage.md)): `DatasetStorage`, `AnnotationStorage`,
  `ReportStorage`, `FileStorage` and `ToolOutputStorage` in `storage/base.py`, each a `Storage`. Every sink is one of
  them: `HDF5Sink`, `ZarrGroupSink`, `ZarrBatchSink` and `DirectorySink` a `DatasetStorage`, `GroupsFileSink` a
  `ReportStorage`, `GroupedFilesSink` a `FileStorage`. A program that needs a sink writing a dataset asks
  `issubclass(sink, DatasetStorage)`.

- **A run says how it went** ([docs/workflow.md](docs/workflow.md)): `recordstream.workflow.RunStatus(step, path)`
  runs one runnable and keeps a JSON status file — `running` with the records done, then `success`, `failed` (with
  the reason, the error raised again) or `stopped`. `run_status(path)` reads it and answers `interrupted` for a run
  whose process is gone. A `Sequence` tells a listener as each step starts (`set_step_listener`), so each step is
  counted on its own.
- **`recordstream run <graph>` runs the graph with its settings file** ([docs/settings.md](docs/settings.md)): the
  lines of `<graph>.settings.yaml` beside the config are laid over it; a line that is none of its settings is
  refused at its `file:line:col`.

### Changed
- **A box is outlined in its TYPE's colour, never its set's.** `Raster.box_colours()` answers
  `{set: {label: colour}}`: a class id (and a name the set's `classes` hold) is its mask class's colour
  (`MASK_COLOURS`), any other name a colour of the new `LABEL_COLOURS` (eighteen) by a hash of its text, so a type
  keeps its colour from record to record; two names that hash alike in one picture are told apart. A box without a
  label keeps its set's colour (`BOX_COLOURS`). `outlined(rgb, colours=)` draws in the whole drawing's colours, so a
  set left out (`drawn_png(shown=)`) changes no other's; `Raster.legend()` says what each colour stands for, per set
  and per mask, in JSON ([docs/views.md](docs/views.md)).
- **A traced entry's picture (`Tracer.picture`) outlines each box in its type's colour** too, as every drawing of
  recordstream's, in place of one red for every box; a type drawn grey or white there is its set's colour, so a grey
  picture never hides it ([docs/trace.md](docs/trace.md)).
- **Low memory pauses a run on workers; it never stops it.** `DatasetProcessor` used to end its workers and raise
  `OutOfMemory` when the machine's free memory was under the reserve with at most one record building — one 0.5 s
  reading of the whole machine could end hours of work. Now a record building under the reserve is left to finish,
  and with none building the run pauses, warns (`paused before record N`, then `still paused … for 12 min` every
  minute) and goes on when the memory is back. `recordstream.resources.OutOfMemory` and `WorkerGovernor.starved`
  are removed: nothing raises or asks them.
- **`DatasetProcessor` chooses its workers by default** ([docs/runnable.md](docs/runnable.md)): `workers` defaults
  to `auto`, no longer `1`. A config that names no `workers` now builds its records in spawn workers, as many as the
  machine holds. A stream that cannot be built on workers (a source that cannot be indexed, a `Parallel` op, a
  `chunk_size`, a source or an op that does not pickle) is built in the running process and the log says why; a
  count that was asked for is refused as before — one that does not pickle now in words, naming it. A stream
  with an op that keeps state from record to record needs `workers: 1`.
- **A summary leaves out a record without its entry** ([docs/views.md](docs/views.md)): `ClassCounts`, `Histogram`
  and `BoxSizes` fold the records that carry the entry, so a dataset half labelled is counted by the half that is.
  Before, the first record without it was refused. An entry NO record holds is still refused: `no record has an
  entry 'nope' — record 0 has: boxes, image, label, sharpness`.
- **`HDF5Source` maps the file and answers by position** ([docs/storage.md](docs/storage.md)): it maps the file once
  when it opens, and a payload stored uncompressed (`HDF5Sink(compression=None)`) is a read-only view of that mapping,
  read only where used — a window cut from a long stored array reads only its own bytes. A compressed payload is read
  whole, as before. `source[i]` reads the `i`-th record. `read_record_group(group, mapped=…)` takes the mapping in
  place of `slices`, which is gone: nothing read through it any more.
- **A worker keeps its ops from record to record**: `Stream.parallel`, `FlowGraph.parallel`, the `Parallel` op and
  `DatasetProcessor(workers=…)` hand each worker the ops once, when it starts, and send the record alone with each
  submit. Before, every record carried a fresh copy of the ops; now an op that loads something on its first record
  loads it once per worker (measured on 8 workers: an op holding 20 MB over 200 records, 1.3 s before, 1.1 s now;
  123 SigMF recordings, 4.8 s either way). An op that
  keeps something from one record to the next (a seeded draw) now gives each worker its own sequence, and which
  worker runs which record follows the timing — still not what one process gives.

- **A drawn record is named by what draws it**: `DrawSource` answers a `dataset_uri` made from its generator, its
  draws and its seed (`draw:<generator class>/<hash>`, never `count`), so its records are `draw:Traffic/…#5` where
  they were `#5`. Two draws no longer share ids: measured before, a `Derive` step gave a second seed's records the
  first seed's kept values. Values kept under the old ids are computed once more.
- **A file under a named root has one id, however it is read**: a file under `PROJECT_ROOT`, `DATA_ROOT` or
  `MODEL_ROOT` (whichever is set; the nearest wins) is named `$NAME#<its path under the root>` by
  `FilesSource` — the same id from its folder, from a folder inside it and from a list of files, and on every
  machine that sets the variable. It was `<the folder read as a file:// URI>#<path under it>`, or
  `<name>#<path>` for a list: three ids for one file, and others on the next machine. A file under no set root, and
  every source that numbers its records by place, is named as before. Rows kept under a file's old id are not
  found under the new one (`recordstream.record_id`: `ROOT_VARS`, `named_roots`, `rooted_id`, `rooted_ids`).
- **`Derive` asks its ops what they are without writing them as text**: before every record it compares the key of
  their document (`confluid.dump_key`, what the text is written from) and writes the text only when that key
  changed. Measured: a kept record is read in 24 µs where it took 77 µs with one small op wrapped, and in 56 µs
  where it took 245 µs with five. The names kept under are the same. Needs a confluid that has `dump_key`.

### Fixed
- **A graph's first opening draws every wire from the app's card.** An entry whose item type is registered by one of the
  graph's own steps (a pane's `input: Signal`) had no wire until the graph was opened a second time.
- **An entry a cheap reading marks `ABSENT` is no input of an `Algorithm`.** It was handed to the step or refused for its
  type, so a step with an optional input made the walk read the whole record; it now counts as not there.
- **A record `DirectorySink` writes over another replaces it.** Its `fields.json` and `fields.npz` were opened and
  written into: in a clone made of links that changed the source's record, and a run stopped there left the new fields
  beside the old arrays, or a file that cannot be read. Both are now written whole, then put in place
  (`storage.base.replaced`).
- **A filter over named records reads no record whole.** A view over an `IdentifiedSource`, or a stream with steps over
  one, read every record to answer what the source's index knows; it has a cheap twin now, the source's with the ids.
- **Why `workers` builds in the running process is said as it is**: every op over the whole stream was said to start
  workers of its own, with the advice to take the `Parallel` out. Only a `Parallel` is told so now; another one is
  said to take the whole stream, where a worker builds one record at a time.
- **`SelectedRecordsSource` reads the ids as they were written.** An id naming its root by a variable
  (`$DATA_ROOT#a.txt`) was read back with the variable filled in by confluid, so no record matched it.
- **A file `replaced` writes keeps the permissions of the one it replaces** — a new one those of any file made in
  the process — never the owner-only ones of a temporary file (`storage.base.replaced`).
- **`ConfigStreamSource` reads a config whose top is a class**: a training run writes `config/final.yaml` as the
  class it ran (`_target_:` at the top), so the whole file built that trainer and `val_set` was refused ("holds no
  'val_set' — it holds: nothing"). The config is now loaded without being built, the key is looked up among the
  class's settings when its top is a class, and only the stream under the key is built — never the trainer, its
  model or another set.
- **`DatasetProcessor`'s workers build side by side again**: its loop waited on every record handed out, and a wait
  returns at once when any of them is done, so records built ahead of the first made it spin and hold the pool's own
  thread off the workers' results. Measured on 123 SigMF recordings at 8 workers: 48.3 s before (1.2 records
  building at a time), 5.2 s now; 16.1 s on one process.
- **A box is outlined on an axis that falls**: `Raster.outlined` read a box's first edge as its first cell, so on an
  axis whose `step` is negative (a waterfall's frequency, highest in the top row) a box was outlined on one row. It
  now covers the cells between its two edges' whichever way the axis runs.
- **A kept value no longer waits for a flush**: `DerivedStore` wrote a table's values every 256 or on `close()`, and
  nothing closes an op when a run ends, so the last rows of a run — 44 of 300, measured — were never written.
  A value is now appended to a pending file when it is put, read from there by any process, and packed into a shard
  as before; a run that is killed keeps what it had computed.
- **`Derive` notices a setting changed on a built op**: it named its producer once, so after a change the earlier
  settings' value was read for a record already kept, and new values went under the earlier name. It now asks its
  ops what they are before every record and keeps each setting's values under that setting's name. This holds for
  an op whose class is `@configurable`; a plain class built from a config is still named by the arguments it was
  built with, so its settings must not be changed after it is built.
- **`ConfigStreamSource` names its records as the dataset it reads**: a record was `#0`, `#1`, … in every config,
  so the `train_set` and `val_set` of one config shared ids, and one `Derive` store over both answered `val_set`
  with `train_set`'s kept rows (measured: 10 where the files hold 200). A record now has its dataset's id —
  `file:///data/train#a.png`, or `$DATA_ROOT#train/a.png` under a named root. With `apply_ops: true` each record
  has the id of the record its ops were run on; ops that make several records of one give none, as before.
  Rows kept under `#0`, `#1` are not found under the new ids.

### Added
- **A plan can be told what a source would fetch** (`recordstream.workflow`: `planning`, `is_planning`,
  `FetchNeeded`): a source that would download before it can be read raises `FetchNeeded` while a plan is made;
  `DatasetProcessor.plan` and `plan_of` list what it says as actions, `FileSelection` says it for every set.
  Before, `recordstream run --dry-run` counted the records and so downloaded the dataset.
- **A record entry a host can do without** (`GraphContract(optional_records=…)`): a graph may declare an entry
  only some of its records carry — a map's coordinates, for the records that had a vector — wired and checked for
  its type like a `records` entry where a record carries it, while a record without it passes. Before, every
  declared entry was required of every record, so such an entry could not be declared or wired at all.
- **A viewer drawing many parts of one picture holds it** (`ImageView.held(record)` → `HeldPicture`): its
  `render(size=, extent=)` answers what `ImageView.render(record, size=, extent=)` answers, byte for byte, but the
  plane's range is read once and the picture made ready for resizing on the first part and kept, so each further
  part costs only its resize. Measured, a 512 × 512 part of a 24-megapixel picture: values 8.2 → 0.46 ms, values
  with missing cells 33.1 → 0.49 ms, colour 8.4 → 1.17 ms, grey 1.0 → 0.56 ms. Holding costs four bytes a pixel for
  a colour picture or a plane of values, none for a grey one. `ImageView.render` now goes through it, and no longer
  checks a plane for missing cells twice.
- **Tags, kept beside the data** (`recordstream.storage.tags`, `recordstream.sources.tagged`): `TagStore(folder=...)`
  keeps words (`hard`, `ambiguous`) for any id — a dataset's `dataset_id`, a record's, a box's — in one file per
  machine, each change one line added, so two programs and two synced machines lose nothing; programs that share tags
  keep them in `SHARED_FOLDER` (`$DATA_ROOT/tags`), and a folder naming an unset variable is refused. `TaggedSource`
  gives each record its own tags under `tags` and, with `having` / `without`, keeps only the records that have (or
  lack) some tags, picked by id without reading one. A source whose records are named by place is refused
  ([`docs/tags.md`](https://github.com/Gearlux/recordstream/blob/main/docs/tags.md)).
- **`dataset_id(source)`** (`recordstream.record_id`): the one name a dataset is kept under — its `dataset_uri`, else
  the folder it reads named by its root (`$DATA_ROOT#captures`, one name on every machine), else the folder's place.
  No record id changes.
- **A Hugging Face dataset pinned to a commit names its records** (`HuggingFaceSource.record_ids_are_keys`): with
  `revision` a 40-character commit hash, `has_record_keys` is true — the ids are the same texts as before — so its
  records can be tagged. A branch, a tag name or a local folder still names records by place only.
- **`named_files(text, folder_files=())`** (`recordstream.storage.derived`): the files a producer's text names — every
  word that is a path to a file on this machine, and a folder as the file that stands for it when asked
  (`folder_files=["package.yaml"]`) — so whoever keeps values by what computed them finds its weights with one rule
  ([`docs/storage.md`](https://github.com/Gearlux/recordstream/blob/main/docs/storage.md)).
- **The parts of a record, made by the graph their set's type names** (`recordstream.parts`: `part_records`,
  `part_graph`, `Parts`, `PartError`; `docs/parts.md`): a set of boxes, regions or bursts is taken apart into one
  record per part — each named `<record id>@<set>.<place>` — by a graph the package owning the set's type ships and
  names on the type (`part_graph`, `part_graph_reads`), so a viewer, a tool or an app shows a part with no rule of its
  own. A part the graph fails on fails alone, with its reason. `Boxes` names recordstream's own: each box's picture
  cut out (`recordstream.ops.image.CutBoxes`), its box stated on the cut. `parts_of(record, graph)` runs a host's
  own copy of a part graph once, over every set it takes.
- **`read_record` reads a part the dataset never cut**: below the records the stream's own ops make, each further `@`
  of an id is one level of parts, made by its set's type's graph — `<capture>@regions.2@bursts.0`, at any depth.
  `listed_root(listed_ids, record_id)` (`recordstream.record_id`) is the rule it starts from, public: the listed id
  an id begins with, then `@`, the longest.
- **`ConfigureOp` sets several parameters in one step**: `param` and `source` may be lists of one length, the value
  under the i-th source set as the i-th parameter before the target is applied once — an op that takes two values
  from each record (a rate and a noise floor) is configured in a graph, where one parameter a step could not, since
  every step applies its target. One name each works as before; a list beside a name, or lists of two lengths, are
  refused naming both.
- **The records of a source named by their ids** (`recordstream.sources.PickedSource(source, ids)`): a part of a
  dataset chosen by name — the records an app's filter kept — read as a dataset of its own, in the source's order.
  The ids are listed once and no record is read to find one; a key-restricted walk goes through the source's own.
- **What a model gives has a type of its own** (`recordstream.items`): `Embedding` (a record's vector in a model's
  space), `FeatureMap` (planes first, with the `stride` one cell spans), `Logits` and `Probabilities` (a score per
  class, with the `classes` they name). They are the types a model package's stages name, kept and read back by the
  derived store like any item. `ModelPredict(kind="embedding")` writes an encoder's one vector per record as an
  `Embedding`, and refuses a row that is no vector, naming its shape.
- **The boxes outlined over a coloured raster**: `Raster.outlined(rgb)` draws every set of boxes lying on the
  raster over its colours, one cell wide on the cells each box's place falls in, each set in its own colour
  (`Raster.box_colours()`, `payloads.BOX_COLOURS`). A box reaching out of a part of the picture is cut at its edge;
  a mask is not drawn; the colours handed in are left as they are.
- **A mask's classes tinted over a coloured raster**: `Raster.tinted(rgb)` gives every cell of a mask's class half its
  colour and half the class's (`payloads.MASK_COLOURS`, by the class's id; a negative id is background and untouched),
  so a reader that only looks at the picture sees where each class lies. `Raster.mask_colours()` names the colour of
  every class the whole mask holds. Tint first, then outline the boxes: `raster.outlined(raster.tinted(raster.rgb()))`.
- **Which box a record is** (`recordstream.record_id.box_of`, also on the package root): the entry its set of boxes
  was under and its place, `('target', 1)` for the record `BoxesToRecords` made of box 1 of `target`, and `None` for
  a picture or a record made of another part. It reads the id by the record's `parent_id`, so a file name holding an
  `@` is never taken for a box.
- **A record made from another is read again by its id** (`recordstream.record_id.read_record`, `NoSuchRecord`): a
  box's record (`<picture>@target.1`), a burst cut from a capture — any record `derive` made, at any depth — is
  listed by no source. `read_record(stream, record_id)` reads the record its id begins with, runs that one record
  through the stream's ops and answers the record of that id; a record the source lists is the stream's record at
  its place. An id of no record is refused naming what the root's records are.
- **`Series`, `Scatter` and `Table`** (`recordstream.payloads`) — the payloads that are no picture: lines over one
  axis, points with an id, and rows under named columns or a matrix with labelled sides. Each is refused where it
  is built when it cannot be what it says (`PayloadError`), and `payload_json` writes each as one JSON form that
  names its kind (`{"payload": "series", …}`), read back by `payload_from_json` — so a page or a tool reads the
  word and never guesses from a shape.
- **Dataset summaries** (`recordstream.summaries`, category `summary`) — a fold over a dataset's records that
  answers one of those payloads: `ClassCounts` (a `Table`: per class its boxes and the records holding one),
  `Histogram` (a `Series`: the records in each bin of a number) and `BoxSizes` (a `Scatter`: a point per box, named
  by the box's own id). A summary reads only the entry it names and runs on a part of a dataset as on the whole;
  `summaries_for(fields)` lists the ones a dataset's entries allow, and a `Summary` of your own joins them by its
  category. Runnable: `examples/summarize_dataset.py`.
- **A record has an id** — `record_ids(source)` names every record `<dataset>#<key>`, the same through any view of
  its dataset (a split, a range, a filter, a concatenation); `IdentifiedSource` writes it into each record under
  `record_id`. A source with its own name for a record answers `record_keys()` (`FilesSource`: the file's path under
  its root); otherwise the id is the record's place, and `has_record_keys` says so. `derive(record, region)` names a
  record made from another and keeps its parent's id (`recordstream.record_id`).
- **A record per box** — `BoxesToRecords` (`recordstream.ops.structure`) turns a record holding N boxes into N
  derived records: each holds its box, its row of every entry named in `rows`, the entries named in `keep`, the id
  `<the record's id>@<entry>.<place>` and its parent's id
  ([`docs/sources.md`](https://github.com/Gearlux/recordstream/blob/main/docs/sources.md)).
  `box_region(entry, place)` writes the part after the `@` and `split_box_region(region)` reads it back
  (`recordstream.record_id`), for code that names a box itself. `box_rows(boxes)` (`recordstream.ops.structure`)
  gives each box of a set as the one-row `Boxes` its record holds, for code that needs one box and no record.
- **What ops compute is kept by record id** — `DerivedStore` (`recordstream.storage.derived`) keeps values by
  producer, output name and record id, the producer a hash of the ops, their settings and the files they read
  (`producer_hash`). The `Derive` op wraps ops whose outputs are kept: they run once per record and are read from the
  store from then on.
- **A row kept from another kept row follows it** — every record a `Derive` hands on carries the name its values
  are kept under (the entry `made_from`, a `MadeFrom`), a record made from another carries its parent's (`derive`,
  so every box of `BoxesToRecords`), and a `Derive` adds the name the arriving record carries to its own. A step
  kept per box is therefore computed again when the step that made its picture's values changes, and read again
  when that is put back; named by its own ops alone it kept reading the first rows (5 and 10 where the truth was
  50 and 100, measured). A `Derive` that follows no keeping step is named as before. Two `Derive`s in a row are
  named in a row whether or not the second reads the first. A step that makes several records of one is refused
  inside a `Derive`, by name: it goes after it
  ([`docs/storage.md`](https://github.com/Gearlux/recordstream/blob/main/docs/storage.md)).
- `DatasetSplit.indices` — the selected view's source indices.
- **`ModelPredict` writes what is inside the model** — `raw` names the entry the model's raw output is written
  under, and `taps` maps a record entry to the dotted path of a module inside a torch model, whose output for the
  record is written under that entry. A model that runs a tapped module on part of a batch (a call per picture
  size) is refused for a batch, naming the tap; such a step runs one record at a time (`batch_size: 1`).
- **`CutScores`** (`recordstream.ops.predict`) — the score cut as a step of its own: keeps the boxes of a
  prediction that score at least `threshold`, with their labels, scores and per-box `extras`. Placed after the
  model's step, it changes the prediction and nothing that step wrote.
- `ModelPredict.forward(batch, gradients=False)` — one forward on a batch in the model's own form: its output and
  the tapped modules' outputs as the model's tensors, the graph kept when asked; `loaded_model()` is the model as the
  op runs it.
- `Subgraph.lineage` — the names of the inner steps on the lineage of the result step.
- **A record carries its frames** — `recordstream.frames`: the `Frames` item under the `frames` entry holds, per
  named frame, the mapping from the record as stored into it (a scale and an offset per axis); `add_step` is what a
  frame-changing op calls, `map_record_boxes` takes boxes from one frame to another. `ResizeDetection(frame=)`
  writes its step, so a box of the resized picture can be taken back to the stored one.
- **A model that resizes inside itself says where** — `ModelPredict(model_frame=)` writes the model's
  `last_frames()` (per record, the step from the picture it was handed to the one its network saw) into the
  record's frames.
- **A record is described** — `describe_record(record)` answers a `Field` per entry: its type, an array's shape
  and element type, the `(H, W)` of the picture drawn of it, the class names it carries, and for a set of boxes the
  picture it lies on (`frame`) and the raster its boxes are stated in (`canvas`). It reads no pixel
  (`recordstream.describe`).
- **A record's picture is a payload** — `ImageView(entry=).render(record, size=)` answers a `Raster`: the pixels or
  values before any colour, their axes in the stored picture's pixels, the plane's range, and the sets of boxes
  lying on the picture as `Overlay`s (each box with its columns, placed in the picture's pixels).
  `Raster.rgb(colormap, low=, high=)` colours it, as often as asked; rendered then coloured is byte for byte what
  `value_to_image` draws. An `Image` declaring `CHW` is read planes first, a plane larger than `size` is made
  smaller before it is coloured, and a value with no raster is refused with a `ViewError`
  (`recordstream.payloads`, `recordstream.views`; `docs/views.md`, `docs/architecture.md` §38).
- **A dataset is described** — `describe(source)` answers a `DatasetSpec` from ONE record read: which dataset it is
  (`identity`, its `dataset_uri`), how many records (`length`), the class names it carries, and each entry's `Field`.
  It takes a source, a view of one, a stream (described as its ops leave its records) or a list of records; an
  iterator is refused (`DescribeError`), and a dataset without records answers what its source declares.
- **Which views a dataset allows** — a drawing view is a `View` registered under the new discovery category `view`
  (`ImageView` is the first): `draws(field)` says which entries it draws, `render(record, size=)` answers a payload.
  `views_for(fields)` lists, per entry, the views that draw it, a package's own among them; a discovery service
  lists the category like any other (`docs/views.md`, `docs/architecture.md` §42).
- **A part of a picture, at an exact size** — `ImageView.render(record, extent=(x0, y0, x1, y1), size=(width,
  height))` draws a part of the picture in exactly that many cells: the whole picture resampled over the part, so
  neighbouring parts meet without a seam, a part of values on the whole picture's colour scale. `size` stays a number
  too (the longest side). An extent with no area, or reaching outside the picture, is refused.
- **A mask on its picture** — a record's `Mask` of class ids is an `Overlay` of `kind` `mask` on the picture it lies
  on (`describe_record` gives it a `frame` and a `canvas`, by the boxes' rule): `cells` on the raster's own grid at
  any size and extent, taken by nearest neighbour, `classes`, and `rows()` — the classes the whole mask holds with
  their share (`docs/views.md`, `docs/architecture.md` §44).

## [0.1.0a4] — 2026-11-26

### Added
- **A plan names what a run deletes** — `DatasetProcessor.plan()` asks its sink `planned_changes()` and lists the
  answers as the plan's actions, so `recordstream run --dry_run` prints them. A sink without the method plans as
  before.
- **`HDF5Sink` and `ZarrBatchSink` say what `overwrite` deletes** — their `planned_changes()` names the file or
  array a run replaces, with its size, so a dry run prints it. `storage.base.size_text` writes a byte count.
- **A run can be asked to stop** — `ProgressReporting.set_stop_request(question)`: a `DatasetProcessor` asks the
  question after each record and, on yes, finishes the record in hand, flushes its sink and returns; a workflow hands
  it to the step it runs and starts no further step. A plain `recordstream run` is unchanged.
- **A traced node's entry as a picture** — a summary of `Tracer.to_dict()` marks an image, a mask and a 2-D array of
  numbers with `picture: true`, and `Tracer.picture(node, entry, side, width=)` answers the PNG, the boxes of the same
  snapshot outlined over it (`recordstream.flow.picture`).
- **Groups of files as one record** — `GroupedFilesSource(root, pattern, prefix, pick, seed)`
  (`recordstream.sources.grouped`) serves a folder whose name starts with `prefix` as ONE record. `pick: next` gives
  another file of the group at every read, so every epoch trains on another one (the count is shared by every worker
  a loader starts); `first` and `seeded` give one fixed file per group, for a validation run.
  `GroupedFilesSink(path, root, file, group, prefix)` (`recordstream.storage.grouped_files`) writes that layout: each
  record's file copied into a folder per group, its place under `root` kept (`docs/sources.md`, `docs/storage.md`,
  `docs/architecture.md` §34).
- **Groups of records without moving a file** — `GroupedSource(source, groups, pick, seed)` wraps any indexable
  source and serves the records a groups file names together as ONE record, with the same `pick`; a dataset whose
  labels name its files by their place stays as it is. `GroupsFileSink(path, group)` writes the file from a run's
  records.
- **A budget of full reads for a key-restricted walk** — `with recordstream.projection.full_read_budget(n):` lets the
  walks in that block read at most `n` records in full (where a cheap answer falls short) and raises
  `FullReadsExceeded` past it. A cheap answer spends nothing, and a nested block keeps its own count. A caller that
  must answer at once runs its walk under a budget and hands a spent one to a background run.
- **A cheap twin may say what it knows of a value, and that an entry is absent** — `StandIn(samplerate=...)` carries
  attributes of the value it stands in for (an archive index's sample rate) and is still never an answer; `ABSENT`
  marks an entry the full record does not carry, counts as an answer and is left out of the walk's record, so a
  record without that entry is not read in full to learn so (`recordstream.formats`).
- **`ConfigStreamSource(config, key, scopes, apply_ops)`** (`recordstream.sources.config`) reads the stream another
  config defines — a path or `pkg://<distribution>/<path>` — so a second graph walks the same records without a copy
  of the dataset's definition. By default it reads the stream's source alone (the records as stored);
  `apply_ops: true` reads the stream with its ops. A key the config does not hold is refused, naming the keys it
  does (`docs/sources.md`).
- **`PadImage(height, width, value)`** (`recordstream.ops.image`) pads a picture to a fixed size — rows at the bottom,
  columns at the right, every added pixel `value` — its `Boxes` unmoved and their `canvas` the new size; a picture
  larger than the size is refused, never cut (`docs/image.md`).
- **`StitchImages` lays several pictures of a record out as one** — in a row, a column or a grid, each panel's own
  pixels, an optional title strip above each; a picture the record lacks is left out (`docs/image.md`).
- **`OpenMask`** — a 2-D boolean `Mask` opened by a `rows` × `cols` rectangle (erosion then dilation, `open_cells`):
  a speck or a stripe thinner than the rectangle goes, every shape the rectangle fits keeps its size. Its entries are
  declared by name when `field` names the mask.
- **`ConnectedComponents(dropped_output=...)`** — the cells of the components `min_area_bins` drops, as a `Mask`
  (`small_component_cells`, grouped as the boxes are); blank, the default, writes none.
- **An indexable source may answer a key-restricted walk through the ops after it** — a `Stream` with ops never
  reached its source's own `project`, so a question an archive's index could answer (which capture a window comes
  from) read every record whole. A source now offers `for_projection()` as an op does: a twin of the same records in the
  same order, `STAND_IN` where the payload would be. `Stream.project` runs the chain over the twin and reads `source[i]`
  for a record whose answer falls short. A twin of another length is not used.
- **`recordstream run` warns about a key nothing takes** — `recordstream run train.yaml --lrr 0.1` printed nothing and
  ran with the default; it now says `Override 'lrr' matched nothing and was ignored`, before the run, as liquifai does
  for a command that builds its objects itself. A key the config declares (`--max_files` beside a `max_files:` line)
  is never judged, and a key an object built later (`!lazy:`) takes counts as taken. A run started by a workflow
  warns the same way for a key the workflow handed it.
- **A key typed on a workflow's command line reaches its runs** — `recordstream run workflow.yaml --show_progress`
  hands every key the workflow does not use itself to each `RunConfig` it starts, after that run's `settings` and in the
  order typed; `--dry_run` shows the same commands. A key a workflow object takes, a key its document declares and the
  command's own options stay the workflow's. `RunConfig(forward=False)` keeps a run to its `settings`. `--help` and TAB
  list the runs' options after the workflow's own (the `liquifai.config_refs` entry point for `RunConfig.config`).
- The two entries above need a liquifai newer than 0.3.1. With liquifai 0.3.1 or older nothing is warned and no key
  is handed on: a run behaves as it did in 0.1.0a3.
- **`Mask.classes`** — a mask may name its values (`Mask(cells, classes=["road"])`: a cell holding `v` is
  `classes[v]`, a negative one background), as `Label.classes` and `Boxes.classes` do; it survives numpy operations,
  pickling and the item codec. `None` (the default) names nothing.
- **`RecordstreamError`**, the root of every error recordstream raises (`from recordstream import RecordstreamError`):
  `except RecordstreamError` catches them all, and each still is the builtin it was (`DrawSpecError` a `ValueError`,
  `WorkflowError` a `RuntimeError`, `OutOfMemory` a `MemoryError`), so an existing `except` keeps working.
- **`DatasetProcessor(stop=N)`** builds only `source[start:N]` — a quick run of a config's first records, or a
  resumed run that ends at N; `null` (the default) builds to the end, and a plan without it is as before
  (`docs/runnable.md`).
- **`FileSelection`** (`recordstream.sources.selection`) — the files of several folders ("sets") as records
  (`{file, set, relative}`), chosen by `pattern` (one glob or several), `exclude`, `max_depth`,
  `max_subfolders_per_folder` (each folder's first subfolders, at every level, so a few folders of every branch),
  `max_folders_per_set`, `max_files_per_folder` and `max_files`, so every config reading a dataset's files limits
  them the same way (`docs/sources.md`).
- **`recordstream <config>` runs a config** — `run` is the default command, so `recordstream config.yaml` is
  `recordstream run config.yaml`, with every flag and setting (`docs/runnable.md`).
- **A workflow's steps around its runs** (`recordstream.workflow`) — `Require(condition, message)` refuses before
  anything runs; `ReplaceFolder(path, marker)` empties a folder once, a marker in it making a re-run resume;
  `RunConfig(config, scopes, settings, …)` runs one config in its own process, a failed one stopping the workflow
  with its exit status. The conditions `EnvSet`, `FreeSpace` and `HasFiles` join `PathExists` / `Not` / `AllOf` /
  `AnyOf`, each saying what it checks (`docs/workflow.md`).
- **`recordstream run <config> --dry_run`** runs nothing: it prints what each step would check, delete, create and
  run, and exits 1 when a real run would stop; `--plan_format json` prints the plan as one line
  (`recordstream.workflow.Plan`). A runnable says what it would do through `plan()`; `DatasetProcessor.plan()` gives
  the records, the start, how many it builds and the sink, or why the source cannot be read. `--plan_format json`
  without `--dry_run` is refused (`Error: --plan_format only applies with --dry_run; …`, exit 1), running nothing,
  and a format other than `text` or `json` is refused naming both.
- **`Sequence(only=[...])`** runs the steps it names and every step without a name; a `Sequence` with a `name` is
  one step of the sequence around it, picked by that name, and its `title` names it in a plan.
- **`RunConfig(environment={NAME: value})`** runs its process with the variables a machine's run needs, each set
  only where the running environment leaves it unset; the dry run is asked in the same environment and its plan
  names what is set.
- **`DatasetProcessor(start: resume)`** asks the sink where it stopped — its `resume_index()` — when the run starts
  (`docs/runnable.md`).
- A workflow refusal is one `Error:` line and exit 1 (`--debug` keeps the traceback).
- **`DatasetProcessor(workers: auto)` picks how many records to build at once** — it measures record 0 in one
  worker (peak memory, cores, GPU memory), then builds as many at once as the machine's free memory, cores and GPU
  hold, following the free memory while it runs; the log says what decided the count (`docs/runnable.md`). The
  default stays `workers: 1`.
- **A memory guard on every run on workers** — a fixed count is lowered when the measured records do not fit, no
  record starts while free memory is under the reserve (2 GB, or a tenth of the machine), and a run under it with one
  record building stops with `recordstream.resources.OutOfMemory` instead of driving the machine into swap.
- `psutil` is a dependency (it reads the machine's free memory).
- **`DatasetProcessor(start=N)` resumes a run** — it builds only `source[N:]` (a `RangeSource` over the source), the
  records a whole run gives at those indices, one at a time or on workers; an unindexable source is refused
  (`docs/runnable.md`).
- **`FilesSource(exclude=…)` holds a FOLDER out** — a glob holding a slash is matched against the path relative to
  `root` (the whole path for a `files` list), `*` crossing folders: `exclude: "*/dvb*/*"` leaves out every file
  under a folder whose name starts with `dvb`, one level down. A glob without a slash still matches the file's name
  alone, as before (`docs/sources.md`).
- **`DifferenceSource(source, remove, key, compare)`** (`recordstream.sources.difference`) — `source` without every
  record whose `key` a record of `remove` also carries (a test set left out of a training pool); `compare` is
  `value`, `name` (the file name, any folder) or `stem` (that name less its extension). The keys are read through
  each source's projection, once (`docs/sources.md`).

### Changed
- **recordstream requires liquifai 0.4.0, confluid 0.5.0 and loggair 0.3.0** (`liquifai>=0.4.0`, was `>=0.2.0`;
  `confluid>=0.5.0`, was `>=0.4.1`; `loggair>=0.3.0`, was `>=0.2.0`): `recordstream run`'s dry run, default command,
  forwarded flags and undeclared-scope refusal are tested against them, and liquifai 0.4.0 requires confluid 0.5.0.
- **The licence is now the PolyForm Noncommercial License 1.0.0** (`LICENSE`, `pyproject.toml`): free for personal, academic and other noncommercial use; commercial use needs a separate licence from the author. It was MIT; the versions released under MIT keep that licence.
- **A `Sequence` checks every step before its first step runs** — each step is built and planned first, and a failed
  check stops the workflow there, naming the step. A step whose inputs an earlier step writes says
  `checked_first: false` (a `RunConfig`).
- `ModelPredict(device=…)` runs a named device this machine lacks on the machine's best one (cuda, then mps, then
  cpu) and says so once in the log — a pipeline written for `cuda` runs on a Mac's GPU or a CPU-only machine; a device
  the machine has, `cpu` included, is used as written.

### Fixed
- **A record contract no longer sends a key-restricted walk back to full reads** — a `RecordContract` at the end of a
  chain refused a cheap twin's `STAND_IN`, so every record was read whole. `RecordContract.for_projection()` hands
  the walk the same check with a stand-in and `ABSENT` accepted; a missing entry and a wrong type are still refused,
  and the contract of a full read is unchanged.
- **The dry run of a workflow that cannot be planned is one `Error:` line** — `recordstream run <workflow> "only=[nope]"
  --dry_run` printed a traceback; it now prints `Error: Sequence: only names nope — the steps are named: …` and exits 1,
  as the real run does (`--debug` keeps the traceback).


## [0.1.0a3] — 2026-10-14

### Added
- **`ConvertToImage` keeps or follows a side** — `width` / `height` may be `None` (that side stays as the source
  has it; both `None` is no resize), `0` (that side follows the other, aspect ratio kept) or a size; `0` and `0`, the
  default, still bound the longest side by `max_size`. A `None` beside a `0` is refused (`docs/image.md`).
- **`FilesSource.paths()`** — every file the source serves, in record order, from one listing (`source[i]` lists a
  `root` folder again on every access).
- **`Quantity(value, kind)`** (`recordstream.quantity`) — a number written with its unit (`2.5 MSa/s`, `250k`,
  `1 MHz`, `5 ms`) as a value node that IS the number: a graph wires it into a number setting by `!ref:`, and a
  settings form shows its `value`. `kind` (`rate`, `frequency`, `time`, `any`) refuses a number written in another
  kind's unit, naming what it takes. `parse_quantity` gains `units=` (refuse any other unit) and `quantity_unit` says
  which unit a number was written in.
- **`remembered`, `remembering`** (`recordstream.draws`) — a generator's check decorated with `remembered` answers a
  question it has answered before (the same settings, field for field) from memory: the same verdict, the same
  refusal; `ignore` leaves out settings a part of the check never reads; `remembering(False)` asks every time
  (`docs/sources.md`).
- **`DatasetProcessor(workers=N)`** builds a run's records in N spawn processes — record `i` is `source[i]`
  through the ops in a worker — and hands them to the sink in index order, so the files are the ones a
  sequential run writes; at most `2 × N` records at once. Needs a source with `len()` and `[i]`; a
  stream-level op or a `chunk_size` is refused (`docs/runnable.md`).
- **`Grid(field, low, high, step, spacing, count, ratio)`, a draw on a grid** — every point a whole multiple of
  `step`, spread `linear` (every multiple), `log` (`count` points) or `power` (`low × ratio^n`); its numbers may be
  written with their unit (`low: 1MHz`, `high: 2.5 MSa/s`, `step: 100kHz`), read by `parse_quantity`
  (`docs/sources.md`).
- **A class whose constructor runs its own `check()` declares `checked_on_construction = True`** — the draws
  then check each value they try once, by the constructor, instead of again after it (`docs/sources.md`).
- **`ConvertToImage(vmin, vmax)`** pins the grey scale: the value that becomes black and the value that
  becomes white, the same for every record; without them the op stretches each array to its own extremes
  as before. Values outside are clamped; `vmax` not above `vmin` is refused (`docs/image.md`).
- **A `GraphContract` record entry can be wired** — `delivered: {input: image}` reads the root's `input` from the
  record key `image`; `stream()` hands the records on with the entry under the root's name, `wired_entries()`
  answers the map. An entry named like an output or like a parameter of a delivered object is refused at
  declaration time (`docs/graph-contract.md`).
- **A `GraphContract` slot the host can do without is declared under `optional`** — never missing, checked
  like an output when something is wired into it; a slot both required and optional, or optional and named
  like a parameter of a delivered object, is refused (`docs/graph-contract.md`).
- **`ReadImage.produces`** — `{output: "Image"}`, the entry it writes, so an editor offers it as an output
  (`docs/sources.md`).
- **A source declares the entries its records carry with `produces`** — `HuggingFaceSource.produces` answers
  from its settings and the dataset's description (`image`, `class`, then every kept metadata column as a
  `Label`), so an editor offers them as outputs that follow the dataset; `described_columns(path, name,
  revision)` reads the description without a row and remembers it per process (`docs/sources.md`).
- **`recordstream.sources.draw.DrawSource` and the draws `Choice` / `Uniform` / `Span` / `Repeat`
  (`recordstream.draws`)** — a generator's settings drawn anew for every record. The draws run top to
  bottom and each picks only among the values the generator accepts given the draws above it (its
  constructors and `check()` judge), so every record is a valid example; a `Choice` with no values
  takes every value the setting's type allows, a `Uniform` the setting's own range. Each record carries
  the drawn generator's settings file under `settings`, and depends only on the seed and its index.
  A list of draws that cannot be met raises `DrawRefused` with the generator's reason; a spec that
  cannot be read, `DrawSpecError`. A `field` step `name[i]` reaches an element a list setting already
  holds (`road.lanes[1].position`); an index past the list's end is a `DrawSpecError`. A `Repeat`
  among a `Repeat`'s `each` grows a list inside each element it adds. Usage: `docs/sources.md`.
- **`GraphContract`'s class-vocabulary slot is `classes`** — an output slot named like a constructor
  parameter of any class the graph delivers is refused at declaration time (confluid broadcasts the
  slot's value into that parameter; measured on `class_names` beside a `Stream`), and the slot accepts
  a typed list or a wired source that declares its class names (`docs/graph-contract.md`).
- **`recordstream.flow.Tracer`** — one record through a `Stream` or a `FlowGraph` on the engine's
  own kernel, a snapshot per node (`ops[i]` for a Stream, the step keys for a flow). `check(seed)`
  refuses an unmet need before anything runs, located at the node, and carries flags across nodes;
  `run(seed, until=node)` pauses BEFORE a node; `step()` / `resume()` continue; `rerun_from(node,
  **params)` rebuilds ONE node through its constructor from its current values and recomputes only
  from there on (a refused value leaves the trace untouched); `value(node, entry)` hands out the
  real object; `to_dict()` is JSON with arrays summarised. Snapshots are references unless
  `copy_snapshots=True`; an op that edits its record in place is flagged `in_place`.
  Usage: `docs/trace.md`.
- **`recordstream.flow.subgraph.Subgraph`** (also `from recordstream.flow import Subgraph`) — a
  `flow:` mapping used as ONE op, written inline in the step that uses it (`steps:` the flow grammar,
  `result:` the inner step whose record it returns; blank = the last). The inside runs on the same
  kernel as any flow. `consumes` / `produces` / `flags` are derived from the inner ops (`produces` and
  `flags` from the steps on the lineage of `result` only — the record the subgraph returns). Refused
  before the first record, naming the outer step and the line of the subgraph that refuses (the inner
  marker of a nested one): a `result:` naming no inner step, a 1→N
  expanding inner op, an inner `from:` / `merge_from:` / `bind:` naming a step outside, a `from:` or
  `merge_from:` written inside an inner op's `!class:` marker, and an outer `bind:` / `from:` /
  `merge_from:` reading a step inside a subgraph. One subgraph is used twice by copying its block or by
  `steps: {include: prep.steps.yaml}` in each use. Usage: `docs/graph.md` → "Subgraphs".
- **`Tracer` looks inside a subgraph step** (in a `FlowGraph` or a `Stream`'s ops list): its inner
  nodes follow it in `names` as `prep/grey` (`ops[1]/grey`, nested `prep/inner/x`), and `run(until=…)`,
  `step()`, `resume()`, `rerun_from()`, `value()`, `statuses`, `generations`, `check()` and
  `to_dict()` take them (`to_dict` rows carry `parent`, a subgraph row `inner`).
- **`recordstream.flow.StepReferenceError`** — the `ValueError` a `from:` / `merge_from:` / `bind:`
  naming no earlier step raises; its `key`, `ref`, `target`, `step` and `param` say which reference.
- **`check_chain(..., raised=…)`** — the flags already raised when the chain starts (the steps ahead of
  a subgraph, when the chain is its inside). Default: none.

### Changed
- **`Choice` asks the generator only about the value it picks**: a refused value is dropped and another picked among
  the rest. Each accepted value keeps its weight's share of the accepted ones, but a seed now draws other records.
- A `flow:` step name may not contain `/` (it names a node inside a subgraph, `prep/grey`):
  `flow: step name 'prep/grey' may not contain '/' …`.
- `parse_flow` no longer changes the steps mapping it is given: a bare marker's `from:` /
  `merge_from:` / `bind:` are read off a copy, so parsing the same steps twice wires the same graph.
- `Tracer` with `copy_snapshots=True` reruns a first node from a copy of the record as it arrived, so a
  first node that edits its record in place gives the same result on every rerun; a refusal raised while
  a tracer builds its plan starts with the tracer's `where`.
- A `Stream` holding a stream-level op (`Parallel`) opens every subgraph member before the first
  record and names it by its own index in `ops`.

### Fixed
- **`DrawSource`'s settings file names every class by its importable path** (`confluid.dump(..., qualified=True)`):
  a bare registry name is unambiguous only among the classes registered when the record was written, so once a
  second package with a class of the same name was installed the file no longer loaded (`'Road' is registered
  by 2 classes, so a bare lookup cannot choose between them`).
- **`Stream.parallel(workers, window=2)` and `FlowGraph.parallel(workers, window=2)` keep at most
  `window × workers` records in flight** and drop each once yielded. They submitted the whole source
  first and held every result until the last: 200 records of 1 MB peaked at 204 MB in the parent (now
  9 MB), the first record waited until the whole source was read, and stopping after 5 records waited
  until the other 195 were processed. `window` (records per worker, at least 1) is new; widen it when a
  few records take far longer than the rest (`README.md`). The `Parallel` op takes the same `window`;
  its default, 2, is the limit it already had. Its `workers` and `window` accept 1 or more, so a config
  with `workers: 0` is refused when it is loaded, naming the file and line, instead of at the first record.

## [0.1.0a2] — 2026-09-27

### Added
- **`recordstream.__version__`** reports the installed version, read from the package metadata
  (`importlib.metadata.version("recordstream")`), so it always matches `pyproject.toml`; an uninstalled
  source tree reports `0.0.0.dev0`.
- `recordstream.ops.contract.RecordContract` — a pass-through interface op asserting what
  each record carries at the boundary where it sits (`fields`: record key → registered
  item type name, `"*"` = present with any type). One class serves input and output
  boundaries, decided by position in the ops list; a violation raises `ContractError`
  naming the boundary, record ordinal, offending entry, and the entries present.
- **Chain contracts.** An op may declare `consumes` / `produces` (record key → item type),
  `reports`, `flags` and a per-instance `requires`. `check_chain(ops, provided=…, where=…)`
  walks a chain once and raises `ChainContractError` naming the op for an unmet `consumes`,
  a flag no earlier op raises, or a flag or report name declared twice. A chain that
  declares none of these passes unchanged. `flag_producers(ops)` maps each flag to the op
  that raises it.
- **Algorithms.** `Algorithm` with the slot declarations `Param` / `Input` / `Output`: an op
  states what it is tuned by, what it reads and what it computes, and writes `compute()`.
  Run as an op, it reads each input from the record entry of the same name and writes each
  output the same way (`keys` names other entries; `Output(replaces=...)` writes back where
  an input was read). The constructor, the settings schema, the output sockets, `consumes` /
  `produces` for `check_chain`, and `algorithm_spec()` are derived from the declarations.
  `run(**inputs)` computes without a record.
- **`ClassNamesOutput`** — the class vocabulary a pipeline delivers, as a graph output
  (`class_names`, `num_classes`); **`ClassNamesScan`** derives one by walking a source's
  label column, for a source that declares none.
- **File lists.** `FilesSource` delivers file paths as `{file}` records, from an explicit
  `files` list or from a folder (`root` + a `pattern` glob: `"*/*"`, `"**/*"`,
  `"one_dir/*"`). Directories and dotfiles are never listed, a pattern that matches nothing
  raises naming the folder and the pattern, and `files` together with `root` is refused.
  An `exclude` glob keeps a paired format's companion half out of the listing.
  `ReadImage` decodes the named file into an RGB `Image`; a file it cannot open passes
  through unchanged.
- **The file-format registry** (`recordstream.formats`). A package registers a
  `FileFormat` under the `recordstream.formats` entry-point group (`FORMAT_GROUP`);
  `file_formats()` lists what is installed. `ReadFile` decodes a `{file}` record through
  the format that matches it and refuses an unknown file naming the installed formats.
  `FilesSource` leaves out exactly the files an installed format consumes as a companion;
  `sibling()` / `bare_name()` pair a file with its companion. No formats ship in
  recordstream itself.
- **Answers from metadata alone.** A format may implement `scan` / `scan_file` to answer
  from its sidecar or header without decoding the payload. `Stream.project` runs that
  cheaper chain and re-runs the full one for any record it could not answer
  (`formats.answers`, `STAND_IN`). Every view source (`RangeSource`, `ConcatSource`,
  `DatasetSplit` views, `FilesSource`) forwards a key-restricted walk through
  `project_indices`, so projecting through a view keeps the source's fast path.
- **Detection review.** `ConvertToBoxes` / `ConvertFromBoxes` convert between canonical
  pixel xyxy and a source's own box layout; `box_iou`, `match_boxes` and `size_bucket`
  back review metrics. `Boxes` carries an optional `classes` vocabulary, like `Label`.
  `HuggingFaceSource.class_names` reads a detection dataset's nested vocabulary
  (`objects.category`).
- **`Normalize`** — per-channel standardization, `(x / max_value - mean) / std`, with
  ImageNet defaults; a uint8 `Image` comes out a float32 `Image`.
- **`Scale`** (`recordstream.ops.numpy`) maps a value range onto another,
  `[source_min, source_max]` → `[target_min, target_max]` (default `0..1`). A blank source bound
  is the integer type's full range, so a bare `Scale` takes `uint8` to `0..1`; a 12-bit sensor
  in `uint16` names `source_max: 4095`. A blank bound on a float is refused.
- **`ToType`** (`recordstream.ops.numpy`) casts to one of `float16` / `float32` / `float64` /
  `complex64` / `complex128` / `uint8` / `int16` / `int32` / `int64`, values unchanged. It
  refuses complex → real and values an integer type cannot hold.
- **`ConvertMode`** (`recordstream.ops.image`) forces a channel layout — `RGB`, `RGBA` or `L` —
  on `uint8` images; anything else is refused.
- `Scale`, `ToType` and `ConvertMode` change every `Image` when `field` is blank (never a
  `Mask`) and exactly the named entry when `field` is set.
- **`RandomNumber`** — a uniformly random number; wire the op itself for a fresh draw per
  record. **`PutField`** puts a value into the record under `key`; a callable value is
  called per record.
- **`ModelPredict`** gains `predict_batch` (one forward per chunk of records), `batch_size`,
  and `frame` (detection boxes scaled back to the size of a named entry).
- `HuggingFaceSource` reads only the dataset columns a projection asks for, and declares
  `class_names` as an output.

### Changed
- `ModelPredict(device=…)` defaults to `"auto"` (cuda, then mps, then cpu) and accepts only
  `auto` / `cpu` / `cuda` / `mps`; naming a device the machine lacks raises, listing the
  devices it has.
- A classification `ModelPredict` adds the confidence (the max probability) under `score`
  beside the predicted label; `score=""` turns it off.
- `ModelPredict` calls a model's `solidify()` only to build it and keeps calling the model
  it was given; the value `solidify()` returns no longer replaces it.
- **`ToTensor` converts and nothing else**: an array becomes a CHW tensor of the same element
  type, so `uint8` pixels arrive as a `uint8` tensor. It takes `field` and `output` only; the
  channel layout is `ConvertMode`, the value range `Scale`, the element type `ToType`, each
  placed before it. `to_tensor(img)` likewise takes the array only.

### Fixed
- **Array items keep their attributes through pickling**, so they survive a spawn worker
  (`Stream(...).parallel(n)`, `FlowGraph.parallel`, a DataLoader worker) in both directions.
  Before, every declared attribute came back as its class default: an `Image` with
  `layout="CHW"` arrived as `"HWC"` without an error, and a `db` spectrogram arrived as
  `scaling="none"`. Every `NDArrayItem` subclass inherits the fix. Storage was never
  affected, because it goes through the item codec.

## [0.1.0a1] — 2026-08-25

First public pre-release. The surface it ships:

### The record model
- A record is a plain `dict` of typed values — `Image`, `Mask`, `Boxes`, `Label`,
  `MultiLabel` — each owning its own metadata. Key names carry meaning; there is no
  wrapper container and no role tags.
- Array-backed items subclass `NDArrayItem`, so numpy operations preserve their declared
  attributes. Structured items are dataclass wrappers. `register_item` opens the set to
  any package.
- `recordstream.io` is the serialization codec, so an externally registered item type
  round-trips through storage with no backend change.

### The engine
- One step-graph engine behind two facades: `Stream` / `JointStream` for the dataset
  surface (`__len__` / `__getitem__` / `.batch` / `.parallel` / `.project`), and
  `FlowGraph` for a `flow:` document of named steps with `from:` / `merge_from:` /
  `bind:` edges. An `ops:` list is the same engine's linear spelling.
- Ops dispatch on value type: a `Transform` samples its parameters once per record and
  applies a per-type kernel to every value it handles.
- Bare albumentations and torchvision `transforms.v2` transforms run as-is through the
  op-family dispatch — one call is one joint draw across image, mask and boxes. The
  family registry (`register_op_family`) is open to other libraries.
- 1→N expanding ops fork the remaining subgraph, in every route including spawn-parallel.
- Multiprocessing uses the `spawn` context; `ensure_materialized` and the OpenCV thread
  guard cover the two fork hazards a forked loader hits.

### Storage
- HDF5, Zarr and Directory sinks, each with a matching source, over the `typedrecord-v1`
  layout.
- Metadata is queryable without loading arrays: the `SupportsMetadataScan` protocol plus
  `MetadataFilterSource`.

### Sources and projection
- `HuggingFaceSource`, `DatasetSplit` train/val/test views, `RangeSource`, `ConcatSource`.
- Every source names the data it reads through `dataset_uri` / `dataset_url`, and a view
  propagates the handle verbatim.
- Key projection (`project`, `iter_key`, `first_value`, `num_classes`, `class_names`),
  the fittable `LabelMap`, and class-balance statistics.

### Running
- `recordstream run <config.yaml>` runs any Confluid-wired runnable — a trainer, an
  evaluator, a dataset processor, a workflow. The `@entrypoint` markers are the dispatch
  table for a runnable that drives several tasks off one `task` knob.
- Workflow combinators (`Sequence` / `Conditional` / `Switch`) plus predicates, so a
  resume-safe multi-stage pipeline is one document.

### Batching
- `collate_records` (the `"record"` default) and `collate_list`, differing in one
  decision — whether array payloads stack — plus the read-back half (`batch_values`,
  `batch_boxes`, `batch_tensor`, `batch_metadata`, `multi_hot`).
- `recordstream.keras.RecordSequence` is the Keras `PyDataset` half, since Keras 3 has no
  `DataLoader` to do the row scheduling.

### Install shape
- The core engine is numpy and installs no ML framework. `[torch]` adds the pieces that
  genuinely produce tensors; `[keras]` adds the `PyDataset` adapter and names no compute
  engine; `[vision]` enables the bare torchvision transform family.
