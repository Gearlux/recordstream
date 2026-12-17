# RecordStream architecture

The *why* behind recordstream's module boundaries and mechanisms. The user-facing documentation
([README](../README.md), the per-topic `docs/*.md`) shows **how to use** each surface; this
document records **why the surface is shaped the way it is** — so a reader who asks "why does this
module exist?" finds the answer here instead of reverse-engineering it from git history.

Maintenance rules:

- Every record keeps the five elements **Context → Decision → Consequences → Example → What you
  may change**, undated (see the workspace `AGENTS.md` → "Architecture Decisions Are Documented").
- A change that alters a mechanism updates its record **in the same change**.
- A superseded decision is **deleted**, not archived: whatever it still binds is folded into its
  successor record. History lives in git, not here.

## The system at a glance

| Layer | Modules | What it is | Where the *why* lives |
|---|---|---|---|
| Data model | `items.py`, `io.py` | A record is a plain `dict` of typed values; one codec serializes any value | [§1](#1-the-record-data-model-and-the-type-dispatched-op-engine), §14, §37 |
| Native ops | `transform.py`, `dispatch.py`, `ops/*` | Type-dispatched `Transform`s (kernels, `field=`), type-changing ops, composing ops | [§1](#1-the-record-data-model-and-the-type-dispatched-op-engine), [§6](#6-every-knob-is-a-declared-parameter--the-enable-toggle), §20 |
| Algorithms | `algorithm.py` | Declared params / inputs / outputs; the op, constructor, schema and chain contract are derived | §21 + [algorithm.md](algorithm.md) |
| Library interop | `core/families.py` (`_apply_op`, `register_op_family`) | External libraries run as-is through the op-family dispatch: no adapters | [§1](#1-the-record-data-model-and-the-type-dispatched-op-engine) |
| Engines | `core/` (`Stream`, `JointStream`), `flow/` (`FlowGraph`) | One op-application chokepoint; one per-record kernel behind two authoring forms | [§3](#3-the-graph-is-the-execution-model--the-lowering-pass-was-deleted), [§5](#5-the-engines-own-callable-wrappers-live-in-core), [§12](#12-core-and-flow-are-packages-too--layered-by-import-direction) |
| Graph wiring | `flow/steps.py`, `flow/parse.py` | Fan-out, fan-in and cross-step values are step GRAMMAR (`from:` / `merge_from:` / `bind:`), never ops | [§3](#3-the-graph-is-the-execution-model--the-lowering-pass-was-deleted) + [graph.md](graph.md) |
| Subgraphs, contracts, tracing | `flow/subgraph.py`, `ops/contract.py`, `flow/trace.py` | A flow used as ONE op; a pipeline's declared interface, checked before it runs; one record through the kernel, probed | §23, §15, §16, §22 |
| A graph's settings, session, tools | `flow/settings.py`, `flow/session.py`, `flow/document.py`, `mcp_server.py` | The values a person changed live beside the graph; a graph on one record; the same functions as MCP tools | §52, §53 + [settings.md](settings.md), [session.md](session.md), [mcp.md](mcp.md) |
| Compute backends | `compute.py` | A kernel has an implementation per backend; a track (step, graph, machine) picks one | §50 + [compute.md](compute.md) |
| Sources | `sources/*`, `draws.py`, `formats.py`, `projection.py` | One class per module; view sources forward a key-restricted walk; a file format may answer from metadata | [§11](#11-sources-are-a-package-one-class-per-module--and-the-module-path-is-the-contract), §17–§19, §24, §31, §33, §34 + [sources.md](sources.md) |
| Identity | `uri.py`, `record_id.py`, `parts.py` | A dataset has a URI, a record an id that survives every view, a part an id read from its parent's | [§13](#13-dataset-identity-is-a-protocol-and-a-view-propagates-it-verbatim-recordstreamuri), §35, §40, §41, §47, §48 |
| Batching | `collate.py`, `batch.py`, `keras.py`, `loaders.py` | Grouping is the engine's; stacking is a pluggable registry; the read-back sits beside it | [§2](#2-batching-is-two-stage-collation-is-a-pluggable-registry-recordstreamcollate), [§10](#10-the-frameworks-batching-half-lives-beside-the-collate-recordstreamkeras) |
| Storage, derived values, tags | `storage/*` | The `typedrecord-v1` key-group layout over the codec; metadata scans without array loads; values kept by what computed them; tags by id | [§1](#1-the-record-data-model-and-the-type-dispatched-op-engine) (contracts), §36, §43, §45, §49 + [storage.md](storage.md), [tags.md](tags.md) |
| Introspection & serialization | `discovery.py` | Callable↔string identity and registration-free module scans | [§4](#4-callablestring-serialization--passive-introspection-recordstreamdiscovery), §25 |
| Runnables & workflows | `runnable.py`, `workflow.py`, `processing.py`, `resources.py`, `cli.py` | `run()` objects, entry-point markers, combinators, the one `recordstream run` runner | [§7](#7-the-entrypoint-markers-are-the-dispatch-table-run_entrypoint), [§8a](#8a-the-autograd-marker-is-named-for-the-framework-its-flag-for-what-it-decides), §28, §32 + [runnable.md](runnable.md), [workflow.md](workflow.md) |
| Model boundary | `outputs.py`, `predictions.py`, `ops/predict.py`, `sliding.py`, `core.ensure_record_dataset`, `labels.py` | Dataset normalization in, prediction contracts and sinks out, class-balance statistics, the model's step | [§8b](#8b-the-model-boundary-belongs-to-the-package-that-reads-it), [§9](#9-torch-is-an-extra-the-engine-is-numpy), §30, §39, §51, §80 + [predictions.md](predictions.md) |
| Describing and drawing | `describe.py`, `payloads.py`, `views.py`, `summaries.py`, `frames.py` | A record is drawn as a payload, coloured afterwards; a dataset is described from one record | §38, §42, §44, §46 + [views.md](views.md) |
| Rust crate | `rust/recordstream` | The record model and the step kernel, following the Python kernel name by name; a graph file loaded with its settings, its ops built through confluid's registry; the trace and the graph tools over MCP; subgraphs | §54, §55, §56, §57, §60 + [rust.md](rust.md) |

## 1. The record data model and the type-dispatched op engine

**Context.** The rejected alternative was a bespoke record container: typed items (that part was right) wrapped in a
`Record` class with per-key role tags, plus an adapter registry that wrapped every external library transform before
it could touch a record (two adapter classes, a coercion registry and about 170 generated per-transform wrapper ops).
The role tags repeated what key names already say (`"mask"` *is* the mask), and dict-native libraries were kept away
from a carrier they could have consumed directly: torchvision `transforms.v2` walks dicts, albumentations takes named
kwargs. "Where does augmentation come from?" had three answers.

**Decision.** One carrier and one op engine.

- **A record is a plain `dict`** (`recordstream.items.Record = Dict[str, Any]`) of **typed values**: `Image`, `Mask`,
  `Boxes`, `Label` and the other items of `items.py`, array-backed ones on the base `NDArrayItem`; an open registry
  (`register_item`); uniform payload accessors (`item_data`, `with_data`). No container class, no roles: **key names
  carry meaning**, and a scalar side value is just another key. Metadata is an attribute of the typed value
  (`Image.layout`, `Label.classes`) or another key. Items are deliberately NOT confluid-`@configurable`: an ndarray
  subclass builds through `__new__`, which fights the `__init__` validation wrap.
- **Native ops are type-dispatched `Transform`s** (`recordstream/transform.py`): `get_params(record)` draws shared
  parameters ONCE per record, per-type kernels (`@MyOp.kernel(ItemType)`, MRO-aware registry in `dispatch.py`) apply
  to every handled value, `field=` pins one key. The second shape, a type-CHANGING op (`Threshold`: array→`Mask`,
  `ConvertToImage`: array→`Image`), overrides `__call__`, resolves its source
  by an explicit `field=` or the first value of the natural type, and raises a `ValueError` naming the record's keys
  on a miss.
- **External libraries run AS-IS through the op-family dispatch** (`recordstream.core.families._apply_op`). An
  albumentations op receives its own kwarg vocabulary (the `image` / `mask` / `masks` / `bboxes` / `keypoints` /
  `labels` keys present in the record; one call = one joint draw; array outputs re-wrapped in the incoming item type).
  A torchvision-v2 op is called on the dict. Everything else is `op(record)`, `None` = drop. The families are an open
  registry, `register_op_family(name, matcher, invoker)`: the built-ins register through the same call, dispatch
  checks the last registered first, and a family is detected by MRO module name, with no import.
- **`Pipeline(transforms=[...])`** is the sequential composer. Every composing op applies its inner ops through
  `_apply_op`, so a bare library transform nests wherever a native op does.
- **A tensor is a plain value.** `ToTensor` writes a live CHW `torch.Tensor` under its key: `collate_records` stacks
  tensors, storage converts with `to_numpy` on write. An `Image` cannot hold one (`NDArrayItem.__new__` runs
  `np.asarray`); a typed tensor item base is open work (`TASKS.md`).
- **Storage is the record key-group layout `typedrecord-v1`.** Everything serializes through the `io.py` codec; a
  plain value rides the `"plain"` tag. There is no reader for another layout: an old or untagged store raises in
  `storage/base.py::require_record_format` (user ruling: re-generate, never add legacy readers).
- **Projection and collation are key-addressed**: `project(source, keys)`, `iter_key`, `num_classes(key="class")`;
  the default collate is `"record"` (§2).
- **An array item carries its attributes through pickle.** numpy's `ndarray.__reduce__` stores the array only and
  rebuilds through a bare `ndarray.__new__`, so every declared attribute fell back to its class default on the way to
  a spawn worker. Measured: an `Image` with `layout="CHW"` arrived in a `.parallel(2)` worker as `"HWC"`; serial runs
  never pickle and showed nothing. `NDArrayItem` defines `__reduce__` / `__setstate__`: numpy's own state plus a dict
  of the `_item_attrs` values. A registered subclass gets it for free. Storage does not use it (it goes through the
  codec, and the directory backend loads with `allow_pickle=False`), so no on-disk format depends on it.

**Consequences.**

- No adapter surface: a library's new transforms are usable the moment the library has them, and a NEW library is
  one `register_op_family` call from any package.
- Cross-key consistency is the library's own joint draw for augmentation and `get_params`-once for native ops.
- YAML needs no special form: a bare `!class:albumentations.HorizontalFlip {p: 0.5}` sits in an `ops:` list like a
  native op (deferred markers are built at route entry).
- The albumentations vocabulary is load-bearing: a value is augmented only under one of the library's key names.
  Routing is an explicit `RenameField`, never engine magic.
- **Contracts that outlive refactors:** the half-open pixel xyxy `(x0, y0, x1, y1)` order of
  `connected_component_boxes` (every `Boxes` producer emits it, §14); the `typedrecord-v1` tag with no second reader;
  the albumentations key vocabulary; the `"module:qualname"` callable-path format (§4).

**Example.** One `Stream` ops list mixing both worlds, no wrappers:

```python
import albumentations as A
from recordstream import Stream, Image, as_transform

stream = Stream(source=records, ops=[
    A.Compose([A.HorizontalFlip(p=0.5)],
              bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"])),
    A.GaussNoise(p=1.0),                                 # bare library op, as-is
    as_transform(lambda d: d - 0.5, handles=(Image,)),   # native type-dispatched op
])
```

```yaml
ops:
  - !class:albumentations.HorizontalFlip
    p: 0.5
  - !class:recordstream.ops.numpy.Threshold
    low_level: 0.5
```

**What you may change.**

- **A new item type**: one class + `@register_item` (array-backed: subclass `NDArrayItem`, declare `_item_attrs`).
  Usage: [record-model.md](record-model.md).
- **A new per-type behaviour for an existing op**: `@Op.kernel(ItemType)`, no core edit.
- **A new library family**: one `register_op_family(name, matcher, invoker)` call, with module-level functions so a
  spawn worker rebuilds the registry. Never an adapter or wrapper class. A fork shadows its base library by
  registering later. Usage: [record-model.md](record-model.md) → "A new library family"; pins:
  `tests/test_op_families.py`.
- **A subclass overriding `__reduce__` / `__setstate__`** must EXTEND the base ones (call `super()` and add to the
  state). `tests/test_items.py::TestPickle` round-trips every registered array item type at every pickle protocol,
  and through `Stream(...).parallel(2)` and `FlowGraph(...).parallel(2)`.
- **The on-disk layout**: a change means a NEW tag and a re-generation story, never a silent dual-read path.

## 2. Batching is two-stage; collation is a pluggable registry (`recordstream.collate`)

**Context.** Turning N pipeline items into one batch has two halves. **Grouping**: the engine yields groups of N
items (`Stream.batch` / `FlowGraph.batch` yield lists; a torch `DataLoader` hands its `collate_fn` a list).
**Stacking**: a collate function turns one group into one batched carrier. The engine owns grouping and must NOT own
stacking, because stacking is task-shaped: every consuming project had shipped its own task collate, and their
batched-metadata conventions had drifted apart. And every model boundary then has to undo the stacking; two consuming
projects had each written that read-back privately, nearly line for line.

**Decision.**

- `recordstream/collate.py` is a registry of collate functions keyed by representation: `register_collate(key)`,
  `get_collate(key)`, `registered_collates()`, `collate(items, key=None)`.
- The default is **`"record"`** (`collate_records`): N record dicts into ONE batched record. Per key, typed values
  encode through the `io.py` codec, payloads stack (torch → stacked tensor, numpy → stacked array, else a list), each
  declared item attribute becomes a LIST of per-record values on the one batched item, and a plain value batches as
  a plain list. Every record of a batch carries the same keys; a mismatch raises.
- **Only shape-generic, parameter-free collates register** (user ruling): `"record"` and `"list"`, which differ in
  one decision, whether array payloads are stacked. A task's batch shape depends on what the task decided (which keys
  are input and target, an int id or a multi-hot target, a channels-last transpose). A registry string cannot carry
  that, and a registered `"tuple"` with default keys baked in would silently use the wrong keys. A task-shaped
  collate is a callable passed to the slot that takes one (`DataLoader(collate_fn=...)`,
  `RecordSequence(transform=...)`).
- The string keys exist for **tools an AI client calls**: a JSON argument can carry `"collate": "list"` but never a
  function, and a tool schema can offer the legal values only if the set can be listed at run time. In Python, and in
  YAML through a dotted `!ref:`, passing the function stays the normal path.
- **The read-back lives here too** (`recordstream.batch`): `batch_values`, `batch_tensor`, `batch_metadata`,
  `multi_hot`. It is the collate's convention read backwards and carries no task opinion: turning class names into an
  `[N]` int64 tensor stays the model boundary's one explicit step.

**Consequences.**

- The engine stacks by key and item type and never learns a task.
- Item metadata batches one way: `batch["image"].layout == ["HWC", "HWC", ...]`.
- A task whose batch the generic rules cannot express (detection's ragged per-record boxes) opts out and emits its
  model family's own contract: [record-model.md](record-model.md) → "Batching".
- Registration happens at module import, so a key exists only once its module is imported. Re-registering a key
  overwrites it.
- A classifier's `[N]` ids, a multi-label `[N, C]` multi-hot and a segmenter's `[N, H, W]` mask all start from
  `batch_values` and are shaped by a small function the consumer keeps. One shared helper for the three would be a
  task switch, the thing the registry exists to avoid.

**Example.**

```python
from torch.utils.data import DataLoader
from recordstream import Stream, batch_metadata, batch_tensor, batch_values, collate, collate_records

batch = collate([stream[0], stream[1]])                   # the "record" default
batch["image"].shape                                      # stacked payloads, one batched Image
batch["image"].layout                                     # per-record attrs -> a list

loader = DataLoader(stream, batch_size=8, collate_fn=collate_records)
loader = DataLoader(stream, batch_size=8, collate_fn=yolo_collate)   # a task's own layout: a callable, never registered

x = batch_tensor(batch, "image", device=device)           # generic: one [N, 3, H, W] tensor
meta = batch_metadata(batch, exclude=("image", "class"))  # generic: N per-record dicts
ids = torch.as_tensor(batch_values(batch, "class"))       # task-specific, stays in the consumer
```

**What you may change.**

- **Your own batch layout**: pass a callable to the slot that takes one. Register a key only for a collate that is
  shape-generic and takes no parameters, one a JSON tool argument could name. Usage: [kinds.md](kinds.md).
- **The default collate's semantics** (how `"record"` stacks, attributes become lists) are an architectural change:
  every batch consumer depends on them. Update this record and the `AGENTS.md` batching rule together
  (`tests/test_batch.py`).
- **A new reader in `recordstream.batch`** is fine when it is the collate read backwards. One that shapes for a task
  (promotes a dtype for one task, picks target keys) belongs to the consumer.

## 3. The graph IS the execution model — the lowering pass was deleted

**Context.** The package once ran a pipeline two ways. A `flow:` document (named steps, explicit edges) was the
authoring form; a flat `ops:` list was the execution form. A lowering pass compiled the first into the second by
inserting six context ops that moved records through an ambient per-record cell store, and a lifting pass rebuilt a
flow document from such a list. That cost a second executor that was strictly less capable, a parity suite on every
change to an op's semantics, and a `contextvars` plane no real config used: every config on disk was a linear `ops:`
list. The deciding argument was the consumer not yet built. A lowered list re-encodes dataflow as mutation of named
cells, and a compiler needs exactly what that destroys: reverse-dependency analysis walks a node's inputs backwards
from the outputs, and a flat list has no inputs.

**Decision.** **One execution model: the step graph.** Both spellings parse to the same `FlowStep` list and run
through the same per-record kernel, `recordstream.flow.execute.run_steps_multi`.

- An `ops:` list compiles to positional steps (`core.linear_steps`: `s0`, `s1`, …) whose names never surface. A
  sequence IS a graph.
- A `flow:` document parses to the same steps with author-chosen names and explicit edges.
- The kernel takes an env-free fast path for a straight chain (`is_linear`), so the linear case carries none of the
  graph bookkeeping.
- Fan-out, fan-in and cross-step values are step GRAMMAR, never ops: `from:` is the fork, `merge_from:` the union,
  `bind:` the cross-step value (a step's result, one entry of it, or a producer's live `@output` as `step.attr`).
- Branch isolation is a property of the environment: each expansion branch gets its own shallow copy of the step
  environment, and a fan-out read copies the value.
- There is no lowering pass, no lifting pass, no context module and no cell store, and no shim for them.

**Consequences.**

- **One executor.** `Stream` and `FlowGraph` are two facades over one kernel; nothing is left to keep in parity.
- **Expanding ops work everywhere.** A 1→N op runs the remaining graph once per child, depth-first.
- **A branchy pipeline has no flat spelling, deliberately.** `FlowGraph.to_stream()` raises for one.
- **Compilation is possible.** A backend reads `FlowGraph.steps` and maps each step to a node with real inputs.
- **Measured cost:** on a 23-step pipeline of trivial ops the graph engine ran at 1.41× the old flat loop; hoisting a
  per-record analysis pass (`_result_readers`) and the linear fast path brought it to 1.02×. With real ops in the
  chain the difference was not measurable.
- **Lost with the cell store:** a hand-written wiring op that stashed a value under its own cell name. What must
  persist belongs in the record; what wires belongs in the grammar.

**Example.**

```yaml
# Fan-out -> two branches -> fan-in, entirely in step grammar.
flow:
  spec:   !class:mypkg.MakeSpectrogram {}
  masked: !class:recordstream.ops.numpy.Threshold {low_level: 0.5, from: spec}
  boost:  !class:mypkg.Boost {from: spec}          # second reader of `spec` = the fork
  out:    {from: boost, merge_from: [masked]}      # union, last write wins
outputs: out
```

```python
from recordstream.flow import parse_flow

steps, outputs = parse_flow(doc["flow"], doc["outputs"])
for step in steps:
    print(step.name, "<-", step.from_, step.merge_from)   # every edge, explicit
# out <- boost ('masked',)
```

**What you may change.**

- **A new step-grammar key** is an architectural change: it widens what every reader of the graph (the engine, a
  compiler front end, a visual editor, the Rust crate of §54) must understand. Update this record, the `AGENTS.md`
  execution rule and [graph.md](graph.md) together.
- **The linear fast path** is an optimization, not a semantic: it must give the results of the general path
  (`tests/test_typed_flow.py`).
- **Do NOT reintroduce a lowering pass.** A flat list that encodes branches as cell mutations is a second execution
  model. A runtime that needs a flattened schedule owns that pass, over its own representation, downstream of the
  graph.

## 4. Callable↔string serialization + passive introspection (`recordstream.discovery`)

**Context.** Two workspace mandates need a bridge the confluid registry deliberately does not provide: every pipeline
round-trips through YAML, and tools discover pipeline pieces without hand-written definitions. The registry is a
curated, opt-in catalog: it resolves *strings → callables* for classes and functions that were registered. It does
not produce a string FROM a live callable (what dumping a bare function such as a mapped transform needs), resolve a
callable out of a plain `.py` script or `__main__`, or walk a module to describe every callable defined in it.

**Decision.** `recordstream/discovery.py` is one small stdlib-only module with two halves.

- **Serialization.** `get_callable_path(fn)` gives an importable `"module:qualname"` string (`__main__` resolved to
  the script's file name, so the path survives a process boundary). `resolve_callable(path)` gives the live object
  back: a module import, a `.py` file load, or a callable passed through.
- **Introspection.** `introspect_callable(fn)` gives a JSON-serializable schema (path, name, doc, per-parameter type,
  default, required). `scan_module(module_or_py)` applies it to every callable *defined in* a module
  (`__module__`-filtered, so imports do not leak in).

Curated discovery (form specs, option pickers by category and task) does NOT use this module; it builds on the
confluid registry. `scan_module` reflects over a module with no curation; the registry resolves a curated name.

**Consequences.**

- `WrappedOp` stores its callable as the string path and resolves it lazily. That is what lets it pickle to a spawn
  worker and dump into YAML verbatim.
- A consuming project resolves its own string-callable knobs through `resolve_callable` instead of writing an import
  dance.
- The `__module__ == module` filter is a contract: a class defined elsewhere and imported into a module is invisible
  to `scan_module`. This is why a package `__init__` needs its `__all__` (§11, §12).
- **One acknowledged overlap:** `resolve_callable`'s plain module-import branch resolves what confluid's
  `resolve_class` and `!ref:` also resolve. The rest (path production, `.py` and `__main__` handling, module scans)
  is why the module exists. Whether the resolution half should delegate to confluid is open work (`TASKS.md`).

**Example.**

```python
import numpy as np
from recordstream.discovery import get_callable_path, resolve_callable, scan_module

path = get_callable_path(np.sqrt)     # "numpy:sqrt": an identity that is safe in YAML and pickle
fn = resolve_callable(path)           # back to the live callable
fn is resolve_callable(fn)            # an already-callable argument passes through

schemas = scan_module("recordstream.ops.numpy")   # one JSON schema per op defined there
```

**What you may change.**

- **A string-callable knob on your own class**: reuse `resolve_callable` (the `WrappedOp.f` pattern).
- **The `"module:qualname"` format and the module-local scan filter are contracts.** Serialized pipelines and node
  generators depend on both; changing either is an architectural change that updates this record.

## 5. The engine's own callable wrappers live in `core`

**Context.** Three classes sit in `core` beside the `Stream` engine and look as if they belong elsewhere: `FilterOp`
and `WrappedOp` (op-shaped, so why not `ops/`?) and `JointStream` (a second engine in the engine's module).

**Decision.** They stay in `core` because of who constructs them and which way imports run.

- All three are what `Stream`'s own fluent API builds: `.filter(pred)` appends a `FilterOp`, `.map(fn)` a
  `WrappedOp`, `Stream.joint([...])` wraps a `JointStream`.
- `core` is the BOTTOM of the op-facing layer: every composing op in `ops/` imports `_apply_op` from it. Moving the
  wrappers into `ops/` would make `core` import `ops` and close a cycle.
- `FilterOp` and `WrappedOp` live in `core/wrappers.py`; `JointStream` sits beside `Stream` in `core/stream.py`. It
  is `Stream`'s iteration-only fan-in sibling (`category="engine"`) and exists to be `Stream.joint`'s return value; a
  module of its own would be structure for its own sake (§12).
- `FilterOp` and `WrappedOp` carry **no discovery category** on purpose: they wrap a raw Python callable, which no
  canvas can wire. Bare `@configurable` keeps them YAML-round-trippable while a palette's positive category list
  keeps them off it (§25).

**Consequences.**

- `ops/` stays a pure consumer of `core`.
- `WrappedOp` is the public "lift a plain function" surface, and its stored-string `f` is the reference use of §4's
  serialization half. Both wrappers are package-root exports; `FilterOp` is normally reached through `Stream.filter`.
- `JointStream` is YAML-addressable (`!class:recordstream.core.stream.JointStream()`) and a canvas engine node. Its
  indexable counterpart for raw sources is `ConcatSource`.

**Example.**

```python
stream = (
    Stream(source=src)
    .map(np.sqrt, key="image")                      # appends WrappedOp(f="numpy:sqrt", key="image")
    .filter(lambda r: float(r["image"].max()) > 0)  # appends FilterOp(p=...)
)
both = Stream.joint([stream_a, stream_b])           # Stream(source=JointStream([stream_a, stream_b]))
```

**What you may change.**

- **A new helper the engine constructs** (another fluent-API target) belongs in `core`, for the same import
  direction. An op a user wires directly (YAML, canvas) belongs in `ops/` with a category and a group.
- **Do not give `FilterOp` / `WrappedOp` a discovery category**: a raw-callable parameter on a canvas is a dead
  widget. Pinned in `tests/test_categories.py`.

## 6. Every knob is a DECLARED parameter — the `Enable` toggle

**Context.** `Enable` gates an inner ops list behind one boolean. Its first design leaned on confluid's
post-construction paradigm: ANY boolean attribute set on the instance was the toggle and its name became the CLI flag
(`visualize: false` in YAML gave `--visualize`). Nothing was declared. That works for one front end, hand-written
YAML, because only the YAML loader has a channel for undeclared keys. Every other caller reads the signature:
`to_pydantic(Enable).model_fields` held only `ops`, so a generated form or canvas node had no toggle;
`Enable(ops=[...], visualize=True)` raised (extras forbidden); and `confluid.accepts_key(Enable, "visualize")` was
`False`, so liquifai silently dropped the bare `--visualize true`.

**Decision.** **If a front end must set it, declare it.**

- The toggle is a declared, defaulted constructor parameter, `enabled: bool = True`, exposed as a settable property.
- Instance identity is the declared `name`, which scopes the flag to `--<name>.enabled`. There are no dynamic toggle
  names.
- A property, not a plain attribute, for two reasons. `accepts_key` admits public settable class attributes, so
  `enabled` stays overridable. And it is ONE place to refuse a non-bool: a write of one raises `TypeError`; through
  the constructor, confluid's validation turns a quoted YAML `enabled: "false"` into `False` and refuses a typo at
  its `file:line`.
- A stray public boolean attribute (what `visualize: false` lands as) raises on the first record, with the
  replacement spelling in the message.
- **A derived value is declared too.** `loaders.loader_slots` derives `persistent_workers` from `num_workers`
  (`!= 0`) and also takes `persistent_workers: Optional[bool] = None`: `None` derives, an explicit value wins, and
  `True` with zero workers raises at construction. The pairing varies on an axis the derivation cannot see: macOS
  stops persistent workers so slowly that a short run spends longer stopping than training. Without the parameter
  that meant replacing all three loader slots, twelve YAML lines that also had to restate `collate_fn`. A flat config
  key does reach a code-created marker by broadcasting, but only for a kwarg the marker does not already carry; this
  one was baked in at construction.

**Consequences.**

- One declaration serves every front end: the YAML key, `--enabled` and `--<name>.enabled`, the Python kwarg, a
  generated tool or form schema, a canvas widget.
- A value that only arrives by post-construction setattr is reachable from YAML alone.
- Strictness is deliberate: `enabled` accepts only `bool`. Every CLI form already delivers one (`--enabled true`,
  `--enabled=false`, `--enabled+`, `enabled=true`).
- A derivation is a good DEFAULT and a bad ONLY option: once one caller knows what the derivation cannot, an
  undeclared value costs a wholesale replacement of the object that holds it. A consuming runnable declares the same
  parameter, so it broadcasts from a flat config as `batch_size` does.

**Example.**

```yaml
- !class:recordstream.ops.enable.Enable
  name: visualize
  enabled: false
  ops: [ !class:recordstream.ops.image.ConvertToImage {} ]
```

```bash
recordstream run pipeline.yaml --visualize.enabled true   # addressed: this wrapper
recordstream run pipeline.yaml --enabled false            # broadcast: every wrapper
```

```python
op = Enable(ops=[convert], name="visualize", enabled=False)   # one call, no setattr step
op.enabled = True                                             # property setter; a non-bool raises

to_pydantic(Enable).model_fields           # {'ops', 'enabled', 'name'}: the schema surface
accepts_broadcast(Enable, "enabled")       # True: the bare --enabled form lands
```

**What you may change.**

- **A new knob on any op**: declare it in `__init__` with a default and an `Args:` line. Post-construction setattr is
  only for values a config layer injects, never for a switch a user sets. Usage: the README, "Toggling a branch from
  the CLI". Pins: `tests/test_enable.py::TestIntrospectionContract`, `tests/test_loaders.py`.
- **Telling instances apart**: use `name:` (confluid reads it for labelling, liquifai for `--<name>.<key>`). Do not
  invent a per-class flag vocabulary.
- **Several switches in one chain**: several `Enable` wrappers with distinct names, never one wrapper with several
  toggles. Each name is addressable on its own, and the broadcast form still flips them all.

## 7. The `@entrypoint` markers ARE the dispatch table (`run_entrypoint`)

**Context.** A merged train+eval runnable exposes several capabilities from ONE class and picks one with a single
`task` knob. Two readers need the task→capability mapping: the runnable's own `run()`, and a discovery consumer (a
config generator, a visual editor) that must know which `task` value means "evaluate". The
`@entrypoint(task, role, primary)` marker served the second reader only; `run()` carried its own copy as a dict
(`{"fit": self.fit, "evaluate": self.evaluate, ...}`), repeated verbatim in three consuming projects. The copies
drift in the direction that bites: a generator pins `task:` from `entrypoint_tasks` (the markers), so a capability
added to the markers and forgotten in the dict gives a GENERATED config that dies at dispatch with "unknown task"
while discovery advertises it. No test could catch it, because the dict was derived from nothing.

**Decision.** The markers are the ONE table, and `run_entrypoint(runnable, task)` is their run-time half. It builds
`{declared task: method name}` from `runnable_entrypoints(type(runnable))`, calls the match, and raises `ValueError`
on an unknown task, listing the declared ones in declaration order. A merged runnable's `run()` is
`run_entrypoint(self, self.task)`. The lookup reads markers off raw function objects through `vars()`, so a dynamic
`__needs_autograd__` property (§8a) never fires during dispatch.

**Consequences.**

- A new capability is ONE edit: decorate a method. Discovery and dispatch read the same annotations.
- The error message is the class's capability list, in declaration order.
- Lost: a type checker verified `self.fit` exists in the dict form; `getattr(self, name)()` is `Any`. Cheap here,
  because a wrong name would have to survive its own `@entrypoint` line.
- The markers are load-bearing at RUN time: dropping an `@entrypoint` breaks the run, where it once only emptied a
  picker. That is intended (a silent discovery gap becomes a loud dispatch failure).

**Example.**

```python
from recordstream import TorchRunner, entrypoint, run_entrypoint

class Classifier(TorchRunner):
    def __init__(self, task: str = "fit") -> None:
        self.task = task

    def run(self) -> None:
        run_entrypoint(self, self.task)          # no second copy of the mapping

    @entrypoint("fit", role="trainer", primary=True)
    def fit(self) -> None: ...

    @entrypoint("test", role="evaluator", primary=True)
    def test(self) -> None: ...
```

```python
>>> Classifier(task="test").run()          # calls Classifier.test()
>>> Classifier(task="export").run()
ValueError: Unknown task 'export'; expected one of ['fit', 'test'].
```

**What you may change.**

- **A new capability**: decorate the method with `@entrypoint("<task>", role=..., primary=...)` and extend the
  runnable's own `task` Literal. Usage: [runnable.md](runnable.md); pins: `tests/test_entrypoint.py`.
- **A capability that is NOT config-selectable**: leave it undecorated and call it directly. The marker means
  "reachable through `task:`", so decorating a helper advertises it to config generators.
- **Another dispatch policy** (aliases, a default task, a default per role): build it on `runnable_entrypoints`,
  never beside it. The markers stay the only place the mapping is written.

## 8a. The autograd marker is named for the framework; its FLAG for what it decides

**Context.** `TorchRunner` exists so a GUI executor, which evaluates graph nodes under `torch.inference_mode()` for
cheap grad-free runs, can tell "this run does gradient descent" from "this run is inference only" and re-enable
autograd around the former. The flag was first named after the class, `__torch_runner__`, which answers a question
nobody asks where it is read. An evaluator set it false, and a merged train+eval runnable overrode it as a per-task
property whose body (`return self.task == "fit"`) contradicted its name: predicting with a torch model does not stop
the object from being a torch runner.

**Decision.** The CLASS keeps its name (`TorchRunner`: autograd is a torch concept, and a non-torch backend would not
inherit the mixin at all). The FLAG is **`__needs_autograd__`**. The two names answer different questions: which
framework's execution mode is at stake, and whether this run needs gradients. There is no alias for another name: the
flag is a duck-typed contract with one reader.

**Consequences.**

- **The read fails OPEN** (`getattr(runnable, "__needs_autograd__", False)`). A reader on another name sees `False`
  for every runnable and silently runs training under `inference_mode` until `loss.backward()` raises *"element 0 of
  tensors does not require grad"*. So the flag's name changes in the reader and the declarer together, or not at all.
- An object that sets the flag without inheriting the mixin has no import to break, so nothing signals a mismatch.

**Example.**

```python
class TorchRunner:
    __needs_autograd__: bool = True          # inherited by trainers and workflow combinators


class Classifier(TorchRunner, L.LightningModule):
    @property
    def __needs_autograd__(self) -> bool:    # type: ignore[override]
        """Only ``fit`` needs autograd; evaluate / test / predict are inference-only."""
        return self.task == "fit"
```

```python
# the executor side (one reader, no import of this package)
if getattr(runnable, "__needs_autograd__", False):
    with torch.inference_mode(False), torch.enable_grad():
        runnable.run()
else:
    runnable.run()
```

**What you may change.**

- **A runnable that never trains**: do not inherit `TorchRunner`; the absent flag is the statement. Usage:
  [runnable.md](runnable.md).
- **A runnable that sometimes trains**: override `__needs_autograd__` as a property, as above.
- **Another execution-mode marker** ("needs a GPU", "must run in one process"): name the class for the concern and
  the flag for the decision the executor makes, and remember that a duck-typed read of a missing flag is silent.

## 8b. The model boundary belongs to the package that reads it

**Context.** Four surfaces lived in an experiment-tracking library: a dataset normalizer (`ensure_record_dataset`),
the prediction-output contracts (`ClassificationOutput` and the others) with their torch builders, a predictions
sink, and class-imbalance weighting. None of them tracked anything. The normalizer's whole body was "already a
`Stream`? else wrap in one". The sink's placement was justified in a circle (it lived there because the contract
lived there) while its body was record plumbing run through this package's ops, and it called itself
modality-neutral while building its diagnostics from one domain's keys. Each describes a boundary whose only READER
is elsewhere, and a contract that outlives its reader collects justifications instead of users.

**Decision.** A package owns a contract when it owns the reader.

- `ensure_record_dataset` and `RecordSource` sit beside `Stream`, the only type they know.
- `recordstream.outputs` holds the contracts AND their torch builders, because `recordstream.predictions`, the sink
  that reads `probs` by name, is next to it.
- `recordstream.predictions` holds the `PredictionsSink` protocol and `ClassificationPredictionsSink`.
- `class_counts` and `inverse_frequency_weights` sit beside `LabelMap`: how often each class occurs is a statistic
  over the labels.

The line is drawn at the *framework convention*, not at "does this import torch" (§9). Whether a loss accepts a
`weight` argument and how to inject it is `torch.nn`'s constructor convention (Keras takes `class_weight` on
`fit()`), so it lives in the consuming runnable as an overridable method. This package never learns what a loss is.

**Consequences.**

- The weights are **numpy**, like `recordstream.batch` (only `batch_tensor` is torch). A torch caller writes
  `torch.as_tensor(w)`; a Keras backend feeds the same array to `fit(class_weight=…)`.
- `inverse_frequency_weights` does the `LabelMap.to_ids` flattening itself, so a multi-label target counts for every
  class it names with no branch at the call site.
- The sink builds with no arguments like every configurable here; a missing `ops` is refused in `write()`.
- Two sink protocols coexist: `DataSink.write(record)` and `PredictionsSink.write(prediction, metadata)`. A model
  emits a batch while the sink contract is per record, so the halves arrive apart, and a visual editor's node palette
  keys off the difference. Collapsing them is open work (`TASKS.md`).

**Example.**

```python
# a trainer walks its targets once and uses that pass three ways
targets = self._walk_targets(self.train_set)          # ONE pass
self.label_map = LabelMap.fit(targets)                # (1) the encoding
num_classes = self.label_map.num_classes              # (2) the head size
weights = inverse_frequency_weights(targets, num_classes, self.label_map)   # (3) the balance

if weights is not None:
    self.apply_class_weights(weights)                 # the runnable's framework hook: torch sets loss.weight
```

```python
# the boundary on the way out
def predict_step(self, batch, batch_idx):
    out = classification_output(self(x))              # recordstream.outputs
    self.predictions_sink.write(out, metadata)        # recordstream.predictions
    return out
```

**What you may change.**

- **A new prediction contract**: add it to `recordstream.outputs`, generic in the array type, with a builder only
  when the payload is DERIVED (logits → probs). A payload the model hands over directly (boxes) gets none. Usage:
  [predictions.md](predictions.md).
- **Another task's predictions sink**: implement `PredictionsSink` beside the classification one, or in a domain
  package when it needs that domain's geometry.
- **Another balancing policy** (effective number, sqrt-inverse): another statistic beside
  `inverse_frequency_weights` in `recordstream.labels`, returning numpy. Do NOT add the injection here; it stays a
  per-backend method on the runnable.

## 9. torch is an extra; the engine is numpy

**Context.** `recordstream` declared `torch` as a hard dependency, so `import recordstream` imported about 2 GB of
PyTorch, and every package built on it inherited that. A Keras-on-TensorFlow install, or a plain numpy
dataset-conversion job, paid for a framework it never called. An audit found the coupling almost entirely nominal.
`Stream` and `FlowGraph` subclassed `torch.utils.data.Dataset`, an empty base: `DataLoader` duck-types its argument
and needs only `__len__` and `__getitem__` (verified with a plain class). Two modules imported torch for an
`isinstance(x, torch.Tensor)` alone, and there the naive fix, a lazy in-function `import torch`, still imports torch
the first time a record is written.

**Decision.** **`torch` is `[project.optional-dependencies] torch`, and `import recordstream` imports no framework.**

1. **No `Dataset` base.** `MapStyle` is a Protocol (`__len__` + `__getitem__`), and
   `RecordSource = Union[MapStyle, Iterable[Record]]` is the contract `ensure_record_dataset` enforces.
2. **Type identity without an import.** `recordstream._compat.is_torch_tensor` consults `sys.modules`. This is exact,
   not a heuristic: a torch tensor cannot exist in a process that has not imported torch. It is the instinct of the
   op-family matchers, which know a library's transform by its MRO module name (§1).
3. **`ToTensor` is a lazy export.** `recordstream.ops` lists it in `_OPTIONAL_OPS` and resolves it in a PEP 562
   module `__getattr__`, raising an `ImportError` that names the extra. `__dir__` still advertises it.
4. **Code that computes with torch imports it in the function body** (`classification_output` /
   `segmentation_output`, `batch_tensor`, the torch paths of `ops.target` and `ops.predict`), or is a module that is
   torch by definition and that nothing imports eagerly (`ops/torch.py`, `loaders.py`). The `TypedDict` contracts of
   `outputs.py` stay module-level: they are typing only, and generic in the array type.

**Consequences.**

- **`DataLoader(stream)` needs `cast(Any, stream)` in type-checked code.** torch's stub declares `Dataset[T]`; the
  run time accepts any map-style object. The bridge belongs at the call site: re-adding the base to satisfy a stub
  would restore the dependency to silence a type checker.
- **`MapStyle` is referenced as the real class in any annotation a consumer introspects, never a string.** confluid
  evaluates annotations in the consumer's namespace, so `Union["MapStyle", ...]` raised
  `NameError: name 'MapStyle' is not defined` from a consumer's `__init__` scan.
- **The numpy-return rule is load-bearing.** `batch_values`, `multi_hot`, `batch_metadata` and the class-balance
  statistics return numpy so this boundary holds; only `batch_tensor` is torch.
- **Nothing in the package may import `recordstream.ops.torch` eagerly.** A convenience re-export would silently
  undo all of the above. Pinned by `tests/test_optional_torch.py`.

**Example.**

```python
# storage/base.py: recognise a tensor without importing torch
from recordstream._compat import is_torch_tensor

def to_numpy(data):
    return data.detach().cpu().numpy() if is_torch_tensor(data) else np.asarray(data)
```

```python
# recordstream/ops/__init__.py: the op is reachable, the import is not eager
_OPTIONAL_OPS = {"ToTensor": ("recordstream.ops.torch", "torch")}
```

**What you may change.**

- **Another optional-framework op**: its own module, one `_OPTIONAL_OPS` entry, one `__all__` entry, and the extra in
  `pyproject.toml`. The error message and `dir()` follow from the mapping.
- **Another framework's tensor type** (a TF tensor, a jax array): a sibling in `_compat.py` with the same
  `sys.modules` rule. No module-level import of that framework anywhere in the core.
- **A torch-typed return from an existing helper**: add a `dtype=` / `device=` parameter and keep the numpy default,
  as `batch_tensor` does. Do not change an existing numpy return, or the next backend has to reimplement it.
- **Installation** is the README's Installation section; what each extra provides is the `pyproject.toml` comment
  beside it.

## 10. The framework's batching half lives beside the collate (`recordstream.keras`)

**Context.** Batching a record source has two halves: **what one batch contains** (`collate_records`) and **which
rows go in which batch** (the row order, the slicing, the short final batch, the reshuffle per epoch). For torch the
second half is free: a `DataLoader` does it, duck-typing any `MapStyle` source (§9) and taking
`collate_fn=collate_records`. Keras 3 has no `DataLoader`: `keras.utils.PyDataset.__getitem__` must return a whole
BATCH, so a consumer writes that loop. The first one did, inside an image classifier, and the adapter read as part of
the task. It was not: sixty percent of it (row order, the rng, `on_epoch_end`, the collate call) mentioned nothing
about classification, while its torch twin was one `DataLoader` line. A second Keras consumer would have copied the
file.

**Decision.**

- **`recordstream.keras.RecordSequence` owns the DataLoader half; the consumer passes the batch shape in.** The split
  is where torch draws it: `transform` is the `collate_fn` equivalent, a callable from one collated record to what
  the model consumes. Without it, `__getitem__` hands over the batched record, which is also what `batches()` yields
  for pairing per-record predictions with per-record metadata.
- **The module owns the `KERAS_BACKEND` ordering.** Keras 3 reads the variable at import and defaults to
  `tensorflow`, which `recordstream[keras]` does not install, so a bare `import keras` dies with
  `ModuleNotFoundError: No module named 'tensorflow'`. The module does a `setdefault` to the first backend present
  (`_first_installed_backend`, probed with `find_spec`, so nothing is imported to look). It must run in the LOWEST
  layer that imports keras: an import sorter puts a library import above a first-party one, so a consumer's own shim
  would sort below `from recordstream.keras import RecordSequence` and lose the race.

**Consequences.**

- **`RecordSequence` is absent from the package root, deliberately.** `inspect.getmembers`, which `scan_module` and
  node generators call, getattrs every name a module advertises, so a lazy root export (the `ToTensor` pattern of §9)
  would import keras on every discovery scan of a torch-only install. The import path is the boundary:
  `from recordstream.keras import RecordSequence`.
- **It is not `@configurable` and has no discovery category.** A runnable builds it in code, like `collate_records`;
  tagging it would put a keras import in the registry scan for a class no YAML wires.
- **The row order is a lazy property (`indices`), not constructor state.** `len(source)` is real work for a deferred
  source (a `HuggingFaceSource` LOADS its dataset to answer), and constructors here do none. `RecordSequence()`
  builds with no arguments; a missing `source` is reported by `indices`.
- **A consumer imports keras THROUGH `recordstream.keras`.** A project that imports keras ahead of it brings the
  TensorFlow failure back.
- **The extra names no compute engine**: `keras = ["keras>=3.0"]` only. torch, TensorFlow or jax come from the
  consumer's own extra.

**Example.**

```python
# The consumer supplies the SHAPE; the engine supplies the batching.
from recordstream.keras import RecordSequence

def to_xy(batch):                                    # the classification decision, 3 lines
    x = np.asarray(batch_values(batch, "image"), dtype="float32")
    return x, np.asarray(batch_values(batch, "class"), dtype="int64")

seq = RecordSequence(stream, batch_size=32, shuffle=True, transform=to_xy)
model.fit(seq, epochs=3)

# the torch twin:
loader = DataLoader(cast(Any, stream), batch_size=32, shuffle=True, collate_fn=collate_records)
```

**What you may change.**

- **Another framework's batching adapter** (a JAX `grain` sampler, a `tf.data` generator): a sibling module behind
  its own extra with the same split. The engine owns row order and collate; the caller owns the batch shape through a
  `transform`-shaped parameter. Do not grow `RecordSequence` a framework switch.
- **`PyDataset`'s prefetch knobs are declared** (`workers`, `use_multiprocessing`, `max_queue_size`, at Keras's own
  defaults). A further passthrough is a named, defaulted, `Args:`-documented parameter, never `**kwargs` (§6).
  Pinned by `tests/test_keras_sequence.py::test_every_knob_is_a_declared_parameter`.
- **Usage**: [kinds.md](kinds.md#keras-recordsequence--the-batching-half-the-framework-leaves-to-you).

## 11. Sources are a package, one class per module — and the module path is the contract

**Context.** A single `sources.py` held unrelated `@configurable` classes: a loader that reaches the network
(`HuggingFaceSource`) and pure view sources that only do index arithmetic (`DatasetSplit`, `RangeSource`,
`ConcatSource`). Nothing tied them together but the word "source". Splitting the file is not free, because a class's
**module path is a published contract**: `confluid.qualname` builds
`f"{cls.__module__}.{cls.__qualname__}"`, and that string is the `!class:` tag a generated config writes and what a
form spec or a tool schema reports. Moving a class to a submodule changes the tag every generator writes.

**Decision.** **One class per module under `recordstream/sources/`, and the submodule path is canonical.** `base.py`
holds the helpers the view sources share; `__init__.py` re-exports every public name, so
`from recordstream.sources import DatasetSplit` works.

Pinning `__module__` back to `recordstream.sources` in `__init__.py`, so that no string moves, was measured and
rejected. It breaks `confluid.registry.key_for()`: the registry finds an entry by recomputing
`f"{cls.__module__}.{cls.__qualname__}"` and comparing it with the key stored when `@configurable` ran, so a
rewritten `__module__` misses. The failure is silent: with a namesake registered, a pinned class dumps the ambiguous
`!class:Thing()` where an unpinned one dumps `!class:__main__.Thing~2()`. It also breaks `inspect.getsource`, which
searches `__init__.py` and raises `OSError: could not find class definition`.

**Consequences.**

- **Both spellings resolve.** `confluid.resolve_class` falls back to `importlib.import_module(module_path)` +
  `getattr`, and the package re-exports every name, so a hand-written
  `!class:recordstream.sources.HuggingFaceSource` loads. Generators WRITE the submodule path.
- **`__init__.py`'s `__all__` is load-bearing.** `scan_module` filters on `member.__module__ == mod_name`, so it
  returns `[]` for the package (§4). A node generator finds the classes only by walking `__all__`; a name missing
  there drops from a palette without an error.
- **One entry point for the package, not one per submodule.** `sources/__init__.py` imports every submodule, so
  importing the package registers every `@configurable`. (`recordstream.ops.*` is the other way: each module has its
  own entry point.)
- **A new source is a new file**, and a source that needs a heavy import keeps it out of its siblings' import path.

**Example.**

```yaml
# canonical: what a generator emits, matching cls.__module__
train_set: !class:recordstream.sources.huggingface.HuggingFaceSource
  path: ylecun/mnist
  split: train

my_split: !class:recordstream.sources.split.DatasetSplit()
  source: !ref:train_set
  val_fraction: 0.1
  seed: 42
```

```python
# the import surface is the package
from recordstream.sources import ConcatSource, DatasetSplit, HuggingFaceSource, RangeSource
```

**What you may change.**

- **A new source**: one module under `recordstream/sources/`, its class re-exported from `__init__.py` AND listed in
  `__all__`. Pins: `tests/test_module_layout.py`.
- **Code shared between view sources**: `base.py`. It is private to the package; a helper a consumer should call
  belongs at the package root.
- **Usage**: [sources.md](sources.md).

## 12. `core` and `flow` are packages too — layered by import direction

**Context.** A single `core.py` held four unrelated things: the op-family registry with the `_apply_op` chokepoint,
the `MapStyle` Protocol, the two fluent-API wrappers and the `Stream` engine. A single `flow.py` held the step model,
the document parser, the per-record kernel and `FlowGraph`. Unlike the sources (§11), neither was class-dominated:
about 45% of `core.py` was free functions, and a literal one-class-per-module rule would have made a 30-line module
for `JointStream`, which §5 rejects. And a split must keep what §5 protects: `core` is the BOTTOM of the op-facing
layer, so a naive split could close the very import cycle that record prevents.

**Decision.** **One module per cohesive unit, layered so imports run strictly one way.** A class gets its own module
when it dominates one (`Stream`, `FlowGraph`); otherwise the unit is the boundary.

    core/    families.py  → mapstyle.py → wrappers.py → stream.py
    flow/    steps.py     → parse.py    → execute.py  → graph.py

- `core/families.py` is the bottom: the registry, the built-in families, `_apply_op` and the expansion protocol.
  Everything about applying ONE op to ONE record, importing nothing from its siblings.
- `flow/execute.py` imports `core.families` directly, which keeps `flow` from reaching into `core.stream`.
  `core.stream` reaches `flow` only through imports inside function bodies.
- Two functions sit where their DEPENDENCY puts them: `ensure_record_dataset` is in `stream.py` (its body builds a
  `Stream`; beside the `RecordSource` type in `mapstyle.py` it would make a pure type module import the engine), and
  so is `linear_steps`, which compiles an ops LIST, `Stream`'s spelling of a pipeline.
- The other modules of `flow/` (subgraphs, the tracer, a graph's settings, model and session) sit above this chain
  and have records of their own (§22, §23, §52).

**Consequences.**

- **The canonical `!class:` path is the submodule one**: `recordstream.core.stream.Stream`,
  `recordstream.core.wrappers.FilterOp`, `recordstream.flow.graph.FlowGraph`. The package spelling still resolves
  (§11).
- **A monkeypatch names the module that USES a symbol, not the one that defines it.** `flow/graph.py` does
  `from recordstream.flow.execute import _result_readers`, which BINDS the name, so patching `recordstream.flow`
  misses without an error: a test asserting a performance property would assert nothing.
- **`_OP_FAMILIES` is the exception, because it is mutable.** The list is re-exported by identity, so
  `core._OP_FAMILIES[:] = snapshot` restores the real registry. Rebinding it (`core._OP_FAMILIES = []`) does not.
- **`core/__init__.py` re-exports PRIVATE names deliberately** (`_apply_op` and others, `# noqa: F401`). They are the
  engine's internal cross-module surface: every composing op in `ops/` imports `_apply_op` from `recordstream.core`.
  They stay out of `__all__`.
- **`__all__` is load-bearing in both packages**, for the reason §11 gives: `Stream`, `JointStream` and `FlowGraph`
  reach a palette only through it.

**Example.**

```yaml
# canonical: what a generator emits, matching cls.__module__
train_set: !class:recordstream.core.stream.Stream()
  source: !ref:hf_train
  ops: !ref:preprocess
```

```python
from recordstream.core import Stream, ensure_record_dataset
from recordstream.flow import FlowGraph, run_steps_multi

# a test double names the USER of a symbol, not its definition:
monkeypatch.setattr(recordstream.flow.graph, "_result_readers", counting)   # ✓
monkeypatch.setattr(recordstream.flow, "_result_readers", counting)         # ✗ misses, silently
```

**What you may change.**

- **A new helper the engine constructs**: `core/wrappers.py` if it wraps a raw callable, else the module of its
  layer. Never a new module above `stream.py`, which would invert the direction (§5).
- **A new op family**: `register_op_family` from anywhere; `core/families.py` holds only the built-ins, which
  register through the same call (§1).
- **Splitting `flow/execute.py` further** when a third route appears: `is_linear` stays the single gate, and the
  routes keep agreeing record for record (§3).
- The layering is pinned by `tests/test_module_layout.py`.

## 13. Dataset identity is a protocol, and a view propagates it verbatim (`recordstream.uri`)

**Context.** A source knew what it read; nothing else could ask. `HuggingFaceSource` stamped `hf_path` / `hf_split`
onto every record, but that is per-record payload: a consumer asking "which data produced this?" for the RUN had to
reach into a record, or into the source's constructor arguments, and assemble an identifier by hand. Each consumer
assembled it differently, so two answers could not be compared. The question needs one string per dataset, stable
across machines and across the wrappers a config puts in front of a source: a trainer's `train_set` is typically a
stream over a split view over the real source, and all three read the same dataset.

**Decision.** **A source may expose `dataset_uri` and `dataset_url`; free functions read them, and following wrappers
happens in the functions, not in every wrapper.**

- Two properties, for two questions. `dataset_uri` is the CANONICAL handle: machine-parseable, stable, the string two
  runs are compared on. `dataset_url` is a link a person can open, `None` when the data has no web page. One property
  would force a choice between a browsable string that lies about local data and a canonical one nobody can click.
- `dataset_uri(source)` materializes a deferred source (as `project` does), reads the property, and when the object
  has none follows its `.source` attribute and asks again, cycle-safe and at most `MAX_WRAPPER_DEPTH` hops. Every
  view source here uses that attribute name, so all of them work with no code of their own.
- **A wrapper propagates the URI unchanged.** Decorating it with the slice or split the wrapper applies was rejected:
  the handle names the *dataset*, how much of it a run read is already in the wrapper's own configuration, and one
  dataset reached two ways would no longer compare equal.
- A source holding SEVERAL datasets (`ConcatSource`) answers `None`; `dataset_uris` is the plural form that fans out
  over `.sources`.

**Consequences.**

- **Asking is free and never loads.** The properties read stored configuration, so a tracking layer can name a
  dataset the run has not touched.
- **A new source needs one property, not a registration.** `SupportsDatasetIdentity` is a `Protocol`.
- **A consumer derives the kind from the URI, not from the source**: the scheme is the kind, the path the name, a
  `split` parameter the split. A new source type needs no change in the consumer.
- **The query string is sorted**, so two identically configured sources give one string.
- **`None` is an ordinary answer**: an unconfigured source, a stream over a list in memory, data with no web page.
- The name a dataset is KEPT under (tags, kept values) is another question, answered by `dataset_id` (§49); record
  ids are §35.

**Example.**

```python
from recordstream import ConcatSource, HuggingFaceSource, RangeSource, Stream, dataset_uri, dataset_uris

source = HuggingFaceSource(path="ylecun/mnist", split="train")
source.dataset_uri   # 'hf://datasets/ylecun/mnist?split=train'
source.dataset_url   # 'https://huggingface.co/datasets/ylecun/mnist/viewer/default/train'

# a view reports the same DATASET: the slice it takes is its own configuration, not identity
dataset_uri(Stream(source=RangeSource(source=source, stop=100)))
# 'hf://datasets/ylecun/mnist?split=train'

# several datasets end to end are not one dataset
dataset_uri(ConcatSource(sources=[a, b]))    # None
dataset_uris(ConcatSource(sources=[a, b]))   # ['hf://datasets/…', 'file:///…']
```

**What you may change.**

- **An identity for a new source**: add the two properties. Keep them cheap and free of side effects; they are asked
  of sources that may never be read. Pins: `tests/test_dataset_uri.py`.
- **A new wrapper shape**: `recordstream/uri.py` follows `.source`; a wrapper with another attribute name implements
  the properties itself.
- **Usage**: [sources.md](sources.md#identifying-a-dataset).

## 14. `Boxes` is pixel-only — the signal-domain region type moved out

**Context.** The structured box item used to sanction two coordinate systems in one field: pixel
`[x0, y0, x1, y1]` rows on an image raster, or physical-unit rows (time and frequency). Nothing on the item said
which one an instance held. Every mechanical consumer here (the detection target ops, `ResizeDetection`'s scaling,
the geometry-desync guards, `canvas` itself, an `(H, W)` raster) assumed pixels, so an item carrying physical
coordinates passed `isinstance` checks written for a contract it did not hold. A third convention hid in the same
type: the connected-component helper emitted inclusive, axis-swapped bin tuples, reconciled by a transpose at one
call site.

**Decision.**

- The item is `Boxes`, and it is pixel-only: half-open absolute-pixel `[x0, y0, x1, y1]` rows (x rightward, y
  downward), `labels` / `scores`, the `(H, W)` `canvas` frame, per-box `extras`.
- A domain package that needs another coordinate system registers its OWN item through the same open
  `register_item` registry. This engine knows nothing of it.
- `connected_component_boxes` emits the same half-open xyxy rows, and `ConnectedComponents` fills `canvas` in, for
  an empty mask too. No reconciling transpose is left.
- No alias for an earlier name of the item: a stored `typedrecord-v1` record naming an item type that is not
  registered fails loudly on decode and is generated again with a current sink.

**Consequences.**

- `isinstance(value, Boxes)` implies the pixel contract the geometry guards and the detection consumers assume.
- The guards stay silent for a domain package's region item. That is correct: physical-unit coordinates do not
  depend on the raster, so "the pixels moved and the boxes did not" is a false alarm for them.
- Every `Boxes` producer emits one row shape.

**Example.**

```python
from recordstream import Boxes, Mask
from recordstream.ops.numpy import ConnectedComponents

out = ConnectedComponents()({"mask": Mask(mask_2d)})
out["boxes"]            # Boxes(boxes=[(x0, y0, x1, y1), ...], canvas=mask_2d.shape)
mask_2d[y0:y1, x0:x1]   # half-open: covers the component exactly
```

**What you may change.**

- Add a pixel-box producer: emit half-open xyxy and fill `canvas` in. Pins: `tests/test_typed_generic_ops.py`.
- A new coordinate system is a NEW registered item in the domain package that owns it, never a second meaning for
  `Boxes`.
- Usage: [record-model.md](record-model.md); the batch read-back is `batch_boxes` ([kinds.md](kinds.md)).

## 15. A pipeline interface is a pass-through op, not a socket type (`RecordContract`)

**Context.** A pipeline built in a visual editor or written as YAML has an implicit contract with its host: the
records it delivers must carry certain entries of certain item types (a classification consumer needs an `Image`
under `image` and a `Label` under `class`). Nothing stated it. A wrong graph loaded and exported cleanly and failed
only downstream, as an empty review queue or a training run with no targets.

**Decision.** The contract is an op: `recordstream.ops.contract.RecordContract`, a pass-through `Record -> Record`
callable that checks each record against a declared `fields` map (record key → registered item type name, `"*"` =
present with any type) and raises a located `ContractError` on the first violation. **Position decides the role**:
the first op of a chain states what the host must feed, the last what the pipeline guarantees. One class serves
both boundaries and there is no `role` knob.

Rejected:

- **A typed socket vocabulary in the editor.** Every op is a generic `Record -> Record`, so no static claim
  survives one op between the source and the boundary.
- **A check in the host only, when it applies the document.** The contract would be invisible in the graph and
  unenforced when the exported document runs elsewhere. As an op it rides the document into every executor.

**Consequences.**

- The item registry is the type vocabulary (`get_item_type` / `item_type_names`), so a domain package's registered
  item can be named in a contract with no change here.
- The check runs on every record (a dict lookup and an `isinstance` per declared entry), so a violation names the
  record's ordinal.
- A conversion that emits plain values (a live tensor) is declared with `"*"`: presence only.
- A host that seeds a graph places a configured contract node at the boundary, so the editor's user sees the
  required shape before wiring the first node.
- A key-restricted walk runs the contract's cheap variant (§19).

**Example.**

```python
from recordstream import Stream
from recordstream.ops.contract import RecordContract

stream = Stream(
    source=my_source,
    ops=[
        RecordContract(fields={"raw": "*"}, name="denoise input"),         # first = input contract
        wrap_raw_as_image,
        RecordContract(fields={"image": "Image"}, name="denoise output"),  # last = output guarantee
    ],
)
# ContractError: denoise input: record #0 has no entry 'raw' (expected *); present: class[Label]
```

**What you may change.**

- Add checks (shape, dtype, value range) as new declared parameters of the op, never a second contract class per
  task.
- Do not add a `role` parameter: position is the role, and a knob would let a graph state one and mean the other.
- Usage: the README ("Stating a pipeline's interface"). Pins: `tests/test_contract.py`.

## 16. An op declares its interface, and a chain is checked before it runs (`check_chain`)

**Context.** A `RecordContract` placed at a boundary (§15) answers "what must reach here?". It does not answer
"does this chain hold together?", the question a chain of a dozen small ops raises. That failure is silent: an op
that reads an entry an earlier op was supposed to write does not raise, the key is absent, the op returns the
record unchanged and the pipeline produces an empty result. A consuming workspace shows a blank pane with no error,
and the boundary contract does not help, because the record crossing the boundary is fine.

**Decision.** An op MAY declare its interface as class attributes, and
`check_chain(ops, provided=(), raised=(), where="")` reads them off the op list once, before the first record:

- `consumes` / `produces`: `{record key: registered item type}`, the vocabulary of `RecordContract.fields`, `"*"`
  for "present, any type";
- `reports`: the op's key in an analysis report (`""` marks a transform);
- `flags`: the boolean findings it raises; the instance parameter `requires` names the one flag that gates an op.

Four things are refused with a `ChainContractError`: a `consumes` key that nothing earlier produces and `provided`
does not carry; a `requires` naming a flag that no op declares (and `raised` does not carry) or one declared only
later; one flag declared twice; two ops reporting under one name.

Declaring is opt-in. An op with none of these attributes is checked for nothing, so a declaring op must not depend
on the output of an op that declares nothing. The refusal says so: declare on the producer.

**Consequences.**

- A mis-wired chain fails at load with a message naming the node and the key.
- `flag_producers(ops)` is total over every declared flag, so "which node decided this branch?" always has an
  answer, for a report and for an editor that draws the gate as a wire.
- The cost is a second vocabulary beside `RecordContract`'s. Both keep one spelling (`{key: item type}`), so a
  chain's boundary contract can be computed from its ops: unmet `consumes` is the input contract, terminal
  `produces` the output contract.
- `check_chain` reads a declaration by entry NAME only. An op that declares item types (a `Transform`'s tuple) is
  never handed to it (§22).

**Example.**

```python
class MeasureSymbolClock:
    consumes = {"signal": "Signal", "inst_freq": "InstFreq"}
    produces = {"symbol_clock": "SymbolClock"}
    reports  = "clock"
    flags    = ()

check_chain(ops, provided={"signal"}, where="view_bte.yaml")
# ChainContractError: view_bte.yaml: MeasureSymbolClock needs the record entry 'inst_freq',
# which nothing before it produces — MeasureInstantaneousFrequency produces it, but LATER in
# the chain — move it before MeasureSymbolClock
```

**What you may change.** Which failures are refused and what a message says. What must hold: the check is opt-in,
the vocabulary stays `RecordContract`'s, a flag has exactly one producer, and the refusal is located (it names the
node). Pins: `tests/test_chain_contract.py`. Usage: [algorithm.md](algorithm.md).

## 17. A file format may answer from its METADATA alone (`scan` + `scan_file`)

**Context.** The format registry asked a file one question that costs anything: `read`, decode it into a record.
For a format that pairs a small metadata file with a large data file, "where was each recording made?" or "which
of them carry annotations?" is answered by the sidecar alone. Measured on a capture library of 1430 recordings:
499 ms to open one capture against 0.03 ms to read the sidecar beside it, twelve minutes against half a second for
a survey. The consumer cannot close that gap itself: which files have sidecars and how to read them is the
format's knowledge.

**Decision.**

- A `FileFormat` MAY implement `scan(path) -> Record`: what the file's metadata says (its sidecar or its header),
  never its payload. The answer is an ordinary record with the payload left out, so one analysis chain serves a
  survey and a recording.
- `scan_file(path, formats=None)` dispatches it: the first format claiming the path, in registry order, with the
  companion rule `ReadFile` follows.
- The capability is optional, the protocol `ScansFiles` (§74), asked with `isinstance`. A format that cannot
  answer cheaply (a raw file whose samples ARE the file) does not implement it.

**Consequences.**

- `scan_file` answers `None`, never a `read`, for a companion half, an unclaimed file and a claiming format with
  no `scan`. The caller asked the cheap question because the expensive one was unaffordable; a silent fallback
  would turn a survey of ten thousand files into ten thousand decodes.
- A `scan` that raises is left to the caller: whether one malformed sidecar skips or fails a survey is the
  survey's decision.
- A scanned record is incomplete: its payload is empty, and a consumer that needs samples asks for them by name.
  How a key-restricted walk tells such a placeholder from an answer is §19.

**Example.**

```python
from recordstream.formats import scan_file

for path in listing:                       # thousands of files
    record = scan_file(path)               # sidecar only — no payload decode
    if record is None:                     # a companion half, or a format that cannot answer
        continue
    where = record["signal"].extras.get("gps_latitude")
```

**What you may change.** Which formats implement it and what a scanned record carries. What must hold: `scan`
never decodes a payload, the dispatcher never falls back to `read`, the companion rule matches `ReadFile`'s, and
the answer stays an ordinary record. Pins: `tests/test_formats.py`.

## 18. A view source forwards a key-restricted walk (`project_indices`)

**Context.** `projection.project(source, keys)` takes a source's own cheap walk only when the object handed to it
implements the protocol. A view source wraps a source without looking inside a record; one that does not implement
the protocol discards its source's efficient path and reads every record whole. Measured on a source whose records
carry about 15 MB of samples, the same records and keys: 0.006 s per record straight from the source, 0.423 s
through a `RangeSource` that did not forward. Forwarding is not `project(self.source, keys)`: a view owns WHICH
records and in what ORDER, and the protocol is iterator-only (there is no "project index i").

**Decision.**

- `projection.project_indices(source, keys, indices)` is the primitive of every view that selects by index
  (`RangeSource`, a `DatasetSplit` view, `DifferenceSource`, `PickedSource`, `TaggedSource`, `GroupedSource`): it
  walks the source's own projection once, keeps the wanted positions and yields them in the order asked for.
- A view that only chains (`ConcatSource`, `JointStream`) chains `project` per part.
- Laziness follows the order. Increasing indices (a contiguous slice, an unshuffled split) stream through and hold
  nothing. An index that arrives out of order is held until its turn, so a reordered view holds at most the
  records between its own extremes, and what it holds is a PROJECTED record, never the payload.
- The walk stops when the last wanted index is delivered.

**Consequences.**

- A wrapper costs what the source under it costs: measured on the same corpus, 0.004 s per record through the
  forwarding `RangeSource`.
- A source without the protocol keeps the ordinary fallback, per part. Nothing requires the protocol.
- A `RangeSource` still walks the records before `start`, at the projected cost: the limit of an iterator-shaped
  protocol.

**Example.**

```python
from recordstream.projection import project
from recordstream.sources.range import RangeSource

# the SOURCE's own project() runs; the window is sliced out of it
list(project(RangeSource(source=indexable, start=1, stop=4), ("class",)))
# [{'class': 1}, {'class': 2}, {'class': 3}]
```

**What you may change.** Which wrappers forward and how much a reordered view is willing to hold. What must hold:
a view yields its own records in its own order, it never makes a key-restricted walk more expensive than the
source's, a source without the protocol still works, and the walk stops at the last index it needs. A new view
source implements `project`. Usage: [projection.md](projection.md).

## 19. A chain that reads files can answer from metadata, verified per record (`for_projection`)

**Context.** `Stream.project` forwards to its source only when `ops` is empty, correctly, since an op may consume
the entry another produces. But a file-reading workspace uses `FilesSource → ReadFile → RenameField`, and there
the chain IS the cost: measured over a capture library of 1430 recordings, one filter term cost 143.5 ms per
record decoded, where the sidecar beside each file answers it in 0.37 ms (`scan`, §17). Four things stood in the
way:

- An op cannot know which keys are wanted, so it cannot decide whether a cheap answer suffices.
- A scan is not "the record minus the payload". The formats measured keep the payload's entry with an empty array,
  because the rate, the centre and the position live on that item: `scan` reported 0 samples where `read` reported
  1,000,001. A filter about the samples would be answered from an empty capture, confidently and wrongly.
- A stream with ops never reached its source's own index, so a question an archive's index answers (which capture
  a window comes from) read every record whole.
- A caller that must answer at once (a page being drawn) could not bound how many records a walk reads in full.

**Decision.** A cheap chain runs first and its answer is verified per record; a record it does not answer is read
by the real chain.

- **An op may offer a cheaper variant of itself**, `for_projection()` (`ReadFile` offers one that scans).
  `Stream.project` runs the chain with those variants.
- **An indexable source may offer a cheap twin** the same way: the same records, in the same order and of the same
  count, with a stand-in where the payload would be. The cheap chain runs over the twin, and a record whose answer
  falls short is read as `source[i]`, never by walking the source. A twin of another length is not used.
- **The verification is `formats.answers`**: every key asked for is present and is no stand-in. A format names the
  entries its scan stands in for (`scan_stands_in`), and `scan_answered` puts `STAND_IN` there.
- **A stand-in may carry what the cheap side knows** of the value (`StandIn(samplerate=…)`, an archive index's
  sample rate). It is still never an answer.
- **`ABSENT` is an answer**: the full record has no such entry, and the entry is left out of the record the walk
  yields. A missing key is not that answer: it sends the record to a full read.
- **`RecordContract.for_projection()`** hands the walk the same check with a stand-in and `ABSENT` let through. A
  missing entry and a wrong type are still refused, and the contract of a full read is unchanged. Without it a
  contract at the end of a chain refused every stand-in and sent every record to a full read.
- **`projection.full_read_budget(n)`** lets the walks in its block read at most `n` records in full. The fallback
  spends it (`spend_full_read`), a cheap answer spends nothing, a nested block keeps its own count, and past it the
  walk raises `FullReadsExceeded`.

Three details, each a measured failure first:

- The placeholder is marked, not removed. Removing it broke the next op (`RenameField: unknown key 'signal'`): a
  chain is written against the record a full read produces.
- The marker rides the value, not the key. The same chain renames that entry two steps later.
- A cheap chain that raises is the same verdict as one that falls short: an op reaching for something the cheap
  step could not supply is expected, and its answer is the real chain's.

**Consequences.**

- Measured end to end on that library, one filter term: 3.4 min → 0.5 s, with 41 records falling back because
  they carry no annotations at all. "Did you get what you asked for?" cannot tell absent from not read unless the
  cheap side says `ABSENT`; the price is per record, not per walk.
- A record the cheap chain drops is not run again: dropping is a decision about the file, not about the keys.
- The cheap path is refused where the stream would not run sequentially (workers, a chunk size, a stream-level
  op). Each would have to be derived again to stay faithful.
- A caller that must answer at once walks under a budget and hands a spent one to a background run.

**Example.**

```python
stream = Stream(source=FilesSource(root=captures, pattern="*/*.json"),
                ops=[ReadFile(), RenameField(src="signal", dst="input")])

list(project(stream, ("regions",)))   # sidecars only — no capture decoded
list(project(stream, ("input",)))     # every capture read; the marker said the scan could not

with full_read_budget(20):
    rates = list(project(windows, ("samplerate",)))   # a stream whose source offers a twin: at most 20 full reads
```

**What you may change.** Which ops offer a cheap variant, which sources offer a twin, what a format stands in for
and what a stand-in carries, when the cheap path is refused. What must hold: a placeholder is marked on the value
and is never an answer; a missing key is never read as "absent"; a twin has its source's order and count; a record
the cheap chain drops is not run again; a cheap chain that cannot finish yields to the real one, not to an error.
Pins: `tests/test_projection.py` (`::TestASourceCanOfferACheapTwin`, `::TestAFullReadBudget`),
`tests/test_formats.py`.

## 20. `ToTensor` converts; the channel layout, the value range and the element type are ops of their own

**Context.** `ToTensor` used to do four jobs: transpose to CHW, turn an array into a tensor, force a channel
layout and rescale, the last one on by default. The rescale could not know the input's range, so it guessed:
`uint8` ÷ 255, and any other value whose maximum was above 1 also ÷ 255. The guess is wrong for data that is
already scaled: an ImageNet-standardized image (`-2.12 .. 2.64`) came out `-0.008 .. 0.010`, and nothing raised.
Configs had learned to switch the rescale off after a standardization, the symptom of a wrong default.

**Decision.** `ToTensor(field, output)` converts an array to a CHW tensor of the same element type and nothing
else. Each value change is its own op, run on numpy before it:

- `ConvertMode`: the channel layout, through PIL. Refuses anything but `uint8`.
- `Scale`: the value range, `[source_min, source_max]` → `[target_min, target_max]`. Refuses a blank bound on a
  float (a float has no full range).
- `ToType`: the element type, values unchanged. Refuses complex → real and values an integer type cannot hold.

Two choices inside that are deliberate:

- **A blank `field` means every `Image` and nothing else.** A `Mask` beside it holds class ids: scaling one turns
  every id into a fraction and a later integer cast turns them all into zero, silently. A mask, a spectrogram or
  a signal's payload takes an explicit `field`.
- **`Scale`'s blank source range is the integer TYPE's range, not the data's.** The data's own min/max would
  change the brightness per image. The cost: a 12-bit sensor stored as `uint16` must name `source_max: 4095`.

**Consequences.**

- A chain says what it does to its values in its own ops list, with one spelling for torch and for channels-last
  engines (a Keras chain omits `ToTensor` and keeps `Scale`).
- A chain with no `Scale` hands a model a `uint8` tensor, which the model refuses loudly (measured on a `Conv2d`:
  `Input type (unsigned char) and bias type (float) should be the same`) instead of training on wrong values.

**Example.**

```yaml
ops:
  - !class:recordstream.ops.image.ConvertMode {mode: RGB}   # RGBA / grayscale rows -> 3 channels
  - !class:recordstream.ops.numpy.Scale {}                  # uint8 0..255 -> float32 0..1
  - !class:recordstream.ops.torch.ToTensor {}               # HWC -> CHW, nothing else
```

**What you may change.** The element types `ToType` offers, the modes `ConvertMode` offers, new value ops of the
same shape. What must hold: `ToTensor` changes no value, and no op guesses an input's range from its values.
Pins: `tests/test_scale_and_to_type.py`, `tests/test_convert_mode.py`,
`tests/test_typed_target_ops.py::TestToTensor`. Usage: [image.md](image.md).

## 21. An algorithm is a typed `compute`; the op is derived (`Algorithm`)

**Context.** An op that reads named record entries and writes named entries (a measurement, a filter, a
type-changing conversion) had to say the same thing up to five times: a constructor parameter per slot to name its
entry, a `resolve_item` call per input, a hand-kept `consumes` / `produces` for the chain checker (§16), a private
field behind a confluid `@output` property so a later step could read the value, and the computation. Nothing
checked that the copies agreed. Measured on a hand-written noise-floor op: 34 lines of code, 8 of them the
computation; the same op as an algorithm is 10 lines, gives the same number, and adds 2.6 µs per record.

Tools pressed the same way. A generated per-node tool (an LLM running one node again with new settings) needs
three lists: the settings it may change, the entries the node reads, and what it returns. Only the first could be
derived from a class.

**Decision.** An `Algorithm` subclass writes its settings as fields and one method whose signature is the rest:

- `name: type = default` is a setting. The base generates a keyword-only constructor from the fields, plus `keys`,
  with a real `__signature__`, annotations and an `Args:` docstring, so `to_pydantic`, `parse_param_docs`, `dump` and
  confluid's validation see an ordinary constructor. confluid needed no change.
  A class gets its own when it adds a setting, and also when its parent's is not yet wrapped by confluid's
  `@configurable`: confluid wraps only a class's own constructor, so a `@configurable` child of a plain base would
  otherwise take its settings unvalidated (YAML reads `1.0e6` as text; validation makes it the number).
- An argument of `compute` is an input; with a default it is optional.
- What `compute` returns are the outputs, named by the decorator `@returns(...)` above it: one name for one value,
  several for the values of a tuple (`@returns("floor", "level") -> Tuple[float, float]`). Without it a single item
  is named after its type (`-> Image` writes `image`); any other result is refused. One named like an input is written
  back into the entry that input was read from. The base installs one read-only confluid `@output` property per
  output, holding the last computed value, so `bind: step.name` works.

**An input is found by its name, else by its type** (`matching.match_inputs`, used by the run, `check_chain`, the
`Tracer`, a `Subgraph`'s boundary and the graph document's wires — one function, so a drawing cannot disagree with a
run): the entry `keys` names; the entry of its own name and type; then, for a required input that is a number or an
item type, the first entry of that type no other input takes, in record order.

The base provides `run(**inputs)` (standalone), `__call__(record)` (the op), `consumes` / `produces`, and
`match_entries(available)`; the module function `algorithm_spec(cls_or_instance)` reports the slots.

**What it replaced (2026-12-14, the user's request).** Until then an algorithm declared each setting, input and output
as a class attribute with a marker object (`percentile: float = Param(default=25.0, doc=…)`, `Input(…)`,
`Output(replaces=…)`), `compute(self)` read them all as `self.<name>`, and inputs were found by name only. The user
found the classes hard to read and asked for plain signatures. Every class was converted in one step and the old
spelling removed; the two never existed side by side.

Rejected:

- **Decorators (`@param`, `@input`).** Python allows decorators on functions and classes only, not on attributes.
- **Both styles at once.** Every reader of a class would have to know two, and every tool to support them.
- **`-> Dict[str, float]` for named results.** It says there are names, not which: no socket to draw, nothing for the
  chain check.
- **A `TypedDict` naming the outputs (2026-12-14 to 2026-12-15).** It names them and a type checker compares them with
  what is returned, but it costs a class of its own per algorithm, written apart from `compute`, and its keys are
  repeated in every `return {...}`. The user asked for a decorator instead: the names sit above `compute`, the values
  come back as a tuple. What mypy no longer checks — that the names line up with the tuple — is refused when the class
  is defined (a count that differs from `Tuple[...]`'s) and when `compute` returns (a tuple of another length).
- **Naming a single plain value after the class (`Sum` gives `sum`).** A hidden rule; `@returns("total")` says it.
- **Finding every input by type.** An optional input would take an entry about something else where its own is absent
  (a mask of other cells), and a `str` input any text of the record (`id`). Both are found by name only.
- **`compute()` assigning outputs (`self.background = ...`).** An output would need a setter, and confluid treats
  a settable property as a configuration knob: every output would appear as a setting in every form and schema.
- **One `<slot>_field` parameter per slot.** One setting per slot in every form and tool schema. One `keys`
  mapping carries the same and is validated against the slot names.

**Consequences.**

- A new op that reads and writes named entries is an algorithm; the "type-changing op" shape of §1 (subclass
  `Transform`, override `__call__`) is not used for new ops. `Transform` with kernels stays for "every value of a
  type" ops, library transforms run as they are, and a hand-written op keeps working.
- The type search was rejected in the first design, because what a chain needs must be known before a run. It is known
  where the types of the entries are: `check_chain` takes `{entry: type}` and every op's `produces` adds to it. An
  entry nothing gives a type leaves the question open: the check passes and the run decides (the `Tracer` marks it
  `unverifiable`).
- A number is a weak type. `a: float` takes the first number left when the record has no entry `a`, where the old
  rule refused the record; `keys` pins the entry.
- Inputs are arguments, so the configured instance never holds a record's arrays and the op pickles into spawn workers like any other object.
- The generated constructor is regenerated only for the first algorithm class and for a subclass that adds a
  setting. Regenerating it otherwise would discard the validation wrapper confluid's `@configurable` put on the
  parent's constructor.
- "Input" means two things: confluid's `input_specs()` lists constructor arguments (the settings and `keys`), while
  an algorithm's record inputs come from `algorithm_spec`.
- `keys` is declared to the type checker under `TYPE_CHECKING` on `Algorithm`, which sits below a private
  decorated base class: a type checker collects fields only from classes derived from the decorated one.

**Example.**

```python
class BackgroundLevel(Algorithm):
    percentile: float = 25.0

    @returns("background")
    def compute(self, image: Image) -> float:
        per_row = np.median(np.asarray(image, dtype=np.float64), axis=1)
        return float(np.percentile(per_row, self.percentile))

BackgroundLevel(percentile=30.0).run(image=image)           # {'background': 10.0}
BackgroundLevel()({"photo": image})                         # {'photo': ..., 'background': 10.0} — found by its type
BackgroundLevel().consumes                                   # {'image': 'Image'}
```

**What you may change.** More derived views of the signature (a generated tool description), better messages. What must
hold: the author never touches a record; every tool-facing view is derived from the fields and the signature, never
declared a second time; outputs stay read-only; one function finds the inputs for the run and for every check;
`compute()` returns one value per output. Pins: `tests/test_algorithm.py`. Usage: [algorithm.md](algorithm.md).

## 22. One record through the kernel, probed: `Tracer`

**Context.** A graph debugger, a per-node tool an LLM calls with new settings, and a test that pins a pipeline
node by node ask the same three things: what did each node receive and produce for THIS record, where does it stop
when asked to, and what changes downstream when one node's parameter changes. `Stream` and `FlowGraph` yield only
the final record, and the kernel (`flow/execute.py`) frees each step's result after its last read. A debugging
executor that walks the steps itself would restate the kernel's rules (a fan-out read copies and a last read
moves; `bind:` sets a step's parameters before it runs; a 1→N step forks the remaining subgraph) and drift from
them, as the lowering pass deleted in §3 did.

**Decision.** `recordstream.flow.Tracer` wraps every node's op in a probe and hands the wrapped step list to the
SAME kernel (`run_steps_multi`, `_run_from`). The probe forwards everything the kernel touches on an op (`setattr`
for `bind:`, `getattr` for a `step.attr` output, `__wrapped__` for an expanding op) and records around
`_apply_op`: the input, the output, the wall time, the parameters the node ran with, the values `bind:` set. A
breakpoint is an exception the probe raises after recording the node's input; `step()`, `resume()` and
`rerun_from()` enter the kernel again at that node with the step environment rebuilt from the recorded outputs
(copies, because the kernel moves a last read and the node may edit what it gets). Four rules:

- **Snapshots are references.** Measured: one 1024x1024 float32 record through four nodes retains 5 MiB by
  reference and 37 MiB deep-copied; over 200 records of 64x64 through four ops a plain run costs 0.103 ms per
  record, a traced one 0.161 ms, deep copies 0.216 ms. An op that edits its record in place makes a reference
  snapshot lie, so the trace flags it (`in_place`, the record's entries compared by identity before and after the
  call), and `copy_snapshots=True` exists for such chains.
- **A rerun goes through the constructor, from the node's CURRENT values**: `type(op)(**{**current, **params})`,
  `current` read off the live op per constructor parameter (`confluid.input_specs`). The constructor is where
  confluid validates, so `rerun_from("floor", percentile=150.0)` is refused with a `ValidationError` and the trace
  is untouched. Setting the attribute directly bypasses the validation and poisons the live op; rebuilding from
  the kwargs captured at construction drops what the host set afterwards (a viewer writes its window into an op by
  `setattr`).
- **The static check is graph-aware.** Each node is checked with `check_chain` (§16) over the nodes whose RECORDS
  reach it (its `from:` line plus `merge_from:`, in schedule order) and itself. A gate therefore sees a flag
  raised on its lineage, and a fork's sibling branch, whose entries and flags never arrive, does not count. A
  `bind:` reference is not lineage: it hands one value to a parameter, not a record. A refusal is raised before
  any node runs, located as `where:node: <message>`.
- **An entry that is a raster has a picture.** A summary marks a value that has a raster by the one rule
  (`describe.raster_of`: an image, a mask, an array of numbers with two dimensions or three holding its planes) with
  `picture: true`, and `Tracer.picture(node, entry, side="output", width=None)` answers PNG bytes: an image as it
  is, a mask black and white, numbers grey from their lowest to their highest finite value, scaled down to `width`
  (never up), every `Boxes` of the same snapshot outlined when its `canvas` is the raster's frame. The drawing is
  `ImageView`'s in grey and the outlines are `Raster.outlined`'s (`recordstream.flow.picture` adds the width and
  draws a grey or white type in its set's colour, which a grey picture never hides), so a picture and every view
  agree. A summary alone says that a node ran, not what it made: a spectrogram pipeline's
  rows all read `float32, 819 x 15624`. Rejected: a renderer in the front end (it would import numpy and Pillow
  and restate the quantizer); a picture inside `to_dict()` (megabytes in every answer). A tensor and a signal have
  no picture.

**Consequences.**

- The tracer imports four private names of the engine (`_apply_op` and `_op_expands` from `core.families`,
  `_result_readers` and `_run_from` from `flow.execute`) and nothing from any front end, so it lives in
  `recordstream/flow/trace.py`. A page or a tool server is a thin JSON adapter over `to_dict()`.
- `check_chain` reads a declaration as `{entry: type}` and would take a `Transform`'s tuple of classes for entry
  names. An op declaring types only is therefore never handed to it: its verdict is `unverifiable`, every node
  after it is checked on incomplete knowledge (`complete: false`), and a refusal there is reported, not raised.
- A 1→N expanding node's trace keeps only its last branch, and a rerun below it is refused.
- A `bind:` / `merge_from:` failure the kernel raises before the op is called is not attributed to a node.
- Inside a subgraph: §23.

**Example.**

```python
tracer = Tracer(FlowGraph.from_yaml("detector.yaml"), where="detector.yaml")
tracer.run(seed)
tracer.rerun_from("floor", percentile=75.0)
tracer.generations                       # {'spec': 0, 'mag': 0, 'floor': 1, 'level': 1, 'gated': 1, 'boxes': 1}
tracer.to_dict()["nodes"][4]["bound"]    # {'low_level': 2.97} — bound again from the recomputed floor
tracer.run(seed, until="gated").statuses
# {'spec': 'ok', 'mag': 'ok', 'floor': 'ok', 'level': 'ok', 'gated': 'paused', 'boxes': 'not reached'}
```

**What you may change.** What a summary carries, more report columns, a richer verdict vocabulary, where a
breakpoint may sit, which values have a picture. What must hold: the run stays the kernel's run (no second
executor); a probe stays transparent to everything the kernel does to an op; snapshots stay references unless
asked; a rerun rebuilds through the constructor from the live values; a refused value or a refused check leaves
the trace as it was; a picture is drawn by `ImageView` and `Raster.outlined`. Pins: `tests/test_trace.py`,
`tests/test_trace_picture.py`. Usage: [trace.md](trace.md).

## 23. A subgraph is an op

**Context.** A graph past a dozen steps wants a group of them folded into one step: a "preparation" block shown
as one node, opened when needed, used in a second place. Three spellings were measured in one file (a grey → scale
block ahead of a threshold, on an image whose right answer is a mask with mean `0.2855`):

- **YAML anchors merged into `flow:`** (`flow: {<<: *prep, …}`). It runs, but YAML merge puts the merged keys
  FIRST: a block merged after an outer step still ran before it, so an inner step could not read an entry the
  outer step writes. A second `<<:` in the same mapping vanished without a word, an outer step with an inner
  step's name silently replaced it, and a gate inside a merged block read a flag the outer step had not raised.
- **A named definition used by reference** (`op: !ref:subgraphs.prep`). Every use is ONE object: after a run the
  first use's `@output` read the second use's value (`0.7145` instead of `0.2855`), and a setting written on one
  use changed the other. The inside was one opaque node.
- **An op whose body is a flow, written inline in the step that uses it.** Runs (`0.2855`), keeps document order,
  scopes names, and each use is its own object.

**Decision.** `recordstream.flow.subgraph.Subgraph(steps, result)` is an ordinary
`@configurable(category="op", group="compose")` class: no new YAML syntax, no confluid change. Its `steps` are the
flow grammar and its `__call__` hands them to the SAME kernel (`run_steps`, the reader accounting cached). There
is no second executor and no lowering of the inside into the outer step list (the mistake of §3 in another shape).
Five rules, each from a measured break:

- **`result`, never `outputs`.** confluid broadcasts a document's top-level `outputs:` into a constructor
  parameter of that name: the outer flow's `outputs: boxes` overwrote it and the run failed with
  `flow: outputs 'boxes' does not name a step`.
- **Declarations are derived.** `consumes` / `produces` come from the inner ops (by entry name when every inner
  op declares names, as a tuple of types otherwise), and so do `flags`: without derived flags a correct graph was
  refused (`Gated is gated on the flag 'bright', which no node before it raises`). `produces` and `flags` describe
  the record the subgraph RETURNS: only the inner steps on the `from:` / `merge_from:` lineage of `result` count.
  Otherwise a `result` naming an earlier step or a sibling branch declares the other branch's entry and flag, and
  `check_chain` passes a need that fails at the first record. `check_chain(raised=…)` hands the inside the flags
  the outer steps raised.
- **Refused before the first record.** `parse_flow` opens a subgraph right after building it (recognised by the
  class attribute `FLOW_SUBGRAPH`, since `subgraph.py` imports `parse.py`), and a `Stream` opens one when it
  compiles its ops. A `result:` naming no inner step, an inner reference to a step outside,
  and a `from:` written inside an inner op's `!class:` marker (measured silently wrong: mask mean `0.0`) are
  refused naming the outer step and its line.
- **An expanding inner op makes the subgraph expand.** A pipeline file that splits a record (one record per box of
  a capture) is one step only if the subgraph can hand on several records: `expands` is read off the parsed inner
  ops and `__call__` then answers every record the result step ends with (`run_steps_multi`), so the steps after it
  run once per part — on the kernel's own expansion rule, depth-first. A class that runs its inside once per item
  and gathers one record of each (a channel-at-a-time loop) says `ONE_RECORD`, calls `run_one`, and refuses an
  expanding inner op when the inside is parsed. An inside that does not parse answers `expands` false, so the
  refusal is still raised where the subgraph is opened, located.
- **A value inside is not read from outside.** An outer `bind: {value: measure.level}` reaching a step inside
  `measure` is refused; the fix is to move the step out.
- **Inner nodes are named `prep/grey`.** A tracer lists them after their subgraph step (a child tracer per
  subgraph step, on the same kernel: `run(until="prep/scaled")` pauses inside it). A step name may therefore not
  contain `/`, as `.` is reserved for `step.attr`.

**Consequences.**

- Reuse is by copy, never by sharing one object: a copied block, or one steps file named by
  `steps: {include: prep.steps.yaml}` in each use (each use gets its own op objects, measured).
- A `bind:` mapping written inside an inner op's marker cannot be refused: confluid reads a mapping under a
  marker as addressed configuration and leaves no trace of it on the built op.
- A `recordstream.Pipeline` step stays one opaque node to the tracer.
- The derived `consumes` takes "earlier" as document order, so a sibling branch's product counts as available
  there (every inner step runs, so its needs count). The tracer's descent checks each inner node on its own
  lineage and is exact.
- A refusal in a nested subgraph points at the marker of the subgraph that refuses: the parser reads the nested
  markers' locations before confluid builds them and keeps each on the built subgraph.

**Example.**

```python
from recordstream.flow import FlowGraph, Subgraph, Tracer
from recordstream.ops.image import ConvertMode
from recordstream.ops.numpy import Scale, Threshold

prep = Subgraph(steps={"grey": ConvertMode(mode="L"), "scaled": Scale(source_min=0.0, source_max=255.0)})
graph = FlowGraph(flow={"prep": prep, "mask": Threshold(low_level=0.5)})
Tracer(graph).names                 # ['prep', 'prep/grey', 'prep/scaled', 'mask']
Subgraph(steps={"grey": ConvertMode(mode="L")}, result="nosuch").flow_steps
# ValueError: Subgraph: result 'nosuch' does not name an inner step (the steps are: ['grey'])
```

**What you may change.** More derived declarations (`reports`), what the refusals say, descending into other
composing ops. What must hold: the inside runs on the engine's kernel (no second executor, no flattening), every
structural refusal comes before the first record, a value inside is not read from outside, reuse copies, and a
subgraph needs no confluid change. Pins: `tests/test_subgraph.py`, `tests/test_trace_subgraph.py`. Usage:
[graph.md](graph.md#subgraphs-a-flow-used-as-one-op), [trace.md](trace.md#inside-a-subgraph).

## 24. A generator's settings are drawn one setting at a time, with the generator as the judge

**Context.** A generator (an `Algorithm` whose settings describe one example, such as a synthetic signal) produces
the same record every time, so a training set needs its settings drawn anew per record, and every draw must be an
example the generator accepts. Its settings interlock: on a radio-cell generator a frame structure forbids data in
some subframes, a bandwidth narrows the control region, an optional sub-object inherits a parent's value until it
is set. Three ways were measured or weighed:

- **Draw every setting independently and discard what the generator refuses.** Measured on that generator: 145 of
  400 random settings valid; of 993 drawn with one of its two frame structures, 4 survived. The kept mix is the
  spec conditioned on validity, which silently drops whatever the rules make rare: a set meant to be 40 % of one
  kind came out 0.4 %.
- **A sampler written per generator** that draws in dependency order. Always valid, but it restates the
  generator's rules (about 25 refusals in that one) in a second place that drifts, and a user can tune only what
  its author exposed.
- **A constraint solver.** The same rules written again in a solver's language, a heavy dependency, and sampling
  a solver's solutions evenly is a problem of its own.

**Decision.** The generator judges, one setting at a time.

- `recordstream.draws` holds five draws (`Choice`, `Uniform`, `Grid`, `Span`, `Repeat`), run top to bottom by
  `draw_settings`. Each picks from its own distribution, but only among the values for which the setting's
  object, and every object above it up to the generator, rebuild through their constructors and pass `check()`.
  Every step keeps the whole object valid, so the last one is valid: there is no final rejection. What each draw
  does: [sources.md](sources.md#drawing-a-generators-settings-drawsource).
- The objects are rebuilt from their constructor parameters, read back from same-named attributes (settings stay
  in the signature), so any `@configurable` class works with no registration.
- **`Choice` picks a value by weight and asks about that one**; a refused value is dropped and the pick repeated
  among the rest. Each accepted value comes out with its weight's share of the accepted ones. Building and
  checking the object for EVERY value before picking was measured: one offset draw checked 547 values to keep one.
- **`Grid` draws a number among whole multiples of a step.** A value from a range is fine for the generator but
  can be costly for what handles it next: a sample rate of 2 389 906.5 Hz over a 100 kHz source made a resampler
  design a 14-million-tap filter (0.43 s a call), while every rate on a 100 kHz grid needed at most 1 501 taps.
  The grid is the spec's to choose (a draw does not know what reads its value) and is written in the setting's
  units (`step: 100kHz`), read by `parse_quantity`, which converts prefixes only. Its points are tried without
  replacement in random order, so the draw is uniform over the accepted ones and a linear grid of a million
  points is never listed.
- **`Span` takes a share**, not a length, of the values a list of integers accepts: the sensible length depends on
  an earlier draw (a run of 100 cannot fit a space of 50).
- **A package draws values of its own with a subclass of `SampledDraw`** (2026-12-16): it writes `sample(root, current,
  rng)`, one value for the setting, and the draw asks the generator, up to `TRIES` times, as `Uniform` does. For values
  no distribution here describes: a simulator draws a whole measured device, an object of settings that belong
  together. A `ValueError` from `sample` counts as a refusal. Rejected: a draw taking a callable (a spec is YAML).
- **A `field` reaches into a list the settings already hold with `name[i]`**, but only to an element that exists.
  An index past the end is a spec error: a list's length is the template's or a `Repeat`'s, never a side effect
  of a path. A `Repeat` among a `Repeat`'s `each` grows a list inside the element being added.
- **A class whose constructor runs its own `check()` declares `checked_on_construction = True`**, and a draw
  leaves out its second check. Measured with a 0.23 ms check on an object deep under every path: the duplicates
  were 7 s of a 49 s training-set build. Declaring it on a class whose constructor does not check would let a
  draw accept a value nothing judged.
- **A check may remember its answers** (`remembered`, a decorator a generator puts on its check). The question is
  every setting, exactly (dataclass fields recursively, arrays by their bytes, a number with its type), plus the
  method's arguments; the answer is the return value or the refusal, raised again as a fresh copy. `ignore`
  leaves out settings a part of a check never reads. Measured: a third of one record's 6 900 checks were repeats.
- **`recordstream.sources.draw.DrawSource` turns the draws into records.** Record `i` is drawn from a random state
  seeded by `(seed, i)` alone and carries the drawn generator's settings file under `settings`, written as
  `confluid.dump(settings, qualified=True)`: every class by its importable dotted path. A bare registry name is a
  statement about the process that WROTE the file: a file written with one package installed stopped loading
  once a second package registered a class of the same name, and a fresh process failed on the first class
  nothing had imported.

Rejected for the memory: a cache keyed by object identity (settings are mutable dataclasses, a slot set in place
would keep a stale verdict), and a cheaper partial check in the draws (it would restate which rules a setting
touches: a second judge).

**Consequences.**

- Measured on the radio-cell generator, 1000 draws: 1000 valid, the frame structures drawn 620 / 380 for an asked
  60 / 40, its six bandwidths 156–176 times each; 60 of 60 generated records read back by an independent decoder.
- The order of the draws decides what a later default allows: with a sub-object's inherited setting drawn after
  its parent's, the parent's largest value was never drawn (0 of 216); drawn before, it was (50 of 216).
- A rule checked only inside `compute()` is invisible. A generator gives such rules a `check()`.
- A list that cannot be met raises `DrawRefused` with the generator's own message, never an invented answer.
- Remembering changes no record (compared byte for byte, with and without). A remembered method that reads
  anything but the fields (a clock, a global, an ignored setting) answers wrongly: each user pins that its check
  gives the same records with and without memory (`remembering(False)`).
- Measured on 8 generated records: 74 066 rebuilt objects became 23 498 with the pick-then-ask `Choice`, and the
  records' time 45.1 s → 37.9 s with the memory too.
- A settings file reloads in any process that has the packages installed. confluid keeps the registry key where
  the path imports nothing (a class of the running script, a class built inside a function).

**Example.**

```python
import random
from recordstream.draws import Choice, Repeat, draw_settings

drawn = draw_settings(Traffic(), [Choice(field="road.width"),
                                  Repeat(field="road.lanes", count=(0, 8), each=[Choice(field="position")])],
                      random.Random(7))
drawn.settings.road  # Road(width=2, closed=None, lanes=[Lane(position=0), Lane(position=1)])
drawn.log            # [('road.width', 2), ('road.lanes[0].position', 0), ('road.lanes[1].position', 1),
                     #  ('road.lanes', '2 of 2')]
```

`Traffic` is the generator defined in [sources.md](sources.md#drawing-a-generators-settings-drawsource): a road
drawn two wide, and the `Repeat` drew two lanes, both of which fit.

**What you may change.** More draws (a normal), more units `parse_quantity` reads, what the refusals say, the
memory's size (`REMEMBERED`), what has a fingerprint, faster judging. What must hold: the generator is the only
judge (no rule is restated in a draw); every step keeps the object valid, so nothing is rejected at the end; a
`Choice`'s odds are each accepted value's weight share; a remembered answer is the answer the method gives; a
record depends only on the seed, its index and the draws; the settings file rides the record and names its classes
by path. Pins: `tests/test_draws.py`, `tests/test_remembered.py`,
`tests/test_draw_source.py::test_the_settings_file_reloads_beside_another_class_of_the_same_name`.

## 25. Discovery categories name a class's role

**Context.** Every `@configurable` class lands in the confluid registry, and a front end that offers classes to a
person (a visual editor's node palette, a discovery service's slot picker, a form generator) asks for one kind at
a time: `list_classes(category="source")`. So `category=` decides where a class can be found. Three cases are easy
to get wrong. `Stream` yields records and has `__len__`, so it looks like a dataset, but it composes a dataset
with ops. `DatasetSplit` wraps another source, so it looks like an engine, but a person wiring a `source:` slot
looks for it among the sources. And some classes are wired by a YAML document but never dragged onto a canvas: a
label map, a storage reader, a wrapper around a raw Python callable.

**Decision.** A category names the role a class plays in a pipeline, not what it resembles.

| category | role | classes |
|---|---|---|
| `engine` | composes sources and ops | `Stream`, `JointStream`, `FlowGraph` |
| `source` | yields records, a view of other sources included | `HuggingFaceSource`, `FilesSource`, `GroupedFilesSource`, `FileSelection`, `DrawSource`, `ConfigStreamSource`, and the views `DatasetSplit`, `RangeSource`, `ConcatSource`, `DifferenceSource`, `PickedSource`, `TaggedSource`, `IdentifiedSource`, `GroupedSource`, `MetadataFilterSource` |
| `op` | `Record -> Optional[Record]` | every op meant to be a node |
| `sink` | writes records at the end of a processing run | `HDF5Sink`, `ZarrGroupSink`, `ZarrBatchSink`, `DirectorySink`, `GroupedFilesSink`, `GroupsFileSink` |
| `value` | produces a value with no record involved | `ClassNamesOutput`, `ClassNamesScan`, `RandomNumber`, `Quantity` (§29) |
| `contract` | states what a whole graph takes and delivers | `GraphContract` |
| `view` | draws one entry of a record as a payload (§42) | `ImageView` |
| `summary` | describes a whole dataset (§46) | `ClassCounts`, `BoxSizes`, `Histogram` |

A class wired only by a document carries NO category: `FilterOp` / `WrappedOp` (they hold a raw callable no canvas
can supply, §5), `LabelMap`, the storage sources, the draws, `WiredEntries` (§26), `RecordSequence` (§10). Front
ends offer a positive allowlist of categories, so "no category" means "in no palette" while the class still loads
from YAML. An op also carries `group=`, which is presentation only: the folder it is listed under (`numpy`,
`image`, `torch`, `structure`, `compose`, `formats`, `contract`, `sink`, `model`, `debug`).

**Consequences.**

- Applying ops is what makes a class an engine. A view source stays a source, so it is offered wherever a source
  is.
- An op without `category="op"` disappears from every palette without an error: an allowlist cannot tell "forgot"
  from "meant". `tests/test_categories.py` pins the tags.
- `RecordSinkOp`, which writes through a `DataSink` in the middle of a chain, is an `op` in group `sink`, not a
  `sink`. A predictions sink is neither: its `write(prediction, metadata)` is not `DataSink.write(record)` (§8b).
- A package `__init__` lists its classes in `__all__`, because a module scan filters on `__module__` and finds
  nothing in a package (§11, §12).

**Example.**

```python
import recordstream                           # registers this package's classes
from confluid import configurable
from confluid.registry import get_registry

@configurable(category="op", group="image")   # a node, listed under …/Op/image
class Sharpen: ...

@configurable                                 # loads from YAML, in no palette
class LookupTable: ...

registry = get_registry()
registry.list_classes(category="engine")      # {'FlowGraph', 'JointStream', 'Stream'}
```

**What you may change.** Add or rename groups freely. Add a category only for a new role, together with the front
ends' allowlist and the pins. What must hold: a category names a role, every node-facing op carries `op`, and a
class wired only by a document carries none.

## 26. A graph root's record entry is wired by the key it is read from

**Context.** A graph root (`GraphContract`) declares the records it delivers by the HOST's names
(`input: Image`, `target: Label`), because the host reads one shape whatever dataset is wired in. A
source writes its own keys: a HuggingFace source writes `image` and `class`. Measured on a classification root fed
by MNIST: every record refused, `classification source: record #0 has no entry 'input' (expected Image); present:
image[Image], class[Label], hf_path[Label], hf_split[Label]`. The person had to know both spellings and place two
rename steps, which nothing on the canvas suggested. Three ways were weighed:

- **Match by type.** The root needs an Image and a Label; MNIST's records carry THREE Labels (`class`, `hf_path`,
  `hf_split`), so type alone picks wrongly or must ask.
- **Rename steps the person places** (`RenameField image → input`). It works; it is what the person could not
  discover.
- **The person wires the entry.** The root's entries are inputs on the canvas, a source's declared entries
  (`produces`) are outputs, and the wire is saved as the key: `input: {type: Image, from: image}`.

**Decision.** The third.

- What an entry is read from is a plain word beside its type, the key; one without is read under its own name.
- `stream()` puts one step of its own, `WiredEntries`, before the `RecordContract` it appends: it checks each
  wired entry under its key and hands the record on with it under the root's name.
- `RecordContract` gained no setting. Measured with a version that gave it an `entries` setting: every pane's
  boundary card grew a field nobody sets and a shipped canvas went stale.
- `WiredEntries` is `@configurable` WITHOUT a category (§25): no palette offers it, but a host that SAVES the
  stream a root hands on gets it back. Measured with a plain class: `dump: … has no reconstructible document
  spelling` on save.
- A source declares the entries every record carries with the `produces` an op uses, as a property answered from
  its current settings, so the outputs an editor draws follow the dataset. `HuggingFaceSource.produces` reads the
  dataset's description, never a row, and remembers it per process (measured 1.5–4 s the first time).
- The image and the label keep the keys `image` and `class` whatever the dataset calls its columns: the source's
  two settings say which column is which, so every consumer reading `image` / `class` works on any dataset.
  Naming them after the columns was dropped (user decision): each training config would repeat the column names.

**Consequences.**

- The rename is in one place (the boundary) and the drawing says it.
- The record leaving the boundary is a new dict whenever an entry is wired. With none (and no optional entry to
  check, §27) no step is added and the record object passes through unchanged.
- An entry may not share a name with an output: both are sockets of one card.
- Only declared entries can be wired. A source that declares nothing still works through the own-name path.

**Example.**

```python
entries = {"input": {"type": "Image", "from": "image"}, "target": {"type": "Label", "from": "class"}}
gives = {"dataset": {"from": "stream", "record": entries}, "classes": ["cat", "dog"]}
contract = GraphContract("classification source", gives=gives).bound({"stream": Stream(source=records)})
contract.wired_entries()          # {'input': 'image', 'target': 'class'}
next(iter(contract.stream()))     # {'input': Image, 'target': Label, …the other entries}
```

**What you may change.** What the refusals say; more sources declaring `produces`. What must hold: the wire is
saved as the key (a word, never a reference to an object), the move happens only at the root's boundary, and an
unwired entry keeps its own name. Pins: `tests/test_graph_contract.py`. Usage:
[graph-contract.md](graph-contract.md#wiring-a-record-entry-the-roots-names-the-sources-keys).

## 27. A graph root says which slots and entries the host can do without: `Optional[…]`

**Context.** Two cases of "the host can do without it":

- A workspace takes records from its source graph (a dataset) and its files graph (the pictures a person drops).
  Both need a class list to annotate against. Requiring a `classes` output on the files root would make the person
  type the dataset's list a second time; leaving it out of the root gives the canvas no socket to wire, and
  dropped pictures had no list. User decision: typed into the files graph, the list is that; left unwired,
  dropped pictures use the source graph's.
- Every entry of a given record is required of every record, so an entry only some records carry (a map's
  coordinates, which an op writes only for the records that had a vector) could not be declared or wired at all.

**Decision.**

- A slot written `Optional[…]` (and the `view`, as it stands) is never missing; every other slot is required and
  `missing()` lists the unwired ones. Wired, an optional slot gets the checks of any other (type, an empty typed list, a
  producer that declares nothing) and `class_names` reads it the same way.
- An entry written `Optional[…]` is wired like any other (§26) and checked for its type by the `WiredEntries` step where
  a record carries it, while a record without it passes. The step is built only when there is a wire or a type to
  check.
- `RecordContract`, the card every pane of a host carries, keeps its two settings and gains no `optional`.

**Consequences.**

- A reader of a root sees which slots must be wired and which the host answers itself; an editor draws an
  optional socket without the required mark.
- The host owns the fallback: this class says nothing about what the host does instead. An optional slot or entry
  is declared only where a host has an answer for its absence.

**Example.**

```python
gives = {"dataset": {"from": "stream"}, "classes": {"type": "Optional[List[str]]"}}
files = GraphContract("classification files", gives=gives).bound({"stream": Stream(source=records)})
files.missing()      # []  — the class list is left to the host
files.class_names    # []  — and the host answers with its source graph's list

entries = {"image": "Image", "projection": {"type": "Optional[Any]", "from": "xy"}}
GraphContract("map", gives={"dataset": {"from": "stream", "record": entries}})
```

**What you may change.** The refusal wording; more optional slots, each with the host's answer named in its docs.
What must hold: a slot and an entry stay required unless their type says `Optional[…]`; an optional slot, once wired, is checked exactly like an
output; an optional entry is checked wherever a record carries it; no `optional` on `RecordContract`. Pins:
`tests/test_graph_contract.py` (`::TestAnOptionalRecordEntry`). Usage:
[graph-contract.md](graph-contract.md#a-slot-the-host-can-do-without-optional),
[graph-contract.md](graph-contract.md#a-record-entry-a-record-may-lack).

## 28. A dataset run builds its records in workers, by index (`DatasetProcessor(workers=N)`)

**Context.** A dataset run whose records are expensive to MAKE ran on one core: a generator's records (5.8 s
each, drawn from `(seed, i)`) are built inside the source, before any op, and the other parallel routes
(`Stream.parallel(n)`, the `Parallel` op) read the source in the running process and ship each finished record to
a worker for the ops. Measured on 32 generated records: one core busy of sixteen, 184.5 s. The work had to move
into the workers, and the sink, which holds per-run state (an index counter, a sidecar, a merged descriptor), had
to stay in one process so the files come out as a sequential run writes them. Two more needs followed: a run that
stopped part way was resumable only by a sink that skips what it holds (7248 captures built again, about an hour,
to reach the 564 missing), and a fixed worker count is sized for one machine (8 workers of 4.1 GB records, right
on 64 GB, drove an 18 GB machine past 80 GB).

**Decision.** `DatasetProcessor(stream, sink, ..., workers="auto", start=0, stop=None)`.

- **`workers` above 1 sends each record's INDEX to a spawn worker**, which builds `source[i]` and runs the
  stream's ops on it (the compiled steps of `linear_steps`, the kernel of the sequential route). The source and
  the steps are pickled once into each worker by the pool's initializer. The running process yields the results
  in index order to the sink. At most `2 × workers` records are being built or waiting.
- **Refused before the first record**, each naming the setting that resolves it: a source without `len()` and
  `[i]`, a stream-level op (it takes the whole stream, a worker builds one record; a `Parallel` starts workers, which
  a worker cannot), a `chunk_size`. Never a silent fallback to one core.
- **`start` / `stop` build `source[start:stop]`** through a `RangeSource` over a copy of the stream; the
  processor's own stream is untouched. Record `i` is `source[i]` whatever the run, so a resumed run builds the
  same records at those indices, sequential or on workers. `stop: None` is the source's end; a stop at or before
  the start builds nothing. The plan names `stop` only when it is set. `start: resume` is §32.
- **`workers: auto` measures the count on the records and holds to it while the run goes.** Each worker measures
  what a record took (`recordstream.resources.measure`): peak resident memory above what it held before the
  record, the MPS driver's memory where the GPU shares the machine's memory, CPU over wall time, CUDA's peak and
  free memory. The running process plans with the largest of each (`WorkerGovernor`): the building records' peaks
  × 1.25, plus the footprint of each worker not started yet, within free memory − a reserve of 2 GB or 10 %; with
  `auto` also within the cores and the GPU. `auto` ramps from one record, so no record is built twice.
- **The memory guard.** The pool is created at the ceiling (`auto`: the core count) and the count is enforced by
  when records are handed out: a process pool cannot resize, a hand-out can. Free memory is read every 0.5 s while
  records build. Under the reserve no record starts. Low memory never stops a run: the free memory read is the
  machine's, so another program's peak would end hours of work. A record building under the reserve is left to
  finish; with none building the run pauses, warns every 60 s, and goes on when the memory is back. The run
  tells its caller of the pause and asks it which reserve to keep (`ProgressReporting.set_pause_listener`,
  `set_reserve_request`): the reserve guards the machine, and the person at the machine may judge a lower one
  enough. The answer only lowers it — a caller never makes a run pause sooner — and what the lowered value is
  (a half, a fixed number) is the caller's rule, never the processor's. `recordstream run` in a terminal is such
  a caller (`recordstream.terminal`): Enter halves the reserve a paused run is under, and the run tells with its
  pause how it is resumed (`resume`, the `how` handed in with the reserve question), so its status file says it.
- **The count is told, not only logged.** How many records may build at once moves with the memory while a run
  goes, so a reader asking "how many processes build this run now?" needs the count as it is, not the log's first
  plan: the run tells `ProgressReporting.set_workers_listener` the planned count, the records building, what
  decided the count and the machine's cores whenever one of them changes, and `RunStatus` keeps it in the status
  file (`workers`), so a run in a terminal is seen too. A run built in its own process says so, with why.
- **The loop waits only on the records still building.** Waiting on every record handed out made
  `wait(FIRST_COMPLETED)` return at once whenever a record built ahead of the first was done: measured, 729 407
  plans asked in 9.6 s and 1.2 records built at a time on 8 workers.
- **Every parallel route starts a worker with its ops** (`flow.execute._start_graph_worker`), once, by the pool's
  initializer. Shipping the compiled ops with every record gave every record a fresh copy of a stateful op and
  sent a heavy one again and again (an op holding 20 MB over 200 records: 1.3 s against 1.1 s).

Three details of the measurement, each a measured failure first:

- On Linux the peak is the worker's own `VmHWM`: `ru_maxrss` starts a spawned worker at its parent's peak (a
  200 MB record measured 1.18 GB).
- The peak is a lifetime peak, so a later, smaller record reads high: the plan errs large.
- What the started workers hold is already missing from free memory and is never charged again. Charging every
  started worker the largest footprint measured planned one record at a time with 4.4 GB free and 0.5 GB records,
  where four fit.

Rejected:

- Dispatching indices from `Stream.parallel`: it would change what every caller pickles (the whole source instead
  of each record) and its contract.
- A `workers` flag on the `recordstream run` CLI: a run's shape lives in its config.
- Parallel sinks: their per-run state would need merging.
- A skip predicate on the sink (the record is built before it is asked); a `start` on each source.
- A `max_records` count instead of `stop`: a resumed run's count would move with its start.
- A separate probe phase for `auto` (it builds records twice or throws them away); killing one worker of several
  to make room (its record would be built again); limiting a fixed count by the cores (that count is the user's
  call); `OMP_NUM_THREADS=1` in the workers (it changes speed).
- Making a stateful op's values those of one process: which worker runs which record follows the timing. A
  config with a stateful op says `workers: 1`.
- `auto` refusing a stream that cannot be built on workers: `auto` is the default, so a config that names no
  `workers` would stop running. It builds such a stream in the running process and logs why; a count that was
  asked for is still refused.

**Consequences.**

- Output is identical to the sequential run (measured on 390 generated files, every one byte for byte the same):
  each record depends only on its index and the sink sees the same order.
- The cost is per worker: each imports its packages afresh (a few seconds) and holds the record it builds, so a
  fixed N is chosen by a record's peak memory.
- A source whose `[i]` and iteration disagree would write different records; the sources here agree.
- `psutil` is a core dependency (no stdlib call reads free memory on macOS).
- Ending a worker mid-record reads the pool's private `_processes` until Python 3.14's `terminate_workers()`.
- The governor serves this route only; `Stream.parallel`, `FlowGraph.parallel` and the `Parallel` op keep a fixed
  count (`TASKS.md`).

**Example.**

```yaml
runnable: !class:recordstream.processing.DatasetProcessor
  workers: auto
  start: 7248
  stream: !class:recordstream.core.stream.Stream
    source: !class:my_package.TrafficSource {count: 10000, seed: 7}
  sink: !class:recordstream.storage.hdf5.HDF5Sink {path: ./runs/traffic.h5}
```

```text
32 records: 184.5 s one at a time, 32.4 s on 8 workers, 26.4 s on 16 — identical records

Building 10 record(s), workers: auto — 1 worker builds record 0 to measure it.
workers: auto → 2 (memory: 4.2 GB free − 2.0 GB reserve, 1.0 GB a record + 0.3 GB a worker; cores: 12 at 1.0 each)
```

**What you may change.** The in-flight bound (`2 × workers`), the reserve, the margin, the GPU share, the monitor
interval, the refusal wording, more cases refused up front. What must hold: the sink stays in the running process
and receives the records in index order; a worker builds a record from its index alone; `workers: 1` is the
sequential route, untouched; `start` / `stop` change nothing about which records are built (`source[start:stop]`,
in order); the count never rises above the one asked for; no record starts under the reserve. Pins:
`tests/test_processing_workers.py` (`::TestAuto`, `::TestTheMemoryGuard`), `tests/test_resources.py`,
`tests/test_processing_start.py`, `tests/test_processing_stop.py`. Usage:
[runnable.md](runnable.md#a-dataset-run-on-several-processes-datasetprocessorworkersn).

## 29. A number written with its unit is a node that IS the number (`Quantity`)

**Context.** A setting a person types is often a rate or a frequency, written with its unit (`250k`,
`2.5 MSa/s`), while the class it configures takes a plain `float` (Hz). The draws read such numbers
(`parse_quantity`, §24), but only inside a `Grid`; a graph had no way to hand a step `2.5 MSa/s`. Reading units in
every step would restate the rule per class; reading them in the configuration layer would make confluid a second
language (the ruling "a configuration utility, not a compiler").

**Decision.** The reading is a NODE: `Quantity(value, kind)` is a `float` subclass whose value is
`parse_quantity(value)`, registered as a `value` (§25).

- A `!ref:` to it hands a number setting the number itself, validated like any number: no new spelling, no
  attribute reference (confluid refuses `!ref:node.output`), no change to the class that takes it. A visual editor
  shows a value node whose class IS a scalar, so the wire meets a number setting.
- `kind` names the KIND (`rate`, `frequency`, `time`, or `any`), never the unit the number is in, which stays in
  the value (user ruling). The units of a kind are one scale (`Hz` and `Sa/s` are both 1/s), and the refusal is
  what a kind buys (`5 ms` typed as a rate).

Rejected: a builder FUNCTION returning the float. Measured: confluid builds it, but a visual editor's document
model resolves classes only, so it could neither draw nor set it.

**Consequences.**

- Every number setting of every graph can take a written unit without its class changing.
- The reading happens in `__new__` (a float's value is fixed when it is made). It is a pure function of two
  settings, so the node stays cheap to build.
- A `Quantity` is a float everywhere a float is read; its settings `value` and `kind` stay readable.

**Example.**

```python
import confluid
document = confluid.load("rate:\n  _target_: Quantity\n  value: 2.5 MSa/s\n  kind: rate\n"
                         "taker:\n  _target_: RateTaker\n  rate:\n    _ref_: rate\n")
document["taker"].rate            # 2500000.0
Quantity(value="5 ms", kind="rate")
# DrawSpecError: Quantity: '5 ms' is a time — a rate is written in Hz, Sa/s, S/s or with no unit (250k, 2.5 MSa/s)
```

**What you may change.** More kinds (a level in dBm), more units `parse_quantity` reads, the refusal's words. What
must hold: the node IS the number (no wrapper a setting would have to unwrap), one reading rule
(`parse_quantity`), a number with no unit is taken as it is. Pins: `tests/test_quantity.py`.

## 30. A named device the machine lacks falls back to its best one (`ModelPredict.device`)

**Context.** A pipeline document carrying `ModelPredict` names where its model runs, and the document runs on
machines other than the one it was written on. Written on a CUDA box as `device: cuda`, it was refused on a Mac
(`device 'cuda' is not available on this machine — available: cpu, mps`), and the only way through was to edit
the document for each machine.

**Decision.** The device is resolved once, on the first torch model. A named device the machine has is used as
written; `auto` (the default), or a named one it lacks, takes the machine's best (cuda, then mps, then cpu). A
fallback from a NAMED device logs one INFO line naming both. The `device` setting keeps its value.

Rejected: a refusal. A prediction is the same answer on any device: another one costs speed, never correctness,
while a refusal stops the whole pipeline. A training loop is a different case (one that takes a device at its word
keeps a benchmark from moving devices silently) and is not this op's concern.

**Consequences.** A document runs on any machine without an edit. `cpu` is always present, so an explicit `cpu`
(to compare against a GPU run, or to keep a GPU free) is never moved. The log line is the record that a run used
another device than the document names.

**Example.**

```yaml
- !class:recordstream.ops.predict.ModelPredict
    model: !class:<your model wrapper> {checkpoint_path: runs/checkpoints/mnist/last.ckpt}
    device: cuda
```

```
document says   machine has          runs on
cuda            cpu, cuda            cuda
cuda            cpu, mps (a Mac)     mps    ModelPredict: device 'cuda' is not available on this machine — running on mps
mps             cpu, cuda            cuda
cuda            cpu                  cpu
cpu             cpu, cuda, mps       cpu
auto            cpu, mps             mps
```

**What you may change.** The order among accelerators, the words of the log line. What must hold: a device the
machine has is used as written, the setting is never rewritten, and a missing device never stops the pipeline.
Pins: `tests/test_ops_predict.py::TestTheDeviceIsSelectableAndLimitedToTheMachine`.

## 31. A set difference compares one key, decided once (`DifferenceSource`)

**Context.** A test set must never reach training, and the two live as separate datasets: a curated test set
copied out of a pool of recordings, the pool itself feeding a training run. Nothing combined two sources other
than end to end (`ConcatSource`); leaving the test set out meant a hand-kept exclude list beside each run, which
drifts the moment the test set changes.

**Decision.** `DifferenceSource(source, remove, key="file", compare="value")` keeps the records of `source` whose
`key` no record of `remove` carries.

- ONE key, compared one of three closed ways: as it is (`value`), by the file name a path ends in (`name`), or by
  that name less its extension (`stem`). The cases met are a path (the same file), a copy in another folder, and a
  file converted on its way into the other set (`x.pickle` → `x.json`).
- A domain whose "same record" is something else (every window of one recording) writes that name into an entry
  with a source of its own and compares it as a value.
- The keys are read through `project` (a listing of recordings answers without decoding a sample, §18), and the
  kept indices are decided once, on first use, like `RangeSource`'s.

Rejected: a regex knob, a predicate, a list of keys combined. Each is a language growing inside a view.

**Consequences.** A test set is left out by naming it, and a change to it reaches every run at its next start. A
record the domain considers "the same" but that agrees on no key is kept: the key is the whole definition, so a
consumer chooses it with care. `remove` is walked whole once; `source` must be indexable.

**Example.**

```python
from recordstream.sources import DifferenceSource

pool = [{"file": "/pool/a/x.pickle"}, {"file": "/pool/a/y.json"}, {"file": "/pool/b/x.json"}]
test = [{"file": "/test/tier1/x.json"}]
[r["file"] for r in DifferenceSource(source=pool, remove=test, compare="stem")]   # ['/pool/a/y.json']
[r["file"] for r in DifferenceSource(source=pool, remove=test, compare="name")]   # ['/pool/a/x.pickle', '/pool/a/y.json']
[r["file"] for r in DifferenceSource(source=pool, remove=test)]                   # all three
```

**What you may change.** The refusal wording; another way of reading the kept records. What must hold: one key,
the closed `compare`, both sides read through their projections, a record without the key refused by its index,
and the kept records in `source`'s order. Pins: `tests/test_difference_source.py`. Usage:
[sources.md](sources.md#leaving-out-another-datasets-records-differencesource).

## 32. A workflow is planned before it runs; its steps run configs in processes of their own

**Context.** The multi-step jobs a consuming project runs (refuse when an input folder is empty or the disk is
too small, delete an output folder unless it holds this layout's marker, then run a dozen configs in turn) lived
in shell scripts: environment knobs, `set -e`, a dry-run branch per step, and a Python steps module per project
repeating the same subprocess runner, settings parser and dry-run planner. The combinators (`Sequence`,
`Conditional`, `Switch`) could chain runnables but not refuse early, empty a folder safely, run a config the way a
person does, or say what they would do.

**Decision.** The steps are runnables of the one document (`recordstream.workflow`).

- **`Require`** refuses, **`ReplaceFolder`** empties once behind a marker, **`RunConfig`** runs
  `recordstream run <config> --scope s key=value` in a process of its own: its memory freed when it ends, its exit
  status the workflow's, its command one a person could type.
- **Every runnable MAY answer `plan() -> Plan`**, a JSON-safe description (checks, actions, commands, numbers,
  nested plans). `Sequence` plans every step and makes every check before its first step runs, and
  `recordstream run --dry_run` prints the plan instead of running.
- **A `RunConfig` is planned by its own process's dry run** (`--plan_format json`, the last JSON line of what it
  printed), so the checks of the config it runs (an empty folder, a sink that cannot say where it stopped) count
  before anything starts.
- **Resume is the run's**: `DatasetProcessor(start="resume")` asks the sink's `resume_index()` when the run
  starts, so a config resumes whoever runs it (§28).
- **`Sequence` takes a `name` and a `title`**, so a whole inner sequence is ONE step an outer `only` picks (a
  choice made of several runs).
- **`RunConfig` takes `environment`**: each variable is set for its process only where the running environment
  leaves it unset, so a machine's own value (a per-machine `.env`) wins. The dry run is asked in the same
  environment and its plan names what is set. A config cannot otherwise write a variable a run needs (an
  allocator setting).
- **A key the workflow does not use reaches its runs.** `recordstream run standardize.yaml --show_progress` was
  dropped without a word, and a workflow listing a knob per setting of its runs limits every run to the options
  its author remembered. The user asked for the typed key to reach the runs and to show in `--help` and TAB,
  accepting a second spelling the configuration-utility ruling would otherwise bar. It stays one rule:
  - *The verdict is confluid's.* `cli.run` builds the runnable inside `confluid.collect_report()` and asks
    `liquifai.overrides.unused_overrides`: a key no object of the workflow took. A key whose head the workflow's
    document declares, and the command's own parameters (`dry_run`, `plan_format`), are never judged. A key a
    `!lazy:` object takes counts as taken.
  - *The delivery is the run's own rule.* `Sequence`, `Conditional` and `Switch` pass the keys to their steps
    (`forward_flags`); a `RunConfig` appends them, `key=value`, AFTER its `settings` in the command it plans and
    runs, so `--dry_run` shows what runs. The child applies them by its one rule: a bare `workers=3` beats the
    author's `runnable.workers=auto` (measured: a bare key beats an addressed one, in either typed order).
    `RunConfig(forward=False)` holds a run to its `settings`.
  - *A runnable without `forward_flags`* has no run to hand a key to: each key nothing took is warned about
    (`Override 'zzz' matched nothing and was ignored`, liquifai's own message).
  - *Limits.* A key a workflow object takes is its own; `--scope` stays the author's `scopes:` knob;
    `+key` / `~key` are not handed on; a dotted key under `runnable` addresses the workflow; a typo goes to every
    run.
  - `--help` and TAB list the runs' options after the workflow's own, through the `liquifai.config_refs` entry
    point registered for `RunConfig.config`.

Rejected:

- Running a config in-process: its overrides would need liquifai's private override machinery, and a plan read
  one way and run another drifts.
- A `dry_run` setting broadcast into every class: every runnable would need the parameter.
- A loop or template step for "one RunConfig per set": a language inside the config (the configuration-utility
  ruling).
- A planned-once cache: a nested workflow is planned again by its own process when it runs.

**Consequences.**

- A whole multi-step job is one config, its dry run exact.
- Each `RunConfig` costs one extra process before the workflow starts (its dry run, a second or two), and a
  nested workflow is planned by its parent and again by itself.
- A step whose inputs an earlier step writes must say `checked_first: false`.
- Every step is built before the first runs. Construction is cheap by the lazy-construction rule, so only a class
  breaking it notices.
- The process environment of a run is part of the document and shows in the dry run.

**Example.**

```yaml
paths:
  output: out/converted
runnable: !class:recordstream.workflow.Sequence
  steps:
    - !class:recordstream.workflow.ReplaceFolder { path: "${paths.output}", marker: .converted_v1 }
    - !class:recordstream.workflow.RunConfig
      name: labels
      config: convert.yaml
      settings: { input: labels, output: "${paths.output}/labels.h5" }
      hint: fetch the labels first
    - !class:recordstream.workflow.RunConfig
      name: train
      config: train.yaml
      environment: {PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"}
```

```text
$ recordstream run workflow.yaml        # labels/ is empty
Error: [2/3] labels: FilesSource: pattern '*.json' matched no files under 'labels' (…) — run: fetch the labels first
```

**What you may change.** The plan's line layout and wording, how it shows the environment, which conditions
exist. What must hold: a `Plan` stays JSON-safe and round-trips; every check is made before the first step runs
(unless `checked_first: false`); a dry run changes nothing and exits 1 exactly when a real run would stop;
`RunConfig` hands `config` to `recordstream run` as written; a variable already set is never replaced, and the
plan and the run see one environment; a forwarded key is applied by the child's own rule; `ReplaceFolder` never
empties a root, the home folder, a path holding an unfilled `${…}`, or a folder whose parent is missing (unless
`parents` says to make it). Pins: `tests/test_workflow_steps.py`, `tests/test_cli_dry_run.py`,
`tests/test_cli_forwarded_flags.py`, `tests/test_processing_resume.py`. Usage: [workflow.md](workflow.md),
[runnable.md](runnable.md).

## 33. Which files of a dataset a run reads is one selection (`FileSelection`)

**Context.** Each config reading a dataset's files limited them its own way — a per-folder maximum inside a domain
indexer, a glob here, an index range there — and a quick run of one meant a different knob in each. The user asked
for one shared part "where we limit which records in the datasets are being processed or rendered".

**Decision.** `FileSelection` is a source over several folders (`sets`). Each set is listed by `pattern` (the
`FilesSource` glob and exclude rules, shared as `glob_files` / `excluded_by`), hidden folders and consumed companions
left out, then limited in this order:

1. `max_depth`: a file more folders below its set is left out;
2. `max_subfolders_per_folder`: each folder, from the set down, keeps its own files and its first N subfolders that
   hold a selected file;
3. `max_folders_per_set`: the first N folders holding a file, at any depth, in name order;
4. `max_files_per_folder`, then `max_files` for the whole selection.

A set is any `os.PathLike`, asked when first listed. The listing is memoised on the settings and the sets' folders: a
dataset of thousands of files is not listed per record (unlike `FilesSource`, whose root is re-listed per access by
its own rule). `select(sets)` answers `(file, set)` pairs of other folders under the same limits, for a run that reads
a copy of its sets. A domain's runnable takes the selection, never a limit knob of its own.

**Consequences.**

- `FilesSource` keeps its rule (no filter knob); the selection is the place for limits.
- The limits are the selection's own parameters, so a config naming them as top-level keys hands a command line's
  `max_files_per_folder=3` to it by name.
- The two folder limits stand side by side because they answer different readings of "5". On a dataset of three
  families of folders, `max_folders_per_set: 5` read the first five folders in name order — all of the first two
  families, none of the third. `max_subfolders_per_folder: 5` read 11 folders of the three families. On one level of
  folders the two read the same.

**Example.**

```python
FileSelection(sets=["/data/A/1.0", "/data/B/2.0"], pattern="**/*.json", max_subfolders_per_folder=5,
              max_files_per_folder=20)
```

**What you may change.** Add a limit (a parameter, its place in `_limited`, a test in
`tests/test_file_selection.py`). Not a limit on `FilesSource`, and not a re-listing per record.

## 34. A group of files is one record, and the file it gives is counted in shared memory (`GroupedFilesSource`)

**Context.** A dataset with many near-copies trains on the copies: 854 measured pictures hold 48 groups of copies, the
largest of 72. Keeping one picture per group (87 left) throws the other 767 away. The user asked for a group as ONE
record and "a different record out of this group for each epoch"; for a validation run, one fixed file per group.

No source is told which epoch it is, so the source must count. A count kept in the object fails under a loader's
workers. Measured with torch's `DataLoader`, 6 groups of 4 files, 4 epochs, the file taken per epoch:

| loader | count in the object | count in shared memory |
| --- | --- | --- |
| no workers | 0, 1, 2, 3 | 0, 1, 2, 3 |
| 2 workers, restarted per epoch | **0, 0, 0, 0** | 0, 1, 2, 3 |
| 2 workers, kept alive | 0, 1, 2, 3 (without shuffling only) | 0, 1, 2, 3 |

A worker restarted per epoch gets a fresh copy of the source: every epoch trains on the first file and nothing says
so.

**Decision.**

- **The pick and its count are one mixin, `_PickOfGroup`.** One count per record lives in a `multiprocessing.Array`
  of the `spawn` context (its lock can be taken by a spawned and by a forked worker). `pick: next` reads and raises
  the count under the lock; `first` and `seeded` count nothing (`seeded` is `random.Random(f"{seed}:{place}")`, so it
  is the same everywhere with no state).
- **The count travels only to a process being started.** `__getstate__` hands it over then (listing first, so the
  count exists before it leaves) and otherwise drops listing and count: a plain pickled copy counts on its own.
  `len()` creates the count too, which a loader asks for before it forks.
- **`GroupedFilesSource`** lists `root` once and takes a folder whose name starts with `prefix` as one record.
  `GroupedFilesSink` writes that layout: a record's file copied under `path`, into `<prefix><group>/` when the record
  carries the group entry, its place under `root` kept so a class folder stays a class folder.
- **`GroupedSource(source, groups, pick, seed)`** is for a dataset that cannot move — label files, an annotation file
  and metadata rows that all name a picture by its flat place. It wraps any indexable source and reads which records
  stand for each other from `{"records": N, "groups": [[i, j, …], …]}` (`GroupsFileSink` writes it, counting the
  records of a run). The file holds indices, so a source of another length is refused; a `project` walk answers each
  group's first record and counts nothing.

**Consequences.**

- The count needs no trainer and no epoch signal. A read outside an epoch (one record read to check the dataset)
  moves one group one file on.
- A source sent to a worker through a queue, not at its start, counts per worker.
- Measured on the 854 pictures through a shuffling `DataLoader`: over 4 epochs every one of the 41 groups of four or
  more files gave four different files, with no workers, workers restarted and workers kept alive. Through
  `GroupedSource` over the detection source, 3 epochs: 87 records per epoch, every one of the 43 groups of three or
  more gave three different pictures, each with its boxes.

**Example.**

```python
train = GroupedFilesSource(root="/data/pictures", prefix="group_", pick="next")   # another file per read
val = GroupedFilesSource(root="/data/pictures", prefix="group_", pick="seeded", seed=7)
train[0]            # {'file': '/data/pictures/cat/group_3/a.png', 'group_size': 4}
```

**What you may change.** Add a `pick`. Not a count kept in the object, not an epoch read from a trainer, not a
groups file a person edits by hand, and never a key match per record: a domain that needs one writes the groups file
from its own notion of "the same record". Pins: `tests/test_grouped_files.py`.

## 35. A record has an id that survives every view (`record_ids`, `IdentifiedSource`)

**Context.** A record was found by its place in a source. Everything a consuming project kept ABOUT records —
predictions, embeddings, analysis results, thumbnails — was keyed by that place, or by a name each made up for itself,
and no two agreed. A place also changes meaning under a view: record 3 of a validation split is not record 3 of the
dataset.

**Decision.**

- **An id is `<dataset>#<key>`.** The dataset is the source's `dataset_uri` (§13), else the folder it reads (`root`,
  as a `file://` URI), else its `name` — the folder before the name, because two sources left at one default name
  read two datasets. The key is the source's own name for the record when it has one (the opt-in
  `SupportsRecordKeys.record_keys()`, one cheap listing), else the record's place in the ROOT source. A file under a
  named root is named by §41.
- **`record_ids(source)` walks wrappers as `dataset_uri` does** and follows a view through its `indices` (or
  `matches`), so a view needs no code of its own to keep its source's ids.
- **The id rides in the record as a plain entry**, `record_id`, written by `IdentifiedSource` — how the record model
  carries anything (§1). A record made from another is named `<parent>@<region>` and carries `parent_id`.
- **A source reading a dataset defined elsewhere answers that dataset's ids** (`ConfigStreamSource`, a config's
  `train_set`). Read with the stream's ops it takes the ids of the source under them: a stream read by place makes
  record `i` from its source's record `i`, and an op that drops it raises rather than shift the rest. An op that
  makes several records of one leaves no ids by place, so that stream is named as any stream is.
- **A drawn dataset is named by what draws it.** `DrawSource.dataset_uri` is
  `draw:<generator class>/<hash of the dumped generator, draws and seed>` — never `count`, which changes no record.

**Consequences.**

- Ids are plain text and never parsed: the parent link is the `parent_id` entry, not something read back out of the
  id (§47 reads a box by its parent's id).
- An id that is a place holds only while the source does not change; `has_record_keys` says which sort a source
  gives, so a consumer can warn or refuse (§49).
- A stream with ops is counted as its own records, since ops may drop or add some: the id is put in the record below
  the ops.
- The failure the last two rules prevent: unnamed sources all answer `#0`, `#1`, …. One `Derive` store (§36) over a
  config's `train_set` and `val_set` answered `val_set` with `train_set`'s rows (measured: 10 where the files hold
  200), and two seeds of one `DrawSource` handed the second seed the first seed's kept values.

**Example.**

```python
files = FilesSource(root="/data/captures", pattern="**/*.png")
record_ids(files)                           # ['file:///data/captures#a/1.png', 'file:///data/captures#a/2.png', …]
record_ids(RangeSource(files, start=1))     # ['file:///data/captures#a/2.png', …] — the same ids
IdentifiedSource(source=files)[0]["record_id"]      # 'file:///data/captures#a/1.png'
```

**What you may change.** Give another source `record_keys()`. Give a new view `indices`. Not an id computed from a
record's content (it would read every record to name it), and not a second entry name for the id. Pins:
`tests/test_record_id.py`, `tests/test_draw_source.py::TestARecordIsNamedByWhatDrawsIt`.

## 36. What is computed from a record is kept by what computed it (`DerivedStore`, `Derive`)

**Context.** Values computed from records were cached in several places, each with a key of its own: a record's
place and a graph file's time, a hash of the record's content, a hash of built graphs. A file's time says a file
was touched, not that the values changed; a content hash reads every record again to find its values.

**Decision.** One store, three names: the producer, the output, the record id (§35). The producer is
`producer_hash(ops, files)` — the ops as the document they build from (`confluid.dump(…, qualified=True)`, every
setting listed) and the content of the files that decide the values. A table is an index and `.npz` shards written
once (§43 says when a value reaches the disk); values go through `io.py`, the one serializer. `Derive` is the
composing op: its inner ops run for a record only when an output is missing, through `_apply_op` like every composing
op. How it names itself per record is §43, and how a later `Derive` follows an earlier one is §45.

**Consequences.** Nothing is ever stale, and nothing is overwritten by a changed setting: old producers stay until
`remove`d, so the store grows, and `producers()` is how a caller sees what to remove. A producer that cannot be
written as a document is refused outright — a silent placeholder would keep two different producers under one name.
Hashing a weights file reads it whole, once per run.

**Example.** Usage: [`storage.md`](storage.md).

```python
store = DerivedStore(root="/data/derived")
embed = Derive(ops=[Embed()], outputs=["embedding"], store=store, files=["/models/encoder.pt"])
embed(record)["embedding"]      # computed once; read from the store for this record id from then on
```

**What you may change.** Add a way to read a table. Not a key that includes a file's time, not a default root, and
not a second serializer beside `io.py`. Pins: `tests/test_derived_store.py`.

## 37. A step that moves the raster writes where it moved it (`recordstream.frames`)

**Context.** `ResizeDetection` worked out its two scale factors, scaled the boxes it was given, and kept neither
factor nor the size it started from. A model fed the resized picture answered in that picture's pixels with no way
back; `ModelPredict(frame=)` recovers the way from two rasters' sizes, which is right for a stretch and wrong for a
pad or a crop. Pooling a feature map over a labelled box needs the same way forwards.

**Decision.** The record carries a `Frames` item under `frames`: per named frame, the mapping from the frame of the
record as stored into it, as a scale and an offset per axis (`(sx, sy, ox, oy)`). A frame-changing op composes its
own step after what is there (`add_step`). The record model already says where such a fact goes — on a value or
under a plain key (§1) — so it travels through every later step, a sink and a worker with no side channel. One scale
and one offset per axis is closed under composition and inversion and covers resize, crop, pad and letterbox.

**Consequences.** A mapping exists only where a step wrote one: a consumer that finds none gets a `FrameError` and
must refuse or check, never assume a stretch. A rotation or a warp is outside the form and writes none.
`ResizeDetection` writes its step only when asked (`frame`), so no record gains an entry unasked. A model that
resizes inside itself says where through `ModelPredict(model_frame=)` (§51).

**Example.**

```python
record = add_step(record, "model", (0.5, 0.5, 0.0, 16.0))          # halved, then padded 16 rows at the top
map_record_boxes(record, answered, from_="model")                  # the model's boxes, in the stored picture
```

**What you may change.** Have another geometry op write its step. Not a matrix form for the sake of rotations no op
here performs, and not a mapping derived from two rasters' sizes. Pins: `tests/test_frames.py`.

## 38. A record is drawn in two steps: a payload, then its colours (`recordstream.payloads`, `ImageView`)

**Context.** `value_to_image` (`ops/image.py`) takes a value to coloured pixels in one call. A reader that wanted
another colour range, the numbers under the pointer, or the boxes on the picture had to write the first half of that
call again, and three places did — this package's tracer and two consuming projects — each with its own answer to the
same questions. Measured with the same records through all three:

| question | the three answers |
| --- | --- |
| is `Image(layout="CHW")` of shape (3, 8, 3) 8 high or 3 high | 8 high, 3 high, 8 high |
| is a bare array of shape (4, 8, 10) 8 high or 4 high | no picture, 8 high, 4 high |
| where do boxes stating `canvas=(96, 128)` lie when no picture is that size | not drawn; stretched over the default picture; flipped by 96 and not scaled |
| where do boxes stating no canvas lie | not drawn; the default picture; the default picture |

**Decision.** Split the call.

- **A drawing view answers a PAYLOAD.** `ImageView.render` → a `Raster`: the pixels or the measured values before
  any colour, the two axes its cells lie on, the plane's range, and what lies on it as `Overlay`s.
- **The payload is coloured afterwards**: `Raster.rgb(colormap, low, high)`, then its masks tinted (`Raster.tinted`)
  and its boxes outlined (`Raster.outlined`). A view STATES the colormap its planes are meant for
  (`View.colormap`, a setting like its others, `viridis` unless given) and its `render` never applies it: the
  reader colours with `rgb(view.colormap)`, or with another colormap of its own choice. A reader that tints or outlines calls these (user ruling: masks are
  tinted and boxes outlined on the payload).
- **`describe_record` answers, per entry, what both steps and every viewer need**: the raster's size, the classes a
  value carries, and the picture a set of boxes lies on.
- **The pixels stay the one renderer's.** `render(record).rgb(colormap)` is byte for byte
  `value_to_image(value, colormap=colormap, max_size=0)`, with three differences taken on purpose:
  1. an `Image` declaring `CHW` is read planes first — a declaration beats a reading of the shape;
  2. a plane larger than the asked size is made smaller BEFORE it is coloured, and its range stays the whole
     plane's — values are averaged as values, and a thumbnail, a preview and another range share one scale;
  3. a value with no raster is refused (`ViewError`) — a card showing a `repr` is not a picture of the record.
- **Where a set of boxes lies is one rule**: a stated `canvas` → the first picture of that size; a canvas of no
  picture → the default picture, stretched (`Overlay.into`, a `FrameMap` of §37); no canvas → the default picture,
  pixel for pixel. An overlay keeps its boxes as the set states them and maps them when asked (`placed()`), so a
  table of the boxes and a drawing of them read one object. A mask lies by the same rule (§44).

**Consequences.**

- Held against the two consuming projects' own functions — 329 pictures (small test pictures, a public detection
  set's test split with its boxes, MNIST digits, generated planes of values up to 1400 px with boxes), bounded at
  512 px: 294 came out byte for byte; the 35 that did not were every plane larger than the bound and nothing else
  (difference 2). "Picture or values" agreed on all 329; the rows and the frame of all 69 sets of boxes were
  identical.
- A plane that holds a NaN keeps it in `Raster.data`: the drawing is the same as the renderer's, and a statistic
  over the data must skip what is not finite.
- Which way an array's planes run is asked in two places that must agree: `ops.image._render_rgb` (the pixels) and
  `describe.raster_size` / `raster_of` (the shape, and the array before colouring). They are held equal by tests over
  every kind of value (`tests/test_describe.py::TestWhichValuesHaveARaster`), not by sharing code: the renderer's
  branch cannot answer for a shape alone, and describing must read no pixel.
- A view is found by its discovery category, and a dataset is described by `describe` (§42). What is no picture has
  payloads of its own (§46).
- The tracer's picture (`flow/picture.py`) asks `raster_of` too and draws through `ImageView` and
  `Raster.outlined`: a second rule of what is a raster made a value a view draws have no picture in the debugger.

**Example.** Usage: [`views.md`](views.md).

```python
from recordstream import ImageView, describe_record

describe_record(record)["boxes"].frame            # 'image' — the picture this set of boxes lies on
raster = ImageView().render(record, size=512)     # rendered once
raster.rgb("viridis")                             # coloured over the plane's own range
raster.rgb("viridis", low=-90.0, high=-40.0)      # coloured again over another, nothing rendered
[overlay.rows() for overlay in raster.overlays]   # each set's boxes, a row per box
```

**What you may change.** Add a payload when a view needs one, another view beside `ImageView`, a setting on a view.
Not a `render` that colours, nor a range on a view (colouring is the second step; a view only states its
colormap), not a second colormap table or quantizer, not a
palette or a blend of a reader's own, and not a fourth reading of an array's planes: change the renderer's and
`describe.py`'s together. Pins: `tests/test_payloads.py`, `tests/test_views.py`.

## 39. A score cut is a step after the model's, not a setting of it (`CutScores`)

**Context.** A detector's wrapper cuts its own answer at a score threshold, so the threshold is a setting of the step
that runs the model. Everything that step writes then depends on it — the prediction, but also the raw answer and a
feature map tapped inside the model (§51) — and whoever names data by the steps that made it (a derived store's
producer, §36) names two cuts as two different feature maps holding the same numbers. Measured on a packaged
torchvision detector at two thresholds: two ids for the feature map and two for the raw answer.

**Decision.** The cut is a step of its own, placed after the model's: `CutScores(threshold)` keeps the rows of
a `Boxes` that score at least the threshold — boxes, labels, scores and every `extras` value with one row per box,
each in the form it came in — and leaves the prediction handed in untouched. The model's step answers every box it
finds.

**Consequences.**

- Another cut changes the prediction and nothing before it: on that detector the feature map's and the raw answer's
  ids are equal at both cuts, and the prediction is the same boxes as the wrapper's own cut gave.
- The raw answer holds every box, not the kept ones.
- The scores are compared as they are stored (64-bit); a wrapper compares in its tensor's precision. A score equal
  to the threshold's 32-bit rounding can land on the other side.
- `ModelPredict` gains no parameter for it — one more setting of that step would be the same defect.

**Example.**

```yaml
flow:
  detect:
    op: !class:recordstream.ops.predict.ModelPredict
      model: !class:mypackage.Detector {score_threshold: 0.0}     # every box the detector gives
      kind: detection
      output: predictions
      taps: {feature_map: backbone.layer4}
  cut:
    op: !class:recordstream.ops.predict.CutScores {keys: {predict: predictions}, threshold: 0.5}
    from: detect
outputs: cut
```

**What you may change.** Add another reading of "enough" (a threshold per class) as a setting of this op, or another
postprocessing step beside it. Not a cut inside `ModelPredict`, and not a step that rewrites what the model's step
wrote (its raw answer, its taps): those are the model's, and a later step may only add to the record. Pin:
`tests/test_ops_predict.py::TestCutScoresKeepsTheBoxesThatScoreEnough`.

## 40. A box is a derived record, and its id has one spelling (`BoxesToRecords`)

**Context.** Records are one per picture, and an analysis of the objects in them needs one row per box. The many
lived as an `[N, C]` array on the picture's record, and whoever wanted a row per box named the boxes itself. One
consumer already kept vectors in a derived store under `<record id>@<set>.<index>`; a second naming written elsewhere
would have given one box two ids in one store. Three places formatted `<entry>.<place>` by hand and one split it by
hand, held together only by a sentence in the docs.

**Decision.**

- **`BoxesToRecords` is the step that makes a record per box**, on `derive` (§35): a box's record holds its one-row
  `Boxes`, its row of each entry named in `rows`, the entries named in `keep` and the two ids. It is an
  `ExpandTransform`, so the kernel runs the steps after it once per box; nothing new in the engine.
- **The id is `<the record's id>@<entry>.<place>`, written once in code**: `box_region(entry, place)` writes the
  part after the `@` and `split_box_region(region)` reads it back (`recordstream.record_id`); the step and every
  consumer call them. The reader takes ASCII digits only, so a region that is no box's reads as `None` and never
  raises. Which box a record is, is read by `box_of` (§47).
- **The cut of a box out of its set is written once too**: `box_rows(boxes)` (`recordstream.ops.structure`) gives
  each box as the one-row `Boxes` a box's record holds, and the step builds its records from it. A reader that wants
  ONE box of a picture carrying no id (the detection that scores highest) asks it and needs no record.

**Consequences.**

- A box is an ordinary record with a parent, so the level of an analysis is whatever the chain of parents says.
- The picture's payload does not ride in every box's record: a box reaches it through `parent_id`, and a config that
  wants an entry beside the box names it in `keep`.
- A pipeline holding the step can only be iterated (§3).
- The id is a place in the set: it holds while the picture's boxes and their order do.
- A picture without boxes gives no record: three pictures holding 2, 1 and 0 boxes gave three records.

**Example.** Usage: [`sources.md`](sources.md) ("A record per box").

```python
from recordstream.ops.structure import BoxesToRecords

first, second = BoxesToRecords(boxes="target", rows={"box_latent": "latent"})(picture)
first["record_id"]     # 'file:///data/pictures#a/1.png@target.0'
second["parent_id"]    # 'file:///data/pictures#a/1.png'
sorted(first)          # ['box', 'latent', 'parent_id', 'record_id']
```

**What you may change.** Give a set of boxes that carries ids of its own a setting that names them instead of the
place. Not the spelling of a place (`<entry>.<place>`), not an f-string or a split of a consumer's own, and not a
second op that names boxes another way. Pins: `tests/test_structure_ops.py`,
`tests/test_record_id.py::TestABoxIsNamedWithinItsRecord`.

## 41. A file under a named root is named by the root, not by how it was read (`rooted_id`)

**Context.** A record's id is `<dataset>#<key>` (§35), the dataset being the folder the source reads. For a file that
names how it was REACHED. Measured on one file, `captures/site_a/one.iq`, read three ways: from the folder
(`file://…/captures#site_a/one.iq`), from the folder inside it (`file://…/captures/site_a#one.iq`) and from a list
of files (`files#…/captures/site_a/one.iq`) — three ids, each holding the machine's absolute path, so three more on
the next machine. Two programs that each kept rows by record id shared none unless both read the dataset the same
way on the same machine.

**Decision.** A file under a set root variable (`ROOT_VARS`: `PROJECT_ROOT`, `DATA_ROOT`, `MODEL_ROOT`) is named
`$NAME#<its path under the root>`; the longest root wins; a file under none keeps `<dataset>#<key>`. The variables
and the `$NAME` spelling are the ones a run's manifest already writes a path with, so a manifest and a record id
name a file the same way. The id holds the variable's NAME, never its value: that makes it the same on two machines,
and it is why a machine that does not set the variable names the file by its folder again.

Rejected:

- the file's absolute path — one id however it is read, and another on the next machine or after a mount point
  changes;
- the file's content hash — the same wherever the file is, but naming a record would read every file (asking for
  ids reads no record, §35), and two copies would be one record;
- a marker file in each dataset's folder — no variable to set, but every dataset has to be given one.

**Consequences.** Folders are resolved to follow a link, one `resolve()` per listed folder, never per file; no file
is opened. Sources that number their records by place still name the dataset by the folder read; a rule for them is
its own decision. Such an id is a path by construction, so it is the one id read back: `rooted_path(id)` names its
file on the machine it is read on (`None` where the root is not set) — an app opening a record of a trail finds
the file so (2026-12-17). Every other id is never taken apart (§35).

**Example.**

```python
# DATA_ROOT=/Volumes/store/data, and on another machine DATA_ROOT=/mnt/data
record_ids(FilesSource(root="$DATA_ROOT/captures", pattern="**/*.iq"))[0]     # '$DATA_ROOT#captures/site_a/one.iq'
record_ids(FilesSource(root="$DATA_ROOT/captures/site_a"))[0]                 # '$DATA_ROOT#captures/site_a/one.iq'
record_ids(FilesSource(files=[".../captures/site_a/one.iq"]))[0]              # '$DATA_ROOT#captures/site_a/one.iq'
```

**What you may change.** Add a variable to `ROOT_VARS`. Give another source that names its records by file the same
rule through `rooted_ids`. Not the spelling, not the value of a variable in an id, and not a root found by reading
a file. Pin: `tests/test_record_id.py::TestAFileUnderANamedRootHasOneId`.

## 42. A dataset is described from one record, and a drawing view is a role (`describe`, `views_for`)

**Context.** `describe_record` (§38) says what ONE record holds. A program that opens a dataset asks the same of the
dataset — which dataset is this, how many records, what does each hold, which of its entries can be drawn and by what
— before it shows anything. The pieces existed, each behind its own call: `dataset_uri` (§13), `len()`,
`class_names`, and `produces` (§26), which only some sources declare and a stream with ops never does. Measured: a
Hugging Face source of MNIST declares `{image: Image, class: Label}`; a stream of a public detection set through two
ops declares nothing, and only its first record says it carries a set of boxes on its picture. Reading that one
record took 5 ms and 396 ms.

**Decision.**

- **`describe(source)` assembles a `DatasetSpec`**: `identity` (`dataset_uri`), `length` (`len()`, `None` when the
  dataset can only be walked), `class_names` (the first the chain of `.source` carries) and `fields` — the FIRST
  record's, by `describe_record`. One record is read, by its index where the source has one, else by walking to it;
  a dataset without records answers its `produces` as types alone. An iterator is refused: reading it would lose the
  record read.
- **An entry the graph's contract declares with a type, and the first record lacks, is a field as its type alone**
  (`Field(type='Boxes')`). The contract is the one place a graph says what its records carry as they leave it
  (`records`, `optional_records`, §26, §27), and the stream it delivers already holds those entries in its last step:
  `describe` reads them there. The case: a folder of pictures whose first one is not labelled yet — its records
  carry `image` alone until one is labelled, so the first record says nothing of the boxes the others hold.
- **A drawing view is a ROLE (§25)**: `@configurable(category="view")` on a `View`, which says which entries it
  draws (`draws(field)`, asked of a `Field`, never of a record) and draws one (`render`). `views_for(fields)` asks
  every class registered under the category. A view is found the way a source and an op are found, so a discovery
  service lists views with no call of its own, and a package ships a view the way it ships any class.

**Consequences.**

- The fields are the first record's: a dataset whose records differ is described as its first one is, but for
  what its graph declares. A declared entry the first record carries is described from the record; one declared
  without a type (`"*"`) is not listed, since a view and a summary are chosen by type.
- What a source declares of its own records (`produces`) is NOT merged into a dataset that has records: it speaks
  of the records before the stream's ops, the contract of the records after them. Reading more records until every
  kind of entry was seen was measured on a folder of 640 x 640 pictures — 3.5 ms a picture, 1.05 s for 300 — and
  rejected with it: the cost grows with the dataset, and a folder with nothing labelled is read whole for nothing.
- A dataset behind a stream of ops is described as the ops leave it, which costs running them on one record.
- `views_for` sees the classes registered so far: a package's views are there once the package is imported or its
  entry points are loaded, which stays the caller's choice, as for every other category.
- `draws` takes a predicate over a field, not a list of item types: a bare array of two dimensions has a picture and
  its type alone does not say so.

**Example.**

```python
from recordstream import describe, views_for

spec = describe(stream)                 # one record read
spec.identity, spec.length              # ('hf://datasets/ylecun/mnist?split=test', 10000)
views_for(spec.fields)                  # {'image': [ImageView]}
```

**What you may change.** Add an attribute to `DatasetSpec` that a source already answers without a read. Add a view.
Not a second record read to "check" the first, not a walk of the dataset inside `describe`, not a parameter of
`describe` naming the entries to expect (the graph says it), and not a registry of views beside the category. Pins:
`tests/test_describe.py` (`::TestWhatAGraphsContractDeclares`), `tests/test_views.py::TestWhichViewsADatasetAllows`.

## 43. A kept value is on disk when it is put, and `Derive` asks its ops every record

**Context.** Two things `Derive` (§36) did were wrong, both measured. A table wrote its values every 256 or on
`close()`, and nothing closes an op when a run ends — not a stream walked to its end, not `DatasetProcessor.run()`:
of 300 records computed, 256 were on disk and 44 were never written. And `Derive` named its producer once: after
`value = 9` was set on a built op that had kept 7 for a record, that record still read 7, and a new record's 9 went
under the earlier name — one table holding two settings.

**Decision.**

- **A value is appended to the writer's own pending file when it is put.** Every `FLUSH_EVERY` pending values, and
  on `flush()`, they are packed into a shard and the file is removed, together with what earlier writers left
  pending.
- **`Derive` asks its ops what they are before every record** and makes the producer's name again when their text
  changed. The question is asked through the key of their document (`confluid.dump_key`): the document the text is
  written from, one step before it is written. Two equal keys mean the same text; the text is written, and
  compared, only when the key changed.

Rejected:

- telling ops that a run ended — the engine has no such signal, a stream read by index has no end, a worker process
  would need its own, and the store would still lose rows to a kill;
- flushing on every put with the shard layout — one shard and one rewritten index per value;
- asking once per run — no signal says a run began;
- a cheaper fingerprint of the ops' attributes — it misses a setting inside a nested object (it missed one list held
  in two slots, and a class whose text a registered spelling writes), and rows of two settings under one name are
  wrong data, not slow data.

**Consequences.**

- Cost of an append, measured: 16 µs for a number, 26 µs for 1,024 floats, 0.4 ms for a 0.8 MB feature map.
- Cost of the question, measured: a kept record is read in 24 µs with one small op wrapped and in 56 µs with five; a
  model step holding a detector takes 71 µs. Writing the text itself took 0.08 to 0.3 ms, nearly all of it in the
  YAML writer, which is why the key is asked. A pass over 10,000 kept records takes 0.2 to 0.8 s where it took 15 ms
  before `Derive` asked at all.
- **Limit.** The question is answered by the document confluid writes for an op. For a `@configurable` class that is
  its attributes as they are. For a plain class built from a config (`!class:`) it is the arguments the object was
  built with: with `channel` set from 1 to 2 on such an op the text still said `channel: 1`, and a new record's
  value went under channel 1's name. `Derive` does not detect that. An op whose settings change after it is built
  has to be `@configurable`; a plain class built in Python is refused.
- A file replaced under the same name while a process runs is not noticed (`files` are hashed when the name is
  made), and two processes writing one table at once are not supported; both are their own decisions.

**Example.**

```python
table.put("d#1", vector)                                  # on disk at once, in pending.<pid>.<token>.bin
DerivedStore(root=same).table(producer, "embedding").get("d#1")     # another process reads it, no flush between
```

**What you may change.** How often pending values are packed (`FLUSH_EVERY`). Not the order — a pending file is
removed only after the shard and the index hold its values — and not the per-record question, unless a signal that
settings changed exists and is proven to miss nothing. The key is the same question in a cheaper form, not such a
signal. Pins: `tests/test_derived_store.py::TestAValuePutIsOnDiskAtOnce`, `::TestDeriveRunsItsOpsOncePerRecord`.

## 44. A part of a picture is the whole picture resampled over it, and a mask's cells are the raster's

**Context.** A viewer that pans and zooms asks for a part of a picture at the size of its window, and lays a mask of
class ids over it. `ImageView.render` (§38) drew the whole picture, bounded. A consuming project that already served
such parts did it with one resize of the whole array, the part as its box, and sampled the mask at the centres of
the window's cells; its y axis grows upward. And every part read the WHOLE picture again: measured on a
24-megapixel picture, one 512 × 512 part cost 8.2 ms for a plane of values, 33.1 ms for one with missing cells (its
gaps filled over the whole plane each time), 8.4 ms for a colour picture — nearly all of it the plane's range and
the copy PIL resizes from, not the resize.

**Decision.**

- **`render(record, extent=, size=)`.** `extent` is `(x0, y0, x1, y1)` in the stored picture's pixels, y downward,
  as a `Boxes` states its boxes; `size` is a number (the longest side, never enlarged) or `(width, height)` (exactly
  that many cells). An extent with no area or reaching outside the picture is refused: the viewer knows the
  picture's size and asks for the part inside.
- **A part is ONE resize of the whole array with the part as its box — never a crop resized**: the cells at the
  part's edge read the pixels beyond it, so two neighbouring parts meet without a seam. A part of values keeps the
  whole plane's range, so every part of one picture is on one colour scale.
- **A `Mask` of class ids lies on a picture by the rule of §38 for a set of boxes** (its own size its canvas), and
  is an `Overlay` of `kind` `mask`. Its `cells` are taken on the RASTER's grid — each raster cell the mask cell under
  its centre, nearest, a centre on a boundary the cell starting there — so they line up with the picture cell for
  cell at any size and extent, and two class ids are never mixed. Its rows are the classes the whole mask holds with
  their share: the legend, whatever part is drawn.
- **A caller drawing many parts holds the picture.** `ImageView.held(record)` reads the picture once — the entry's
  raster, its plane's range, where its boxes and masks lie — and answers a `HeldPicture`, whose
  `render(size=, extent=)` answers what `ImageView.render` answers. The resize's copy is made on the first part
  asked and kept. `ImageView.render` IS `held(record).render(...)`: one path, so the two cannot differ. The view
  keeps no state; the caller keeps the held picture for as long as it draws parts of it.

Rejected: cutting a window around the part before resizing it — a colour part 7 times faster, but 1 493 of 2 000
random colour parts came out different (PIL rounds the box's coordinates differently once they are moved) and parts
of values by up to 1.3e-3. Rejected: the range handed in as an argument — it saves the range and not the copy, most
of a colour part's cost.

**Consequences.**

- Held against that project's own functions, its rows flipped (300 by 480 picture, 5 extents by 4 sizes): parts of
  a colour picture, of a grey one and of a plane of values 20 of 20 byte for byte each; the cells of a mask of the
  picture's size 19 of 20 and of one a quarter its size 20 of 20; the legend identical. The one mask tile differed
  in one row whose cells' centres lay exactly on a boundary between two mask rows: the rule here takes the row
  starting there, the other's upward arithmetic rounded to the row before.
- A cell that is not finite is read as the nearest end of the range before a part is resampled (§38's rule for a
  smaller picture).
- Held, measured on the 24-megapixel picture over 300 random parts, each byte for byte `render`'s: values 8.2 →
  0.46 ms, values with missing cells 33.1 → 0.49 ms, colour 8.4 → 1.17 ms, grey 1.0 → 0.56 ms; holding took 11, 40,
  8 and 2 ms.
- The kept copy costs four bytes a pixel for a colour picture or a plane of values, none for a grey picture. A held
  picture is the record as it was when held: a part drawn after its arrays changed may show them as they were.
- A mask of several planes, uneven mask rows and cells centred on their positions are a domain's and are not drawn
  here.

**Example.**

```python
picture = ImageView().held(record)                                  # the range read, nothing resized yet
tile = picture.render(extent=(100, 50, 340, 200), size=(256, 160))  # = ImageView().render(record, extent=…, size=…)
tile.data.shape                         # (160, 256, 3)
tile.x.start, tile.x.step               # (100.0, 0.9375)
[o.kind for o in tile.overlays]         # ['boxes', 'mask'] — the mask's cells: (160, 256)
```

**What you may change.** Add a resampling choice as a setting of the view; where a caller keeps a held picture and
when it lets it go. Not a crop resized (the seam comes back), not a mask interpolated, not a range read from the
part, not a cache inside the view, and not a held part that differs from `render`'s. Pins:
`tests/test_views.py::TestAPartOfAPicture`, `::TestAHeldPicture`, `::TestAMaskOnAPicture`.

## 45. A kept row carries the name of what it was made from (`MadeFrom`)

**Context.** `Derive` names its rows by its inner ops and `files` (§36). A step that keeps a row computed from
ANOTHER kept row was right only when it held the earlier step inside its own `ops`. Across a step that makes several
records of one that cannot be written: `BoxesToRecords` cannot be inside a `Derive`, which keeps one record's values
under that record's id. So a step kept per box was named by its own ops alone. Measured with two boxes whose vectors
are `[3, 4]` and `[6, 8]`: lengths 5 and 10; with the model's `scale` set to 10 the model ran again and the per-box
step did not — it read 5 and 10 where the truth was 50 and 100.

**Decision.** The record carries the name (user ruling).

- Every record a `Derive` hands on, computed or read, carries
  `made_from: MadeFrom(<the name its values are kept under>)`.
- `derive()` hands a parent's entry to the record it makes.
- A `Derive` adds the name the arriving record carries to its own
  (`producer_hash("<own name> made from <carried name>")`); `Derive._ready` is the one place that chains. A record
  that carries none is named by the ops and `files` alone.
- The entry is an object and no text: a reader that lists a record's entries as its values skips an object (as it
  skips `frames`) and would show a text as a value of the record.

Rejected:

- naming the earlier step in the later one's config (`after:`) — forgotten once, the rows are stale again with
  nothing to say so;
- a `Derive` that holds the one-to-many step and keeps each new record under its own id — it would have to list a
  record's children to read them back, a second index for the same thing;
- only a record made from another adds its parent's name — two `Derive`s at one level would stay independent, and
  the stale read would stay for whoever did not nest them.

**Consequences.**

- Two `Derive`s in a row are named in a row whether or not the second reads the first: change the first and the
  second computes again, and two programs share a step's rows only where the kept steps before it are the same.
- A step before a `Derive` that is in no `Derive`, and a step that builds a new record without `derive()`, are not
  seen.
- The name can differ from one record to the next, so a `Derive` holds one set of tables per name it has met. The
  chained name is made from the two names as text, so no weights file is read again.
- Reading a kept record costs what it did without the entry (measured in one process: 47.4 µs against 48.5 µs with
  one small op wrapped).
- A one-to-many op among a `Derive`'s `ops`, and a record whose own data has an entry called `made_from`, are refused
  in words.

**Example.**

```python
kept = Derive(ops=[Embed(scale=1.0)], outputs=["box_latent"], store=store)          # per picture
per_box = Derive(ops=[Length(field="latent")], outputs=["length"], store=store)     # per box
boxes = list(Stream(source=[picture], ops=[kept, BoxesToRecords(rows={"box_latent": "latent"}), per_box]))
boxes[0]["made_from"]            # MadeFrom(name='…'): the per-box op AND what the picture's values came from
kept.producer                    # follows no keeping step: producer_hash([Embed(scale=1.0)])
```

**What you may change.** Let a `Derive` name the entries it reads, so that it follows only the steps that wrote
them. Not a `Derive` named by its own ops alone, not the entry as a text, and not a second place that chains the
names. Pin: `tests/test_derived_store.py::TestAKeptRowFollowsWhatItWasMadeFrom`.

## 46. What is no picture says what it is, and a dataset is summarized as one of them (`Series`, `Scatter`, `Table`)

**Context.** A drawing view answers a `Raster` (§38). Everything that is no picture — a spectrum, a histogram, a map
of points, a table of counts, a confusion matrix — reached its reader as a bare mapping of arrays, and the reader
told them apart by shape. One page's rule was: the first two arrays are the plot, the rising one is the axis, and
where neither rises they are points. Run on five payloads: a spectrum with rising frequencies was a line; the same
spectrum with its frequencies falling was drawn as points; one whose level happened to rise was a line with the
level along the axis; four constellation points listed in the order of their first coordinate were a line, and in
another order points. Three of five wrong, and nothing in the data was wrong.

**Decision.**

- **Three more payloads beside `Raster` and `Overlay`, each saying what it is**: `Series` (the positions `x`, in
  any order, and one or more named lines of that length), `Scatter` (an id per point, two or three coordinates,
  optionally a value per point) and `Table` (named columns of one length, or a matrix with a label per row and per
  column).
- **A payload that cannot be what it says is refused where it is built** (`PayloadError`), so a wrong one never
  reaches a reader.
- **`payload_json` writes each as ONE plain-JSON form** naming its kind under `payload`; `payload_from_json` reads
  it back.
- **A summary answers them**: a class registered under the category `summary` that reads one entry of every record
  and folds a dataset into a payload — `ClassCounts` a `Table`, `Histogram` a `Series`, `BoxSizes` a `Scatter`. It
  mirrors a view (§42): `reads(field)` where a view has `draws(field)`, `summaries_for` where there is `views_for`,
  settings as constructor parameters.

Rejected:

- a tag added to the mappings in use (`{"kind": "series", "freqs_hz": …}`) — the reader still has to find which
  array is the axis;
- one `Chart` type with a `kind` — its fields would be the union of the three, most unused at a time, and the
  refusals could not be stated. `Raster.kind` and `Overlay.kind` already mean something else (a picture or values;
  boxes or a mask), so the three are told apart by their class and, in the JSON form, by `payload`;
- a summary as an op in a stream — an op sees one record, and a fold needs the walk.

**Consequences.**

- In the JSON form lines and columns are lists, because a reader may sort a mapping's keys (a script engine does,
  for names that look like numbers); a number that is not finite is `null`, since JSON has no word for it. A
  `Raster` has no JSON form — its cells go as a picture.
- A summary reads through `projection.project` with the one entry it names, so a source that can leave pictures
  undecoded does.
- `BoxSizes` names a point as `BoxesToRecords` names the record of that box (`derived_id`, `box_region`, §40), so a
  point leads to its box.
- `Histogram` holds every number it reads before it bins them: one float a record.
- A record without the entry is left out and the rest are folded: a dataset half labelled is counted by the half
  that is. Only an entry NO record holds is refused, with what the first record holds, so a misspelled entry is
  never an empty answer. The first summaries refused the first record without the entry, which made a half-labelled
  dataset and a misspelled entry the same refusal. The records left out are a dataset of their own, by the sources
  there are: the whole less the ones `FilterSource` keeps with `drop_missing` (`DifferenceSource` by record id,
  §61).
- An entry the graph's contract declares (§42) is no misspelling, so where no record holds it yet a summary answers
  an empty count instead of refusing: `ClassCounts` a row of zeros per class the dataset names (a `Boxes` entry
  with its `boxes` column, by the declared type), `BoxSizes` no point. A dataset nobody labelled yet is then
  counted like any other, and an entry the graph does not declare is refused.

**Example.**

```python
ClassCounts(entry="boxes").summarize(pictures).rows()
# [{'class': 'cat', 'boxes': 2, 'records': 2}, {'class': 'dog', 'boxes': 4, 'records': 3},
#  {'class': 'bird', 'boxes': 0, 'records': 0}]
payload_json(BoxSizes(entry="boxes").summarize(pictures))["payload"]        # 'scatter'
```

**What you may change.** Add a summary, or a field a payload needs to be drawn without guessing (`Series.step` is
one: the width of the bins its values count). Not a second JSON form for a payload, not bare arrays handed to a
reader, not a payload built without its checks, and not a record refused for an entry it does not carry. Pins:
`tests/test_payloads.py`, `tests/test_summaries.py`.

## 47. Which box a record is, is read by its parent's id (`box_of`)

**Context.** A consumer that scores records needed to know whether a record is a box's record (`BoxesToRecords`,
§40), and of which set: a metric that matches the boxes of a picture with each other gives another value read one
box at a time (measured: 0.5 per picture, 1.0 per box for two annotated boxes under one detection), so it must
refuse a box's record. The region a box is named by was written by `box_region` and read by `split_box_region`, but
nothing gave the part after the `@` of a record's id. A consumer would have cut it with an `rpartition` of its own,
which the record-id rule forbids (§35), and which is wrong where a file's own name holds an `@`.

**Decision.** `box_of(record)` in `record_id.py`: the record's id must begin with `derived_id(<its parent_id>, "")`,
and the rest is read by `split_box_region`. A record without both ids, one whose id does not begin with its
parent's, and a region that names no box all answer `None`. The id alone is never cut.

**Consequences.** The one spelling stays in `record_id.py`: `derived_id` and `box_region` write it,
`split_box_region` and `box_of` read it. A box's record made by anything but `derive` (and so without `parent_id`)
is not known as a box.

**Example.**

```python
boxes = BoxesToRecords(boxes="target")({"record_id": "d#k1", "target": Boxes(boxes=[[0, 0, 2, 2], [1, 1, 3, 3]])})
box_of(boxes[1])                         # ('target', 1)
box_of({"record_id": "d#photo@target.2"})   # None: no parent, so the id is not cut
```

**What you may change.** A record kind beside boxes, read the same way. Not a reading of the id without its parent's.
Pin: `tests/test_record_id.py::TestABoxIsNamedWithinItsRecord`.

## 48. A record's parts are made by the graph their set's type names (`part_records`)

**Context.** A record may hold parts: a picture its boxes, a capture its regions, a region the bursts inside it. A
reader that shows one part needs the part as a record of its own, with a picture of its own. Each reader had its own
rule: one cut a box out of the record's picture by reading where the box lay — a box stated in pixels, or a domain's
region carrying its pixel box and its picture's size under `extras`, a convention written for that one reader —
another drew no part at all. A third kind of part, or a third level, would have needed a third rule in every
reader. The user's rulings: a part is extracted by a graph that returns it, the graph belongs to the project that
owns the data, the readers only include it — "do not write project specific code, only implement a mechanism to
include it" — and it works for any hierarchical representation, not image and boxes alone.

**Decision.**

- **The set's type names its graph.** A class attribute `part_graph` — a path beside the module that sets it, or an
  absolute one — and `part_graph_reads`, the graph's setting that takes the set's entry. The package that owns the
  type writes both; recordstream keeps no list of graphs and no registry: the type itself is asked, as a drawing
  view is found by its category and never by a list.
- **One run, `part_records(record, entry)`.** The graph is loaded with `{<part_graph_reads>: entry}` laid over it —
  confluid's own broadcasting, one precedence rule — fed the one record, and run in two steps: its ops up to and
  including the first that makes several records of one make the parts' records; the rest run once per part, so a
  part that fails fails alone, its reason kept (`Parts.failed`). A part is kept under the place its id names
  (`<record id>@<entry>.<place>`, `derive` with `box_region`), never by its place among what the graph made.
- **One reader at any depth.** `read_record` goes one `@` at a time: what the stream's ops make of the listed record
  is theirs; below the deepest record they made that the id begins with, each `@` is one level of parts made by
  `part_records` with that level's set's type's graph. No second function answers "the record of this id"; the
  listed record an id starts from is `listed_root`, public, so a reader that only needs the listed record asks it
  instead of matching ids.
- **`Boxes` names recordstream's own graph** (`graphs/box.yaml`, package data): `CutBoxes`, one record per box
  (`BoxesToRecords`' records) given the pixels its box covers — placed by `describe_record`'s rule for the picture a
  set lies on, cut by `Raster.outlined`'s cell rule from `describe.raster_of`'s raster. Nothing new decides where a
  box is or which pixels it covers.

**Consequences.**

- A reader shows a part with no rule of its own: it asks `part_records` or `read_record`.
- A domain whose regions are not pixels ships the graph that turns one into a record (its samples cut out, a
  spectrogram drawn) and names it on its type; the readers change nothing.
- A type that names no graph has no parts, refused in words (`PartError`).
- The graph is loaded on every call: a reader that shows many parts of one record asks `part_records` once and keeps
  the records.
- A part is named by the set's entry, so a set renamed between two reads names other parts.

**Example.** Usage: [`parts.md`](parts.md).

```python
parts = part_records({"record_id": "pictures#3", "image": Image(picture), "target": Boxes(...)}, "target")
parts.records[0]["record_id"], parts.records[0]["image"].shape     # ('pictures#3@target.0', (24, 16, 3))
read_record(captures, "$DATA_ROOT#a.sigmf-meta@regions.2@bursts.0")  # two levels of parts, each by its type's graph
```

**What you may change.** Another step in a type's graph, another type naming a graph, a reader asking for parts.
Not a rule of a part in a reader, not a list of graphs kept beside the types, not a second reader of an id. Pins:
`tests/test_parts.py`, `tests/test_read_record.py`.

## 49. Tags are kept beside the data, by id, one file per machine, lines only added

**Context.** A person reviewing a dataset, or a step scoring one, wants to say something ABOUT a thing — this record is
`hard`, this box is `ambiguous`, this dataset is a `benchmark` — and to find the things said so later, in another
program. The thing cannot hold it: a Hub dataset cannot be written to, a file is the original, and a tag written into
a record's file would leak into everything that reads it. Several programs show the same data at once and each may
tag; the data folder is synced between machines by a tool that compares sizes. The user's choice: one store of tags,
shared by every program, keyed by the ids recordstream already gives — never a store per program.

**Decision.**

- **A tag is a word kept for an id.** The ids are the ones that exist: `dataset_id` for a dataset (below),
  `<dataset>#<key>` for a record (§35), `<record id>@<entry>.<place>` for a part (§40). The store knows no level; the
  three never meet. A tag is one word (`TAG_WORD`), because a filter reads a comma or a space as the end of a word.
- **A change is a line added, never a file rewritten.** A writer that rewrote the file would lose what another
  program wrote since it read. Each change of one id is one JSON line, added under `flock` with one `write`.
- **One file per machine** (`<machine>.jsonl`). A file both machines add to would be copied whole, one over the
  other, by a sync that compares sizes. A file that grows on one machine only survives it. The tags are every file's
  lines replayed in time order.
- **A reader is never stale.** Every read compares the files' sizes and times with the ones it read last.
- **A line without its end is skipped; a whole line that is no change is refused.** The first is a write in progress
  or a write a crash cut (the next change on that machine drops it); the second is a hand edit, and the refusal names
  the file and the line.
- **A record named by its place cannot be tagged.** `TaggedSource` refuses a source whose ids are places
  (`has_record_keys` false): a tag kept for `#17` would be another record's once the records or their order change. A
  Hub dataset pinned to a commit answers `record_ids_are_keys`: those places cannot change.
- **One shared folder** (user approval). Programs that share tags take `shared_store(by)`, the store of
  `SHARED_FOLDER` (`$DATA_ROOT/tags`) kept per folder and writer, never a store or a copy of the text of their own;
  there is no default folder. A folder naming an unset variable is refused, as it would otherwise
  be made under its literal name where the program runs.
- **A dataset is named on every machine by `dataset_id`** (user approval): the `dataset_uri`, else the folder named
  by its root (`$DATA_ROOT#captures`), else its place. A folder of files has no `dataset_uri`, and its `file://`
  place differs per machine. Record ids are left as they are: giving `FilesSource` a `dataset_uri` would have changed
  every id a store keeps.

**Consequences.**

- A tag set in one program is seen by the next read of every other, on every machine after a sync.
- The files only grow; a removed tag is a line, so a record's history is one search of the folder.
- A tag whose record was renamed stays under the old id until something lists it.
- A box is named by its place in its set, so a set a person edits renumbers its boxes: a program that lets a person
  edit boxes must move their tags when it writes the set, never leave them under the old places.

**Example.** Usage: [`tags.md`](tags.md).

```python
store = TagStore(folder="$DATA_ROOT/tags", by="review")
store.add(["$DATA_ROOT#captures/a/1.png", "$DATA_ROOT#captures/a/1.png@target.2"], "suspect")
list(TaggedSource(source=FilesSource(root="$DATA_ROOT/captures"), store="$DATA_ROOT/tags", having=["suspect"]))
```

**What you may change.** Another reader of the store, another word rule only together with the filter that reads it.
Not a tag written into a record's data, not a file rewritten, not a store per program, not a tag kept for a place.
Pins: `tests/test_tags.py`, `tests/test_tagged_source.py`, `tests/test_record_id.py::TestADatasetsId`.

## 50. A kernel has an implementation per backend, and a track picks one (`recordstream.compute`)

**Context.** Every op ran on the CPU. A GPU was reachable only by writing an op a second time for a framework and
naming that second class in the graph, so the graph decided the hardware and a machine without that hardware could
not run it. Measured on an Apple M-series machine (torch 2.13 on its GPU, complex64, results equal to scipy's within
9e-7), the whole call each time, input from host memory and result back in it:

| call | scipy, 8 threads | torch on the GPU |
|---|---|---|
| one FFT of 4 194 304 samples | 33 ms | 1.8 ms |
| 512 FFTs of 65 536 samples in one call | 14 ms | 11 ms (2.7 ms of it computing) |
| one FFT of 16 384 samples | 0.03 ms | 0.3 ms |
| the first GPU call of a process | — | 73 ms |

So a GPU wins by a wide margin on a large call, barely on a batch whose transfer dominates, and loses on a small
one. Which backend is right depends on the call's size and on the machine, never on the op alone. A profile of one
analysis workload put 48 % of its time in three inner functions of ops that are thousands of lines long: the op is
too coarse a unit to implement once per framework.

**Decision.**

- **The unit is a kernel**: a named numeric function. Its first implementation is the reference — arrays in host
  memory in and out, on the backend `cpu` — and every kernel has it. Other implementations register per backend
  FAMILY (`@spectrum.on("torch")`); one `torch` implementation serves `torch:cpu`, `torch:mps` and `torch:cuda` and
  is handed the device. A caller never names a backend.
- **A node's own implementation is the same mechanism**: `@Op.kernel(Item, backend="torch")` makes the pair's
  reference kernel a compute kernel and adds to it. There is no second registry.
- **A track picks**: an ordered list of backends, or `measured`. It is set on a flow step (`compute:`), on its
  graph (`compute:`) and on the machine (`$RECORDSTREAM_COMPUTE`); the nearest replaces the others whole. `cpu`
  ends every track. This is step grammar, like `from:` and `bind:` — never an op and never a parameter of one.
- **A backend may not run a call**: no implementation, not on this machine, no double precision for a kernel that
  needs it, a call below the implementation's `min_size`. The next backend of the track is asked. A narrowed input
  is never handed over silently.
- **`measured` reads a table this machine wrote** (`recordstream compute calibrate`): seconds per kernel, backend
  and size, the whole call. It takes the fastest at the nearest measured size. The table is keyed by the processor
  and the library versions; another key makes it stale and unused. The reference is left only for a backend at
  least 10 % faster (`MEASURED_MARGIN`; measured: torch on the CPU read 1 % faster than numpy at some sizes, inside
  the timing's noise). Calibration is an explicit command (user choice), never timings taken on the first real
  calls: those would slow the first runs and vary with the data.
- **Data stays in host memory between kernels.** An implementation moves its input in and its result back. That
  costs a transfer per call, and buys two things: every implementation is interchangeable with the reference, and
  a timing that includes the transfer makes the fastest backend per kernel also the fastest path through a chain.
- **The reference is the truth.** `calibrate` compares each backend's result with the reference before timing it
  and stores no timing for one that disagrees; `parity(kernel)` gives a test the same comparison.
- **A failing implementation falls back once, visibly**: the next backend runs the call, the error is in
  `usage().fallbacks`. `RECORDSTREAM_COMPUTE_STRICT=1` raises instead.
- **Unset, the machine's track is `measured`, and without a table that is the reference.** A machine that never
  calibrated computes on `cpu` alone.

**Consequences.**

- A graph runs on any machine: a backend the machine lacks is passed over.
- The gain of a kernel is bounded by the share of time it holds, and a kernel called many times with small inputs
  gains nothing until its caller hands it the batch. Finding kernels is profiling work, per package.
- A chain of kernels pays a transfer at each one. A node that must stay on the device registers its own
  implementation; data resident on a device BETWEEN nodes is not offered.
- A track is held per thread and task (`contextvars`): a thread or a worker process started inside a step starts
  on the machine's track.
- `compute` is a reserved step key: an op with a constructor parameter of that name cannot be written in a `flow:`.
- `import recordstream` imports no framework (§9): a probe runs when a track first names its backend.

**Example.**

```yaml
compute: measured
flow:
  filter:
    op: !class:mypkg.Filter {}
  decode:
    op: !class:mypkg.Decode {}
    compute: [numba:cuda, cpu]
```

`filter`'s kernels run on whatever this machine measured fastest at each call's size; `decode`'s on numba's CUDA
compiler where the machine has it and the kernel an implementation for it, else on the reference. Usage:
[`compute.md`](compute.md).

**What you may change.** Add a backend (`register_backend`) or a kernel's implementation freely. Keep: the
reference on `cpu` for every kernel; host memory at a kernel's boundary; one precedence rule (the nearest track
replaces, nothing merges); no timing stored for a backend that disagrees with the reference; no framework imported
by `import recordstream`. Offering device-resident data between nodes, or lazy calibration, is a new decision. Pins:
`tests/test_compute.py`.

## 51. A model's step writes what is inside the model, a row per record, and one place calls the model (`ModelPredict(raw=, taps=)`, `forward`)

**Context.** A step that runs a model wrote the prediction alone. An analysis of the model — a feature map pooled
over a labelled box, a row of scores before the answer is taken from it, a gradient of the output with respect to
the input — needs what the model computed on the way, for the same record and from the same forward as the
prediction. A second call of the model written beside the op would drift from it: another device, another mode,
another preprocessing.

**Decision.**

- `raw` names the entry the model's raw output for the record is written under, before it is turned into the
  stamped prediction; `taps` maps a record entry to the dotted path of a module inside the model
  (`backbone.layer4`), whose output for the record is written under that entry as an array. The hooks are set once,
  when the model is made ready, and the module is found by the model's own `get_submodule` — duck-typed, so the op
  imports no framework.
- A tap holds its module's LAST call, and a batch's rows are matched to its records. A module the model ran several
  times for one batch, each on part of it (a call per picture size), is refused for that batch, naming the tap and
  `batch_size: 1`: nothing says which records its rows belong to. One call per batch, and several calls that each
  see the whole batch, are read.
- `forward(batch, gradients=)` is the ONE place the model is called; `predict_batch` goes through it, and
  `__call__` is a batch of one. It converts nothing, answers the model's own output and the tapped outputs as the
  model's tensors, and sets the gradient mode itself — off unless asked.
- `model_frame` names the frame the network saw each picture in, for a model that resizes inside itself: the op
  writes the model's own `last_frames()` into the record's frames (§37) and never works a mapping out from sizes.
- What a model gives at a stage has a type of its own (`Embedding`, `FeatureMap`, `Logits`, `Probabilities`);
  `kind="embedding"` writes one vector per record and refuses any other shape in words — never a flatten of a
  feature map. An `Embedding` names its `space`, because vectors of two models can be equally long; the op leaves it
  `None`, since a network does not say which weights it holds, and what knows the model states it.
- The op's parameters are only ever appended, never inserted: a saved node of a visual editor holds its settings
  in their order.

**Consequences.** A prediction and an analysis read one forward. A tapped model that splits a batch runs one record
at a time. The raw answer and the taps are the model's step's own: a later step may add to the record, never
rewrite them (§39).

**Example.** Usage: [`predictions.md`](predictions.md).

```python
step = ModelPredict(model=detector, kind="detection", output="predictions", raw="answer",
                    taps={"feature_map": "backbone.layer4"})
sorted(step({"image": picture}))                 # ['answer', 'feature_map', 'image', 'predictions']
output, tapped = step.forward(batch, gradients=True)   # the model's tensors, the graph kept
```

**What you may change.** Another thing the step writes, appended as a parameter. Not a second place that calls the
model, not a tapped row guessed for a record, and not a parameter inserted before an existing one. Pins:
`tests/test_ops_predict.py::TestTheRawOutputAndTheTaps`, `::TestATapGivesOneRowPerRecord`,
`::TestAModelThatResizesInsideItselfSaysWhere`, `::TestTheFrameKnob::test_frame_is_appended_last`.

## 52. A graph's settings file is read here, and its nodes are named without an editor (`recordstream.flow.settings`)

**Context.** A graph names the parameters a person tunes in its `app:` block, and the values they change are kept in
`<graph>.settings.yaml` beside it. The code that reads that file — which line names which node, what is refused, how
the two are loaded together — lived in a visual editor's package. So every program that RUNS a graph with its
settings had to install and import the editor, and the check of each line needed the editor's whole drawing model
(sockets, wires, positions) only to learn three things per node: its name, its class and its parameters. A graph
could not be run with its settings from a script, a command line or an agent's tool without the editor.

**Decision.**

- **The settings file's rules are recordstream's**: `recordstream.flow.settings` (`settings_path`,
  `declared_settings`, `read_settings`, `set_setting`, `composed`, `load_graph`, `SettingsError`), with the YAML
  text patcher they use (`recordstream.flow.yamltext`).
- **`setting_nodes(graph)` reads the nodes off the document itself** (`confluid.load(until="document")`): one node
  per `!class:` marker, named as `Tracer` names it, with the constructor parameters a value is typed into. A
  parameter another node is wired into is none of them — by name (`WIRED_SLOTS`, the engine grammar), by annotation
  (an item or a configurable class), or because the document puts a marker or a reference there. Nothing is built.
- **`load_graph` checks the settings file against those nodes**, then loads graph and settings as one document by
  confluid's `include:` rule.
- **An `app:` input names a class or a named node** (`declared_settings`). `[Class, param]` gives a setting on every
  node of the class; `[node, param]` on that flow step or top-level object alone, which is the only way to give two
  nodes of one class different settings — a source chain keeping some classes, then the records that carry boxes, is
  two `FilterSource`s. The word is the node's name, the head its settings line already has, so no line of a settings
  file changes. A word that is both a named node and a class is a located problem, never read as one of them. When
  this was added, no graph file of a workspace needed it (122 graphs with an `app:` block): the two that give one
  entry a setting on two nodes meant both.
- **The class a short name stands for** is found by `recordstream.flow.classes.resolve_target`, one entry point at
  a time; one process keeps one list of entry points still to import.
- **A graph runs on one record by four functions** (`recordstream.flow.session`): `describe_graph`, `run_graph`,
  `rerun_node`, `set_setting`. Each is a few lines over what exists: `setting_nodes` and `read_settings` to
  describe, `load_graph` and `Tracer.run` to run, `Tracer.rerun_from` to rerun, the text patcher to set. A value for
  one run is a settings line laid over the file in memory (`load_graph(text=)`), so it is named, checked and
  delivered exactly as a line of the file is, and nothing is written. The record is a record, or a file read
  through the format registry (`ReadFile`).
- **The model and the edits of a graph are here too** (`recordstream.flow.document`). `Graph` holds the texts of a
  graph's files, derives the drawing model (nodes with typed sockets, wires, located problems) and carries every
  edit: a parameter, a step, a card, a wire, a rename, the subgraph edits. Each edit patches the YAML text, is
  derived and checked, and is refused unchanged when it adds a problem. What only an editor has — the undo history,
  the saved baseline, the layout file — is an editor's subclass. The two meet in hooks `Graph._commit` calls after
  an edit passed its check (`_accepted`, `_renamed`, `_members_shifted`, `_members_reordered`, with `_places`,
  `_fresh_settings`, `_derived` and `_one_edit` around them); in `Graph` they do nothing. `Graph.write()` compares
  with the disk at that moment and keeps no baseline.
- **The graph itself is changed by one call an edit** (`flow.session`): `set_param`, `add_step`, `remove_step`,
  `add_node`, `add_wire`, `remove_wire` and `rename_node` each open the graph as a `Graph`, make one of its edits,
  write the files it changed and answer plain JSON: the `files` written and the `node` the edit names. They hold no
  rule: what is refused, and in which words, is `Graph`'s. A call is whole — read from disk, changed and written,
  nothing held between two calls — so a tool needs no session object to edit.

**Consequences.**

- A graph runs with its settings wherever recordstream is installed. PyYAML is a declared dependency.
- A visual editor keeps its own node list (it draws from its model) and pins it equal to `setting_nodes`. The
  naming rules so exist twice, held equal by the editor's test; a change here that the editor does not follow fails
  there. Measured on every graph file of a workspace that holds a node (335 files): `setting_nodes` answered the
  same names, classes and parameters, in the same order, as the editor's model.
- A rename is refused while a line of the settings file names the old node, as `Graph` refuses it.
- `flow.document` holds no history, no drawing's positions and no web import.

**Example.** Usage: [`settings.md`](settings.md), [`session.md`](session.md), [`document.md`](document.md).

```python
from recordstream.flow.settings import load_graph, setting_nodes

[node.name for node in setting_nodes(graph)]     # ['numbers', 'stream']
load_graph(graph, settings)["numbers"].stop      # 5 — count.settings.yaml holds `numbers.stop: 5`
```

**What you may change.** How a value is spelled on its line, and a further way to name a node that confluid's own
broadcast delivers to exactly that node. Not: a setting written into the graph, a second precedence rule beside
`include:`, a line that names nothing left to a warning, an `app:` word that is a node and a class read as either,
a node listing that builds the graph's objects, a rule of an edit in `flow.session`, or editor state in
`flow.document`. Pins: `tests/test_flow_settings.py`,
`tests/test_short_name_lookup.py`, `tests/test_flow_session.py`, `tests/test_flow_session_edits.py`,
`tests/test_flow_graph.py`, `tests/test_flow_document_*.py`.

## 53. The graph session is served to an AI client as tools, one per function (`recordstream-mcp`)

**Context.** A graph can be described, run on one record and changed by eleven functions (`flow.session`, §52). An
AI client reaches a program through MCP tools. The tools for graphs were planned inside a visual editor, which a
client would then have to start and keep running to change one line of a YAML file.

**Decision.** `recordstream/mcp_server.py` is an MCP server (`liquifai.mcp.LLMSafeMCPServer`) started as the console
script `recordstream-mcp`, behind the extra `recordstream[mcp]`. It registers one tool per function of
`flow.session`, with the function's arguments and answer. Three things are the server's own:

- a run is kept by id (`run-1`, …; the last `RUNS_KEPT`, eight), because a tool call cannot carry a run object;
- every tool answers what its function raises as `{"error": <the function's words>}` (`_in_band`), so a model reads
  the located refusal and corrects its call;
- `run_graph` takes the record as `record` or as `file`, two arguments of one type each, because a union in a schema
  is refused by strict clients.

**Consequences.** A graph is changed by a client with nothing running but the server, in the environment that has
the graph's classes. The server holds no graph between two calls and no rule of an edit. Runs are lost when the
server stops. The MCP SDK is installed by the extra only, and `import recordstream` never reaches it.

**Example.** What a client that reads `.mcp.json` is given; the tools are listed in [`mcp.md`](mcp.md).

```json
{"mcpServers": {"recordstream": {"command": "recordstream-mcp"}}}
```

**What you may change.** The number of runs kept, and a tool for a function added to `flow.session`. Not: a rule
of an edit or of a run in this module, a tool that raises, an argument with two types, or state on disk. Pins:
`tests/test_mcp_server.py`.

## 54. The Rust crate follows the Python kernel, name by name and word by word (`rust/recordstream`)

**Context.** A graph of analysis steps was timed on one record (a two-step graph over a capture of 120,000
samples): loading the graph took 2 ms, its first step 1 µs, its second 163 ms, of which 83% in one function called
about 2,000 times per record, each call a handful of small numpy calls. The engine costs almost nothing; the time is
the interpreter's, inside an op. An op written in Rust needs a record to take and a kernel to run in, and a graph
that runs with no Python needs both on the Rust side.

**Decision.** `rust/recordstream` holds the record model and the step kernel: `Record` (an ordered map), `Value`
(nothing, a truth value, a number, a text, a list, a mapping, an `Array`, an `Item`), `resolve_entry` with Python's
rule, the `Op` trait, and `Flow` over `FlowStep`s with `from`, `merge_from`, `bind` and `outputs`. Every reference
is checked in `Flow::new`, before the first record, and each refusal Python words is written in the same words. The
crate is its own Cargo workspace under `rust/`, imports no Python and is not loaded by the package.

Four things differ, on purpose. An op names the parameters it takes, so a `bind` to another is refused where
Python sets any attribute. A `bind` to an entry a record lacks names the step and the keys where Python raises a
bare `KeyError`. A branch gets a copy of the record that shares its arrays and items where Python makes a deep
copy: an op takes its record by value and cannot change what another branch holds. A flow without steps is
refused, where Python runs an empty `ops:` list as the identity graph.

**Consequences.** A graph means the same on both sides, and a message reads the same whichever side ran it. The
crate grows by what a graph needs next: reading a `flow:` document is §55; the
tracer is §56, subgraphs §60; expanding steps, workers, compute tracks, sources and storage are not there. Two kernels hold one
grammar, so a change to the grammar is a change to both, and only the tests of each side hold them together.

**Example.** `rust/recordstream/examples/flow.rs` (`cargo run --example flow`, from `rust/`): one record through a
graph with a branch, an op's output bound to another op's parameter. Usage: [`rust.md`](rust.md).

**What you may change.** The value kinds an `Array` or a `Value` holds, and what the crate implements next. Not:
a grammar or a refusal that differs from Python's without a row in `docs/rust.md`, a Python import in the crate, or
a domain's item in it. Pins: `rust/recordstream/tests/`.

## 55. A graph file runs in Rust: its ops are built by confluid's registry under the Python class names (`rust/recordstream/src/graph.rs`)

**Context.** §54's `Flow` takes steps built in code. A host that runs a shipped graph without Python must read the
same file Python reads (`flow:` with `op: !class:<dotted name> {}`), with its settings file over it, and must build
each op from the name the file gives. Two ways to go from a name to a Rust op were weighed: a table of names to
constructors kept in this crate, or confluid's Rust registry, where each op crate registers its type under the
Python class's dotted name (`#[configurable(name = "<module>.<Class>", implements(recordstream::Op))]`). The user
chose the registry: one registry and one way to build on both sides, since a graph is a confluid document.

**Decision.** `Graph` is `flow/session.py`'s `run_graph` for a `flow:` document or a `Stream`.

- `Graph::load_with(graph, settings, params)` reads the settings file (`settings`, else `<graph>.settings.yaml`
  beside the graph) as `load_graph` does: the graph's declared settings (`declared_settings`, over its flow steps),
  every line checked (`read_settings`, the same refusals at the same `file:line:col`), the two loaded as one
  document through confluid's `include:` of a held wrapper (`composed`). A value for one load is laid over the text
  as a line (`set_setting`), checked as a line is, and never written.
- confluid loads the document up to its settled stage; each step's op marker is then built alone
  (`confluid::flow_value`) and taken as a `SharedTrait<dyn Op>`. An object the document holds beside its flow, a
  host's `contract:`, is read and never built: no Rust class need stand behind it. `Op` is therefore `Send + Sync`.
- `fill(values)` hands the values to every op declaring all their names (the window to each op with `start_s` and
  `stop_s`), through confluid's slots, and says how many took them — what a Python host does by setting attributes.
- A document holding one `Stream` — the whole document, or the object under one of its keys — is read as Python's
  `runs_through` reads it. Every object at its top is built by confluid (a contract apart), so `source: !ref:<key>`
  is the object under that key, and the stream's ops are the steps, `ops[0]`, `ops[1]` …, which the graph calls
  `<key>.ops[i]` (`<stem>.ops[i]` when the document is the stream). `Stream` and the trait `Source` are this crate's
  (`stream.rs`): a stream runs its source's records through its ops on the same kernel, `Flow::linear`, where an
  empty list hands the record back. Several streams, and none, are refused in Python's words.

**Consequences.** A crate offers an op to graphs by one attribute line; the Rust op keeps its Python name, so the
shipped file needs no Rust spelling. confluid's registry is filled when a program is linked, and the linker keeps a
crate's registrations only with code of that crate the program uses: a host names the op crates it builds graphs
with. Measured on a domain package's shipped two-step pane: its file, filled with seven windows and bands, answers in
Rust what the Python graph answers, every note letter for letter and every number to 1e-9. The differences are rows
of `docs/rust.md`: a `flow:` document or a `Stream` is read (subgraphs since §60, no `compute:` track), and a flow step is one
node, its op's markers none.

**Example.** `Graph`'s documentation (`cargo test --doc`, from `rust/`): an op registered, a graph file loaded,
filled and run. Usage: [`rust.md`](rust.md).

**What you may change.** What kinds of document `Graph` reads next. Not: a second registry or a name table in this
crate, a settings rule of Rust's own, or a refusal that differs from Python's without a row in `docs/rust.md`. Pins:
`rust/recordstream/tests/test_graph.rs`.

## 56. The graph tools serve from Rust: the server is a library, the program a domain crate's (`rust/recordstream/src/mcp.rs`)

**Context.** `recordstream-mcp` (`mcp_server.py`) lets an AI client describe, run and change graph files. A host
running graphs without Python needs the same tools. confluid's registry is filled when a program is linked, and the
linker keeps a crate's registrations only with code of that crate the program uses (§55), while this crate names no
domain. A program here could therefore build no domain op. Two layouts were weighed: one server program in this
crate, or the server as a library here and a small program in each domain crate that names its op crates. The user
chose the library and a domain program.

**Decision.** Three modules, each the twin of a Python one, for a `flow:` graph.

- `trace.rs`: `Tracer` is `flow/trace.py`'s, on the same kernel. `Flow::run_watched` runs the steps from any step
  on, telling a watch of each (the record it got, the values bound, what it made or the refusal); a straight chain
  runs on the general schedule when watched. A rerun re-enters at the node with copies of the earlier nodes'
  recorded outputs, rebuilds the node's op through confluid (`Graph::rebuild`: its current slot values, the new ones
  over them) and counts a generation. `to_json` writes `Tracer.to_dict`'s keys, values summarised as
  `_summarize_value` does. Before the first node, each node is checked over its lineage as `Tracer.check` checks it
  (`check_chain`): an op declares the entries it reads and writes on the `Op` trait (`consumes`, `produces`, `None`
  by default), asked of the built op as Python asks its ops — the user's choice over a declaration in confluid's
  registry, which could not follow an op's settings.
- `session.rs`: `describe_graph`, `run_graph`, `rerun_node`, `set_setting` of `flow/session.py`. The settings
  module now reads the graph's mode and its located problems (`declared_settings`) and the entries a settings file
  sets (`read_settings`), as Python's do.
- `document.rs`: `set_param`, `add_step`, `remove_step` and `rename_node` of `flow/document.py`'s `Graph`. A node
  is an object at the top of the document (a card: `contract:`, any `!class:` value beside `flow:`) or a step of the
  flow, in Python's order, with the synthetic `<host>` of a contract that declares inputs. The step edits patch the
  text as Python's do (`yamltext.rs`: a step's lines inserted or removed, every step reference and `!ref:`
  renamed). A setting goes to the settings file; any other parameter is patched where the marker writes it
  (`yamltext.rs`: `set_kwarg`, the marker located at its tag as confluid locates it, a value spelled as PyYAML
  spells it), every other byte kept. Python checks an edit by deriving the edited graph's model and refusing a
  gained problem (`_commit`). Here the problems are the edited graph's refusal to LOAD (its settings read, every op
  built), else its model's problems (§58: a contract's declaration checked against the graph slot kinds and the
  item types a domain crate registers with `register_item`) and its chain refused: from the contract's inputs, or,
  without a contract, for an outcome no step raises. The problems are compared without their locations and counted, as
  Python compares them.
- `mcp.rs`: `Server::call_tool` answers a tool as `_in_band` does, `{"error": ...}` for a refusal; `serve_on` speaks
  JSON-RPC a line at a time (the `initialize` handshake, `tools/list`, `tools/call`). The tools' descriptions and
  schemas are the Python server's, word for word.

**Consequences.** A domain crate serves its graphs with a program of a few lines. The answers are held to the Python
server's: `tests/mcp_rust_references.py` makes the same calls on twin ops (registered under `twins.<Class>` on both
sides, declaring the same entries) and writes each answer with the times left out;
`rust/recordstream/tests/test_mcp.rs` replays them and finds every answer equal. Where an answer cannot be the same
is a row of `docs/rust.md`: the kernel has no reports, `in_place` is always `false` (an
op takes its record by value),
`changed` compares values, not objects, and a typed item is summarised by its text. The edit tools of cards and
wires (`add_node`, `add_wire`, `remove_wire`) are §59.

**Example.** `rust/recordstream/tests/test_mcp.rs::the_server_speaks_json_rpc_over_lines`. Usage:
[`rust.md`](rust.md).

**What you may change.** The tools the Rust server offers next. Not: a server program in this crate, a tool answer
that differs from the Python server's without a row in `docs/rust.md`, or reference answers written by hand. Pins:
`rust/recordstream/tests/test_mcp.rs`, `tests/test_mcp_rust_references.py`.

## 57. A node is drawn from what its class declares (`flow/document.py`: `_declared_kind`, `_declared_sockets`, `guesses`)

**Context.** The graph tools wire nodes: a wire is refused when its types do not meet, written in the spelling its
ends take, and checked to be drawn as asked. That needs each node's kind and typed sockets. The model took them
partly from the class's shape (a `run()` without arguments is a runnable, a call with a record an op, iteration a
source) and its annotations (a slot annotated with an item or a configurable class is wired). Measured over the
registered classes: 743 of 1111 had their kind from their shape, and 155 parameters were sockets by their
annotation. A reader without Python's introspection — the Rust crate, which reads only what a class declares to
confluid's registry — cannot draw those classes the same. The user chose declarations, and a `sockets` declaration
on the class (beside `consumes` / `produces`) over a mark on confluid's slots.

**Decision.** The model reads declarations first. A node's kind is its `node_kind`, else the kind its confluid
category or role names; a category also puts a class in an editor's palette, so a class kept out of palettes, or
one whose category does not say it (`Subgraph`, `Algorithm`, both `op`), declares `node_kind`. A wired slot beyond
the engine grammar's named slots, an `@output`, and a value's `object` output are typed by `sockets`; a class that
declares `sockets` has no slot wired by its annotation. A class that declares neither is drawn as before, and
`guesses(cls)` lists each thing guessed.

**Consequences.** recordstream's own classes guess nothing (`tests/test_flow_document_declarations.py`); a project
whose classes a Rust graph holds pins its own the same way. Every registered class is drawn as before: the kind and
the sockets of all 1111 were compared before and after the declarations. Classes of other libraries are still
guessed, and a reader without introspection does not draw them.

**Example.** `tests/test_flow_document_declarations.py::TestSockets::test_a_declared_socket_types_a_slot_and_an_output`.
Usage: [`document.md`](document.md#what-a-node-is-drawn-as).

**What you may change.** Which classes declare, and the words a kind or a socket takes. Not: a new shape rule for a
class of this package, a category given to a class only to name its kind, or a socket type read from an annotation
of a class that declares `sockets`. Pins: `tests/test_flow_document_declarations.py`.

## 58. A graph's model in Rust: kinds from confluid categories, sockets from Rust types (`rust/recordstream/src/model.rs`)

**Context.** Python checks an edit by deriving the edited graph's model — its nodes, typed sockets and wires — and
refusing a gained problem (§56). Without the model the Rust edits missed what only the wires show: a wire whose
types do not meet, a required input nothing is wired into. Removing a card also left every `!ref:` to it in place, so the edited graph referred to nothing.
Python reads a node's kind and sockets from what its class declares (§57), partly through its annotations. A Rust
class declares two things to confluid's registry that can stand for those: its `category` mark and the Rust type
of each slot. The user chose those over a socket mark added to confluid.

**Decision.** `model::derive` reads the document at confluid's document stage (markers placed, `!ref:` unresolved)
and derives Python's model in Python's order: the top-level nodes (a marker nested in a slot a node of its own,
wired into the slot; a list member a `list` wire; a stream's ops chained by record and entry wires), then the flow
(record wires from `from:` or the step before and `merge_from:`, bind wires, entry wires along each step's lineage
from the nearest producer, else the host), then every `!ref:` (a `ref` wire), then what
the contract gives (a `delivered` wire per name, an `entry` wire per record entry) and takes (`host` wires), and the
`<host>` last.

- A node's kind is its class's confluid `category` (`_CATEGORY_KINDS`), else `source` for the role `dataset`. A
  class with neither is an `op` in a flow step or an op list, else a `value`. A Rust twin carries its Python
  class's category: `Stream` is `engine`, `GraphContract` is `contract`.
- A slot is a socket by the engine grammar's name (`source`, `ops`, …), else by its Rust type: a field whose
  schema is a shared trait object (`SharedTrait<dyn Source>`, inside an `Option` or a `Vec`) is a socket of the
  trait's name, a list of them for a `Vec`; a slot the document fills with a marker or a reference is `*`. A socket
  is required when its slot is `mandatory` or has no default. Every other slot is a parameter, typed by its schema
  as `_schema_types` types it.
- An op's and a source's record entries are read off the object built from its own parameters, as `_build` reads
  them; a node whose parameters hold a marker or a reference, or that lacks a required socket, is not built.
- `ops: !ref:<key>` of a top-level list of steps wires those steps into the Stream (`wire_list`); two Streams may
  share one list, whose steps are drawn once.
- An outcome an op raises (`Op::flags`) is an output, after its entries; a step that runs on one (`Op::requires`) is
  wired from it. A subgraph leaves out the outcomes only its own steps run on.
- The problems (`Model::check`) are what deriving found (a wire whose types do not meet, a reference that names
  nothing, a step reference that names no earlier step, a class that cannot be found), each required input nothing
  is wired into (`_dangling`), then the contract's declaration (`Sides::check_declaration`, then
  `check_names`: each name its blocks write is a key at the top of the graph).
- Removing a card (`remove_step`) drops every `!ref:` to it — its pair, or its list item — and is allowed exactly
  the required inputs that leaves open; a card read as `${ref:…}` inside a text or by `_ref_:` is refused, naming
  the place.

**Consequences.** The edit check finds what Python's finds for what the model draws. The model is held to Python's:
`tests/mcp_rust_references.py` writes each document of its `models` with Python's nodes, sockets, wires and
problems, and `rust/recordstream/tests/test_mcp.rs::a_documents_model_is_pythons_nodes_wires_and_problems` finds
Rust's equal. What it does not draw is a row of `docs/rust.md`: a stream box's feed wires, a `values` card, an
object written twice. A Rust class registered without a
category is drawn by where it stands, never by its shape.

**Example.** `rust/recordstream/tests/test_mcp.rs::a_card_is_removed_with_the_references_to_it`. Usage:
[`rust.md`](rust.md).

**What you may change.** What the model draws next (the wire edits read it). Not: a kind read from a Rust class's
shape, a socket table by class in this crate, a model answer that differs from Python's without a row in
`docs/rust.md`. Pins: `rust/recordstream/tests/test_mcp.rs`, `tests/test_mcp_rust_references.py`.

## 59. Cards, wires and op-list members edited in Rust (`rust/recordstream/src/wiring.rs`)

**Context.** The Rust server answered `describe_graph`, the runs and the step edits as Python does, but not
`add_node`, `add_wire` or `remove_wire`, and it refused to add or remove a member of an op list
(`stream.ops[1]`). A graph that is a `Stream` is built from those: its source is a card, wired into the stream's
`source:` slot, and its ops are list members. The model (§58) now draws the wires these edits change, so the edits
can be checked as Python checks them: the edited model must not gain a problem, and must draw the wire asked for.

**Decision.** `wiring.rs` ports `Graph.add_node`, `add_wire`, `remove_wires` (one wire) and the op-list half of
`add_step` / `remove_step`, each a text patch of `yamltext.rs` checked by `document::check`.

- `add_node` writes `<key>: !class:<Class> {params}` directly above the graph's contract and the comment lines over
  it, else at the end. The key is the class name in snake case (`_snake`), `_2` … when it is taken: a top-level
  key, a loader word, a node, or a constructor parameter of any card (confluid hands a top-level key to every
  parameter of that name). An op is refused (it is a step), so is a flow graph and a file that is one object.
  `add_step` with a class that declares another kind adds it as a card.
- `add_wire` is refused in Python's order and words: an output or input the nodes do not have, a wire already
  there, a record wire or a wire into an op list (they are the order of the steps), types that do not meet, a
  record entry wired anywhere but a contract's entry, a wire of a flow, a file that is one object. It then writes
  `<slot>: !ref:<source>` on the card the wire enters, or the source's name in what the contract gives
  (`dataset: {from: <source>}`, `sink: <source>`). A bare `!ref:` is drawn from the source's first output that fits, so
  only that output can be wired; the edited model must draw exactly the wire asked for.
- `remove_wire` drops the `!ref:` pair, or the name in what the contract gives. The required
  input it leaves open is allowed; any other problem refuses it.
- A member of an op list is added after a member in the list's own style — a `- !class:…` line in a block list,
  `, !class:…` in a one-line `[…]` — and removed with its lines (a comment written above it goes with it) or its
  text and one comma; the last member of a block list leaves `ops: []`. The members after it take the next places.
- A member moves to another place of its block list (`move_member`, a tool on both sides): its lines, with the
  comment lines above it, cut and put at the new place, every other line kept. Refused in Python's words: a node
  that is no member, a member the list has not, a place the list has not, a list written on one line. A member
  moved to its own place writes nothing. A settings line naming a member by its place is not rewritten, as with
  `remove_step`.
- A wire from a card written inside another card's slot moves that card out first: to a top-level key named after
  its class (`count`, `count_2` …, the rule of `add_node`), inserted directly above the key it was written under,
  its text kept whole and dedented, comments included; the slot then reads `!ref:<key>`. Removing such a wire moves
  the card out the same way and drops the slot, so both cards stay. A card
  inside a list or a plain mapping is refused in Python's words.
- A record entry of the contract is wired by key: `<entry>: {type: <type>, from: <key>}`, the key the source's output
  writes. The model draws it from the last card of the given stream (its source, then its ops) that writes the
  key, so the wire is refused when the contract gives no dataset, when no stream is wired into it yet, when the
  source is not in that stream, and when a later card writes the same key.

**Consequences.** The Rust server serves every tool `recordstream-mcp` serves, held to the Python answers by the
cases `add_node`, `add_wire`, `remove_wire`, `moved_out`, `members`, `record_entry` and `moved` of
`tests/mcp_rust_references.py`. Two of those answers needed the crates to build as Python builds: a mandatory slot
left out is built with its default (confluid), and a `Stream` is a `Source`, so one stream feeds another's
`source:`. Moving a member came to the server on both sides at once: Python's editor had it, its session did not.

**Example.** `rust/recordstream/tests/test_mcp.rs::a_wire_is_saved_as_a_reference_in_the_slot_it_enters`. Usage:
[`rust.md`](rust.md).

**What you may change.** Moving several members at once. Not: a wire written without checking that the edited model draws it, a card key that a constructor parameter of another card
takes, an answer that differs from Python's without a row in `docs/rust.md`. Pins:
`rust/recordstream/tests/test_mcp.rs`, `tests/test_mcp_rust_references.py`.

## 60. A subgraph runs in Rust on the graph's own kernel (`rust/recordstream/src/subgraph.rs`)

**Context.** A shipped graph may hold a subgraph (§23): a `flow:` used as ONE op, written in the step that uses it.
The Rust crate refused nothing about one and could not build it, so such a graph did not load in Rust.

**Decision.** `Subgraph` is a Rust op registered as `recordstream.flow.subgraph.Subgraph`, with Python's slots
`steps` and `result`.

- confluid holds the markers under `steps:` unbuilt (the slot is `partial`), so the inner steps are built and
  checked by `parse_steps`, the function that builds a graph's own steps, and run by `Flow`. There is no second
  parser and no second executor. An included steps file works as it does for a flow.
- A graph opens each subgraph right after building its step, and a `Stream` opens each of its ops before its
  first record, so a mistake inside is refused before the first record: an empty `steps:`, steps that are no
  mapping, a `result` naming no inner step, an inner reference to a step outside, a step key written inside an
  inner op's `!class:` marker, a `/` in an inner step name. The refusal is Python's, word for word:
  `flow step 'prep' (a subgraph): …` or `Stream.ops[1] (a subgraph): …`, with `(at file:line:col)` pointing at
  the marker of the subgraph that refuses, nested ones included.
- A step outside a subgraph cannot read a step inside it: `from: prep/a`, `bind: value=measure.level` reading an
  inner step, are refused naming the inner step. `bind: value=measure.result` reads the subgraph's own output.
- `consumes` / `produces` are derived from the inner ops: what an inner op needs that no earlier inner step makes,
  and what the steps on the lineage of `result` write. The trace's check reads them as it reads any op's.
- The trace looks inside. The kernel offers each step to the trace before it calls the op (`Watch::descend`); the
  trace runs a subgraph node's inside itself, on the same kernel, and keeps the inner nodes' visits under that
  node's own. Inner nodes are named `prep/grey` (`ops[1]/grey` in a stream, `prep/inner/x` nested) and addressed
  by the positions of their steps, level by level. `until` pauses inside; a rerun of an inner node runs the rest of
  the inside from the recorded outputs before it, then the nodes after the subgraph. The check descends too: an
  inside is checked with what reaches its subgraph, and a refusal inside is the one answered, naming the inner node.
- An inner node built again writes its new marker into its subgraph's `steps`, and each enclosing subgraph's
  marker is refreshed from its current values, so a later rebuild of a subgraph keeps the edits made inside it.
- The inner nodes are the graph's nodes. `describe_graph` lists them after the steps; a settings line reaches one
  by its class, as in Python (Rust confluid takes a class block under the last part of a dotted name, as Python's
  `__name__` does); `set_param` patches its marker. The model draws a subgraph with its inside, the `<in>` and
  `<out>` boundary nodes and the problems inside. Every other edit naming an inner node is refused, in words that
  say what the Rust server does instead.

**Consequences.** A graph with a subgraph loads, runs, is checked, is traced, is described and has its inner
parameters set in Rust as in Python. Structural edits inside a subgraph stay Python's. The
differences are rows of `docs/rust.md`: declarations are names, never types or flags.

**Example.** `rust/recordstream/tests/test_subgraph.rs::a_subgraph_runs_its_steps_on_the_record_it_receives`.
Usage: [`rust.md`](rust.md).

**What you may change.** What a subgraph's inside shows in a model. Not: a second step parser or executor for the
inside, a rebuild of a subgraph that drops an edit made inside it, a refusal that differs from Python's without a
row in `docs/rust.md`. Pins: `rust/recordstream/tests/test_subgraph.rs`, `test_trace_subgraph.rs`, `test_document_subgraph.rs`, their
Python twins `tests/test_subgraph.py`, `tests/test_trace_subgraph.py`, `tests/test_flow_document_subgraph_model.py`,
`tests/test_flow_document_subgraph_edits.py`, and the Python server's answers in the cases `subgraph` and
`stream_subgraph` of `rust/recordstream/tests/references/mcp_answers.json`.

## 61. A filter is a view decided from the source's twin; `project()` walks a twin (`sources.FilterSource`, `projection.cheap_twin`)

**Context.** Keeping some of a dataset's records — some classes, or the records a person annotated — was a setting
of each domain source that needed it: one archive source held a class filter and an "annotated only" filter of its
own, and another source of the same records could not use them. The free function `project()` took a source's cheap
path only through `SupportsProjection`, so a view over a source that offered a twin and no `project` of its own read
every record whole to answer a question the twin knew.

**Decision.**

- **`FilterSource(source, key, values, drop_missing)`** keeps the records whose `key` holds one of `values`, or,
  with `drop_missing`, that carry `key`. It reads `key` alone, through `project(source, (key,))`, once, on first
  use, and keeps the indices; a kept record is read from `source` on demand. A record without the entry holds none
  of the values. A set of boxes, or a multi-label, holds a class when one of its labels is it, read by
  `summaries.classes_held` — the one reading `ClassCounts` counts by, so the pictures a class's bar counts are the
  ones its filter keeps. A value no record holds is refused, naming the values they hold: a typo is never an empty
  dataset.
  No values and no `drop_missing` is no filter, and reads nothing. It is a view: `indices` (ids pass through),
  `produces`, `project` (`project_indices`) and `for_projection` (the kept part of the source's twin).
- **`cheap_twin(source)`** is the one answer to "what does a walk read in this source's place": its twin when the
  source is indexable, offers `for_projection()` and the twin has the source's length, else the source itself.
  `project()` walks the twin when the source has no `project` of its own, reading `source[i]` for a record the twin
  falls short on and spending the full-read budget for it (§19); `Stream`'s cheap path asks the same function.

**Consequences.** A filter on an entry an index knows reads no record whole, and a view of a view of an archive
still answers from the archive's index. A domain source keeps no filter setting: a dataset limited to some records is
the dataset with a `FilterSource` over it, and two filters over one dataset are two nodes of the one class.

**Example.**

```python
from recordstream.sources import FilterSource

pets = FilterSource(source=animals, key="class", values=["cat", "dog"])
annotated = FilterSource(source=animals, key="boxes", drop_missing=True)
len(pets)   # decided from the twin of `animals` when it offers one
```

**What you may change.** What a refusal says. Not: a filter that reads records whole where the twin answers, a twin
of another length used, a filter setting on a domain source. Pins: `tests/test_filter_source.py`,
`tests/test_projection.py` (`::TestProjectWalksASourcesTwin`, `::TestTheCheapTwinOfASource`).

## 62. An HDF5 file is mapped once; an uncompressed payload is a view of it (`storage.hdf5.HDF5Source`)

**Context.** A long stored row — a capture of hundreds of megabytes, archived once — is read by a windowing source
over `HDF5Source` many times over, a window at a time. `HDF5Source` read every payload whole (`dset[()]`), so each
window cost its whole row, and learning how many windows a row holds meant reading the row. The windowing source had
to read the file itself, through a partial read keyed by field (`read_record_group(group, slices=…)`), and so kept a
copy of what a reader of stored records is.

**Decision.**

- **`HDF5Source` maps its file once, on open** (`np.memmap`, read-only). A payload stored contiguous and uncompressed,
  of plain numbers, is a view of that mapping (`read_record_group(group, mapped=…)`): nothing is read until used, and
  a slice reads only its bytes. A compressed payload is stored in chunks and is read whole, as before.
- **One mapping per file, never one per payload:** each mapping holds a file descriptor of its own, and a consumer
  holding a few hundred records of mapped payloads would run out of them (macOS starts a process with 256).
- **`source[i]`** reads the `i`-th row by its group name, sorted once on open; `__iter__` is the same reads in order.
- `slices` is gone: a slice of the mapped payload is the partial read, and nothing read through it any more.

**Consequences.** A windowing source over `HDF5Source` needs no reading code of its own, and the file is written
uncompressed when it is meant to be windowed. A mapped payload is read-only: a consumer that changes it in place copies
it first. A file grown after it was opened maps only what it held then; a later payload past the mapping is read.

Measured on an uncompressed file of three 800 MB rows (complex64 captures): a windowing source listed the 237 windows
it kept in 0.33 s, peak memory 354 MB, and read one window in 2 ms.

**Example.**

```python
from recordstream.storage.hdf5 import HDF5Source

rows = HDF5Source(path="captures.h5")     # written by HDF5Sink(compression=None)
part = rows[2]["signal"].data[5_000_000:6_000_000]   # these samples only
```

**What you may change.** Which payloads are mapped (another dtype kind, a compact dataset). Not: a mapping per
payload, a mapped payload made writable in the file. Pins: `tests/test_typed_storage.py`
(`::TestHDF5::test_an_uncompressed_payload_is_a_view_of_the_mapped_file`,
`::test_every_payload_of_a_file_is_a_view_of_one_mapping`, `::test_a_compressed_payload_is_read`,
`::test_getitem_answers_each_record_by_position`).

## 63. A graph may state the view its records are drawn by (`GraphContract`, the slot kind `View`)

**Context.** A host that shows a dataset's records drew each one by a view it looked up itself: `ImageView` for a
picture, else the first view `views_for` offers for one of the record's entries. Nothing a person could read or
edit said which view that was, and the view ran with its constructor's defaults — a view with settings (a
transform's size, a window) could not be given them for one dataset. The dataset is a graph, and a graph already
says what it delivers through its contract.

**Decision.**

- `View` is a graph slot kind (`GRAPH_SLOT_KINDS`). A contract declares `optional: {view: View}` and the graph
  wires a drawing view into it — a node like any other, its settings written on it and offered through the
  graph's `app:` inputs.
- The slot is optional (§27): the host hands the wired view to `views_of` as `own`, which draws a record by it when it
  draws the record; for a graph that wires none, or a record it does not draw, the rest of `views_of`'s order answers
  — the record's picture, the view of the dataset a version reads, the drawing the record's item types declare, the
  first view `views_for` offers ([views.md](views.md#what-draws-a-record-and-its-plots-views_of)).
- `check()` refuses a wired value that is no `recordstream.views.View`.
- `View` declares `sockets = {"object": "View"}` (§57), so every drawing view's card offers a `View` in a graph's
  drawing and only a view meets the slot.
- The contract reads nothing of the view and has no accessor for it: the host takes `delivered["view"]` and calls
  `render`.

**Consequences.**

- Which view draws a dataset, and with which settings, is a line of the dataset's graph and a setting of its
  settings file; two datasets of one item type may be drawn differently.
- A view stays out of a canvas's palette (§25); it enters a graph by being written into it, as a source template
  does.
- The Rust crate's `GRAPH_SLOT_KINDS` holds the kind, and its refusal of an unknown kind lists it.

**Example.**

```yaml
drawn_by: !class:recordstream.views.ImageView
  entry: heat
contract: !class:recordstream.ops.contract.GraphContract
  name: heat maps
  gives:
    dataset: {from: stream}
    view: drawn_by
```

**What you may change.** The slot's name in a host's graphs (the kind is what is checked). Not: a view setting on
the contract, a colormap or a range on the slot (§38: a payload is coloured afterwards, in the colormap the view
states), a required `View` output
where a host has its own answer. Pins: `tests/test_graph_contract.py::TestAViewSlot`,
`tests/test_flow_document_wires.py::TestAViewSlot`. Usage:
[graph-contract.md](graph-contract.md#the-view-a-graphs-records-are-drawn-by-view).

## 64. A run keeps its own status; `recordstream run` runs a graph with its settings (`workflow.RunStatus`, `cli.run`)

**Context.** A program that makes a graph — a dataset's version, with its sink — could run it only itself: it knew
whether the run ended because it had started it, and kept that knowledge in a file of its own. The same graph run
with `recordstream run` in a terminal wrote the same data and left the program saying "not written"; it then refused
to write into a folder holding files it had not written. Two things were missing. Nothing in a run said how it went.
And `recordstream run` ignored `<graph>.settings.yaml` (measured: a `sink.path` line there, and the run still wrote
into the graph's folder), so a terminal ran another graph than the program did.

**Decision.**

- **`RunStatus(step, path)` is a runnable around a runnable.** It writes `path` when the run starts (`running`, its
  process and machine), about once a second while it goes (the records its step reports), and when it ends:
  `success`, `failed` with the reason — the error raised again — or `stopped` (asked to stop, or interrupted from
  the keyboard). The file is replaced whole each time, never appended to.
- **Truth and estimate.** What the run did is the truth only the run has, so the run writes it. What no run can
  write is its own death: a killed process leaves `running`. `run_status(path)` is the reader's side: `running` by
  a process that no longer runs on this machine — the same process id AND start time — is answered `interrupted`.
  On another machine the reader cannot tell, and `running` stays.
- **One run per file.** A second `RunStatus` on a file whose run lives is refused before its step runs.
- **Steps are counted apart.** A `Sequence` tells a listener as each step starts (`set_step_listener`); `RunStatus`
  opens a count per step (`counts`). The progress callback is left as it was: it reports one step's records and
  carries no step boundary — two steps of one record each cannot be told apart from it.
- **`recordstream run` lays the settings file over the graph.** The run command's `config_keys` reads
  `<config>.settings.yaml`, checks it with `read_settings` and adds each setting under its full key. A line that is
  no setting of the graph ends the command at its `file:line:col`.

**Rejected.**

- Judging a run by its output folder (records counted, a marker file a sink leaves): a run that failed half-way and
  one that ended look alike, and each sink would need its own rule.
- A status written by the program that starts the run: it covers only the runs that program starts.
- The status file inside the sink's folder: a sink may empty its folder when it opens.
- A step boundary sent through the progress callback (a report of zero): a canvas's progress bar is fed by that
  callback, and `tests/test_workflow.py` pins what a `Sequence` forwards.

**Consequences.**

- A graph that holds a `RunStatus` under `runnable:` is run the same way by a program and by a person; the program
  reads the file and needs no command of its own.
- A step that reports no progress (a source with no length) is counted as zero records.
- Every graph with a settings file beside it now runs with it from the command line.

**What you may change.** The file's extra fields, how often a running run writes. Not: a status inferred from a
folder, a reader that checks a process itself, a second way to merge a settings file. Pins:
`tests/test_run_status.py`, `tests/test_cli_settings.py`. Usage: [workflow.md](workflow.md),
[settings.md](settings.md).

## 65. A source read several times gives each copy its own id; an op may say what kind of step it is (`sources.RepeatSource`, `role=`)

**Context.** An augmented dataset holds more records than its source: each record several times, each time through
ops that draw at random. Nothing read a source more than once, and `ConcatSource` of the same source three times
gives three records one id — a sink that names its files by the id then writes one file three times over.
Separately, a host that offers ops to a person as steps to add ("resize", "add noise") had no way to tell which
ops are such steps and of which kind, short of keeping a list of class names.

**Decision.**

- **`RepeatSource(source, times)`** is a view over an indexable source: its `indices` are the source's places, the
  whole run `times` times. It is lazy as every view is — the source is measured at first use — and copies nothing.
- **It writes its own `record_ids()`.** The rule is that a view exposes `indices` and takes its ids from its
  source by place. That rule cannot hold here: a place read twice would give one id twice. The first time's
  records keep the source's ids, so a dataset read once is unchanged; a record of time `k` is `<id>~<k>`.
  `record_ids_are_keys` follows the source.
- **A record read again carries `copy`**, the time it is read (`k` for time `k`, none the first time). An op
  seeded from the record — the same record, the same values, as a reproducible tool wants — would otherwise make
  every copy alike; it adds `copy` to what it seeds from. An op drawing from a running generator needs nothing.
- **`project()`** walks the source's own key-restricted walk once per time, and adds `copy` only when asked for it.
- **An op may carry a `role`** in its decorator: `preprocess` (every record made alike, nothing drawn) or
  `augment` (drawn at random per record). It is a registry tag beside `category` and `group`, read with
  `list_classes(category="op", role=...)`. It changes nothing in how the op is built or run.

**Consequences.**
- An augmented dataset is a graph of existing parts: the source, a `RepeatSource`, a stream of ops, an op inside
  `RandomApply` where it applies to a share of the records.
- The copies are reproducible only as far as the ops' own seeds are: `RepeatSource` draws nothing.
- The first time's records are the source's own, unchanged; a record of a later time has one entry more, which a
  sink writing every entry of a record writes too.
- A view over a `RepeatSource` (a split, a filter) sees `times` × the records, each with its own id; splitting
  after repeating can put copies of one record in two splits. Repeat after the split.
- An op with no `role` is offered by no host as a step; it still runs in any graph.

**Example.** `source` holds the ids `a`, `b`. `RepeatSource(source, times=3)` has 6 records with the ids `a`, `b`,
`a~1`, `b~1`, `a~2`, `b~2`.

**What you may change.** The suffix's spelling, further roles. Not: two records of one source under one id, a
repeat that copies its records, a role that changes how an op runs. Pins: `tests/test_repeat_source.py`. Usage:
[sources.md](sources.md).

## 66. A library transform is offered as a step by registering its own class (`ops.augmentations`)

**Context.** An op says it is a step with a word in its decorator (§65). A library's transform has no decorator of
ours, so the blur, noise and colour transforms a person expects in a list of augmentations were offered nowhere,
though a graph could always name them: the albumentations family runs them as they are.

**Decision.**

- **The library's class is registered, not wrapped.** `ops/augmentations.py` calls
  `confluid.register(cls, category="op", role="augment")` for each class of `PICTURE_AUGMENTATIONS`. A graph names
  the library's class; the family invokes it. No adapter class, no second name for a transform.
- **Only a transform that changes values is listed** — an `ImageOnlyTransform`. One that moves pixels moves the
  picture and leaves a `Boxes` entry behind in this family; offering it as a step would write wrong boxes without a
  word. Such a step is an op that moves both, as `ResizeDetection` is.
- **The list is short and named**, not every class the library ships: a step is a promise that it works on a
  record as it is.
- **The module is imported at discovery only** (its entry point), so importing the package costs nothing more.

**Consequences.**
- A step's description and settings are the library's, in the library's words, and change with its version.
- The library's own share of the records, `p`, is a constructor setting like the others; a host that has a share of
  its own writes it as `p`.
- Flips, rotations and crops with boxes are not offered until an op of ours moves the boxes with the picture.

**What you may change.** The list. Not: a wrapper class around a library transform, a pixel-moving transform in the
list. Pins: `tests/test_picture_augmentations.py`. Usage: [augmentation.md](augmentation.md).

## 67. A flow document on disk is used as one op, meaning what it means alone (`PipelineFile`)

**Context.** A subgraph (§23) is written inside the graph that uses it; reusing one meant copying the block or
including its steps. A training dashboard saves a person's steps as a file and offers that file as one step, and a
config wants the same steps at its own values — one file, used in several places, each with its own settings.

**Decision.**

- **`flow.pipeline.PipelineFile(file, settings)` is a `Subgraph` whose steps are a file's `flow:`.** The file's
  plain top-level values are its settings; a use states the ones it adjusts as plain values, so a host that writes
  a step as a class and its values writes a pipeline the same way. The file is read on first use.
- **The file means as a step what it means alone.** `PipelineFile` reads the file as a document, replaces the
  top-level values the use adjusts, and hands the whole document to confluid, which resolves every `!ref:` and
  hands each top-level value to every object below with a parameter of that name — as `recordstream run` and
  `load_graph` do with the same file. `PipelineFile` resolves nothing itself.
- **A pipeline file named inside another by a relative path is the one beside it.** The path is resolved against
  the holder's folder before the steps are built; an absolute path and a `pkg://` reference are left as written.
- **The first line names it:** `# pipeline: <title> — <description>`, read by `pipeline_said` without building.

**Consequences.**
- A setting reaches every step with a parameter of its name, whether the step reads it by `!ref:` or not: a
  setting is named for what it is (`threshold_db`), and a step that must keep its own value states it.
- Rejected: putting the settings where a `!ref:` names them and building the `flow:` alone. The same file then
  meant one thing as a step and another under `recordstream run`, and a second resolver of `!ref:` lived beside
  confluid's (the design review's finding).
- A folder of pipeline files that name each other by file name can be moved or shipped as one.
- The Rust crate has no `PipelineFile`: it is no kernel grammar (docs/rust.md lists it).

**Example.** A file with `amount: 5`, a step `first` reading `amount: !ref:amount` and a step `second` of the same
class stating nothing: both add 5, as a step and as the file run alone. Pin:
`tests/test_pipeline_file.py::test_the_file_means_the_same_as_a_step_and_as_a_document_of_its_own`.

**What you may change.** Further top-level keys beside `flow:` and `outputs:`, the first line's spelling. Not: a
setting handed to a step that does not read it, a relative inner path read from the run's folder, building at
construction. Pins: `tests/test_pipeline_file.py`. Usage: [graph.md](graph.md#pipeline-files-a-flow-document-used-as-one-op).

## 68. Records kept by conditions on several entries, combined by all, any and not (`WhereSource`)

**Context.** A dataset of recordings is cut into versions by what a record IS and by where it LIES: the WLAN
recordings but not the long ones, the recordings of two standards under one folder. `FilterSource` (§61) keeps
records by one entry; a second condition, a negation or an "or" needed a filter over a filter, a
`DifferenceSource` and a `ConcatSource` — a graph nobody reads as the sentence it stands for.

**Decision.**

- **`WhereSource(source, where)`: one source, one condition tree.** A condition tests ONE entry: `{entry, is:
  [values]}` (the entry holds one of them, as `FilterSource` keeps it — a set of boxes by its classes), `{entry,
  matches: [patterns]}` (the entry, as text, matches one of them: shell-style, the whole text, case by case — a
  file's path) or `{entry, present: true|false}` (the record carries the entry at all). Conditions combine as `{all: [...]}`, `{any: [...]}` and `{not: ...}`, nested as deep as needed.
  The tree is plain data, so a graph file and a page say it alike.
- **Decided once, from the source's projection** (§61): only the entries the conditions name are walked, through
  the source's twin where it has one, so a listing that names each record's file and class decides with no record
  read whole. The kept records are read on demand; each keeps its id.
- **A record without the entry meets no test of it**, so `not` of a test keeps it.
- **What would leave an empty dataset by mistake is refused** — a value no record holds (naming the ones held), a
  pattern no record matches (naming one value there), conditions that together keep none — and what is written
  wrong is refused where it is written (`where.all[1].not: …`). `check()` refuses the second kind with no record
  read, for a host that writes the tree before the data is there.
- **`FilterSource` stays** the one-entry case; `WhereSource({entry, is})` keeps what it keeps.
- **An item says itself which classes it holds** (`summaries.HoldsClasses`, `classes_held()`): a package's own item, the
  annotated stretches of a recording, is selected, shared out and taken in turns as a set of boxes is, with no rule of
  it here.
- **The same conditions are a step, `KeepWhere(where)`**, asked of each record as it passes: of what the steps before
  it wrote. One reader of the tree (`where.checked`, `where.meets`) serves both. The step sees one record at a time, so
  it cannot refuse a value no record holds; the source can, and is the one to choose a dataset's records with. Over a
  cheap twin (§19) it decides only on an entry the twin answers: an entry marked `STAND_IN` or not mentioned makes the
  engine read that record in full, never taken as missing.

**Consequences.**
- A host offers a selection as rows — an entry, a test, its values — joined by all or any, and writes the tree it
  stands for into a graph; nothing of it is a host's own rule.
- A pattern on a path depends on how the source spells the path: a listing's relative path and a file source's
  absolute one match different patterns (`*/WLAN_Long/*` matches both).

**What you may change.** Further tests of one entry (a range of numbers) as further keys beside `is`, `matches` and
`present`.
Not: a test reading two entries, a match by search instead of the whole text, an empty result answered, a record read
whole to decide where the twin answers. Pins: `tests/test_where_source.py`, `tests/test_keep_where.py`,
`tests/test_classes_of_an_item.py`. Usage:
[sources.md](sources.md#keeping-records-by-conditions-wheresource).

## 69. A run that keeps records but changes none writes their ids (`SelectedRecordsSink`, `DatasetStorage.reads`)

**Context.** A version of a dataset that only CHOOSES records — a filter, a range, a split — holds records that are
already on disk. Writing them again through a dataset sink copies the data, as many gigabytes as the part is, for
nothing a reader could not have read where it lies.

**Decision.**

- **`SelectedRecordsSink(path, source, split)` writes one file, `<path>[/<split>]/selected.yaml`:** the source the records are
  of, as confluid dumps it (importable class names), and the kept records' ids, in the order written. A run in the
  parts of a split writes a folder per part. The sources in it that only leave records out — a range, conditions — are
  not written: they change no id, and read anew they may keep others, so a cut over one would hold no record of an id
  written. An order is written.
- **`SelectedRecordsSource(folder, split)` reads it back** as those records of that source, through `PickedSource`
  (§35's one reader by id): nothing copied, each record keeping its id. With no `split` named, a folder of parts reads
  every part end to end, by name. It is the sink's `read_by`.
- **A sink may say it reads some entries only: `DatasetStorage.reads`.** `SelectedRecordsSink` reads `record_id`.
  `DatasetProcessor` then hands it the records WALKED for those entries in the running process — the stream's cheap
  path (§18, §19) — never built in full or on workers. A stream with no op gives each record the id `record_ids`
  gives it through every view, so no `IdentifiedSource` is needed; so does one whose ops are all a `FilterTransform`
  (a record kept is the source's). Under any other op, a record carries an id only where the stream puts one.

**Consequences.**
- Writing a version that only selects takes the time of a listing, and its folder holds a few kilobytes.
- A version written so reads its records where the source reads them: a source moved or changed changes what it
  reads, and an id the source no longer holds is refused when the records are first asked for.
- A host that decides between this sink and a dataset sink asks whether the version changes records (a step, a copy),
  never what the records are.

**What you may change.** The file's further keys. Not: records copied by this sink, ids computed from content, a walk
on workers. Pins: `tests/test_selected_records.py`. Usage:
[storage.md](storage.md#which-records-a-run-kept-selectedrecordssink).

## 70. A run writes a dataset in place: cloned first, done records skipped (`CloneFolder`, `SkipDone`, `replaced`)

**Context.** A run that derives metadata from a dataset's records — an analysis over every annotation — writes the
whole dataset again through a dataset sink, when only the derived part is new. Run again after a stop, it builds
every record again too: `start: resume` (§28) counts the records a sink holds from index 0, so records done out of
order are built again.

**Decision.**

- **`workflow.CloneFolder(source, path)` clones the dataset before the run**, a step of the workflow (§32) with its
  plan: copy-on-write where the file system can (`cp -c` on macOS, `cp --reflink=always` elsewhere), else its
  `fallback` — links to the source's files (default), a whole copy, or a failure. The clone is made beside `path` and
  moved in whole with a marker naming its source: a re-run keeps a clone of the same source, anything else at `path`
  is refused and never deleted.
- **The run reads the clone and writes into it:** its source and its sink name the clone's folder; its
  `DatasetProcessor` says `checked_first: false`, so the workflow checks it once the clone is made. The sink writes a
  file through `storage.base.replaced`, which replaces the file whole — a linked file is the source's, so it is never
  opened to change it. A record of several files has them all written before the first is replaced (`DirectorySink`):
  one new file beside the others' old ones is no record.
- **`ops.sink.SkipDone(check)` is a node that drops a record whose output is written**, asking `check.done(record)`
  (`storage.base.DoneCheck`). The check is a node of its own, independent of the sink: what makes a record done is
  the check's to say, whichever sink writes it. With no check every record passes.

**Consequences.**
- A run writes only what it derives; with copy-on-write the clone takes the space of what was rewritten.
- A run stopped half-way goes on where it is, whatever order the records were done in.
- A clone is a copy of the source when it was made: a later change of the source is not read.

**What you may change.** The fallbacks, the marker's further keys. Not: a folder deleted that this step did not make,
a linked file written into, a done check of the processor's own, a done check tied to a sink. Pins: `tests/test_in_place_runs.py`. Usage:
[workflow.md](workflow.md#a-run-that-writes-a-dataset-in-place-clonefolder-skipdone).

## 71. A graph names its settings file in its own last line (`include:`; `flow.settings.write_settings`)

**Context.** §52 kept a person's values in `<graph>.settings.yaml` beside the graph and NEVER in it; every host then
joined the two by the naming rule (`composed`, held), and §64 taught `recordstream run` the same rule. The graph file
alone was therefore not the document a host ran: plain confluid read `root: ""` where the dataset's page read a
folder, and only a program that knew the rule could run it. The owner ruled it application logic to know, and asked
(2026-12-10) for the graph to say it with an include statement.

**Decision.**

- **The graph names its settings file**, in its own LAST top-level line: confluid's `include: <graph>.settings.yaml`,
  relative to the graph's folder. Last, because confluid pastes an include where it stands: each setting wins over
  what the graph spells, with no rule of ours. `include_settings` adds it (after the files an `include:` written last
  names; after a graph that includes a base FIRST, as the named include `include-settings:` in a line of its own —
  confluid reads every `include-<name>:` key as an include where it stands, confluid's record 45 — never by moving
  the base's line, which would change what wins);
  `included_settings` reads it; `write_settings` writes the settings file and the line together.
- **Nothing finds a settings file by its name any more.** `load_graph(graph)` follows the line (checking each line of
  that file first, §52) and then loads the graph file alone; `settings_texts`, `Graph.settings_path` and
  `session._files` read what the graph names; `recordstream run` lays nothing over the graph (`_settings_beside`
  removed). A file beside a graph that does not name it is no part of it.
- **A settings file kept elsewhere stays explicit.** A host that keeps the person's settings of a graph it must not
  change (a shipped one) names that file to `load_graph(graph, settings)`, which lays it over the graph held
  (`composed`) — the caller names it, so it is no rule to know.
- **Writers keep the file and the line together.** The editor's setting edit carries the graph's line as part of the
  same edit (a settings-only graph accepts it: it is the settings' own); a reset writes the file empty while the
  graph names it (an included file that is not there is confluid's error, after a search of `~/.config`); a node the
  editor adds goes above the line.

**Rejected.**

- The include FIRST in the graph: a setting would lose to every node after it.
- Moving an `include:` that is not last to the end: it would change what wins in a graph that includes a base first
  and overrides it after (the review's model graphs).
- A check of the settings lines in `recordstream run`: it is the rule again under another name; a host that wants the
  check calls `load_graph`.

**Consequences.**

- Every graph with a settings file was given the line (2026-12-10, in the workspaces and the repositories); three
  generated review copies whose base `include:` comes first were given it once confluid read a second `include:`.
- `recordstream run` on a graph whose settings file it does not name runs the graph as written.

**What you may change.** The spelling of the name (relative to the graph). Not: a settings file found by its name, a
line that is not last, a second way of joining a graph and its settings. Pins: `tests/test_flow_settings.py::
TestAGraphNamesItsSettingsFile`, `tests/test_cli_settings.py`, `tests/test_flow_graph.py`, `tests/test_flow_session.py`.
Usage: [settings.md](settings.md).

## 72. A pane graph states where the box goes and how it grows (`flow.box`: `app: box`, `app: grow`)

**Context.** An annotation app filled a pane's window "by shape": every op holding `start_s`/`stop_s` got the span, every op
holding `f0_hz`/`f1_hz` the band. It also grew an identifying pane's box in steps until the pane named something. Two
other programs needed the same rule and each copied or borrowed it: a scanning tool filled by the same attribute names
in its own loop, and a signal package opened a whole annotation workspace to ask a pane, so it imported the
annotation app.

**Decision.** The graph states the rule and recordstream runs it.
- `app: box` names the parameters that take the box's span (`y`) and band (`x`). `box_fill` reads it and refuses a
  missing or malformed block, naming the file. `fill` writes each pair into every node holding both names
  (`flow_nodes` walks `Subgraph` steps in place). It skips an axis the box lacks and refuses a `y` pair no node takes.
- `app: grow: {step, max, named, refused}`: `over_box(run, nodes, record, box, declared, grow=)` runs the box as
  drawn, then grows the band by `step` of its width about its centre, up to `max`.
  - It stops at the first run where the dotted path `named` is non-empty, or where `refused` is truthy, or where the
    answer is not a map.
  - With nothing named, the answer is the as-drawn run's. A box with no band, or `grow=False`, runs once.
  - The answer is a `BoxAnswer(record, tried, named_at, band)`.
- `Pane(graph, settings=None)` opens a graph by path or `pkg://`, with `load_graph` and `runs_through`. It runs steps
  with `run_steps`, and `Pane.optional` is the contract's `optional:` slots (what a pane may deliver beside its
  answer).
- The record handed in is never changed.

**Consequences.**
- An annotation app runs every window graph through `over_box` with its own runner, under its own lock, cancel and
  request knobs. A program that holds no app uses `Pane`; one with its own built ops calls `over_box` with
  `grow=False`.
- The shipped signal panes, the exports (by `include:`), the selection graph and the tool graphs state `app: box`.
  The identifying panes state `grow: {step: 0.05, max: 0.25, ...}`.
- A graph run over a window without `app: box` is refused; it is never guessed.

**Example.**
```yaml
app:
  box: {y: [start_s, stop_s], x: [f0_hz, f1_hz]}
  grow: {step: 0.05, max: 0.25, named: cell.annotation.label, refused: cell.refused}
```
```python
answer = Pane("cell_view.yaml").over(record, {"y0": 0.0, "y1": 0.02, "x0": 1930e6, "x1": 1940e6})
answer.tried, answer.named_at   # [0, 5, 10], 10
```

**What you may change.** How a growth step is spaced. What must hold:
- the box as drawn is tried first;
- a naming run ends the search;
- a refusal is never grown;
- naming is read off the path the graph names, never off a domain word.

Pins: `tests/test_flow_box.py`.

## 73. Every edit of a graph document is `Graph`'s, the editor's text edits included (`flow/document.py`)

**Context.** A design review asked whether the edits only the graph editor calls — copy, paste, templates, cutting
steps into a subgraph or a file and back — belong in the editor's package, the document here keeping only the model
and the edits the session, the MCP server and the Rust crate follow.

**Decision.** `Graph` holds every edit. What a document is and how its nodes, wires, lists, maps, parameters and text
change is recordstream's; the editor owns the page and when it calls them.

**Consequences.** Measured over `Graph`: the 8 editor-only methods (`copy_text`, `paste_text`, `template_text`,
`replace_text`, `convert_to_subgraph`, `extract_steps`, `include_steps`, `insert_steps`) are 670 lines and reach 21
private members of the document's derivation — where a step lives, its level, its list, the commit — 5 to 8 each.
Moved, the editor would import those private names across two published packages; made public, `Graph` would grow by
21 names to lose 670 lines.

Several settings changed by one gesture are ONE edit, `Graph.set_settings`, never a loop of `set_param`: each edit
derives and checks the whole graph. Measured on a detection pane of 36 settings, a saved set of them took 4.1 s in a
loop and 0.21 s as one edit, with the same text. A loop also refuses two settings that hold only together (the key one
step writes and the next one reads), in either order. Pins: `tests/test_flow_graph.py::TestSeveralSettingsAtOnce`,
which counts derivations, not seconds.

One derivation reads each thing once. Every reader of a text shares its parsed tree (`flow/yamltext.py::_composed`),
so a node of it is never changed; and the settled reading, one more load of the whole graph, is made only when a
top-level key has the name of a parameter or a slot a card leaves open (`_handed_by_name`). Measured on the same pane
of 36 settings: three features of the drawing, each reading once more what was read already, had taken one derivation
with its check from 61 ms to 110 ms; the graph's text was parsed 13 times for one setting. Reading once, a saved set
of settings loads in 78 ms where it took 228 ms. Pins: `tests/test_flow_graph.py::TestWhatARebuildReads`, which counts
parses and loads.

**What you may change.** Where inside recordstream an edit is written, along a real seam (the model versus the edits).
Not: an edit of a document held outside recordstream.

## 74. A format is one object; its optional parts are declared protocols (`ScansFiles`, `WritesFiles`, `WritesAnnotations`, `NamesEntries`)

**Context.** `FileFormat` declared only `matches`, `consumes` and `read`. Three more parts existed: `scan` (§17), a
whole record written as new files (a converter writing every file of a folder in a format the user names), and edited
annotations written back into the file a record was read from (a sink updating recordings of several formats in one
pass). Their callers found them with `getattr(fmt, "<method>", None)`, in six places across this package and a domain
package. Nothing declared them: a converter typed its writer as `Any`, and a format author learned the parts only by
reading their callers. A writing part duplicates no sink: a sink decides where a record goes and under what name, the
format decides the bytes.

Which entries a file's record holds was said nowhere either. A graph that starts with `ReadFile` was drawn without
them, so a step after it could not be shown, or checked, to find the one it reads.

**Decision.**

- One format object carries every part it has. `FileFormat` is what every format implements; `ScansFiles` (`scan`),
  `WritesFiles` (`write`, `written_last`) and `WritesAnnotations` (`write_annotations`) are optional, each a
  `runtime_checkable` protocol beside it.
- `NamesEntries` (`entries`, `{"signal": "Signal"}`) says which entries the format's records hold, before a file is
  read. `named_entries(formats)` puts several formats together; an entry two of them type differently is of unknown
  type. `ReadFile.match_entries` answers them as what it writes, so a graph draws and wires them.
- `ReadFile` declares no `produces`: a format names what a record MAY hold, and a declaration is a promise the check
  before a run would refuse a file for.
- A caller asks `isinstance(fmt, WritesFiles)`, never a method by name.
- `written_last` belongs to `WritesFiles`: a writer says which file it writes last, so a caller tells a finished write
  from one stopped halfway.
- `scan_stands_in` stays an optional attribute of a scanner, outside `ScansFiles`: most scanners stand in for nothing
  and say nothing, and as a protocol member it would make such a format stop counting as a scanner, with no error.

**Consequences.** A format with `write` and no `written_last` is no `WritesFiles`: a caller refuses it as it refuses a
format that only reads. `isinstance` checks that the names exist, not their signatures; mypy checks the signatures
where a format is passed as the protocol.

**Example.**

```python
from recordstream.formats import WritesFiles, file_formats

writers = [fmt.name for fmt in file_formats() if isinstance(fmt, WritesFiles)]
```

**What you may change.** A new optional part is one more protocol here, asked with `isinstance`. Not: a part found by
name with `getattr`, a part declared only in a comment, or a second format object per direction. Pins:
`tests/test_formats.py::TestTheOptionalPartsAreDeclared`.

## 75. Every record, its classes taking turns (`InterleavedSource`)

**Context.** A dataset is annotated from the top of its list. In the source's order the first rows are often all one
class — a folder per class, a dataset sorted by label — so the first hundred annotations teach nothing of the other
classes. Annotating a few records of each class first needs the records in another order, and the annotations made on
them must still be the dataset's own records', wherever the order puts them.

**Decision.**

- **`InterleavedSource(source, key, per_class)`: a view whose `indices` are a permutation of the source's places.**
  The classes take turns, `per_class` records each, round after round, until every record is listed; none is dropped.
- **The classes take turns in one fixed order:** class ids ascending, told by `is_class_id` (a numpy or torch id is
  the same class as the plain number), then class names alphabetically. A record holding several classes is listed
  once, at the first turn that reaches it; a record holding none comes last, in the source's order.
- **Decided once, from the projection of `key`** (§61, as `FilterSource` decides): a source whose twin knows each
  record's class decides with no record read whole. The order is then kept.
- **A row keeps its source's id**, through `indices` (§35): whatever is kept by record id — an annotation app's edits,
  tags, a sink fed by id — is the source record's.
- **A key no record holds a class in is refused**, so a typo never hands back the source's order as if reordered.

**Consequences.**
- A walk of some entries through it (`project`) holds each record's projected entries until its turn comes
  (`project_indices`). Over a source sorted by class that is nearly every record's entries at once: a walk asking
  for a payload entry holds nearly every payload. A stream with ops reads each record by its place and holds none.
- An annotation app's list shows the new order and keeps each annotation under the record's own id; a reorder changes
  nothing the app stores.
- The view carries its source's `class_names`, as `PieceSource` does: what its records are annotated with is the
  dataset's own class list. A source without names leaves it without. `FilterSource` and `WhereSource` carry no
  attribute of their own: `class_names()` asks the source they read.
- `class_names()` asks down the chain of `.source` and stops at a stream with a step that writes a `Label`,
  `MultiLabel` or `Boxes`: the step may have numbered the classes anew, and a name given to the wrong class is worse
  than none (`tests/test_labels.py::test_class_names_stop_at_a_step_that_writes_classes`). A step that declares nothing
  it writes is not seen.

**Example.**

```yaml
by_class: !class:recordstream.sources.interleaved.InterleavedSource
  source: !ref:animals
  key: class
  per_class: 3
```

**What you may change.** An explicit class order beside the fixed one. Not: dropping records or a cap on them (a
`RangeSource` over the view takes the first rows), turns decided by reading records whole, an order that moves after it
was decided, or ids of its own. Pins: `tests/test_interleaved_source.py`. Usage:
[sources.md](sources.md#classes-taking-turns-interleavedsource).

## 76. A converter that mirrors folders (`recordstream.convert.ConvertFiles`)

**Context.** A library of files in one format had to become a library in another, folder for folder. A conversion is
normally composed (a `DatasetProcessor` over a source and ops into a sink), and the reading half existed: `FilesSource`
lists a folder without a paired format's companion half, `ReadFile` decodes through the format registry. Composition
cannot express the OUTPUT NAME: a sink names what it writes from the record or a counter, and nothing in a record says
which input folder it came from.

**Decision.**

- `ConvertFiles(inputs, output, to, pattern, formats, overwrite)` owns only the LAYOUT: each input folder becomes a
  folder of the same name under `output`, each file keeps its sub-folder and stem. Listing and decoding are
  `FilesSource` and `ReadFile`, so a file is decoded exactly as a viewer decodes it and a companion half is never
  converted alone. The listing's `file` entry (the INPUT path) is removed before writing.
- `to` names a format that writes files (`WritesFiles`, §74). It has no default: this package ships no format.
- The record read is the record written. What a format's `read` adds for a viewer and its file should not hold is left
  out by that format's `write`, so the converter knows no entry of any domain.
- Every refusal (no inputs, an input not a folder, output inside an input or the reverse, two inputs with one name, a
  format that cannot write, two files mapping to one name) comes from a PLAN made before the first write.
- A re-run skips a file when the file its conversion writes LAST (`written_last(stem)`) exists and is at least as new as
  the LISTED file, so a run stopped halfway counts as not done. `>=`, not `>`: a file system keeping whole seconds gives
  both one time. `overwrite` converts everything, also after a reader changed, which no time can show.
- Progress: a rich terminal bar naming each file as its read starts (`ProgressReporting` for a front end), counting only
  files that will be read; one `debug` line per file.

Rejected: a sink's setting naming its file from the `file` entry — it needs each input's ROOT, so every input would need
its own processor (this loop written in YAML). Rejected: comparing the time of the data file a sidecar reads (one more
optional part in every paired format) — it catches a data file replaced under its old name, which a library never does;
its sidecars are what change. Why skipping and progress: a library on a network share read at about 40 s per 33.5 MB
file, printed nothing until its last line, and re-read everything on every run.

**Consequences.** A package adds a readable format by registering it, a writable one by adding `write` and
`written_last`. A file no format claims is skipped and listed (a library holds notes); a file a format claims but cannot
decode stops the run. A source edited within the same second as its conversion, on a whole-second file system, counts as
converted.

**Example.**

```python
from recordstream.convert import ConvertFiles

ConvertFiles(inputs=["/data/day1", "/data/day2"], output="/data/tables", to="table").run()
# /data/day1/site a/x.csv  ->  /data/tables/day1/site a/x.table
report = ConvertFiles(inputs=["/data/day1", "/data/day2"], output="/data/tables", to="table").run()
# report["converted"] == [], report["up_to_date"] == [every source]: nothing was read again
```

**What you may change.** A listing rule (a filter, an exclude) belongs in `FilesSource`. What must hold: the output name
is the input folder's name plus the file's relative path and stem, the input path never reaches the output, nothing is
written before every refusal is checked, and a file is skipped only when the file its conversion writes last is at least
as new as it. Pin: `tests/test_convert.py`. Usage: [runnable.md](runnable.md#converting-files-convertfiles).

## 77. An order is a view of every record; one that must not move is a file of ids (`RandomOrderSource`, `OrderedSource`)

**Context.** §75 gave one order: the classes taking turns. A program that lets a person choose how a dataset is listed
needs to find the orders there are, to chain them, and to keep the one chosen — through a run that writes only ids
(§69), whose reader put every list back in the source's order, and over a folder written in place, whose records a
later reader lists by file name and whose classes change while it is annotated.

**Decision.**

- **An order source is a link of a chain (§79) that derives from `sources.base.ReorderedSource`.** It lists every record
  of `source` once, in another order, and is otherwise a view (ids, projection, twin and class names are the source's).
  `InterleavedSource` and `RandomOrderSource` are the two here; a package adds its own.
- **`RandomOrderSource(source, seed)`:** one seed, one order, decided from the number of records alone.
- **`OrderedSource(source, file)`: a kept order is a JSON list of record ids in a file of its own,** never a list in a
  graph: confluid fills in the variables of a graph's text, and an id may name its root by one (§41). It only orders —
  an unknown id is passed over, an unnamed record comes after — so the same list still reads a folder a file was
  deleted from or added to. With `rest: left_out` the unnamed records are left out: the list kept is then a selection, read
  as a view still — a file deleted since is passed over, where `PickedSource` refuses it. It is not registered as a
  link: a person does not choose it, a program writes it.
- **A list of ids is read in its own order only when it says so.** `PickedSource` keeps the source's order unless
  `as_listed`; `SelectedRecordsSink(ordered=True)` writes `ordered: true` into its file, and `SelectedRecordsSource`
  passes it on. A split shuffles its parts, so the order a run happened to write its ids in is not one a person chose.

**Consequences.**
- An order before a split by place is undone and changes which records land in which part: that split shuffles what it
  reads. Put it after the split, one per part, or let the split go by name (§79), which keeps the order of its source.
- An order over a folder that is being rewritten is decided before the run or after it, then kept; deciding it anew from
  records being annotated moves the list under the annotator.
- `OrderedSource` names records by id: over a source whose ids are places, a record added or deleted before others
  moves what the list names.

**Example.**

```yaml
mixed: !class:recordstream.sources.random_order.RandomOrderSource
  source: !ref:animals
by_class: !class:recordstream.sources.interleaved.InterleavedSource
  source: !ref:mixed
  key: class
```

**What you may change.** More orders (by a number an entry holds). Not: an order source that drops or repeats records, a
`PickedSource` that orders by default, ids inlined in a graph. Pins: `tests/test_random_order_source.py`,
`tests/test_ordered_source.py`, `tests/test_picked_source.py`,
`tests/test_selected_records.py::TestTheOrderARunWroteItsRecordsIn`. Usage:
[sources.md](sources.md#a-random-order-randomordersource).

## 78. A run leaves out what a step does not fit (`recordstream.left_out`)

**Context.** Two steps that cannot handle a record ended a run in two ways, and neither said which record. A step that
raises stopped the whole run at that record: four good records of five were not written. A step that makes several
records and made none of it dropped the record in silence: the run ended as a success with four of five. A setting per
step (*refuse or skip*) had begun to appear on single ops, each wording it its own way, and it made the first case as
silent as the second.

**Decision.**

- A step refuses a record by raising `ValueError` or `KeyError` — what every op here already raises for a record it
  cannot handle — or by making nothing of it. What that MEANS is decided by who runs the steps, never by the step.
- The kernel takes an optional `Account` of ONE source record (`run_steps_multi(..., account=)`). Without one it
  raises, as before. With one it notes a `LeftOut` (step, words, which part) and ends that branch alone. The account is
  an ARGUMENT on both routes of the kernel and into a subgraph's inside, so it reaches exactly the steps of the run.
- `DatasetProcessor` alone hands one in, per record, in its own process and on workers; the rows are named by the
  processor's WHOLE source, so a run that starts at record 300 names the same record a whole run names.
- A record is read, and written, outside the account: an error there is the machine's or the dataset's, not a record a
  step does not fit. An op that sees the whole stream is outside it too: the generator that raised has ended, and the
  records after it would be lost unsaid.
- What a `FilterTransform` drops is no row: dropping is its work. A wrapper holding a filter counts as one.
- A run stops where nothing fits: after 100 records left out with none made, or at its end with nothing written. The
  list would be the whole dataset, and the cause is a setting. In a `Sequence` what the steps before it wrote counts
  (`set_written_request`): a held-out part of one record that does not fit fails no run whose train part is written.
- The list lies beside the status file, not in the folder the run writes: a sink may empty that folder, and a reader of
  the records would find files that are none. It is written by `RunStatus`, which already says how the run went.
- The records are kept as ids and the source they name, in the form `SelectedRecordsSink` writes: what was left out is
  itself a dataset, read by the class that reads any other choice of records. The source is the one UNDER the views
  that only keep, order or repeat records: a selection by class goes by what labelling the record changes.

Rejected: a *skip* setting on each op — one more setting per op, forgotten on the next op, and silent. Rejected: trying
every record before a run — it builds each one twice, or asks every op for a second method. Rejected: a context variable
holding the account — an op running a graph of its own (a mixture retrying a draw) catches its refusals itself, and
would find them taken away. Rejected: catching every `Exception` — a full disk or a typing mistake in an op is not a
record that does not fit.

**Consequences.**

- An op keeps one duty: raise `ValueError` or `KeyError`, with words a person can act on. The words are shown as they
  are, without the op's name in front.
- An op that raises one of the two for something else — a setting that is wrong for every record — has its records left
  out, and the run stops after 100 of them instead of one.
- The cost is one `try` per step: a chain of 23 steps that do nothing takes 37.9 µs a record with an account and
  36.4 µs without one.
- A source that cannot name its records gives places, which hold only while its records and their order stay.

**Example.** Three recordings, cut into parts of which one is too long:

```
source      b.wav          -> part 1 (1 s)   part 2 (5 s)   part 3 (2 s)
AtMostFour                    kept           refused        kept
written     2 records
the list    {"step": "AtMostFour", "why": "the part lasts 5 s", "part": [2], "record": "$DATA_ROOT#b.wav", "place": 1}
```

**What you may change.** The number 100, the words, what a row holds beside its five fields. What must hold: no account
means the kernel raises; a branch ends alone; the rows of a run are the same with any number of workers; an op gets no
setting about it; the two refusals stay the only ones. Pins: `tests/test_left_out.py`,
`tests/test_processing_left_out.py`, `tests/test_run_status_left_out.py`. Usage:
[runnable.md](runnable.md#what-a-run-leaves-out), [workflow.md](workflow.md#the-list-of-what-a-run-left-out).

## 79. Sources are links of one chain; a split goes by the records' names (`role="chain"`, `whole_ids`, `DatasetSplit(by="name")`)

**Context.** A person makes a dataset of another by choosing records, ordering them, cutting them into windows, and
then sharing them out over train, val and test. A program that offers this had a fixed place for each question, one
selection, one order after the split, and no place for a source it did not know. The split was the reason for the fixed
places: it shuffled the PLACES of the records, so whatever stood before it decided who was validated on. One recording
fewer, or an order, and records trained on before were validated on after; windows of one recording were in both parts.

**Decision.**

- **A source a person may put into a chain is registered `@configurable(category="source", role="chain")`.** It has one
  `source`, the link before it, and settings. Here: `FilterSource`, `WhereSource`, `RangeSource`, `RandomOrderSource`,
  `InterleavedSource`; a package adds its own.
- **There are two kinds of link, and the base class says which.** A `KeptSource` hands on the same records, fewer or in
  another order. Any other link makes other records. Nothing is declared twice: a link that only selects needs the
  indices `KeptSource` gives it, and one that forgets the base counts as making records, the kind that costs a write
  and never the kind that loses one.
- **`whole_ids(source)`: for every record, the id of the record it was cut from.** A source that cuts answers it
  itself, from its own listing; views are followed as `record_ids` follows them (§35). An id is never taken apart.
  It also hands on the source's own key of the record, the file's place under its folder (`WholeId.key`).
- **`DatasetSplit(by="name")` gives every name a number** from `seed` and the name, the same on every machine: a file's
  name is its key, so the folder the dataset lies in does not enter. `val`
  takes the first stretch of the numbers, `test` the next, `train` the rest. Nothing below the split enters into it, so
  an order, a filter or a record added moves no other record; what was cut from one record stays together, and so does
  a group whichever of its records name it; each part keeps the order of its source.
- **`exact_share` is the choice between two things that cannot both hold:** that a record keeps its part, and that the
  parts keep their share. By numbers alone the share is rough over few names. With `exact_share` the names are ranked by
  their numbers and cut at the share: an order still moves nothing, a record fewer moves a few. A balanced split counts
  records class by class and so always keeps the share.
- **By place stays the default**, record for record what it was: a run repeated gives the parts it gave.

Rejected: a third kind for links that cut, between selecting and making records — every reader of the kind asks one
question, whether a record is still the source's own. Rejected: a declared `kind=` beside the base class — two answers
to one question. Rejected: reading the recording off the id of its window (the text before `@`) — a file may hold the
mark in its name, and then two recordings are one. Rejected: a split that shuffles the names — it keeps windows
together and is still split anew by every record taken away.

**Consequences.**

- The same share asked of two seeds gives two sizes of `val`: over 43 recordings, 20 % asked gave between 13 % and 30 %
  over six seeds, and 19 % to 20 % with `exact_share`. Taking away one of two kinds of recording then moved between 0
  and 20 of about 60 validated windows out of `train`; by name alone it moved none.
- A record renamed is another record to a split by name. A source whose ids are places (§35) has no names: there a
  split by name moves records as one by place does.

**Example.**

```yaml
long_ones: !class:recordstream.sources.where.WhereSource
  source: !ref:recordings
  where: {entry: file, matches: ["*_Long/*"]}
mixed: !class:recordstream.sources.random_order.RandomOrderSource
  source: !ref:long_ones
val_set: !class:recordstream.sources.split.DatasetSplit
  source: !ref:mixed
  split: val
  val_fraction: 0.2
  seed: 42
  by: name          # the recordings held out of `recordings` whole, less the ones that are not long
```

**What you may change.** More links; more ways to go by, as further values of `by`. Not: the numbers (every split by
name written before would change), an id taken apart, the kind of a link declared. Pins: `tests/test_chain_sources.py`,
`tests/test_dataset_split_by_name.py`. Usage: [sources.md](sources.md#sources-offered-as-links-of-a-chain-rolechain),
[sources.md](sources.md#train--val--test-splitting-datasetsplit).

## 80. Sliding is a model around a model, not a setting of the predict step (`recordstream.sliding.SlidingDetector`)

**Context.** A picture far larger than a detector's input is trained on in pieces, cut at random
(`RandomCropDetection`) or side by side (`PieceSource`). Two places then need the answer on the WHOLE picture: the
step that predicts, and the evaluation that scores the predictions. Scored piece by piece, a detector is measured on
something nobody runs: a thing across a piece's edge counts twice, a find in two pieces is never merged, and a record
of the evaluation is a piece, which opens nowhere.

**Decision.** `SlidingDetector` has a detector inside it and has a detector's contract: pictures in, one
`{boxes, scores, labels}` per picture out. The predict step, the evaluation and whatever else calls a model take it in
the model's place and know nothing of pieces. The cut (`piece_starts`) and the merge (`merge_piece_predictions`) are
functions of their own, because a package compiled for another runtime cuts inside its graph and merges outside it.

Two finds of different pieces are one when they share a label and their boxes overlap by `merge_iou` inside the stretch
both pieces cover; the rule is applied transitively. `score_threshold` drops a find before the merge. The merged score
is the best member's, so a higher cut may be made afterwards (`CutScores`, an evaluation's sweep of the confidence).

Rejected: piece settings on `ModelPredict` — it runs every kind of model, and five settings would mean something for
one. Rejected: a source that cuts and a step that gathers — a stream is one record in, one record out.

**Consequences.** Cutting after the merge is not exactly cutting before it: a weak find may stretch the box of the
strong one it joins. On seven pictures holding 326 boxes, at a confidence of 0.5, the merge over all finds above 0.05
found 312 with a precision of 0.86, the merge over the finds above 0.5 found 311 with 0.85. All pieces of a picture go
to the model in one call, so the picture's size sets the memory.

**What you may change.** The merge rule, with the numbers above measured again. Not: a second copy of it in a package
that predicts. Pins: `tests/test_sliding.py`.

## 81. A contract is two blocks that hold names (`recordstream.sides`, `GraphContract(takes=, gives=)`)

**Context.** A contract was seven flat maps, half of them empty in most graphs, and said "records in, a stream out".
What a person picks in the app — the method, its parameters, the box drawn on the record — stood apart from it in an
`app:` block, and a training said what it needs in comments. Nobody could read off a graph what it needs.

**Decision.** A contract is written as `takes` (a dataset, a model, methods, parameters, a selection) and `gives` (a
dataset, or a record, a plot, a label, boxes). `sides.py` reads the two blocks into `Taken` and `Given`; what a reader
asks by slot — `inputs`, `outputs`, `records`, … — are properties of the contract worked out from them. A contract has no
other key: the seven maps are gone, and an editor names one that is still written.

The blocks hold NAMES. Measured 2026-12-15: with `from: !ref:scores` inside `gives`, confluid handed the block's
`model` and `plot` to the object, when the contract stood before it or the object was built in place. Marking the
contract `broadcast=False` or its parameters `NoBroadcast` changed nothing: the keys reach the object held, not the
contract. `contract_of` finds the contract by class and looks the names up in the built document, on a copy.

The contract's own parameters are `NoBroadcast`: a top-level key of the graph named `takes` or `gives` never reaches it.

Rejected: one word per axis here (`time`, `frequency`) — a table has neither; a domain registers its words
(`register_axis`). Rejected: a second class — every reader asks `isinstance(…, GraphContract)`.

**Consequences.** A contract with neither block is refused when it is loaded through `contract_of`, saying which blocks
to write. The Rust crate reads the same two blocks (`sides.rs`, `side_cards.rs`), held to Python's answers by
`tests/mcp_rust_references.py`; a Rust program registers a domain's axis words itself.

An editor draws the blocks as two cards (`flow/side_cards.py`, `Node.side`): the sections and lines are worked out here,
so every editor and the MCP server draw the same. A wire into a card is a patch of the text that writes a name.

**What you may change.** A new section, read in `sides.py`, worked out in the contract's properties and listed in
`side_cards.taken_lines` / `given_lines`. Not: an object or a `!ref:` inside a block. Pins: `tests/test_graph_sides.py`,
`tests/test_flow_document_sides.py`.

## 82. A record made from others carries its whole trail (`Lineage`, `derive(by=, also=)`)

**Context.** A record cut from another carried its parent's id (`parent_id`, §35) and nothing more. Once a run wrote
the cut records and another run cut those again, a record named only the record one step back, and nothing said which
op made it. An app showing a derived record could not lead a person back to the capture it began as, nor say what
made each step, when the datasets between were never written or were gone.

**Decision.** `derive()` writes the trail: `lineage: Lineage(steps=…)`, the parents' steps, then one `LineageStep`
naming the record made (`made`), the records it was made of (`parents`), the region and what made it (`by`). The
whole trail rides in every record, never the parent alone. A record made of several says so with `also=`: the step
lists every parent, and their trails are joined, a shared step kept once. A step names records by their ids and the
trail is read off the steps: no id is taken apart (`roots` are the parents no step made). `by` is an op, kept as its
class's dotted name, or a name a caller gives; `BoxesToRecords` names itself. `run` names the run the step was made
in (§83).

A step may say WHERE in its first parent the record lies: `place`, `derive(..., place={axis: (low, high)})`, in the
parent's own axes, each axis it does not span whole — `y` / `x` of a box, or a word a domain registered for one
(`sides.register_axis`, the words a contract's `selection` already uses). An unregistered word, or a span that is no
finite stretch, is refused where the step is made. `LineageStep.box()` reads it back as a box's axes, so an app shows
the place in the parent with no word of a domain's (2026-12-17). The region stays the name: it is text no reader
parses, but for a box's, which `split_box_region` reads.

A file a program OUTSIDE recordstream made declares its trail too (2026-12-17): in the file where its format keeps
one (a SigMF recording's `recordstream:lineage`), else in a hidden sidecar beside it, `.<its name>.lineage.json`,
holding the same rows (`Lineage.as_json`). Every op that reads a file into a record hands the record back through
`with_declared_lineage` (`ReadFile`, `ReadImage`): the file's own trail first, else the sidecar's — one stat per file
read. `declare_origin(file, parents, …)` writes a sidecar for a Python script; any other program writes the rows.

`Lineage` is a registered item with its own codec: the steps as ONE JSON text attribute, no payload, so every storage
keeps it as it keeps a `Label`, with no change to a storage.

Rejected:

- the parent's id alone, followed back by reading each parent — it needs every dataset between to stay, and a step
  that was never written (a window cut and cut again in one run) has nothing to read;
- a step's parents taken from `made` by its `@` — an id is never parsed (§35);
- the op found from the call stack — `by` is said, or nothing is;
- a sidecar that is not hidden — every source and folder walk would list it as a record of its own;
- one file of origins per folder — a file copied or moved alone would lose its origin, and two programs writing one
  folder would write one file;
- a place read out of the region's text (`<start>:<stop>` samples) — a region is a domain's own spelling, and which
  axis and unit it counts in only the domain knows.

**Consequences.**

- A record made by `derive()` holds one entry more; a test that lists every entry of one names it.
- An op that builds a record made from another without `derive()` gives it no trail.

**What you may change.** A field of `LineageStep` (the codec keeps every field). Not: the trail without its oldest
steps, or a second place that writes one. Pins: `tests/test_record_id.py::TestARecordCarriesItsWholeTrail`.

## 83. A run names itself, and a dataset sink keeps it (`recordstream.runs`, `DatasetStorage.keep_run`, `as_written`)

**Context.** A record's trail (§82) said which op cut it, never which run: nothing named the config, the keys typed or
the code a dataset was written with. A folder of records could not say how to make it again, nor whether the code had
changed since.

**Decision.**

- A run has an id (`started()`): `recordstream run` starts one named by its config file and the keys typed, a
  `DatasetProcessor` with none running starts its own. It is `current_run()` where it was started — a context
  variable, so two jobs a web app runs at once in two threads each know their own — and the processes it starts are
  handed its id as `$RECORDSTREAM_RUN`: a pool's workers by its initializer (`enter_run`), a workflow step's run by
  its environment (`run_environment`). So a step made on a worker names it as one made in the process does. The
  running process's environment is never changed. A run started inside another names it (`within`).
- A dataset sink keeps the run's manifest beside what it writes, `<run_folder()>/.recordstream/runs/<id>.yaml`, in
  the folder its file, store or folder lies in, never inside what it wrote: the
  config, the keys, `within`, the start, the status, the records written, and every loaded distribution's version,
  with the commit and whether the checkout held changes for one installed from a git checkout. The processor asks
  the sink (`keep_run`) when the sink is open and when the run ends; it knows no folder (§70's rule). A reader holding
  a file the run wrote finds its manifest by `manifest_near(run, file)`: one file asked for in each of at most
  `MANIFEST_LEVELS` folders above it, none listed.
- Beside the manifest, `<id>/config.yaml` keeps the COMPLETE config of the object the run runs — `recordstream run`'s
  runnable, else the processor that started the run — as `confluid.dump(…, qualified=True)` writes it: every setting
  of every object, defaults and the keys typed included, so `recordstream run <id>/config.yaml` runs it again. The
  manifest names it with its digest (`config_dump: {path, sha256}`). A path under a named root is written `$NAME/…`
  (`contracted`, on a path boundary: what `os.path.expandvars` reads back). It is dumped once a run; an object confluid
  cannot dump keeps none, and the log says so — the run goes on.
- A sink that keeps a record's entries writes each through `as_written`: one more step, `made: ""` (the record
  holding the trail, named by `lineage_of` with the id it is read back with), its parent the record's id at the write,
  `by` the sink, `run` the run.

Rejected:

- the manifest in every record — the same text once per record;
- the run as `$RECORDSTREAM_RUN` set in the running process — two jobs a web app runs at once would name each
  other's records;
- the run's folder chosen by the processor — the sink owns its folder;
- the manifests inside a `DirectorySink`'s folder, where they would travel with it — a reader that counts the
  folder's sub-folders as records counted them as one (rederai's version page said 2 records for 1);
- `$RUN_DIR` for the manifests — they would not travel with the data they describe;
- the written step naming the stored record's id — that id is the reader's to give (§35), not the sink's;
- the complete config inside the manifest — the manifest stays plain YAML, and confluid's `_target_` document is its
  own format (matrainer keeps a training run's the same way, `config/final.yaml`);
- the size and time of each parent as read (`seen`) in each step of a trail — a `stat` per parent in every `derive`;
  a file's time against the run's start (annotaide's *changed since*) answers the question it was for.

**Consequences.**

- What a sink wrote holds what it held before; a folder copied alone leaves its runs' manifests behind.
- A manifest is written twice per run; looking up the packages takes under a second, once per run. The config is
  dumped once a run and written with each manifest.
- A config holding a secret or a machine path keeps it beside the data, as the config file did. An object confluid
  spells only by its class (no `@configurable`) is written `{_target_: <class>}` and reloads with its defaults; confluid
  warns which.
- A run of `ZarrBatchSink` or `SelectedRecordsSink` keeps no manifest: they keep no record's entries.

**What you may change.** A field of the manifest; another sink keeping runs (`run_folder` + `as_written`). Not: a
folder named by the processor, a step written without the run's id. Pins: `tests/test_runs.py`.
