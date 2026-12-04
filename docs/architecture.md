# RecordStream architecture

The *why* behind recordstream's module boundaries and mechanisms. The user-facing documentation
([README](../README.md), the per-topic `docs/*.md`) shows **how to use** each surface; this
document records **why the surface is shaped the way it is** — so a reader who asks "why does this
module exist?" finds the answer here instead of reverse-engineering it from git history.

Maintenance rules:

- Every record keeps the five elements **Context → Decision → Consequences → Example → What you
  may change**, dated (see the workspace `AGENTS.md` → "Architecture Decisions Are Documented").
- A change that alters a mechanism updates its record **in the same change**.
- A superseded decision is **deleted**, not archived: whatever it still binds is folded into its
  successor record. History lives in git, not here.

## The system at a glance

| Layer | Modules | What it is | Where the *why* lives |
|---|---|---|---|
| Data model | `items.py`, `io.py` | A record is a plain `dict` of typed values; one codec serializes any value | [§1](#1-the-record-data-model-and-the-type-dispatched-op-engine-2026-07-25) |
| Native ops | `transform.py`, `dispatch.py`, `ops/*` | Type-dispatched `Transform`s (kernels, `field=`) + structural/compose ops | [§1](#1-the-record-data-model-and-the-type-dispatched-op-engine-2026-07-25) |
| Algorithms | `algorithm.py` | Declared params / inputs / outputs; the op, constructor, schema and chain contract derived | [§21](#21-an-algorithm-declares-its-params-inputs-and-outputs-the-op-is-derived-algorithm-2026-09-27) + [algorithm.md](algorithm.md) |
| Library interop | `core._apply_op`, `register_op_family` | External libraries run as-is via the op-family dispatch — no adapters | [§1](#1-the-record-data-model-and-the-type-dispatched-op-engine-2026-07-25) |
| Engines | `core/` (`Stream`/`JointStream`), `flow/` (`FlowGraph`) | One op-application chokepoint, four routes; one per-record kernel behind two authoring forms | [§1](#1-the-record-data-model-and-the-type-dispatched-op-engine-2026-07-25), [§3](#3-the-graph-is-the-execution-model--the-lowering-pass-was-deleted-2026-07-30), [§5](#5-the-engines-own-callable-wrappers-live-in-core-2026-07-20-still-true-after-the-2026-08-01-package-split) |
| Compute backends | `compute.py` | A kernel has an implementation per backend; a track (step, graph, machine) picks one, `measured` from this machine's timing table | [§50](#50-a-kernel-has-an-implementation-per-backend-and-a-track-picks-one-recordstreamcompute-2026-12-04) + [compute.md](compute.md) |
| Graph wiring | `flow/steps.py`, `flow/parse.py` | Fan-out/fan-in/cross-step values are step GRAMMAR (`from:`/`merge_from:`/`bind:`), never ops | [§3](#3-the-graph-is-the-execution-model--the-lowering-pass-was-deleted-2026-07-30) |
| Subgraphs | `flow/subgraph.py` | A flow used as ONE op, written inline; its inside runs on the same kernel | [§23](#23-a-subgraph-is-an-op-2026-09-29) |
| Batching | `collate.py` | Grouping is the engine's; stacking is a pluggable registry | [§2](#2-batching-is-two-stage-collation-is-a-pluggable-registry-recordstreamcollate-2026-07-17) |
| Storage & query | `storage/*` | The `typedrecord-v1` key-group layout over the codec; metadata scans without array loads | [§1](#1-the-record-data-model-and-the-type-dispatched-op-engine-2026-07-25) (contracts) + [storage.md](storage.md) |
| Introspection & serialization | `discovery.py` | Callable↔string identity + registration-free module scans | [§4](#4-callablestring-serialization--passive-introspection-recordstreamdiscovery-2026-07-20) |
| Runnables & workflows | `runnable.py`, `workflow.py`, `processing.py`, `cli.py` | `run()` objects, entry-point markers, combinators, the one `recordstream run` runner | [§7](#7-the-entrypoint-markers-are-the-dispatch-table-run_entrypoint-2026-07-29) + [runnable.md](runnable.md), [workflow.md](workflow.md) |
| Model boundary | `outputs.py`, `predictions.py`, `core.ensure_record_dataset`, `labels.class_counts` | Dataset normalization in, prediction contracts + sinks out, class-balance statistics | [§8b](#8b-the-model-boundary-belongs-to-the-package-that-reads-it-2026-07-29) + [predictions.md](predictions.md) |

---

## 1. The record data model and the type-dispatched op engine (2026-07-25)

### Context

The rejected alternative was a bespoke record container: typed items (that part was right)
wrapped in a `Record` class with per-key role tags, plus an adapter registry that wrapped every
external library transform in an adapter object before it could touch a record (two adapter
classes, a coercion registry, and ~170 generated per-transform wrapper ops — all maintenance
surface). The container was the friction point: role tags duplicated what key names already say
(`"mask"` *is* the mask), and dict-native libraries — torchvision `transforms.v2` walks dicts,
albumentations takes named kwargs — were kept at arm's length from a carrier they could have
consumed directly. With two op-authoring surfaces (native transforms vs the adapter/generated
families), "where does augmentation come from?" had three answers.

### Decision

Collapse to ONE carrier and ONE op engine:

- **A record is a plain `dict`** — `recordstream.items.Record = Dict[str, Any]` — of **typed
  values** (`Image`/`Mask`/`Boxes`/`Label`, base `NDArrayItem`; open registry `register_item`;
  uniform payload accessors `item_data`/`with_data`). No container class, no roles, no
  `primary()`: **key names carry meaning** (`"image"`, `"mask"`, `"bboxes"`, `"class"`), and a
  scalar side value is just another key. Metadata is attrs on the typed value (`Image.layout`,
  `Label.classes`) or more dict keys (`"samplerate": 30.72e6`). Items are deliberately NOT
  confluid-`@configurable`: an ndarray subclass builds through `__new__`, which fights the
  `__init__` validation wrap — they live in their own registry.
- **Native ops are type-dispatched `Transform`s** (`recordstream/transform.py`):
  `get_params(record)` draws shared parameters ONCE per record, per-type kernels
  (`@MyOp.kernel(ItemType)`, MRO-aware registry in `recordstream/dispatch.py`) apply to every
  handled value, `field=` pins one key. The second sanctioned shape — type-CHANGING ops
  (`Threshold`: array→`Mask`, `ConvertToImage`: array→`Image`, `ConnectedComponents`:
  `Mask`→`Boxes`, the target ops) — overrides `__call__`, resolves its source by an explicit
  `field=` or the first value of the natural type, and raises a `ValueError` naming the record's
  keys on every miss.
- **External libraries run AS-IS through the engine's op-family dispatch**
  (`recordstream.core.families._apply_op`): an albumentations op receives exactly its own kwarg vocabulary
  (`image`/`mask`/`masks`/`bboxes`/`keypoints`/`labels` keys present in the record; one call =
  one joint draw; array outputs re-wrapped in the incoming `NDArrayItem` type so `Image`/`Mask`
  survive); a torchvision-v2 op is called on the dict as-is; everything else is `op(record)` with
  `None` = drop. **The families are an open registry** — `register_op_family(name, matcher,
  invoker)`; the built-ins register through the same API, dispatch checks last-registered first,
  and matchers/invokers are module-level functions so spawn workers rebuild the registry. Family
  detection is by MRO module name — no eager imports, no adapters, no generated wrappers.
  Box-carrying augmentation is the library's own `A.Compose(..., bbox_params=...)`; seeding is
  the libraries' own mechanisms.
- **`Pipeline(transforms=[...])`** (`recordstream/transform.py`) is THE sequential composer; every
  composing op routes inner ops through `_apply_op`, so bare library transforms nest anywhere a
  native op does.
- **Tensors are plain values.** `ToTensor` writes a LIVE CHW `torch.Tensor` (the payload's own element type) under its key —
  a record value can be anything (`collate_records` stacks tensors natively, storage converts via
  `to_numpy` on write, a downstream tv2 op transforms them as-is). An `Image` itself cannot hold
  a tensor (`NDArrayItem.__new__` runs `np.asarray`); a typed tensor ITEM base is a tracked
  follow-up (root `TASKS.md`).
- **Storage is the record key-group layout** (`typedrecord-v1`): everything serializes through
  the `recordstream/io.py` codec; plain values ride the `"plain"` tag; NO backward compatibility
  with the pre-record layout (an old/untagged store raises via
  `storage/base.py::require_record_format` — an explicit decision: re-generate, never accrete
  legacy readers).
- **Projection and collation are key-addressed**: `project(source, keys)` / `iter_key` /
  `num_classes(key="class")`; the collate registry's default is `"record"` = `collate_records`.

### Consequences

- Zero adapter surface: a new library version's transforms are available the moment the library
  is — nothing to regenerate; a NEW library family is one `register_op_family` call from any
  package.
- Cross-key consistency is the LIBRARY's own joint draw (albumentations Compose / tv2's dict
  walk) for augmentation, and `get_params`-once for native ops — one mechanism per world, both
  automatic.
- YAML needs no special forms: a bare `!class:albumentations.HorizontalFlip {p: 0.5}` sits in an
  `ops:` list like any native op (deferred markers flow at route entry).
- The albumentations vocabulary is load-bearing: a value augments only if it rides one of the
  library's key names — routing is an explicit `RenameField`, never engine magic.
- **Contracts that outlive refactors:** the HALF-OPEN pixel xyxy `(x0, y0, x1, y1)` order of
  `connected_component_boxes` (every `Boxes` producer emits it; a downstream back-projection
  reads exactly that order); the `typedrecord-v1` tag + no-back-compat rule; the albumentations
  key vocabulary; the `"module:qualname"` callable-path format (§4).
- Anything that used the old container API must migrate — there are deliberately no aliases and
  no legacy read path.

### Example

One `Stream` ops list mixing both worlds, no wrappers:

```python
import albumentations as A
from recordstream import Stream, Image, as_transform

stream = Stream(source=records, ops=[
    A.Compose([A.HorizontalFlip(p=0.5)],
              bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"])),
    A.GaussNoise(p=1.0),                                 # bare library op — as-is
    as_transform(lambda d: d - 0.5, handles=(Image,)),   # native type-dispatched op
])
```

The same shape in YAML:

```yaml
ops:
  - !class:albumentations.HorizontalFlip
    p: 0.5
  - !class:recordstream.ops.numpy.Threshold
    low_level: 0.5
```

### What you may change (and where it's documented)

- **A new item type** — one class + `@register_item` (array-backed: subclass `NDArrayItem`,
  declare `_item_attrs`); usage in [record-model.md](record-model.md).
- **A new per-type behaviour for an existing op** — `@Op.kernel(ItemType)`, no core edit.
- **A new library family** — one `register_op_family(name, matcher, invoker)` call from any
  package (MRO module-name matcher + the library's native calling convention; module-level
  functions so spawn workers rebuild the registry). Never an adapter/wrapper class. The
  built-ins register through the same API; dispatch is last-registered-first, so
  forks/extensions shadow their base library by registering later. Usage:
  [record-model.md](record-model.md) → "A new library family".
- **The `typedrecord-v1` tag and the no-back-compat rule are contracts** — changing the on-disk
  layout means a NEW tag and a re-generation story, never a silent dual-read path.

### Amendment: an array item carries its attributes through pickle (2026-09-27)

`__array_finalize__` carries an item's attributes through every numpy construction path, but
pickling is not one of them. numpy's `ndarray.__reduce__` stores the array only. On load it
rebuilds the object through a bare `ndarray.__new__` (never `NDArrayItem.__new__`), and
`__array_finalize__` receives no source object. So every declared attribute fell back to its
class default. Pickling is how a record crosses a spawn worker, and it broke silently in both
directions. Measured: an `Image` with `layout="CHW"` arrived in the worker as `"HWC"`, an
`Image` built in the worker came back as `"HWC"`, and a `db` spectrogram reached a
`.parallel(2)` worker as `scaling="none"`, which a dB-only op then refused. Serial runs never
pickle and were unaffected, which is why nothing showed it.

`NDArrayItem` therefore defines `__reduce__` / `__setstate__`: numpy's own state, plus a dict of
the `_item_attrs` values, restored after numpy's `__setstate__`. It sits on the base class, so an
array item type registered by a domain package gets it without writing anything. Storage is a
separate path and does not use it: backends go through the item codec (`recordstream/io.py`),
which already wrote the attributes explicitly, and the directory backend loads with
`allow_pickle=False`. So the fix changes no on-disk format.

```python
import pickle
from recordstream import Image

img = Image(rgb_chw, layout="CHW")
pickle.loads(pickle.dumps(img)).layout   # "CHW" (was "HWC", the class default)
```

What you may change: a subclass may override either method, but it must EXTEND the base ones
(call `super()` and add to the state), never replace them. The pins in `tests/test_items.py`
(`TestPickle`) round-trip every registered array item type at every pickle protocol, and through
`Stream(...).parallel(2)` and `FlowGraph(...).parallel(2)`.

---

## 2. Batching is two-stage; collation is a pluggable registry (`recordstream.collate`, 2026-07-17)

### Context

Turning N pipeline items into one batched carrier has two distinct halves:

1. **Grouping** — the engine yields groups of N items (`Stream.batch` / `FlowGraph.batch` yield
   `list`s, and a torch `DataLoader` hands its `collate_fn` a list).
2. **Stacking** — a *collate function* turns one group into one batched carrier.

The engine owns grouping; it must NOT own stacking, because stacking is task-shaped: historically
every consuming project shipped its own task collate (classification, segmentation, detection),
and divergent batched-metadata conventions emerged between them.

### Decision

`recordstream/collate.py` is a **pluggable registry of collate functions keyed by representation**:
`register_collate(key)` / `get_collate(key)` / `collate(items, key=None)`, where an omitted key
uses the default **`"record"`** collate (`collate_records`) — N plain record dicts into ONE
batched record: per key, typed values encode through the `recordstream/io.py` codec, payloads stack
(torch → stacked tensor, numpy → stacked array, else a list), each declared item attr becomes a
LIST of per-record values (decoded back into one batched item of the same type), and a
`"plain"`-tagged value batches as the plain list. Batches must be key-homogeneous — a mismatch
raises. The registry is **engine-internal**: only shape-generic, parameter-free collates register
(`"record"` and `"list"` — they differ in one decision, whether array payloads are stacked, and that
decision belongs to the model). A task's batch shape is parameterized by task-decided state — which
keys are input and target, an int-id vs multi-hot target, a channels-last transpose — that a bare
registry string cannot carry; a registered `"tuple"` with baked default keys would be the
silent-wrong-keys trap. So a task-shaped collate is passed as a callable to the slot that takes one
(`DataLoader(collate_fn=...)`, `RecordSequence(transform=...)`) and never registered (decided
2026-08-06; no workspace consumer had ever registered one). Re-registering a key overwrites it.

The open, string-keyed half of the registry exists first and foremost for **AI-callable tools**
(the workspace converges on an MCP tool surface — see the root `AGENTS.md` end-goal): a JSON tool
argument can carry `"collate": "list"` but never a Python function object, and a tool schema can
offer the legal values only if the set is discoverable at runtime (`registered_collates()`). In
ordinary Python (and in YAML via a dotted `!ref:` to the function), passing the collate function
directly remains the normal path.

### Consequences

- The engine stays task-agnostic: recordstream stacks by key + item type, never
  classification/detection/….
- Item metadata batches deterministically: per-record attrs become lists on the ONE batched item
  (`batch["image"].layout == ["HWC", "HWC", ...]`), plain values become plain lists — there is
  no second batched-metadata convention in this package.
- A task whose batch shape the generic rules cannot express (detection's ragged per-record
  boxes) opts OUT entirely and emits its model family's native contract — see the worked
  example in [record-model.md](record-model.md) → "Batching".
- Registration happens at module import, so a key exists only after its defining module has been
  imported.

### Example

```python
from torch.utils.data import DataLoader

from recordstream import Stream, collate, collate_records

stream = Stream(source=my_source, ops=[...])

batch = collate([stream[0], stream[1]])                  # the "record" default
batch["image"].shape                                 # stacked payloads, one batched Image
batch["image"].layout                                # per-record attrs -> a list

loader = DataLoader(stream, batch_size=8, collate_fn=collate_records)


# A task's own batch layout is a plain callable, passed straight to the slot — never registered.
def yolo_collate(items):
    ...  # stack to the task's own batch layout


loader = DataLoader(stream, batch_size=8, collate_fn=yolo_collate)
```

### Addendum: the READ-BACK lives here too (`recordstream.batch`, 2026-07-29)

**Context.** Every model boundary has to undo the three rules above: get past a wrapper item,
turn a per-record list into one tensor, transpose the leftover columns into per-record dicts for
a predictions sink. That is not task knowledge — it is the collate's own convention read
backwards. Two consumer packages had independently written it: one for classification, one for
segmentation, with two near-identical private `_batch_metadata` implementations and two separate
test files pinning them. A third consumer would have written a third.

**Decision.** `recordstream.batch` ships the inverse beside the collate — `batch_values`,
`batch_tensor`, `batch_metadata` — and it carries **no dtype or shape opinion**. Rule 2 above
says turning class names into an `[N]` int64 tensor is "the model boundary's one explicit step,
not a generic-engine guess"; that still holds. What moved is *reading*, not *shaping*.

**Consequences.** The three shapes a consumer actually wants — a classifier's `[N]` int64 ids, a
multi-label trainer's `[N, C]` float multi-hot, a segmenter's `[N, H, W]` int64 mask — all start
from `batch_values` and are shaped by a small task-specific function the consumer keeps. Folding
those three into one shared helper would produce a function whose body is a task switch, which
is the thing the collate registry exists to avoid.

**Example.**

```python
from recordstream import batch_tensor, batch_values, batch_metadata

x = batch_tensor(batch, "image", device=self.device)      # generic: one [N, 3, H, W] tensor
meta = batch_metadata(batch, exclude=("image", "class"))  # generic: N per-record dicts

# task-specific, stays in the consumer:
ids = torch.as_tensor(batch_values(batch, "class"))       # a classifier's [N] class ids
mask = batch_tensor(batch, "target").long()               # a segmenter's [N, H, W] int64 mask
```

### What you may change (and where it's documented)

- **Plugging in your own batch layout** is the supported extension point — pass your callable to
  the slot that takes one (`DataLoader(collate_fn=...)`, `RecordSequence(transform=...)`). Register
  a key only for a collate that is shape-generic and takes no parameters, one a JSON tool argument
  could name. Usage: [kinds.md](kinds.md); the detection walkthrough:
  [record-model.md](record-model.md).
- **Changing the default collate's semantics** (how `"record"` stacks, the attrs-become-lists
  convention) is an architectural change: every batch consumer depends on it. Update this record
  and the recordstream `AGENTS.md` metadata mandate together.
- **Adding a reader** to `recordstream.batch` is fine when it is the collate read backwards.
  Adding one that shapes for a task (promotes a dtype, builds a multi-hot) is not — that belongs
  to the consumer, or the helper becomes a task switch.

---

## 3. The graph IS the execution model — the lowering pass was deleted (2026-07-30)

*(Supersedes "The per-record Context is an ambient wiring plane", 2026-07-17.)*

### Context

Between 2026-07-17 and 2026-07-30 this package had two ways to run a pipeline. A `flow:`
document (named steps, explicit `from:`/`merge_from:`/`bind:` edges) was the readable authoring
form; a flat `ops:` list was the execution form. A **lowering pass** (`to_ops`) compiled the
first into the second by inserting six *context ops* — `Save`/`Use`/`Drop`/`Apply`/`Capture`/
`MergeFields` — that moved records through an ambient per-record cell store, and a **lifting
pass** (`from_ops`) reconstructed a flow document from such a list. Execution parity in both
directions was a pinned contract with its own suite.

The arrangement was coherent but it cost a second executor (`FlowGraph` duplicating `Stream`'s
iteration, length, indexing and batching while being strictly less capable — no `to_sink`, no
`project`, and a `NotImplementedError` on 1→N expanding steps), a permanent parity tax on every
change to an op's semantics, and an ambient `contextvars` plane that nothing in the workspace's
15 real configs ever used. Adoption told the story plainly: every config on disk was a linear
`ops:` list; zero were `flow:` documents; the only producer of branchy pipelines — the visual
editor — compiled its canvas graph *down* to context ops and then lifted it *back* to a flow
document purely for readability.

The decisive argument was about the consumer nobody had built yet. A lowered list re-encodes
dataflow as imperative mutation of named cells, which is exactly the information a compiler
needs and cannot recover: reverse-dependency analysis walks `node.inputs` backwards from the
outputs, and a flat list has no inputs. Handing a compiler the lowered form means asking it to
run the lifting pass first to rebuild what was just destroyed.

### Decision

**One execution model: the step graph.** Both spellings parse to the same `FlowStep` list and run
through the same per-record kernel (`recordstream.flow.execute.run_steps_multi`).

- An `ops:` list compiles to positional steps (`core.linear_steps` — `s0`, `s1`, …) whose names
  never surface. A sequence IS a graph; no lifting is involved.
- A `flow:` document parses to the same steps with author-chosen names and explicit edges.
- The kernel takes an **env-free fast path** for a straight chain (`is_linear`), so the linear
  case carries none of the graph bookkeeping.
- `to_ops`, `from_ops`, `Stream.from_flow_yaml`, `recordstream.context` and
  `recordstream.ops.context` are **deleted**, with no back-compat shims.

Fan-out, fan-in and cross-step values are expressed as step GRAMMAR rather than as ops: `from:`
is the fork, `merge_from:` the union, `bind:` the cross-step value (including a producer's live
`@output` via `step.attr`). Branch isolation, which the cell store provided by deep-copying on
read, is now a property of the environment: each expansion branch gets its own shallow copy of
the step env, and a fan-out read copies.

### Consequences

- **One executor.** `Stream` and `FlowGraph` are two facades over one kernel; the parity suite is
  gone because there is nothing left to keep in parity.
- **Expanding ops work everywhere.** The graph gained 1→N support (the remaining subgraph runs per
  child, depth-first) that the old `FlowGraph` refused outright.
- **A branchy pipeline has no flat spelling — deliberately.** `FlowGraph.to_stream()` raises for
  one, and a visual editor's ops-export raises pointing at its flow export. This is the honest
  consequence of deleting the pass that manufactured such a spelling.
- **Compilation becomes possible.** A backend reads `FlowGraph.steps` and maps each step to an IR
  node with real `inputs`; reverse-dependency pruning runs on the result.
- **Measured cost:** on a 23-step pipeline of trivial ops the graph engine was 1.41x the old flat
  loop; hoisting a per-record analysis pass and adding the linear fast path brought it to 1.02x,
  and with real ops in the chain the difference is not measurable.
- **Lost with the cell store:** a hand-written wiring op that stashed a value under its own cell
  name. Anything that must persist belongs in the record; anything that wires belongs in the
  grammar.

### Example

```yaml
# Fan-out -> two branches -> fan-in, entirely in step grammar. No cells, no snapshots.
flow:
  spec:   !class:mypkg.MakeSpectrogram {}
  masked: !class:recordstream.ops.numpy.Threshold {low_level: 0.5, from: spec}
  boost:  !class:mypkg.Boost {from: spec}          # second reader of `spec` = the fork
  out:    {from: boost, merge_from: [masked]}      # union, last-write-wins
outputs: out
```

```python
# The same graph, and what a compiler front end reads off it.
from recordstream.flow import parse_flow

steps, outputs = parse_flow(doc["flow"], doc["outputs"])
for step in steps:
    print(step.name, "<-", step.from_, step.merge_from)   # every edge, explicit
# out <- boost ('masked',)
```

### What you may change (and where it's documented)

- **Adding a step-grammar key** is an architectural change: it widens the contract every consumer
  (the engine, a compiler front end, a visual editor's compiler) reads. Update this record, the
  `AGENTS.md` flow mandate, and [graph.md](graph.md) together.
- **The linear fast path** (`is_linear`) is an optimization, not a semantic: it must produce
  results identical to the general path, and the suite pins that both spellings agree.
- **Do NOT reintroduce a lowering pass.** A flat list that encodes branches as cell mutations is
  a second execution model wearing the first one's clothes; the reason it was removed is written
  above. If a future runtime genuinely needs a flattened schedule, it owns that pass — over its
  own IR, downstream of the graph.

---

## 4. Callable↔string serialization + passive introspection (`recordstream.discovery`, 2026-07-20)

### Context

Two workspace mandates — *Serialization Symmetry* (every pipeline round-trips through Confluid
YAML) and *Passive Introspection* (tools discover pipeline pieces without hand-written
definitions) — need a bridge the Confluid registry deliberately does not provide. The registry is
a **curated, opt-in catalog**: classes *and* builder functions participate, but only after an
explicit `@configurable`/`register()`, keyed by name/category/task/role, resolving *strings →
callables* for config materialization. What it does NOT do: produce a string **from** a live
callable (the dump direction a bare-function value like a mapped transform needs), resolve a
callable out of a plain `.py` script or `__main__`, or walk a module to introspect every callable
*defined in it* — registered or not.

### Decision

`recordstream/discovery.py` is one small stdlib-only module with **two halves**:

- **Serialization** — `get_callable_path(fn)` → an importable `"module:qualname"` string
  (resolving `__main__` to the script filename so the path survives process boundaries) and
  `resolve_callable(path)` back to the live object (module import, `.py`-file load, or an
  already-callable passthrough).
- **Introspection** — `introspect_callable(fn)` → a JSON-serializable schema (path, name, doc,
  per-parameter type/default/required), and `scan_module(module_or_py)` applying it to every
  callable *defined in* a module (`__module__`-filtered, so imports don't leak in).

Curated discovery (MCP form-specs, task/category option pickers) deliberately does **not** use
this module — it builds on the Confluid registry. The two surfaces answer different questions:
`scan_module` reflects over *a module, no curation required*; the registry resolves *a curated
name/category*.

### Consequences

- `WrappedOp` stores its callable as the string path and resolves it lazily — which is exactly
  what makes it pickle across `spawn` workers and serialize into YAML verbatim.
- The dotted-path idiom became the workspace's generic **string-callable hook pattern**:
  consuming packages resolve their own hook knobs (metadata encoders, exporter callables) through
  `resolve_callable` instead of hand-rolling import dances.
- A visual editor's node bridge scans op/source modules and auto-generates one node (plus its
  property-panel widgets) per callable — no manual node definitions anywhere.
- The `__module__ == module` filter in `scan_module` is a real contract: a class defined
  elsewhere and merely *imported* into a module is invisible to it (registry-based passes exist
  for that case).
- **One acknowledged overlap**: `resolve_callable`'s plain module-import branch resolves the same
  importable-function targets confluid's `resolve_class` module-path branch / `!ref:` grammar can
  — two spellings of one job. The non-overlapping remainder (path *production*, `.py`-file and
  `__main__` handling, module scans) is why the module exists; whether the resolution half should
  delegate to confluid is a tracked follow-up in the root `TASKS.md`.

### Example

```python
import numpy as np

from recordstream.discovery import get_callable_path, resolve_callable, scan_module

path = get_callable_path(np.sqrt)     # "numpy:sqrt" — YAML/pickle-safe identity
fn = resolve_callable(path)           # back to the live callable
fn is resolve_callable(fn)            # an already-callable argument passes through

schemas = scan_module("recordstream.ops.numpy")   # one JSON schema per op defined there
```

### What you may change (and where it's documented)

- **Adding a string-callable knob to your own class**: reuse `resolve_callable` (the
  `WrappedOp.f` pattern) — never write a bespoke import dance.
- **The `"module:qualname"` format and the module-local scan filter are contracts** — serialized
  pipelines and node bridges depend on both; changing either is an architectural change that must
  update this record.

---

## 5. The engine's own callable wrappers live in `core` (2026-07-20; still true after the 2026-08-01 package split)

> **Note (2026-08-01).** `core.py` became the `core/` PACKAGE (§11). Everything below holds
> unchanged — the split preserved exactly the property this record protects. `FilterOp` and
> `WrappedOp` moved to `core/wrappers.py` and `JointStream` sits beside `Stream` in
> `core/stream.py`, still inside `core`, still importing one way. What a config SPELLS changed
> (`!class:recordstream.core.wrappers.FilterOp`); what depends on whom did not.

### Context

Three classes sit in `core` next to the `Stream` engine that look, at first glance, like they
belong elsewhere: `FilterOp` and `WrappedOp` (op-shaped, so why not `ops/`?) and `JointStream`
(a second engine in the engine module).

### Decision

They stay in `core` because of **who constructs them and which way imports flow**. All three
are the construction targets of `Stream`'s own fluent API — `.filter(pred)` appends a `FilterOp`,
`.map(fn)` appends a `WrappedOp`, `Stream.joint([...])` wraps a `JointStream` — so the engine itself
instantiates them. And `core` is the *bottom* of the op-facing layer: every composing op in
`ops/` imports `core._apply_op` (the op-family dispatch chokepoint); moving `FilterOp`/`WrappedOp`
into `ops/` would make `core` import from `ops` and close an import cycle. `JointStream` is
`Stream`'s iteration-only fan-in sibling (`category="engine"`), 20 lines that exist to be
`Stream.joint`'s return value — a module of its own would be structure for structure's sake
(`FlowGraph` earns its separate module by size and its own document grammar).

`FilterOp`/`WrappedOp` carry **no discovery category** on purpose: they wrap a *raw Python
callable*, which no GUI can wire, so they are neither canvas ops nor sources — bare
`@configurable` keeps them YAML-round-trippable while the positive category allowlist keeps them
off visual canvases.

### Consequences

- `ops/` stays a pure consumer of `core` — the layering is one-directional.
- `WrappedOp` is a package-root export (the public "lift a plain function" surface, and its
  stored-string `f` is the reference use of the discovery serialization half); `FilterOp` is not
  root-exported (normally reached via `Stream.filter`; importable as `recordstream.core.wrappers.FilterOp`).
- `JointStream` is YAML-addressable (`!class:recordstream.core.stream.JointStream()`) and canvas-composable as
  an engine node; its indexable counterpart for raw sources is `ConcatSource`.

### Example

```python
stream = (
    Stream(source=src)
    .map(np.sqrt, key="image")                      # appends WrappedOp(f="numpy:sqrt", key="image")
    .filter(lambda r: float(r["image"].max()) > 0)  # appends FilterOp(p=...)
)
both = Stream.joint([stream_a, stream_b])                 # Stream(source=JointStream([stream_a, stream_b]))
```

### What you may change (and where it's documented)

- **A new engine-constructed helper** (another fluent-API target) belongs in `core` for the
  same import-direction reason; an op users wire *directly* (YAML/canvas) belongs in `ops/` with
  a category and group.
- **Do not add a discovery category to `FilterOp`/`WrappedOp`** — surfacing a raw-callable
  parameter on a canvas is a dead widget; the taxonomy is pinned in `tests/test_categories.py`.

## 6. Every knob is a DECLARED parameter — the `Enable` toggle (2026-07-27)

### Context

`Enable` gates an inner ops list behind one boolean. Its original design leaned on Confluid's
post-construction paradigm: **any** boolean attribute set on the instance was the toggle, and that
attribute's NAME became the CLI flag — `visualize: false` in YAML produced `--visualize`, and a
`name:` was only needed to disambiguate two wrappers. Nothing about the toggle was declared; it
existed purely as a runtime attribute Confluid setattr'd from an unrecognised YAML key.

That works for exactly one front-end — hand-written YAML — because only the YAML loader has a
channel for undeclared keys. Every other caller reads the *signature*:

- `to_pydantic(Enable).model_fields` returned `['ops']`, so a schema/form/canvas generator built a
  node with no toggle at all — the wrapper rendered as a pass-through and then raised at runtime.
- `Enable(ops=[...], visualize=True)` raised `ValidationError: Extra inputs are not permitted`
  (the generated config model forbids extras), so neither Python nor a generated tool call could
  construct a toggled wrapper — the only spelling was construct-then-setattr.
- `confluid.accepts_key(Enable, "visualize")` was `False`, so liquifai *silently dropped* the bare
  broadcast the docstring advertised (`--visualize true`). Only `--<name>.<toggle>` landed, and
  only via the addressed branch's "the key is already in the YAML kwargs" escape hatch.

A knob that only YAML can reach is a knob three of the four front-ends cannot offer.

### Decision

The toggle is a **declared, defaulted constructor parameter** — `enabled: bool = True` — exposed as
a **settable property**, and instance identity is the **declared `name`**, which scopes the flag to
`--<name>.enabled`. Dynamic toggle naming is retired.

A property rather than a plain attribute for two reasons: `confluid.accepts_key` admits "public
settable class attributes", so the property keeps `enabled` overridable independently of the
signature; and it gives ONE funnel to reject a non-bool, so nothing lands as the toggle silently truthy:
through the constructor confluid's validation turns a quoted YAML `enabled: "false"` into `False` and
refuses a typo (`"ture"`) at its `file:line`, and a plain attribute write of a non-bool raises.

The retired form is not silently ignored: a stray public boolean attribute (what `visualize: false`
now lands as) raises on first record with the replacement spelling in the message.

### Consequences

- One declaration serves every front-end: YAML key, `--enabled` / `--<name>.enabled` override,
  Python kwarg, generated tool/form schema, canvas widget. No front-end-specific glue.
- The generalisable rule: **if a front-end must set it, declare it.** A value that only ever
  arrives via post-construction setattr is reachable from YAML alone.
- Breaking change: `visualize: false` (and any other dynamic toggle name) must become
  `name: visualize` + `enabled: false`; the CLI flag becomes `--visualize.enabled`.
- `flag_name` is gone — with a fixed toggle name there is nothing to introspect.
- Strictness is deliberate: `enabled` accepts only `bool`. Every CLI form already delivers a real
  bool (`--enabled true`, `--enabled=false`, `--enabled+`, `enabled=true`), so the rejection only
  catches genuinely ambiguous config.

### Example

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
op = Enable(ops=[convert], name="visualize", enabled=False)   # one call — no setattr step
op.enabled = True                                             # property setter; non-bool raises

to_pydantic(Enable).model_fields           # {'ops', 'enabled', 'name'} — the schema surface
accepts_broadcast(Enable, "enabled")       # True — the bare --enabled form now lands
```

### What you may change (and where it's documented)

- **Adding a knob to any op**: declare it in `__init__` with a default and an `Args:` line. Reach
  for post-construction setattr only for values a *config layer* injects, never for a user-facing
  switch. Usage lives in the project README (`Toggling a branch from the CLI`).
- **Distinguishing instances**: use `name:` — Confluid reads it for hierarchy labelling and
  liquifai for `--<name>.<key>` addressing. Do not invent a per-class flag vocabulary; that was
  the retired design.
- **More than one switch in a chain**: use several `Enable` wrappers with distinct names rather
  than teaching one wrapper several toggles — each name is independently addressable, and the
  broadcast form still flips them all.

### Amendment: a DERIVED value is a knob nobody can reach either (2026-08-22)

`loader_slots` derived `persistent_workers` from `num_workers` (`!= 0`) and its docstring said
there was "deliberately no separate knob, because the pairing never varies". The pairing does vary,
along an axis the derivation cannot see: macOS terminates persistent workers slowly enough that a
short run spends longer stopping than training, so a config there wants workers WITHOUT persistence.
Reaching that meant replacing all three loader slots wholesale — twelve YAML lines that also had to
restate `collate_fn`, because a replaced slot loses the code default and torch's `default_collate`
then crashes on string metadata.

The reason a plain top-level key was not enough is worth stating, because the neighbouring case
looks identical and behaves differently: a flat config key DOES reach these code-created markers by
broadcasting — `multiprocessing_context: fork` lands in all three slots with no parameter anywhere
(measured) — but only for a kwarg the marker does not already carry. `persistent_workers` is BAKED
here at construction, so there was nothing for a config to reach.

The rule above answers it unchanged: **if a front-end must set it, declare it.** The parameter is
`persistent_workers: Optional[bool] = None` — `None` derives exactly as before (so nothing that
does not pass it changes), an explicit value wins, and `True` with `num_workers=0` raises at
construction rather than inside torch at first iteration, which is the one invariant the
derived-only version had protected by construction. The same parameter is declared by every
consuming runnable, so it broadcasts from a flat config like `batch_size` does.

The generalisation for the next time: deriving a value is not a way to avoid declaring it. A
derivation is a good DEFAULT and a bad ONLY option — the moment one caller knows something the
derivation cannot, the undeclared value costs a wholesale replacement of the object that holds it.

## 7. The `@entrypoint` markers ARE the dispatch table (`run_entrypoint`, 2026-07-29)

### Context

A merged train+eval runnable exposes several capabilities from ONE class and selects between them
with a single `task` knob. Two readers need to know the task→capability mapping: the runnable's own
`run()`, which must call the right method, and a discovery consumer (a config generator, a visual
editor), which must know that one class both trains and evaluates and which `task` value means
"evaluate". The `@entrypoint(task, role, primary)` marker was introduced for the second reader only;
`run()` carried its own copy:

```python
dispatch = {"fit": self.fit, "evaluate": self.evaluate, "test": self.test, "predict": self.predict}
```

So every merged runnable stated the same mapping twice — once in the decorators, once in the dict —
and three consumer packages carried that same five-line block verbatim. The two copies drift in a
direction that bites: a config generator pins `task:` from `entrypoint_tasks` (the markers), so a
capability added to the markers and forgotten in the dict yields a *generated* config that dies at
dispatch with "unknown task" while discovery advertises it as supported. Nothing could catch that —
the dict is not derived from anything, so no test can compare it to a source of truth.

### Decision

The markers are the ONE table, and `run_entrypoint(runnable, task)` is their runtime half: it builds
`{declared task: method name}` from `runnable_entrypoints(type(runnable))`, calls the match, and
raises `ValueError` on an unknown task listing the declared ones in declaration order. A merged
runnable's `run()` is then `run_entrypoint(self, self.task)` — the decorators are the only place the
mapping exists.

The lookup reads markers off raw function objects via `vars()` (as `runnable_entrypoints` already
did), so a dynamic `__needs_autograd__` property never fires during dispatch.

### Consequences

- Adding a capability is ONE edit: decorate a method. Discovery and dispatch cannot disagree,
  because they read the same annotations.
- The error message doubles as the class's capability list, in declaration order rather than the
  sorted order a set would give.
- What is lost: the dict form let a type checker verify `self.fit` exists; `getattr(self, name)()`
  is `Any`. Cheap here — the methods are decorated in the same file, and a wrong name would have to
  survive its own `@entrypoint` line.
- Cost is one MRO walk per `run()` — once per training run.
- The markers are now load-bearing at RUNTIME, not just for discovery: dropping an `@entrypoint`
  breaks the run, where before it only emptied a picker. That is the intended direction (a silent
  discovery gap becomes a loud dispatch failure), but it means the decorators are no longer
  optional metadata for a class that dispatches this way.

### Example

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

### What you may change (and where it's documented)

- **Adding a capability**: decorate the method with `@entrypoint("<task>", role=..., primary=...)`
  and extend the runnable's own `task` Literal. Nothing else — usage lives in `docs/runnable.md`.
- **A capability that is NOT config-selectable**: leave it undecorated and call it directly; the
  marker means "reachable through `task:`", so decorating a helper would advertise it to config
  generators as a runnable capability.
- **A different dispatch policy** (aliases, a default task, a per-role default): build it on top of
  `runnable_entrypoints` rather than beside it — the invariant to preserve is that the markers stay
  the only place the mapping is written down.

## 8a. The autograd marker is named for the framework; its FLAG for what it decides (2026-07-29)

### Context

`TorchRunner` exists so a GUI executor — which evaluates graph nodes under
`torch.inference_mode()` for cheap, grad-free runs — can tell "this run does gradient descent"
from "this run is inference-only" and re-enable autograd around the former. The mixin set a flag
named after ITSELF, `__torch_runner__`, and that name answers a question nobody asks at the one
place it is read:

```python
torch_runner = bool(getattr(runnable, "__torch_runner__", False))   # "is this a torch runner?"
```

Every runnable in this workspace is a torch runnable, so read literally the flag is always true —
yet it is deliberately false for an evaluator, and the merged train+eval runnables override it as
a per-task property whose body (`return self.task == "fit"`) contradicts its own name: predicting
with a torch model does not stop the object from being "a torch runner". The name described the
declaring class instead of the decision the reader makes with it.

### Decision

Keep the CLASS name (`TorchRunner` — autograd is a torch concept, and a non-torch backend would
not inherit this mixin at all), rename the FLAG to **`__needs_autograd__`**. The two names then
answer different questions on purpose: which framework's execution mode is at stake, and whether
this particular run needs gradients.

No compatibility alias. The flag is a duck-typed contract with exactly one reader, so the rename
lands in both packages at once — consistent with the workspace's no-back-compat precedent.

### Consequences

- The dynamic per-task override reads as what it means, which is where the old name hurt most.
- **The read fails OPEN** (`getattr(runnable, "__needs_autograd__", False)`): a reader left on the
  old name sees `False` for every runnable and silently executes training under `inference_mode`
  until `loss.backward()` raises *"element 0 of tensors does not require grad"*. That is why the
  rename is all-or-nothing across the reader and the declarer — never a partial rollout.
- An external duck-typed implementer (an object that sets the flag without inheriting the mixin)
  must be updated by hand; there is no import to break and therefore no compile-time signal.

### Example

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

### What you may change (and where it's documented)

- **A runnable that never trains**: do not inherit `TorchRunner` at all — the absent flag is the
  statement. Usage lives in `docs/runnable.md`.
- **A runnable that sometimes trains**: override `__needs_autograd__` as a property, as above.
- **Another execution-mode marker** (a "needs a GPU", "must run single-process" flag): follow the
  same rule — name the class for the concern, the flag for the decision the executor makes, and
  remember that a duck-typed read of a missing flag is silent.

## 8b. The model boundary belongs to the package that reads it (2026-07-29)

### Context

Four surfaces used to live in the workspace's experiment-**tracking** library: a dataset
normalizer (`ensure_record_dataset`), the prediction-output contracts (`ClassificationOutput` &
co) with their torch builders, a predictions sink (`PredictionsSink` +
`ClassificationPredictionsSink`), and class-imbalance weighting (`apply_class_weights` and its
inverse-frequency arithmetic).

None of them tracked anything. The normalizer's whole body was "already a `Stream`? else wrap in
one". The sink's own module docstring justified its placement circularly — it lived there
*because the contract and the output type lived there* — while its body was record plumbing plus a
numpy `argsort`, threading its result through recordstream ops. And the sink advertised itself as
modality-neutral while building its diagnostics from `pack_id` / `iq_file` /
`window_start_sample`: signal-domain keys, in a class a tabular classifier was supposed to reuse.

The pattern underneath: each of these describes a boundary whose only READER is elsewhere, and a
contract that outlives its reader accumulates justifications instead of users.

### Decision

A package owns a contract when it owns the reader. So:

- `ensure_record_dataset` / `RecordSource` land beside `Stream` — the only type they know.
- `recordstream.outputs` holds the contracts *and* their torch builders, because
  `recordstream.predictions` — the sink that reads `probs` by name — is right next to it.
- `recordstream.predictions` holds the sink and the `PredictionsSink` protocol.
- `class_counts` / `inverse_frequency_weights` land beside `LabelMap`, because how often each
  class occurs is a statistic over the labels.

The line is drawn at the *framework convention*, not at "does this import torch" (torch is an
optional extra of this package, not a dependency of the engine — record 9). What did NOT move:
whether a loss accepts a `weight` argument and how to inject it. That is `torch.nn`'s constructor
convention — Keras takes `class_weight` on `fit()` — so it lives in the consuming runnable as an
overridable method, and this package never learns what a loss is.

### Consequences

- The weights come back as **numpy**, matching `recordstream.batch` (only `batch_tensor` is
  torch). A torch caller writes `torch.as_tensor(w)`; a Keras backend feeds the same array to
  `fit(class_weight=…)`. One statistic, no framework baked in.
- `inverse_frequency_weights` absorbed the `LabelMap.to_ids` flattening consumers used to write by
  hand, so a multi-label target counts for every class it names with no call-site branch.
- The engine's own rules bit immediately and usefully: the package-wide zero-arg-construction
  sweep failed on the imported sink (`ops` was a required constructor argument), so the check
  moved to `write()` where it belongs. Stricter host, better tenant.
- Two sink protocols now coexist (`DataSink.write(record)` vs
  `PredictionsSink.write(prediction, metadata)`). That is deliberate — a model emits a batch while
  the sink contract is per-record, so the halves arrive separately — and load-bearing downstream,
  where a visual editor's node palette keys off the distinction. Collapsing them is filed in
  `TASKS.md` rather than left to drift.
- No back-compat aliases: a stale import from the old location fails loudly.

### Example

```python
# a trainer, walking its targets exactly once and reusing that pass three ways
targets = self._walk_targets(self.train_set)          # ONE pass
self.label_map = LabelMap.fit(targets)                # (1) the encoding
num_classes = self.label_map.num_classes              # (2) the head size
weights = inverse_frequency_weights(targets, num_classes, self.label_map)   # (3) the balance

if weights is not None:
    self.apply_class_weights(weights)                 # framework hook — torch: loss.weight = ...
```

```python
# the boundary on the way out
def predict_step(self, batch, batch_idx):
    out = classification_output(self(x))              # recordstream.outputs
    self.predictions_sink.write(out, metadata)        # recordstream.predictions
    return out
```

### What you may change (and where it's documented)

- **A new prediction contract**: add it to `recordstream.outputs`, generic in the array type, and
  give it a builder only if the payload is DERIVED (logits → probs). A payload the model hands you
  directly (boxes) gets no builder. Usage lives in `docs/predictions.md`.
- **Another task's predictions sink**: implement `PredictionsSink` beside the classification one,
  or in the domain package when it needs domain geometry (a detector's back-projection to
  time/frequency does).
- **A different balancing policy** (effective-number, sqrt-inverse): add it beside
  `inverse_frequency_weights` in `recordstream.labels` as another statistic returning numpy. Do
  NOT add the injection here — that stays a per-backend method on the runnable.

---

## 9. torch is an extra; the engine is numpy (2026-07-30)

### Context

`recordstream` declared `torch` as a hard dependency, so `import recordstream` imported ~2GB of
PyTorch — and every package built on it inherited that transitively, declaring no torch of its
own. That was fine
while every consumer was a Lightning trainer. It stopped being fine when a second training engine
landed: a Keras-on-TensorFlow install, or a plain-numpy dataset-conversion job, paid for a
framework it never called.

Auditing what actually needed torch found the coupling was almost entirely nominal:

- **`Stream` and `FlowGraph` subclassed `torch.utils.data.Dataset`.** This was the expensive
  line, and it bought nothing. `Dataset` is an empty base — `DataLoader` duck-types its argument,
  needing only `__len__` and `__getitem__` (verified against a plain class with those two
  methods and no base). Nothing in the workspace does `isinstance(x, Dataset)`, and nothing
  subclasses `Stream`.
- **`storage/base.py` and `ops/image.py` imported torch for `isinstance(x, torch.Tensor)` alone** —
  to decide whether a payload needed `.detach().cpu().numpy()` before being written or rendered.
- Only `ops/torch.py` (`ToTensor`) and `outputs.py`'s `softmax`/`argmax` builders genuinely
  compute with it.

The two isinstance sites are the interesting case, because the naive fix — a lazy in-function
`import torch` — still *imports torch* the first time a record is written.

### Decision

**`torch` moved from `dependencies` to `[project.optional-dependencies] torch`, and the core
imports no framework.** Four mechanisms, one per coupling:

1. **The `Dataset` base is dropped** in favour of a `MapStyle` Protocol (`__len__` +
   `__getitem__`) — the engine still *says* "map-style dataset" in its own vocabulary, and
   `RecordSource = Union[MapStyle, Iterable[Record]]` stays the contract `ensure_record_dataset`
   enforces.
2. **Type identity without an import**: `recordstream._compat.is_torch_tensor` consults
   `sys.modules` rather than importing. This is exact, not a heuristic — *a torch tensor cannot
   exist in a process that has not imported torch*, so the absence of the module proves the
   negative. It is the same instinct as the op-family matchers, which identify an albumentations
   or torchvision transform by its MRO module name.
3. **`ToTensor` is a lazy export** — `recordstream.ops` maps it in `_OPTIONAL_OPS` and resolves it
   in a PEP 562 module `__getattr__`, raising an `ImportError` that names the extra instead of a
   traceback from three libraries down. `__dir__` still advertises it so completion works.
4. **`outputs.py` splits by what needs a runtime**: the `TypedDict` contracts stay module-level
   (they are typing-only, and generic in the array type), while `classification_output` /
   `segmentation_output` import torch in the function body — they are the only part that computes.

### Consequences

- **`DataLoader(stream)` now needs `cast(Any, stream)` in type-checked code.** torch's *stub*
  declares `Dataset[T]`; the runtime accepts any map-style object. This is a stub's stricter view
  of a contract that works, and the bridge belongs at the four call sites (all in tests) rather
  than in the engine — re-adding the base to satisfy a stub would restore the 2GB dependency to
  silence a type checker.
- **`MapStyle` must be referenced as the real class in any annotation a consumer introspects, never
  a string forward-ref.** confluid evaluates annotations in the *consumer's* namespace, so
  `RecordSource = Union["MapStyle", ...]` raised `NameError: name 'MapStyle' is not defined` from
  a consumer's `__init__` scan, three packages away.
- **The numpy-return rule elsewhere is now load-bearing, not stylistic.** `batch_values`,
  `multi_hot`, `batch_metadata` and the class-balance statistics return numpy precisely so this
  boundary holds; only `batch_tensor` is torch.
- **`recordstream.ops.torch` cannot be eagerly imported by anything in the package** — a new
  convenience re-export there would silently undo all of the above.

### Example

```python
# storage/base.py — recognise a tensor without importing torch
from recordstream._compat import is_torch_tensor

def to_numpy(data):
    return data.detach().cpu().numpy() if is_torch_tensor(data) else np.asarray(data)
```

```python
# recordstream/ops/__init__.py — the op is reachable, the import is not eager
_OPTIONAL_OPS = {"ToTensor": ("recordstream.ops.torch", "torch")}

def __getattr__(name):
    entry = _OPTIONAL_OPS.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, extra = entry
    try:
        return getattr(importlib.import_module(module_path), name)
    except ImportError as exc:
        raise ImportError(f"recordstream.ops.{name} needs the {extra!r} extra: "
                          f"pip install 'recordstream[{extra}]'") from exc
```

### What you may change (and where it's documented)

- **Add another optional-framework op**: put it in its own module, add one `_OPTIONAL_OPS` entry
  and one `__all__` entry, and declare the extra in `pyproject.toml`. No other edit — the error
  message and `dir()` follow from the mapping.
- **Recognise another framework's tensor type** (a TF tensor, a jax array): add a sibling to
  `_compat.py` using the same `sys.modules` rule. Do not add a module-level import of that
  framework anywhere in the core.
- **Need a torch-typed return from an existing helper**: add a `dtype=`/`device=` parameter and
  keep the numpy default, as `batch_tensor` does — do not change an existing numpy return, or the
  next backend has to reimplement it.
- **Installation** is documented in the README's Installation section; what each extra provides
  is the `pyproject.toml` comment beside it.

## 10. The framework's batching half lives beside the collate (`recordstream.keras`, 2026-07-30)

### Context

Batching a record source has two halves: **what one batch contains** (recordstream's
`collate_records`) and **which rows go in which batch** (the row order, the slicing, the short
final batch, the per-epoch reshuffle). For torch, the second half is free — a `DataLoader` does it,
duck-typing any `MapStyle` source (§9) and taking `collate_fn=collate_records` for the first half.
So recordstream shipped only half of the pair, and nobody noticed the other half was missing.

Keras 3 has no `DataLoader`. `keras.utils.PyDataset.__getitem__` must return a whole BATCH, so a
consumer has to write that loop itself. The first one did, in a training project — a
`RecordSequence(keras.utils.PyDataset)` inside an image classifier — and the result read as if the
adapter were part of the task. It was not: sixty percent of it (row order, `np.arange`, the rng,
`on_epoch_end`, `collate_records([source[i] for i in rows])`) mentioned nothing about
classification, while its torch twin in the same project was a single
`LazyClass(DataLoader, shuffle=True, collate_fn=collate_records)` line. A second Keras consumer
would have copied the file.

### Decision

**`recordstream.keras.RecordSequence` owns the DataLoader half; the consumer passes the batch
shape in.** The split is drawn exactly where torch draws it: `transform` is the `collate_fn`
equivalent, a callable mapping one collated record to what the model consumes. With no
`transform`, `__getitem__` hands over the batched record — the identity, which is also what
`batches()` yields for pairing per-record predictions with per-record metadata.

The module also owns the **`KERAS_BACKEND` ordering**, which is why it exists as one module rather
than a class dropped somewhere. Keras 3 reads that variable at import time and defaults to
`tensorflow`, which `recordstream[keras]` does not install (Keras is an API; the compute engine is
the operator's choice), so a bare `import keras` dies inside `keras.src.tree.optree_impl` with
`ModuleNotFoundError: No module named 'tensorflow'`. A `setdefault` to the first backend actually
present — probed with `find_spec`, so nothing is imported just to look — has to run in the LOWEST
layer that imports keras: import sorters put a library import above a first-party one, so a
consumer's own shim sorts BELOW `from recordstream.keras import RecordSequence` and would lose the
race.

### Consequences

- **`RecordSequence` is absent from the package root, deliberately.** `inspect.getmembers` — what
  `discovery.scan_module` and the GUI bridges call — getattrs every name a module advertises, so a
  PEP 562 lazy export at the root (the `recordstream.ops.ToTensor` pattern) would import keras on
  every discovery scan of a torch-only install. The import path is the boundary marker:
  `from recordstream.keras import RecordSequence`.
- **It is not `@configurable` and carries no discovery `category`.** It is engine plumbing a
  runnable builds in code, like `collate_records`; tagging it would put a keras import in the
  registry scan for a class no YAML wires.
- **The row order is a lazy `@property`, not constructor state.** `len(source)` is real work for a
  deferred source (a `HuggingFaceSource` LOADS its dataset to answer it), and recordstream
  constructors do none — so `RecordSequence()` builds zero-arg and a missing `source` is reported
  by `indices` with a clear message.
- **A consumer's keras imports now route through recordstream.** A training project keeps its own
  one-line shim for spelling, but the ordering rule has one home; a project that imports keras
  ahead of `recordstream.keras` reintroduces the TensorFlow failure.
- **The extra names no compute engine.** `keras = ["keras>=3.0"]` only; torch/TF/jax come from
  whichever consumer extra selected one, and `_first_installed_backend` adapts to what is there.

### Example

```python
# The consumer supplies the SHAPE; the engine supplies the batching.
from recordstream.keras import RecordSequence

def to_xy(batch):                                    # the classification decision, 3 lines
    x = np.asarray(batch_values(batch, "image"), dtype="float32")
    return x, np.asarray(batch_values(batch, "class"), dtype="int64")

seq = RecordSequence(stream, batch_size=32, shuffle=True, transform=to_xy)
model.fit(seq, epochs=3)

# ...and the torch twin, for the symmetry this restores:
loader = DataLoader(cast(Any, stream), batch_size=32, shuffle=True, collate_fn=collate_records)
```

### What you may change (and where it's documented)

- **Add another framework's batching adapter** (a JAX/`grain` sampler, a TF `tf.data` generator):
  a sibling module behind its own extra, same split — the engine owns row order + collate, the
  caller owns the batch shape via a `transform`-shaped parameter. Do not grow `RecordSequence` a
  framework switch.
- **`PyDataset`'s prefetch knobs are already declared** (`workers` / `use_multiprocessing` /
  `max_queue_size`, forwarded to `super().__init__()` at Keras's own defaults). Any further
  passthrough follows the same rule — a named, defaulted, `Args:`-documented parameter, never a
  `**kwargs` escape hatch, per the declared-parameter mandate (§6). Pinned by
  `test_every_knob_is_a_declared_parameter`.
- **Usage** is [docs/kinds.md](kinds.md#keras-recordsequence--the-batching-half-the-framework-leaves-to-you);
  what the extra provides is the `pyproject.toml` comment beside it.

## 11. Sources are a package, one class per module — and the module path is the contract (2026-08-01)

### Context

`recordstream/sources.py` had grown to four unrelated `@configurable` classes in 511 lines: a
concrete loader (`HuggingFaceSource`, which reaches the network) and three pure view sources that
only do index arithmetic (`DatasetSplit`, `RangeSource`, `ConcatSource`). Nothing tied them
together beyond the word "source" — editing the HF metadata resolution meant scrolling past the
split partitioner, and a reader looking for the concat offsets had to know it was the last class
in the file. `recordstream.ops` had already been a package for exactly this reason.

The split is not free, because in this workspace a class's **module path is a published
contract**. `confluid.pydantic_export._qualname` builds it as `f"{cls.__module__}.{cls.__qualname__}"`,
and that string is what a generated config emits as its `!class:` tag, what a form-spec / MCP
schema reports, and what keys the discovery-service enrichment table. Moving a class to a
submodule therefore changes the tag every generator writes.

### Decision

**One class per module under `recordstream/sources/`, and the submodule path is canonical.**
`huggingface.py` / `split.py` / `range.py` / `concat.py`, plus a `base.py` holding the one helper
the three view sources share. `__init__.py` re-exports every public name so
`from recordstream.sources import DatasetSplit` is unchanged.

The alternative — pinning `__module__` back to `recordstream.sources` in `__init__.py` so no
downstream string moves — was measured and rejected. It breaks
`confluid.registry.key_for()`: `_entry_for_object` finds an entry by recomputing
`f"{cls.__module__}.{cls.__qualname__}"` and comparing against the key stored when
`@configurable` ran, so a rewritten `__module__` misses. The fallout is silent — with a namesake
registered, a pinned class dumps the ambiguous `!class:Thing()` while an unpinned twin correctly
dumps its disambiguated `!class:__main__.Thing~2()`. It also breaks `inspect.getsource`, which
searches `__init__.py` and raises `OSError: could not find class definition`.

### Consequences

- **Both spellings still resolve.** `confluid.resolve_class` falls back to
  `importlib.import_module(module_path)` + `getattr`, and the package re-exports every name, so a
  hand-written `!class:recordstream.sources.HuggingFaceSource` in an old config keeps loading.
  What *changed* is what generators WRITE, so every such string in the workspace was updated in
  the same change — including the discovery-service enrichment key, whose miss would have silently
  dropped a field alias rather than failing.
- **`__init__.py`'s `__all__` became load-bearing.** `recordstream.discovery.scan_module` filters
  members on `member.__module__ == mod_name`, so it now returns `[]` for the package. A visual
  editor's node bridge survives only through its second pass, which walks `__all__` — verified by
  running that bridge before and after and diffing the registered node keys (identical).
- **One entry point for the package, not one per submodule.** Unlike `recordstream.ops.*`, where
  each module is entry-pointed, `recordstream/sources/__init__.py` imports all four submodules, so
  importing the package registers every `@configurable`. Adding per-submodule entry points would
  only re-scan the same classes.
- **A new source is a new file.** There is no longer a "where in the file" question, and a source
  that needs a heavy import keeps it out of its siblings' import path.

### Example

```yaml
# canonical — what a generator emits, matching cls.__module__
train_set: !class:recordstream.sources.huggingface.HuggingFaceSource
  path: ylecun/mnist
  split: train

my_split: !class:recordstream.sources.split.DatasetSplit()
  source: !ref:train_set
  val_fraction: 0.1
  seed: 42
```

```python
# the import surface is the package, unchanged by the split
from recordstream.sources import ConcatSource, DatasetSplit, HuggingFaceSource, RangeSource
```

### What you may change (and where it's documented)

- **Add a source**: one new module under `recordstream/sources/`, its class re-exported from
  `__init__.py` AND listed in `__all__` — the second half is what puts it in a visual editor's
  palette, and forgetting it fails silently.
- **Share code between view sources**: `base.py`. It is private to the package; a helper a
  consumer should call belongs at the package root instead.
- **Usage** is [docs/sources.md](sources.md).

## 12. `core` and `flow` are packages too — layered by import direction (2026-08-01)

### Context

`core.py` was 713 lines holding four unrelated things: the op-family registry and the
`_apply_op` chokepoint, the `MapStyle` Protocol, the two fluent-API callable wrappers, and the
`Stream` engine. `flow.py` was 708: the step model, the document parser, the per-record kernel,
and `FlowGraph`. Both had crossed the line where a reader looking for one thing scrolls past
three others — the same threshold that made `sources.py` a package (§11).

Unlike `sources.py`, neither file is class-dominated: roughly 45% of `core.py` was free
functions. A literal one-class-per-module rule would have produced a 30-line `joint_stream.py`
and two ~35-line wrapper modules, which §5 had already considered and rejected as "structure for
structure's sake". And the split had to preserve something load-bearing: §5's whole argument is
that `core` is the BOTTOM of the op-facing layer, so a naive split risked closing the very
import cycle that record exists to prevent.

### Decision

**One module per cohesive unit, layered so imports run strictly one way.** A class gets its own
module when it dominates one (`Stream`, `FlowGraph`); otherwise the unit is the boundary.

    core/    families.py  → mapstyle.py → wrappers.py → stream.py
    flow/    steps.py     → parse.py    → execute.py  → graph.py

`core/families.py` is the bottom: the registry, the built-in families, `_apply_op`, and the
`EXPANDS` protocol — everything about applying ONE op to ONE record, importing nothing from its
siblings. `flow/execute.py` imports it directly, which is what keeps `flow` from reaching back
into `core.stream`; `core.stream` reaches `flow` only through body-local imports, exactly as
`core.py` did.

Three functions sit where their DEPENDENCY puts them rather than where their name suggests:
`ensure_record_dataset` is in `stream.py` (its whole body builds a `Stream`, and putting it in
`mapstyle.py` beside the `RecordSource` type it consumes would have made a pure type module
import the engine); `linear_steps` likewise, because it compiles an ops LIST, which is `Stream`'s
spelling of a pipeline. (A parallel route's worker runs the compiled steps it was started with:
`flow.execute._start_graph_worker`, amendment 2026-12-01.)

### Consequences

- **The canonical `!class:` path moved** — `recordstream.core.stream.Stream`,
  `recordstream.core.wrappers.FilterOp`, `recordstream.flow.graph.FlowGraph`. The package
  spelling still resolves (§11), so hand-written configs keep loading, but generators emit the
  new one, so all 64 downstream files were updated in the same change.
- **A monkeypatch must now name the module that USES a symbol, not the one that defines it.**
  This is the one behaviour change with teeth. `flow/graph.py` does
  `from recordstream.flow.execute import _result_readers`, which BINDS the name — so patching
  `recordstream.flow` (which worked when both lived in one module) silently misses. The suite
  caught it immediately; a test that had been asserting a performance property was suddenly
  asserting nothing. `recordstream/core/__init__.py` carries a note saying so.
- **`_OP_FAMILIES` is the exception, and only because it is mutable.** The registry list is
  re-exported by identity, so `core._OP_FAMILIES[:] = snapshot` still restores the real registry.
  Rebinding it (`core._OP_FAMILIES = []`) would not.
- **`core/__init__.py` re-exports PRIVATE names deliberately** (`_apply_op` and friends), marked
  `# noqa: F401`. They are the engine's internal cross-module surface — every composing op in
  `ops/` imports `_apply_op` from `recordstream.core` — so the package boundary has to carry them
  even though `__all__` (and therefore a visual editor's palette) must not.
- **`__all__` became load-bearing in both packages**, for the reason §11 gives. `core.py` had
  none at all, so `Stream` and `JointStream` reached the palette purely through
  `scan_module`'s `__module__` filter; after the split that pass returns `[]`. Verified by
  diffing the registered node keys before and after (identical).

### Example

```yaml
# canonical — what a generator emits, matching cls.__module__
train_set: !class:recordstream.core.stream.Stream()
  source: !ref:hf_train
  ops: !ref:preprocess
```

```python
# the import surface is the package, unchanged by the split
from recordstream.core import Stream, ensure_record_dataset
from recordstream.flow import FlowGraph, run_steps_multi

# ...but a test double names the USER of a symbol, not its definition:
monkeypatch.setattr(recordstream.flow.graph, "_result_readers", counting)   # ✓
monkeypatch.setattr(recordstream.flow, "_result_readers", counting)         # ✗ silently misses
```

### What you may change (and where it's documented)

- **Add an engine-constructed helper**: `core/wrappers.py` if it wraps a raw callable, else the
  module whose layer it belongs to — never a new module above `stream.py`, which would invert the
  direction the layering protects (§5).
- **Add an op family**: `register_op_family` from anywhere; `core/families.py` only holds the
  built-ins, and they register through the same public API (§1).
- **Split `flow/execute.py` further** if a third route appears — but `is_linear` must stay the
  single gate, and the routes must keep agreeing record-for-record (§3).

## 13. Dataset identity is a protocol, and a view propagates it verbatim (`recordstream.uri`, 2026-08-02)

### Context

A source knew what it read; nothing else could ask. `HuggingFaceSource` logged
`Loading mnist (train)...` and stamped `hf_path` / `hf_split` onto every record, but both are
per-record payload — a consumer wanting to answer "which data produced this?" for the RUN had to
reach into a record, or reach into the source's constructor arguments and reassemble an
identifier by hand. Every such consumer reassembled it differently, so two answers to the same
question could not be compared.

What the question needs is one string per dataset that is stable across machines and across the
wrappers a config puts in front of a source — a trainer's `train_set` is typically a stream over
a split view over the real source, and all three read the same dataset.

### Decision

**A source may expose `dataset_uri` and `dataset_url`; free functions read them, and following
wrappers happens in the functions rather than in every wrapper.**

Two properties, because they answer different questions. `dataset_uri` is the CANONICAL handle
— machine-parseable, stable, the string two runs are compared on. `dataset_url` is a link a
person can open, and `None` whenever the data has no web page. Collapsing them would force a
choice between a browsable string that lies about local data and a canonical one nobody can
click.

`dataset_uri(source)` materializes a deferred source (as `project` does), reads the property,
and — when the object has none — follows a `.source` attribute and asks again, depth-capped and
cycle-safe. Every view source in this package uses that attribute name, so all of them work with
no code of their own, and so does any third-party wrapper that follows the convention.

**A wrapper propagates the URI unchanged.** Decorating it with the slice or the split the wrapper
applies was considered and rejected: the handle identifies the *dataset*, and how much of it a
run consumed is already recorded by the wrapper's own configuration. Decorating would mean one
dataset reached two ways no longer compares equal — the single property the handle exists to
have.

A source holding SEVERAL datasets (`ConcatSource`) answers `None` rather than picking a member;
`dataset_uris` is the plural form that fans out over them.

### Consequences

- **Asking is free and never loads.** The properties read stored configuration, so a tracking
  layer can identify a dataset that the run has not touched yet — and a source that is never
  iterated still names itself.
- **A new source needs one property, not a registration.** `SupportsDatasetIdentity` is a
  `Protocol`, so a domain package opts in by defining the members.
- **A consumer derives the classification from the URI, not from the source.** The scheme is the
  kind, the path is the name, a `split` parameter is the split — so a consumer recording datasets
  needs no knowledge of any particular source type, and a new source type needs no change there.
- **The query string is sorted.** Two identically-configured sources must produce one string;
  parameter order that depended on insertion would silently break comparison.
- **`None` is an ordinary answer**, not an error: an unconfigured source, a stream over an
  in-memory list, and data with no web page all legitimately have nothing to say.

### Example

```python
from recordstream import HuggingFaceSource, Stream, dataset_uri, dataset_uris, dataset_url

source = HuggingFaceSource(path="ylecun/mnist", split="train")
source.dataset_uri   # 'hf://datasets/ylecun/mnist?split=train'
source.dataset_url   # 'https://huggingface.co/datasets/ylecun/mnist/viewer/default/train'

# a view reports the same DATASET — the slice it takes is its own configuration, not identity
dataset_uri(Stream(source=RangeSource(source=source, stop=100)))
# 'hf://datasets/ylecun/mnist?split=train'

# several datasets end to end are not one dataset
dataset_uri(ConcatSource(sources=[a, b]))    # None
dataset_uris(ConcatSource(sources=[a, b]))   # ['hf://datasets/…', 'file:///…']
```

### What you may change (and where it's documented)

- **Give a new source an identity**: add the two properties. Keep them cheap and side-effect free
  — they are asked of sources that may never be read.
- **Recognise a new wrapper shape**: `recordstream/uri.py` follows `.source`; a wrapper using a
  different attribute name implements the properties itself instead.
- **Usage** is [docs/sources.md](sources.md#identifying-a-dataset).

## 14. `Boxes` is pixel-only — the signal-domain region type moved out (2026-08-10)

### Context

The structured item was born as `Regions`, and its own docstring sanctioned TWO coordinate
systems in one field: pixel `[x0, y0, x1, y1]` rows on an image raster, or signal
`[f0, f1, t0, t1]` rows in time/frequency. Nothing on the item said which one a given
instance held — consumers disambiguated by record key and by which op produced the value.
Every mechanical consumer in this package (the detection target ops, `ResizeDetection`'s
scaling, the three geometry-desync guards, `canvas` itself — an `(H, W)` raster) assumed the
pixel reading; a `Regions` carrying signal coordinates satisfied `isinstance` checks written
for a contract it did not hold. A third convention hid inside the same type:
`connected_component_bboxes` emitted INCLUSIVE `(row_min, row_max, col_min, col_max)` bin
tuples, axis-swapped from every other producer, reconciled by a transpose at exactly one
call site.

### Decision

The item is **`Boxes`**, and it is **pixel-only**: half-open absolute-pixel
`[x0, y0, x1, y1]` rows (x rightward, y downward), `labels`/`scores`, the `(H, W)` `canvas`
frame, per-box `extras`. A domain package needing a different coordinate system registers its
OWN item through the SAME open `register_item` registry — exactly the modality-neutrality
story the item registry exists for; this engine keeps zero knowledge of it.
`connected_component_boxes` (renamed WITH its contract, so stale callers break loudly) now
emits the same half-open xyxy convention, `ConnectedComponents` fills `canvas` in (empty
masks included), and the one reconciling transpose in `masks_to_detection` is gone. There is
NO back-compat alias in either direction (the workspace rename convention): a stored
`typedrecord-v1` record carrying `__item_type__: "Regions"` fails loudly on decode and is
re-generated with a current sink.

### Consequences

- One name, one convention: `isinstance(value, Boxes)` now implies the pixel contract the
  geometry guards and detection consumers were already assuming.
- The guards correctly go SILENT for a domain package's region item — physical-unit
  coordinates are raster-independent, so "the pixels moved and the boxes did not" was a false
  alarm for them all along.
- Every `Boxes` producer emits the same row shape; the `+1`/transpose fix-ups that existed
  only to bridge `connected_component_bboxes`' divergent order are deleted rather than moved.
- Stored datasets from before the rename must be re-generated (loud `KeyError`/`TypeError` on
  decode — the established `typedrecord-v1` no-back-compat rule).

### Example

```python
from recordstream import Boxes, Mask
from recordstream.ops.numpy import ConnectedComponents

out = ConnectedComponents()({"mask": Mask(mask_2d)})
out["boxes"]            # Boxes(boxes=[(x0, y0, x1, y1), ...], canvas=mask_2d.shape)
mask_2d[y0:y1, x0:x1]   # half-open: covers the component exactly
```

### What you may change (and where it's documented)

- **Add a new pixel-box producer**: emit half-open xyxy and FILL `canvas` in (the
  metadata-on-the-value mandate); the pins live in `tests/test_typed_generic_ops.py`.
- **A new coordinate system** is a NEW registered item in the owning domain package, never a
  second meaning for `Boxes` — that is the mistake this record exists to prevent.
- **Usage** is [docs/record-model.md](record-model.md); the batch read-back is `batch_boxes`
  ([docs/kinds.md](kinds.md)).

## 15. A pipeline interface is a pass-through op, not a socket type (`RecordContract`, 2026-08-25)

### Context

A pipeline built in a visual editor (or authored as YAML) has an implicit contract with its
host: the records it delivers must carry certain entries with certain item types — a
classification consumer needs an `Image` under `image` and a `Label` under `class`. Nothing
stated that contract. A wrong graph loaded cleanly, exported cleanly, and failed only
downstream — as an empty review queue or a training run with no targets — far from the
place the mistake was made. Two alternative homes for the contract were considered: a typed
socket vocabulary in the editor (statically narrow the stream wire per record schema), and a
host-side check at apply time (peek a record after loading the document).

### Decision

The contract is an **op**: `recordstream.ops.contract.RecordContract`, a pass-through
`Record -> Record` callable that checks each record against a declared `fields` map
(record key → registered item type name, `"*"` = present with any type) and raises a
located `ContractError` on the first violation. **Position decides the role** — the first
op in a chain states what the host must feed (input contract), the last what the pipeline
guarantees (output contract) — so ONE class serves both boundaries and there is no `role`
knob. Socket-level typing was rejected because every op is a generic `Record -> Record`:
no static claim survives one op between source and boundary, so a socket schema would be
enforcement theater. A host-side-only check was rejected because it leaves the contract
invisible in the graph (nothing to see or edit) and unenforced when the exported document
runs elsewhere; as an op, the contract rides the document into every executor.

### Consequences

- The item registry is the type vocabulary (`get_item_type` / `item_type_names` — already
  documented as the enumerable socket-type vocabulary), so a domain package's registered
  item is contractable with zero core changes.
- The check runs on EVERY record (a dict lookup + `isinstance` per declared entry) — a
  violation names the exact record ordinal, not just "somewhere in the stream".
- A conversion that emits plain values (a live tensor) is expressible via `"*"` —
  presence-only, no item type demanded.
- A host that seeds a graph places a pre-configured contract node at the boundary; the
  editor's user sees the required shape before wiring the first node.

### Example

```python
from recordstream import Stream
from recordstream.ops.contract import RecordContract

stream = Stream(
    source=my_source,
    ops=[
        RecordContract(fields={"raw": "*"}, name="denoise input"),        # first = input contract
        wrap_raw_as_image,
        RecordContract(fields={"image": "Image"}, name="denoise output"),  # last = output guarantee
    ],
)
# a record without "raw" fails AT THE INPUT boundary:
# ContractError: denoise input: record #0 has no entry 'raw' (expected *); present: class[Label]
```

### What you may change (and where it's documented)

- **Add checks** (shape, dtype, value range) as new declared parameters on the op — never a
  second contract class per task.
- **Do not add a `role` parameter**: position already is the role, and a role knob would let
  a graph state one and mean the other.
- **Usage** is the README ("Stating a pipeline's interface"); pins live in
  `tests/test_contract.py` (incl. the input+output dual-position group).

## 16. An op declares its interface, and a chain is checked before it runs (`check_chain`, 2026-09-05)

**Context.** Record 15 put a pipeline's interface on the canvas as a pass-through op: you PLACE a
`RecordContract` at a boundary and it asserts. That answers *"what must reach here?"* and it is the
right shape for a boundary — but it does not answer *"does this chain hold together?"*, and that is
the question a chain of a dozen small ops actually raises.

The failure is silent, which is what makes it worth machinery. An op that reads a record entry an
earlier op was supposed to write does not raise: the key is simply absent, so the op returns the
record unchanged and the pipeline produces an empty result. In a consuming workspace that surfaces
as a blank pane with no error anywhere — the reader has nothing to go on, and the boundary contract
is no help, because the record crossing the boundary is fine.

**Decision.** An op MAY declare its interface as class attributes, and `check_chain(ops)` reads them
off the op list once, before the first record:

* `consumes` / `produces` — `{record key: registered item type}`, the SAME vocabulary
  `RecordContract.fields` uses, `"*"` for "present, any type";
* `reports` — the op's key in an analysis report (`""` marks a transform rather than an analysis);
* `flags` — the boolean findings it raises, with the instance parameter `requires` naming the one
  flag that gates an op.

Four things are refused, each of which would otherwise surface as an empty result: a `consumes` key
nothing earlier produces; a `requires` naming a flag no op declares, or one declared only later; two
ops declaring one flag; two ops reporting under one name.

Declaring is **opt-in**. An op with none of these attributes is checked for nothing, so every chain
written before the mechanism keeps working untouched — which also means a declaring op must not
depend on an undeclared op's output. That is a real limit, and the refusal says so: the fix is to
declare on the producer.

**Consequences.** A mis-wired chain fails at load with a located message naming the node and the key,
instead of running to completion and answering nothing. `flag_producers(ops)` is total over every
declared flag — exactly one producer per flag is what `check_chain` enforces — so "which node decided
this branch?" always has an answer, for a report and for a visual editor that wants to draw the gate
as a wire rather than a widget.

The cost is a second vocabulary beside `RecordContract`'s, describing the same kind of fact at a
different scale. They are deliberately kept in one spelling (`{key: item type}`) so a chain's boundary
contract stays computable from its ops — unsatisfied `consumes` IS the input contract, terminal
`produces` IS the output contract.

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

**What you may change.** Which failures are refused, and what a message says. What must hold: the
check is opt-in (an undeclaring op is checked for nothing), the vocabulary stays `RecordContract`'s,
a flag has exactly one producer, and the refusal is LOCATED — a reader must never have to guess
which node broke.

## 17. A file format may answer from its METADATA alone (`scan` + `scan_file`, 2026-09-10)

**Context.** The format registry asked a file exactly one question that costs anything:
`read` — decode it into a record. For the formats that pair a small metadata file with a large
data file, that is the expensive question, and it is not the one every consumer has. "Where was
each of these recordings made?", "how long is each one?", "which of them carry annotations?" are
answered entirely by the sidecar, and a consumer surveying a whole listing cannot afford a decode
per file to get there.

Measured on a real capture library: **499 ms** to open one capture against **0.03 ms** to read the
sidecar beside it. Over 1430 recordings that is twelve minutes versus half a second — the
difference between a survey that exists and one that does not.

The consumer cannot close that gap itself. It would have to know which files have sidecars, what
those sidecars are called, and how to read them — which is the format's knowledge, and the whole
reason the registry exists.

**Decision.** `FileFormat` gains an OPTIONAL capability, `scan(path) -> Record`: what this file's
metadata says, its sidecar or its header, never its payload. It returns an ordinary record with
the payload left out, so every op and graph downstream reads a scan exactly like a decode — which
is what lets a consumer run the SAME analysis chain over a survey as over a recording.
`scan_file(path, formats=None)` dispatches it: the first format claiming the path, in registry
order, with the same companion rule `ReadFile` follows.

Optional, and probed structurally — like the write capability the annotation sink dispatches. A
format that cannot answer cheaply (a raw IQ file whose samples ARE the file) simply does not
implement it.

**Consequences.** `scan_file` answers `None` — never a `read` — for a companion half, an unclaimed
file, and a claiming format with no `scan`. The absent fallback is the point: the caller asked the
cheap question because the expensive one was unaffordable at this scale, so quietly answering the
expensive one turns a survey of ten thousand files into a decode of ten thousand files. A `scan`
that RAISES is left to the caller, because whether one malformed sidecar skips or fails a survey
is the survey's decision, not the registry's. And a scanned record is honestly incomplete: its
payload is empty, so a consumer that needs samples must ask for them by name.

**Example.**

```python
from recordstream.formats import scan_file

for path in listing:                       # thousands of files
    record = scan_file(path)               # sidecar only — no payload decode
    if record is None:                     # a companion half, or a format that cannot answer
        continue
    where = record["signal"].extras.get("gps_latitude")
```

**What you may change.** Which formats implement it, and what a scanned record carries. What must
hold: `scan` never decodes a payload, the dispatcher never falls back to `read`, the companion rule
matches `ReadFile`'s, and the returned record stays an ordinary record so one chain serves both.

## 18. A view source forwards a key-restricted walk (`project_indices`, 2026-09-10)

**Context.** `projection.project(source, keys)` takes a source's own cheap walk only when the
object handed to it implements the protocol. Every view source here — `RangeSource`,
`ConcatSource`, `DatasetSplit`'s `_SplitView`, and `JointStream` — wraps a source without looking
inside a record, and none of them implemented it. So wrapping a projecting source in the thinnest
possible slice silently discarded its efficient path and fell back to reading every record whole.
Measured on a source whose records carry ~15 MB of samples, for the same records and the same
keys: 0.006 s per record straight from the source, 0.423 s through a `RangeSource` around it.

Forwarding is not simply `project(self.source, keys)`, because a view owns WHICH records and in
what ORDER, while the protocol is iterator-only — there is no "project index i". Two of the four
wrappers are a plain chain; the other two select by index, and one of those (a split) reorders.

**Decision.** `projection.project_indices(source, keys, indices)` is the shared primitive the
index wrappers call: it walks the source's own projection once, keeps the wanted positions, and
yields them in the order asked for. `ConcatSource` and `JointStream` chain `project` per part
instead — there is no index question there.

Laziness follows the ORDER, because that is the only thing that decides whether it can. Increasing
indices — a contiguous slice, an unshuffled split — stream straight through holding nothing. An
index arriving out of order is held until its turn, so a reordered view holds at most the records
between its own extremes, and what is held is a PROJECTED record: the entries asked for, never the
payload the projection exists to skip. That asymmetry is what keeps a shuffled view affordable
where materializing the source is not. The walk stops as soon as the last wanted index is
delivered, so a window at the front of a large source costs the front of it.

**Consequences.** A wrapper costs what the source under it costs — remeasured on the same corpus,
0.423 s → 0.004 s per record. A source without the protocol keeps the ordinary fallback, per part,
so nothing requires the protocol. What a `RangeSource` cannot avoid is walking the records before
`start`: it pays the projected cost for them rather than a full read, which is the honest limit of
an iterator-shaped protocol and is documented rather than hidden.

**Example.**

```python
from recordstream.projection import project
from recordstream.sources.range import RangeSource

# the SOURCE's own project() runs; the window is sliced out of it
list(project(RangeSource(source=indexable, start=1, stop=4), ("class",)))
# [{'class': 1}, {'class': 2}, {'class': 3}]
```

**What you may change.** Which wrappers forward, how much a reordered view is willing to hold.
What must hold: a view yields its own records in its own order, it never makes a key-restricted
walk more expensive than the source's, a source without the protocol still works, and the walk
stops at the last index it needs.

## 19. A chain that reads files can answer from metadata, verified per record (`for_projection`, 2026-09-10)

**Context.** `Stream.project` forwards to its source only when `ops` is empty — correctly, since
an op may consume the entry another produces. But the shape a file-reading workspace actually
uses is `FilesSource → ReadFile → RenameField`, and there the chain *is* the cost: measured over
a 1430-recording capture library, a filter term costing 143.5 ms per record decoded, where the
sidecar beside each file answers the same question in 0.37 ms. The cheap machinery already
existed (`scan` / `scan_file`, §17); the projection could not reach it.

Two things stood in the way, and both were found by measuring rather than reasoning.

An op cannot know which keys are wanted — that is the caller's question — so it cannot decide
whether a cheap answer suffices. And a scan is not simply "the record minus the payload": both
shipped formats *keep* the payload's entry with an empty array, because the rate, the centre and
the position live on that item and a survey needs them. Measured, `scan` reports 0 samples where
`read` reports 1,000,001 and 100,000,000 — so a filter about the samples would have been answered
from an empty capture, confidently and wrongly.

**Decision.** An op may offer a cheaper variant of ITSELF (`for_projection()`); the stream runs
that chain and verifies the result per record, re-running the real chain when it falls short.
The verification is `formats.answers`, which counts a placeholder as an absence — and a format
states which entries it stands in for (`scan_stands_in`), which `scan_answered` marks.

Three details are load-bearing, each of them a measured failure first:

- The placeholder is **marked, not removed**. Removing it broke the next op outright
  (`RenameField: unknown key 'signal'`), because a chain is written against the record a full
  read produces.
- The marker rides the **value**, not the key. The same chain renames that entry two steps
  later, so a caller checking a name would be checking the wrong one.
- A cheap chain that **raises** is the same verdict as one that falls short. An op reaching for
  something the cheap step could not supply is expected, not exceptional; its answer is the real
  chain's.

**Consequences.** Measured end to end on that library, one filter term: 3.4 min → 0.5 s, with 41
records falling back because they carry no annotations at all — the cheap answer is right about
them, and "did you get what you asked for?" cannot tell *absent* from *not read*. That is the
price of a rule with no promises in it, and it is per record rather than per walk. The cheap path
is refused where the stream would not run sequentially (workers, a chunk size, a stream-level
op): each would have to be re-derived to stay faithful, and the measured case needs none of them.

**Example.**

```python
stream = Stream(source=FilesSource(root=captures, pattern="*/*.json"),
                ops=[ReadFile(), RenameField(src="signal", dst="input")])

list(project(stream, ("regions",)))   # sidecars only — no capture decoded
list(project(stream, ("input",)))     # every capture read; the marker said the scan could not
```

**What you may change.** Which ops offer a cheap variant, what a format stands in for, when the
cheap path is refused. What must hold: a placeholder is marked on the value and counts as an
absence, a record the cheap chain drops is not re-run (dropping is a decision about the file, not
the keys), and a cheap chain that cannot finish yields to the real one instead of to an error.

### Amendment: a source offers a cheap twin, a stand-in may say what it knows, and full reads have a budget (recorded 2026-12-04)

**Context.** A `Stream` with ops never reached its source's own `project`, so a question an archive's index could
answer (which capture a window comes from) read every record whole. A record that has no such entry at all was read
in full only to learn so. A `RecordContract` at the end of a chain refused a stand-in, which sent every record back
to a full read. And a caller that must answer at once (a page being drawn) had no way to bound how many records a
walk reads in full where the cheap answer falls short.

**Decision.**

- An INDEXABLE source may offer `for_projection()` as an op does: a twin of the same records, in the same order and
  of the same count, with `STAND_IN` where the payload would be. `Stream.project` runs the cheap chain over the twin
  and reads a record whose answer falls short as `source[i]` — never by walking the source. A twin of another
  length is not used.
- A stand-in may carry what the twin knows of the value (`StandIn(samplerate=…)`, an archive index's sample rate)
  and is still never an answer.
- An entry the full record does NOT carry is `ABSENT` in the twin: an answer, left out of the record the walk
  yields. A missing key is not that answer — it sends the record to a full read.
- `RecordContract.for_projection()` hands the walk the same check with a stand-in and `ABSENT` let through, and
  nothing else: a missing entry and a wrong type are still refused, and the contract of a full read is unchanged.
- `projection.full_read_budget(n)` lets the walks in its block read at most `n` records in full; the cheap walk's
  fallback spends it (`spend_full_read`), a cheap answer spends nothing, a nested block keeps its own count, and
  past it the walk raises `FullReadsExceeded`.

**Consequences.** A source's index answers through the ops after it. A caller that must answer at once walks under
a budget and hands a spent one to a background run.

**Example.**

```python
with full_read_budget(20):
    rates = list(project(stream, ("samplerate",)))   # the twin answers; at most 20 records read in full
```

**What you may change.** Which sources offer a twin, what a stand-in carries. Not a twin of another order or count,
not a stand-in counted as an answer, and not a missing key read as "absent". Pins:
`tests/test_projection.py::TestASourceCanOfferACheapTwin`, `::TestAFullReadBudget`.

## 20. `ToTensor` converts; the channel layout, the value range and the element type are ops of their own (2026-09-27)

**Context.** `ToTensor` used to do four jobs: transpose to CHW, turn an array into a tensor, force
a channel layout (`mode`), and rescale (`normalize`, on by default). The rescale could not know the
input's range, so it guessed: `uint8` ÷ 255, and any other value whose maximum was above 1 also
÷ 255. The guess is wrong for data that is already scaled — an ImageNet-standardized image
(`-2.12 .. 2.64`) came out `-0.008 .. 0.010`, a linear-power spectrogram (`0.001 .. 800`) came out
`0 .. 3.14`, and nothing raised. The workspace's own configs had learned to write
`normalize: false` after a standardization, which is the symptom of a default that is wrong.

**Decision.** `ToTensor` converts an array to a CHW tensor of the same element type and nothing
else. Each value change is a separately named, separately placed op, run on numpy before it:
`ConvertMode` (channel layout, through PIL), `Scale` (value range, `[source_min, source_max]` →
`[target_min, target_max]`) and `ToType` (element type, values unchanged). Each refuses what it
cannot do honestly instead of guessing: `Scale` with a blank bound on a float (a float has no full
range), `ToType` complex → real and values an integer type cannot hold, `ConvertMode` anything but
`uint8`.

Two choices inside that are deliberate:

- **A blank `field` means every `Image` and nothing else.** A `Mask` beside it holds class ids;
  scaling one turns every id into a fraction and a later integer cast turns them all into zero,
  silently. Reaching a mask, a spectrogram or a signal's payload takes an explicit `field`.
- **`Scale`'s blank source range is the integer TYPE's range**, not the data's. The data's own
  min/max would change the brightness per image — a different normalization for every record.
  The cost is the con case: a 12-bit sensor stored as `uint16` must name `source_max: 4095`.

**Consequences.** A chain now says what it does to its values in its own ops list, the same
spelling for torch and channels-last engines (a Keras chain omits `ToTensor` and keeps `Scale`,
where it used to lose the rescale along with the transpose). A chain that relied on the old
default gets a `uint8` tensor, which a model refuses loudly (measured on a `Conv2d`: `Input type (unsigned char) and bias type (float) should be the same`) rather
than training on wrong values. A saved canvas holding a `ToTensor` node loses its first two widgets
(`normalize`, `mode`), so its remaining widget values read shifted; no shipped canvas holds one.

**Example.**

```yaml
ops:
  - !class:recordstream.ops.image.ConvertMode {mode: RGB}   # RGBA / grayscale rows -> 3 channels
  - !class:recordstream.ops.numpy.Scale {}                  # uint8 0..255 -> float32 0..1
  - !class:recordstream.ops.torch.ToTensor {}               # HWC -> CHW, nothing else
```

**What you may change.** The element types `ToType` offers, the modes `ConvertMode` offers, new
value ops of the same shape. What must hold: `ToTensor` changes no value, and no op guesses an
input's range from its values.

## 21. An algorithm declares its params, inputs and outputs; the op is derived (`Algorithm`, 2026-09-27)

**Context.** An op that reads named record entries and writes named entries (a measurement, a
filter, a type-changing conversion) had to say the same thing up to five times: a constructor
parameter per slot to name its entry (`field`, `<input>_field`, `output`), a `resolve_item` call per
input, a hand-kept `consumes` / `produces` for the chain checker (§16), a private `_last_*` field
behind a confluid `@output` property so a later step could read the value, and finally the
computation. Nothing checked that the copies agreed. Measured on a consumer's hand-written
noise-floor op: 34 lines of code, of which the computation was 8. The same op rewritten as an
algorithm is 10 lines and gives the same number (`-100.0449` dB on the same spectrogram, 14.81 ms
against 14.87 ms per record; 2.6 µs of added cost per record with the computation removed).

The second pressure came from tools. A generated per-node tool (an LLM re-running one node with new
settings) needs three lists: the settings it may change, the entries the node reads, and what it
returns. Before this record, only the first was derivable from the class.

**Decision.** An `Algorithm` subclass declares three kinds of slot as class attributes and writes
`compute()`:

* `name: type = Param(default=..., doc=...)` is a setting. The base generates a keyword-only
  constructor from the params, plus `keys`, with a real `__signature__`, annotations and an `Args:`
  docstring. `to_pydantic`, `parse_param_docs`, `dump` and confluid's validation therefore see an
  ordinary constructor, and confluid needed no change.
* `name: type = Input(doc=...)` is read from the record entry `name`.
* `name: type = Output(doc=..., replaces=...)` is written to the record entry `name`, or back into
  the entry an input was read from. The base installs one read-only confluid `@output` property per
  output, holding the last computed value, so `bind: step.name` works unchanged.

`compute()` reads params and inputs as `self.<name>` and returns every output by name. The base
provides `run(**inputs)` (standalone), `__call__(record)` (the op), `consumes` / `produces` (derived,
following `keys` and `replaces`) and `algorithm_spec()`.

Alternatives rejected, each measured or shown on a concrete case:

* **Decorators (`@param`, `@input`).** Python only allows decorators on functions and classes, not on
  attributes.
* **Annotation markers (`percentile: Param[float] = 25.0`).** They read well, but a type checker
  cannot tell from an annotation that an input is not a constructor argument. With
  `dataclass_transform`, mypy demanded `spectrogram` and `noise_floor_db` as arguments and refused
  the correct call `NoiseFloor(percentile=30.0)`; without it, mypy checks no call at all. Field
  specifiers carry `init: Literal[False]`, and mypy then reports exactly the typo, the wrong type,
  and an input passed to the constructor.
* **`compute()` assigning outputs (`self.background = ...`).** An output would need a setter, and
  confluid treats a settable property as a configuration knob, so every output would appear as a
  setting in every form and schema.
* **One `<slot>_field` parameter per slot** (the earlier convention for multi-input ops). It adds one
  setting per slot to every form and tool schema. One `keys` mapping carries the same information
  and is validated against the declared slot names.
* **Finding an input by type when its entry is missing** (the "blank field = first of that type"
  rule of `resolve_item`). Existing pipelines would need no change, but which entry an op reads would
  then be decided only while it runs, and `check_chain` could no longer say before a run what a
  pipeline needs. Inputs are found by name only; a pipeline that names the entry differently says so
  once, with `keys` or a `RenameField`.
* **In-place writing configured in every YAML (`keys: {kept: boxes}`).** It works, but an op whose job
  is to replace what it read would, whenever one config forgot the line, quietly add a second entry
  next to the original. `Output(replaces="boxes")` declares it once, in the class.

**Consequences.** The "type-changing op" shape of §1 (subclass `Transform`, override `__call__`) is
superseded for new ops: reading named entries and writing named entries is an algorithm. `Transform`
with kernels stays for "every value of a type" ops, and library transforms still run as they are.
Existing hand-written ops keep working and migrate one at a time. `run()` puts the inputs on a
shallow copy of the object, so the configured instance never holds a record's arrays, and the op
pickles into spawn workers like any other object. The generated constructor is regenerated only for
the first algorithm class and for a subclass that adds a param. Regenerating it otherwise would
discard the validation wrapper confluid's `@configurable` put on the parent's constructor.

Two limits are accepted. The word "input" means two things: confluid's `input_specs()` lists
**constructor** arguments (for an algorithm, the params and `keys`), while an algorithm's record
inputs come from `algorithm_spec()`. And `keys` is declared to the type checker under
`TYPE_CHECKING` on `Algorithm`, which sits below a private decorated base class, because a type
checker collects fields only from classes derived from the decorated one.

**Example.**

```python
class BackgroundLevel(Algorithm):
    percentile: float = Param(default=25.0, doc="Percentile rank across the per-row medians.")
    image: Image = Input(doc="The image to read.")
    background: float = Output(doc="The background level.")

    def compute(self):
        per_row = np.median(np.asarray(self.image, dtype=np.float64), axis=1)
        return {"background": float(np.percentile(per_row, self.percentile))}

BackgroundLevel(percentile=30.0).run(image=image)           # {'background': 10.0}
BackgroundLevel(keys={"image": "photo"})({"photo": image})  # {'photo': ..., 'background': 10.0}
BackgroundLevel().consumes                                   # {'image': 'Image'}
```

**What you may change.** New slot options (a per-slot `doc` format, a unit), more derived views of
the declarations (a generated tool description), better messages. What must hold: the author never
touches a record; every tool-facing view is derived from the three declarations, never declared a
second time; outputs stay read-only; inputs are found by name only; `compute()` returns every output.
Usage: [algorithm.md](algorithm.md).

## 22. One record through the kernel, probed: `Tracer` (2026-09-28)

**Context.** A graph debugger, a per-node tool an LLM calls with new settings, and a test that pins a
pipeline node by node all ask the same three things of a graph: what did each node receive and
produce for THIS record, where does it stop when asked to, and what changes downstream when one
node's parameter changes. The engine offered none of it: `Stream` and `FlowGraph` yield the final
record, and the kernel (`flow/execute.py`) frees each step's result after its last read. The obvious
build — a debugging executor that walks the steps itself — would restate the kernel's rules (a fan-out
read copies and a last read moves; `bind:` sets a step's parameters before it runs; a 1→N step forks
the remaining subgraph) and drift from them, which is what the lowering pass deleted in §3 did.

**Decision.** `recordstream.flow.Tracer` wraps every node's op in a probe and hands the wrapped step
list to the SAME kernel (`run_steps_multi`, `_run_from`). The probe forwards everything the kernel
touches on an op — `setattr` for `bind:`, `getattr` for a `step.attr` output and for `EXPANDS` — and
records around `_apply_op`: the input, the output, the wall time, the parameters the node ran with,
the values `bind:` set. A breakpoint is an exception the probe raises after recording the node's
input; `step()`, `resume()` and `rerun_from()` re-enter the kernel at that node with the step
environment rebuilt from the recorded outputs (copies, because the kernel moves a last read and the
node may edit what it gets). Three rules, each measured:

* **Snapshots are references.** One 1024x1024 float32 record through four nodes retains 5 MiB by
  reference and 37 MiB deep-copied; over 200 records of 64x64 through four ops a plain run costs
  0.103 ms per record, a traced one 0.161 ms (0.027 ms of it the static check), deep copies 0.216 ms.
  An op that edits its record in place makes a reference snapshot lie, so the trace flags it
  (`in_place`) by comparing the record's entries before and after the call by identity, and
  `copy_snapshots=True` exists for such chains.
* **A rerun goes through the constructor, from the node's CURRENT values.**
  `type(op)(**{**current, **params})`, with `current` read off the live op per constructor parameter
  (`confluid.input_specs`). The constructor is where confluid validates, so
  `rerun_from("floor", percentile=150.0)` is refused with `ValidationError: percentile Input should be
  less than or equal to 100` and the trace is untouched. Setting the attribute directly bypasses that
  validation and poisons the live op; rebuilding from the kwargs captured at construction drops what
  the host set afterwards (a viewer writes its window into an op by `setattr`) — measured both ways.
* **The static check carries flags across nodes and is graph-aware.** Each node is checked with
  `check_chain` (§16) over the nodes whose RECORDS reach it — its `from:` line plus `merge_from:`, in
  schedule order — and itself. `check_chain([Decode(requires="bright")], provided=…)` on its own
  refuses the gate (`Decode is gated on the flag 'bright', which no node before it raises`); over the
  lineage `[BackgroundLevel, Classify, Decode]` the gate sees the flag, and a fork's sibling branch —
  whose entries and flags never arrive — does not count. A `bind:` reference is not lineage: it hands
  one value to a parameter, not a record. A refusal is raised before any node runs, located as
  `where:node: <message>`.

**Consequences.** The tracer imports four private kernel names (`_apply_op`, `_result_readers`,
`_run_from`, `_op_expands`) — the internal cross-module surface `flow/__init__.py` already declares —
and nothing from any front end, so it lives in `recordstream/flow/trace.py`; a page or a tool server
is a thin JSON adapter over `to_dict()`. `check_chain` reads a declaration as `{entry: type}` and
takes a `Transform`'s tuple of classes for entry names (root backlog), so an op declaring types only
is never handed to it: its verdict is `unverifiable`, every node after it is checked on incomplete
knowledge (`complete: false`) and a refusal there is reported, not raised. Two accepted limits: a 1→N
expanding node's trace keeps only its last branch (a rerun below it is refused), and a
`bind:`/`merge_from:` failure raised by the kernel before the op is called is not attributed to a node.

**Amendment 2026-11-25 — an entry as a picture.** A summary says that a node ran, not what it made: on a spectrogram
pipeline every row read `float32, 819 x 15624` and nothing showed whether the bursts were there. A summary now marks an
entry that is a raster — an image, a mask, a 2-D array of numbers — with `picture: true`, and
`Tracer.picture(node, entry, side="output", width=None)` answers it as PNG bytes: an image as it is, a mask black and
white, numbers grey from their lowest to their highest finite value, scaled down to `width` (never up), with every
`Boxes` of the same snapshot outlined when its `canvas` is the raster's own frame. The pixels are
`ops.image.value_to_image`'s (`recordstream.flow.picture` adds the question, the width, the boxes and the PNG), so a
picture and every other preview agree. Measured on that pipeline: 16 to 55 ms for a picture 1200 pixels wide of an
819 x 15624 array. Rejected: a renderer in the front end (it would import numpy and Pillow and restate the quantizer);
a picture inside `to_dict()` (megabytes in every answer, for entries nobody looks at). A tensor and a signal have no
picture yet.

**Example.**

```python
tracer = Tracer(FlowGraph.from_yaml("detector.yaml"), where="detector.yaml")
tracer.run(seed)
tracer.rerun_from("floor", percentile=75.0)
tracer.generations                       # {'spec': 0, 'mag': 0, 'floor': 1, 'level': 1, 'gated': 1, 'boxes': 1}
tracer.to_dict()["nodes"][4]["bound"]    # {'low_level': 2.97} — re-bound from the recomputed floor
tracer.run(seed, until="gated").statuses
# {'spec': 'ok', 'mag': 'ok', 'floor': 'ok', 'level': 'ok', 'gated': 'paused', 'boxes': 'not reached'}
```

**What you may change.** What a summary carries, more report columns, a richer verdict vocabulary,
where a breakpoint may sit. What must hold: the run stays the kernel's run (no second executor); a
probe stays transparent to everything the kernel does to an op; snapshots stay references unless
asked; a rerun rebuilds through the constructor from the live values; a refused value or a refused
check leaves the trace as it was. Usage: [trace.md](trace.md).

## 23. A subgraph is an op (2026-09-29)

**Context.** A graph that grows past a dozen steps wants a group of them folded into one step — a
"preparation" block shown as one node, opened when needed, reused in a second place. The flow
grammar has no such spelling, and three ways of writing one were measured against each other in the
same file (a grey → scale block ahead of a threshold, on an image whose right answer is a mask with
mean `0.2855`):

* **YAML anchors merged into `flow:`** (`subgraphs: {prep: &prep {…}}`, then `flow: {<<: *prep, …}`).
  Runs, but YAML merge puts the merged keys FIRST: a block merged after an outer step still ran before
  it (`[('twice', …), ('frac', …)]` for a document that wrote `frac` first), so an inner step reading
  an entry the outer step writes could not be written at all; a second `<<:` in the same mapping
  vanished without a word; an outer step with an inner step's name silently REPLACED it (the run then
  died in the wrong op: `ConnectedComponents expects a 2-D mask; got shape (120, 160, 3)`); and a gate
  inside a merged block read a flag the outer step had not raised yet (`gated_ran False`, silently).
* **A named definition used by reference** (`subgraphs: {prep: !class:… {…}}`, then
  `op: !ref:subgraphs.prep`). Every use is ONE object: after a run the first use's `@output` read
  `0.7145` — the second use's value — instead of its own `0.2855`, and a setting written on one use
  (`!ref:thr {low_level: 0.2}`) changed the other; written on a dotted target it vanished. The inside
  was one opaque node.
* **An op whose body is a flow, written inline in the step that uses it.** Runs (`0.2855`), keeps
  document order, names are scoped, each use is its own object.

**Decision.** `recordstream.flow.subgraph.Subgraph(steps, result)` is an ordinary
`@configurable(category="op", group="compose")` class — no new YAML syntax, no confluid change. Its
`steps` are the flow grammar and its `__call__` hands them to the SAME kernel (`run_steps`, with the
reader accounting cached): there is no second executor, and no lowering of the inside into the outer
step list (the §3 mistake in another shape). Five rules, each from a measured break:

* **`result`, never `outputs`**: confluid broadcasts a document's top-level `outputs:` into a
  constructor parameter of that name — the outer flow's `outputs: boxes` overwrote it and the run
  failed with `flow: outputs 'boxes' does not name a step`.
* **Declarations are derived.** `consumes` / `produces` come from the inner ops (by entry name when
  every inner op declares names, as a tuple of types otherwise), and so do `flags` — without derived flags a
  graph that runs correctly was refused: `Gated is gated on the flag 'bright',
  which no node before it raises`. `produces` and `flags` describe the record the subgraph RETURNS:
  only the inner steps on the `from:` / `merge_from:` lineage of `result` count (amended 2026-09-29 —
  measured, a `result` naming an earlier step or a sibling branch still declared the other branch's
  entry and flag, so `check_chain` passed a need that failed at the first record and a gate that ran
  without its flag; the same steps written flat were refused). `check_chain` gained `raised` (flags raised before a chain starts)
  so the inside is checked knowing the flags the outer steps raised.
* **Refused before the first record.** `parse_flow` opens a subgraph right after building it (by duck
  typing, `FLOW_SUBGRAPH` — `subgraph.py` imports `parse.py`), and a `Stream` opens one when it
  compiles its ops, so a `result:` naming no inner step, an expanding inner op, an inner reference to a
  step outside, or a `from:` written inside an inner op's `!class:` marker (measured silently wrong:
  mask mean `0.0`) is refused naming the outer step and its line — before, some of these failed at the
  first record with no line, and the outside→inside `bind:` passed the static check and died at run.
* **A value inside is not read from outside.** An outer `bind: {value: measure.level}` reaching a step
  inside `measure` is refused; the fix is to move the step out.
* **Inner nodes are named `prep/grey`.** A tracer lists them after their subgraph step (a child tracer
  per subgraph step, on the same kernel — `run(until="prep/scaled")` pauses inside it), and a step
  name may therefore not contain `/`, as `.` was already reserved for `step.attr`.

**Consequences.** Reuse is by copy — a copied block, a steps file kept as a template and inserted as
a copy, or one steps file named by `steps: {include: prep.steps.yaml}` in each use (each use gets its
own op objects, measured) — and never by sharing one object. A `bind:` mapping written inside an
inner op's marker cannot be refused: confluid reads a mapping under a marker as addressed
configuration and leaves no trace of it on the built op. A `recordstream.Pipeline` step stays one
opaque node to the tracer. The subgraph's derived `consumes` takes "earlier" as document order, so a
sibling branch's product counts as available there (every inner step runs, so its needs count); the
tracer's descent checks each inner node on its own lineage and is exact. A refusal in a nested subgraph
points at the marker of the subgraph that refuses: the parser reads the nested markers' locations
before confluid builds them and keeps each on the built subgraph.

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

**What you may change.** More derived declarations (`reports`), what the refusals say, descending into
other composing ops. What must hold: the inside runs on the engine's kernel (no second executor, no
flattening), every structural refusal comes before the first record, a value inside is not read from
outside, reuse copies, and a subgraph needs no confluid change. Usage: [graph.md](graph.md#subgraphs-a-flow-used-as-one-op),
[trace.md](trace.md#inside-a-subgraph).

## 24. A generator's settings are drawn one setting at a time, with the generator as the judge (2026-10-02)

**Context.** A generator — an `Algorithm` whose settings describe one example, such as a synthetic
radio signal — produces the same record every time, so a training set needs its settings drawn anew
per record, and every draw has to be an example the generator accepts. Its settings interlock: on a
radio-cell generator a frame structure forbids data in some subframes, a bandwidth narrows the
control region, an optional sub-object inherits a parent's value until it is set. Three ways were
measured or weighed:

* **Draw every setting independently and discard what the generator refuses.** Measured on that
  generator: 145 of 400 random settings valid; of 993 drawn with one of its two frame structures, 4
  survived (840 of 1007 with the other). The kept mix is the spec conditioned on validity, which
  silently drops whatever the rules make rare — a set meant to be 40 % of one kind came out 0.4 %.
* **A sampler written per generator** that draws in dependency order. Always valid, but it restates
  the generator's rules (about 25 refusals in that one generator) in a second place that drifts,
  every generator needs its own, and a user can tune only what its author exposed.
* **A constraint solver.** The same rules rewritten in a solver's language, a heavy dependency, and
  sampling a solver's solutions evenly is a problem of its own.

**Decision.** The generator judges, one setting at a time. `recordstream.draws` holds four draws (a fifth, `Grid`, below) —
`Choice`, `Uniform`, `Span`, `Repeat` — run top to bottom by `draw_settings`; each picks from its own
distribution, but only among the values for which the setting's object, and every object above it up
to the generator, rebuild through their constructors and pass `check()`. The objects are rebuilt from
their constructor parameters read back from same-named attributes (the workspace rule that settings
stay in the signature), so any `@configurable` class works — a dataclass, an `Algorithm`, a plain
class — with no registration. Because every step keeps the whole object valid, the last one is valid:
there is no final rejection. `Choice` picks a value by weight and asks about it, a refused one dropped
and another picked (given no values: a closed `Literal`, a bool, an integer range of at most 1024);
`Uniform` tries up to 100 values from its range; `Span` measures the values a list
of integers accepts one at a time and takes a run covering a share of them (a share, because the
sensible length depends on an earlier draw — a run of 100 cannot fit a space of 50); `Repeat` grows
a list one element at a time, the element's first draw deciding whether there is room.
`recordstream.sources.draw.DrawSource` turns the draws into records: record `i` is drawn from a random
state seeded by `(seed, i)` alone and carries the drawn generator's settings file under `settings`.

**Consequences.** Measured on the radio-cell generator with its 1000 draws: 1000 valid, the frame
structures drawn 620 / 380 for an asked 60 / 40, its six bandwidths 156–176 times each, data blocks
5.2 per frame on one structure and 3.9 on the other (fewer subframes had room); 200 of 200 generated;
60 of 60 read back by an independent decoder; 5 ms per draw, 55 ms with a `Span` over 110 values,
against 22–32 ms to generate the example. The order of the draws decides what a later default
allows: with a sub-object's inherited setting drawn after its parent's, the parent's largest value
was never drawn (0 of 216); drawn before, it was (50 of 216). A rule checked only inside `compute()`
is invisible — a generator gives such rules a `check()`. A list that cannot be met raises
`DrawRefused` with the generator's own message, never an invented answer. A `Repeat` among a
`Repeat`'s `each` grows a list inside the element being added (2026-10-05): its path runs through
that element, which its first placement puts in the list. It waited for confluid to build a model
for a class that contains itself — before that, the self-referring annotation switched validation
OFF with a warning ("validation is OFF … RecursionError", measured on confluid 0.4.0, where
`Repeat(count=(-1, 2))` was then accepted). A `field` reaches into a list the settings already hold with `name[i]` — the settings of
several bursts in one record, each with its own values, are drawn this way — but only to an element
that exists: an index past the end is a spec error, not a new element, so a list's length stays the
template's or a `Repeat`'s, never a side effect of a path. A class whose constructor runs its own
`check()` declares `checked_on_construction = True` and a draw leaves out its second check
(2026-10-07): a generator whose settings object is deep down every path checked it at every
rebuild, and with an expensive check (a radio carrier's, 0.23 ms on average) the duplicates
were 7 s of a 49 s training-set build. A class without the attribute is checked after its
constructor as before; declaring it on a class whose constructor does not check would let a draw
accept a value nothing judged. A fifth draw, `Grid` (2026-10-07), draws a number among whole
multiples of a step: a value drawn from a range is fine for the generator but can be costly for what
handles it next — a sample rate of 2 389 906.5 Hz over a 100 kHz source made a resampler design a
14-million-tap filter (0.43 s a call; over 33.3 kHz 1.4 billion taps, a record that never finished),
while every rate on a 100 kHz grid needed at most 1 501 (8 records in 3.8 s). The grid is the
spec's to choose — a draw does not know what reads its value — and it is written in the units
of the setting (`step: 100kHz`), read by `parse_quantity`, which converts prefixes only. Its points
are tried without replacement in random order, so the draw is uniform over the accepted ones, and a
linear grid of a million points is never listed.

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

**What you may change.** More draws (a normal), more units `parse_quantity` reads, what the refusals say, faster
judging (checking only the objects a change reaches). What must hold: the generator is the only
judge — no rule is restated in a draw; every step keeps the object valid, so nothing is rejected at
the end; a record depends only on the seed, its index and the draws; and the settings file rides the
record. Usage: [sources.md](sources.md#drawing-a-generators-settings-drawsource).

### Amendment: a Choice asks about the value it picks, and a check remembers its answers (2026-10-08)

**Context.** Choosing the settings was the largest single part of a generated radio record: 19 % of
8 records' 44.5 s. A check was not slow (0.10-0.17 ms), but one record asked about 6 900 of them, for
two reasons: a `Choice` built and checked the object for EVERY value before picking one (one offset
draw checked 547 values to keep one), and a third of the questions had been answered already — the
same settings judged again, mostly a `Choice` re-checking the value already set.

**Decision.** Two changes, each keeping the generator the only judge. `Choice` picks a value by
weight and asks about that one; a refused value is dropped and the pick repeated among the rest.
Each accepted value comes out with its weight's share of the accepted ones, exactly as before — only
the random numbers are spent differently, so a seed draws other (equally valid) records. And
`remembered`, a decorator a generator puts on its check: the question is every setting, exactly
(dataclass fields recursively, arrays by their bytes, a number with its type), plus the method's
arguments; the answer the return value or the refusal, raised again as a fresh copy. `ignore` leaves
out settings a part of a check never reads, so a part that does not look at a list the draws keep
changing is asked once for every version of the list. Rejected: a cache keyed by object identity
(settings are mutable dataclasses — a slot set in place would keep a stale verdict) and a cheaper
partial re-check in the draws (it would restate which rules a setting touches — a second judge).

**Consequences.** Measured on 8 generated cellular records: 74 066 rebuilt objects became 23 498 with
the pick, and the records' time 45.1 s → 37.9 s with both (two runs each).
Remembering changes no record (compared byte for byte, with and without); the pick changes every
drawn record, with the same odds (the share of a rare setting over 384 drawn carriers: 5.2 % before,
5.5 % after). A test that pinned what one seed happens to draw is measured again. A remembered method
that read anything but the fields — a clock, a global, an ignored setting — would answer wrongly: the
decorator states the contract, and each user pins it (a check run with and without memory gives the
same records; an ignored setting replaced by one that fails on any read).

**Example.**

```python
from recordstream.draws import Choice, draw_settings, remembered, remembering

draw_settings(road, [Choice(field="width", values=[2, 4], weights=[1, 3])], random.Random(0))
# picks 4 three times in four, 2 once — asking the generator about the value picked only

with remembering(False):          # every question asked again: the same records, slower
    drawn = draw_settings(road, draws, random.Random(7))
```

**What you may change.** The memory's size (`REMEMBERED`), what has a fingerprint (more value types),
the refusal wording. What must hold: a remembered answer is the answer the method gives — the records
are the same with and without memory; a `Choice`'s odds are each accepted value's weight share.

### Amendment: the settings file names its classes by path (2026-10-12)

**Context.** The settings file was `confluid.dump(settings)`, which names a registered class by its registry key:
the bare name while no other class has it. That is a statement about the process that WROTE the file. A
generator's settings written with one package installed stopped loading once a second package with a class of the
same name was (`'Road' is registered by 2 classes, so a bare lookup cannot choose between them`), and a file read in
a fresh process failed on the first class nothing had imported yet.

**Decision.** `DrawSource` writes `confluid.dump(settings, qualified=True)`: every class by its importable dotted
path, which resolves whatever else is registered and imports its own module. confluid keeps the registry key where
the path imports nothing (a class of the running script, `__main__`; a class built inside a function).

**Consequences.** A settings file reloads in any process that has the packages installed. It is longer (a module
path per class) and no longer equals `confluid.dump(settings)`; it equals the qualified dump. Files written before
keep their bare names and load only where those names are still unique.

**Example.**

```python
record = source[0]
record["settings"].splitlines()[0]          # '_target_: traffic.Traffic' (the class in module traffic)
confluid.load(record["settings"])           # the same generator, whatever else is registered
```

**What you may change.** Nothing about the spelling without a reload test beside a namesake
(`tests/test_draw_source.py::test_the_settings_file_reloads_beside_another_class_of_the_same_name`): a shorter name
that holds only in the writing process brings the defect back.

## 25. Discovery categories name a class's role (2026-10-02)

**Context.** Every `@configurable` class lands in the confluid registry, and a front end that
offers classes to a person — a visual editor's node palette, a discovery service's slot picker, a
form generator — asks for one kind at a time: `list_classes(category="source")`. So `category=`
decides where a class can be found. Three cases are easy to get wrong. `Stream` yields records and
has `__len__`, so it looks like a dataset — but it is the thing that composes a dataset with ops.
`DatasetSplit` wraps another source, so it looks like an engine — but a person wiring a
`source:` slot looks for it among the sources. And some classes are meant to be wired by a YAML
document but never dragged onto a canvas: a label map, a storage reader, a wrapper around a raw
Python callable.

**Decision.** A category names the role a class plays in a pipeline, not what it resembles.

| category | role | classes |
|---|---|---|
| `engine` | composes sources and ops | `Stream`, `JointStream`, `FlowGraph` |
| `source` | yields records, a view of other sources included | `HuggingFaceSource`, `FilesSource`, `GroupedFilesSource`, `GroupedSource`, `DrawSource`, `DatasetSplit`, `RangeSource`, `ConcatSource`, `MetadataFilterSource` |
| `op` | `Record -> Optional[Record]` | every op meant to be a node |
| `sink` | writes records at the end of a processing run | `HDF5Sink`, `ZarrGroupSink`, `ZarrBatchSink`, `DirectorySink`, `GroupedFilesSink`, `GroupsFileSink` |
| `value` | produces a value with no record involved | `ClassNamesOutput`, `ClassNamesScan`, `RandomNumber` |
| `contract` | states what a whole graph takes and delivers | `GraphContract` |
| `view` | draws one entry of a record as a payload (§42) | `ImageView` |

A class wired only by a document carries NO category: `FilterOp` / `WrappedOp` (they hold a raw
callable no canvas can supply, §5), `LabelMap`, the storage sources, the draws, `RecordSequence`
(§10). Front ends offer a positive allowlist of categories, so "no category" means "in no palette"
while the class still loads from YAML. An op also carries `group=`, which is presentation only:
the folder it is listed under (`numpy`, `image`, `torch`, `structure`, `compose`, `formats`,
`contract`, `sink`, `debug`).

**Consequences.**

- Applying ops is what makes a class an engine. A view source stays a source, so it is offered
  wherever a source is.
- An op without `category="op"` disappears from every palette without an error: an allowlist
  cannot tell "forgot" from "meant". `tests/test_categories.py` pins the tags so a dropped or
  renamed tag fails there instead of emptying a picker.
- `RecordSinkOp`, which writes through a `DataSink` in the middle of a chain, is an `op` in group
  `sink`, not a `sink`. A predictions sink is neither: its `write(prediction, metadata)` is not
  `DataSink.write(record)` (§8b, the model boundary).
- A package `__init__` lists its classes in `__all__`, because a module scan filters on
  `__module__` and finds nothing in a package (§11, §12).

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
registry.list_classes(category="value")       # {'ClassNamesOutput', 'ClassNamesScan', 'RandomNumber'}
```

**What you may change.** Add or rename groups freely. Add a category only for a genuinely new
role, together with the front ends' allowlist and the pins. What must hold: a category names a
role, every node-facing op carries `op`, and a class wired only by a document carries none.

## 26. A graph root's record entry is wired by the key it is read from (2026-10-04)

**Context.** A graph root (`GraphContract`) declares the records it delivers by the HOST's names —
`records: {input: Image, target: Label}` — because the host reads one shape whatever dataset is wired
in. A source writes its own keys: a HuggingFace source writes `image` and `class`. Measured on a
classification root fed by MNIST: every record refused, `classification source: record #0 has no
entry 'input' (expected Image); present: image[Image], class[Label], hf_path[Label], hf_split[Label]`.
The person had to know both spellings and place two rename steps, which nothing on the canvas
suggested. Three ways were weighed:

* **Match by type.** The root needs an Image and a Label; take the record's Image and its Label. MNIST's
  records carry THREE Labels (`class`, `hf_path`, `hf_split`), so type alone picks wrongly or must ask.
* **Rename steps the person places** (`RenameField image → input`). Works today; it is exactly what
  the person could not discover.
* **The person wires the entry.** The root's entries are inputs on the canvas, a source's declared
  entries (`produces`) are outputs, and the wire is saved as the key: `delivered: {input: image}`.

**Decision.** The third. `delivered` already holds what the drawing wired into the root, so a wired
record entry joins it as a plain word — the key it is read from. `stream()` puts one step of its own
before the `RecordContract` it appends (`WiredEntries`): it checks each wired entry under its key and
hands the record on with it under the root's name. `RecordContract` gained no setting — measured with a
first version that gave it an `entries` setting: every pane's boundary card grew a field nobody sets, a
shipped canvas went stale and a settings form counted 15 fields instead of 14. `WiredEntries` is
`@configurable` WITHOUT a category: no palette offers it, but a host that SAVES the stream a root hands
on (a workspace file dumps the stream it lists) gets it back — measured 2026-10-05 with a plain class:
`dump: … has no reconstructible document spelling` on save, then `Failed to construct … missing 3
required positional arguments` when the saved workspace was opened again. An entry nothing is wired into is read under its own name,
so a chain that already writes `input` needs no wire. A source declares the entries every record
carries with the same `produces` an op uses — the SOURCE API: a property answered from the source's
current settings, so the outputs an editor draws follow the dataset (`HuggingFaceSource.produces` reads
the dataset's description, never a row, and remembers it per process: measured 1.5–4 s the first time,
0 ms after). The image and the label keep the keys `image` and `class` whatever the dataset calls its
columns: the source's two settings already say which column is which, so every consumer reading
`image` / `class` works on any dataset unchanged. Naming them after the columns was weighed and
dropped (2026-10-04): each training config would have had to repeat the column names.

**Consequences.** The rename is one place (the boundary) and the drawing says it. The record leaving
the boundary is a new dict whenever an entry is wired; with none, no step is added and the record
object passes through unchanged as before. Because a `delivered:` key is broadcast by confluid into a
sibling that takes a parameter of that name, a record entry gets the output slots' refusal (an entry
named like a parameter of a delivered object), and an entry may not share a name with an output.
Only declared entries can be wired; a source that declares nothing still works through the
unwired, own-name path.

**Example.**

```python
contract = GraphContract(
    name="classification source",
    outputs={"stream": "Stream", "classes": "List[str]"},
    records={"input": "Image", "target": "Label"},
    delivered={"stream": Stream(source=records), "classes": ["cat", "dog"], "input": "image", "target": "class"},
)
contract.wired_entries()          # {'input': 'image', 'target': 'class'}
next(iter(contract.stream()))     # {'input': Image, 'target': Label, …the other entries}
```

**What you may change.** What the refusals say; more sources declaring `produces`. What must hold:
the wire is saved as the key (a word, never a reference to an object), the move happens only at the
root's boundary, and an unwired entry keeps its own name. Usage:
[graph-contract.md](graph-contract.md#wiring-a-record-entry-the-roots-names-the-sources-keys).

## 27. A graph root declares the slots the host can do without apart, under `optional` (2026-10-05)

**Context.** A workspace takes records from two graphs: its source graph (a dataset) and its files
graph (the pictures a person drops). Both need a class list to annotate against. The files graph's
list lived on a loose `ClassNamesOutput` card that nothing was wired to and that shipped empty, so
dropped pictures had no list (measured: names `∅` → a dropped record's classes `[]`). Requiring a
`classes` output on the files root would make the person type the dataset's list a second time;
leaving it out of the root gives the canvas no socket to wire. The person picked: typed into the
files graph, the list is that; left unwired, dropped pictures use the source graph's (user decision
2026-10-05).

**Decision.** `GraphContract` gains `optional: {slot: kind}` beside `outputs`. `outputs` keep their
meaning — every one required, `missing()` lists the unwired ones — and an optional slot is never
missing. Wired, it gets the same checks as an output (kind, an empty typed list, a producer that
declares nothing) and `class_names` reads it the same way. The declaration refuses a slot that is
both required and optional, and runs the broadcast-collision rule over optional slots too.

**Consequences.** A reader of a root sees which slots must be wired (`outputs`) and which the host
answers itself (`optional`); an editor draws an optional socket without the required mark. The
host owns the fallback — this class says nothing about what the host does instead — so an optional
slot is only declared where a host has an answer for it.

**Example.**

```python
files = GraphContract(
    name="classification files",
    outputs={"stream": "Stream"},
    optional={"classes": "List[str]"},
    delivered={"stream": Stream(source=records)},
)
files.missing()      # []  — the class list is left to the host
files.class_names    # []  — and the host answers with its source graph's list
```

**What you may change.** The refusal wording; more optional slots, each with the host's answer
named in its docs. What must hold: `outputs` stay required, and an optional slot, once wired, is
checked exactly like an output. Usage: [graph-contract.md](graph-contract.md#a-slot-the-host-can-do-without-optional).

### Amendment: a record entry the host can do without (`optional_records`, 2026-12-01)

**Context.** Every entry a graph declared under `records` was required of every record, so an entry only some
records carry — a map's coordinates, which an op writes only for the records that had a vector — could not be
declared or wired at all.

**Decision.** `GraphContract` takes `optional_records` beside `records`: an entry wired like a `records` entry
(`delivered: {entry: <the key it is read from>}`) and checked for its type by the `WiredEntries` step where a record
carries it, while a record without it passes. The step is built only when there is a wire or a type to check. An
entry declared under both is refused. `RecordContract` — the card every pane of a host carries — keeps its two
settings and gains no `optional`.

**Consequences.** A host reads the entry where it is there and does without it elsewhere; what it does instead is
the host's, as for an optional slot.

**Example.**

```python
GraphContract(name="map", outputs={"stream": "Stream"}, records={"image": "Image"},
              optional_records={"projection": "*"}, delivered={"stream": stream, "projection": "xy"})
```

**What you may change.** The refusal wording. Not an `optional` on `RecordContract`, and not an optional entry left
unchecked where a record carries it. Pin: `tests/test_graph_contract.py::TestAnOptionalRecordEntry`.

## 28. A dataset run builds its records in workers, by index (`DatasetProcessor(workers=N)`, 2026-10-08)

**Context.** A dataset run whose records are expensive to MAKE ran on one core: a signal
generator's records (5.8 s each, drawn from `(seed, i)`) are built inside the source, before any op,
and the two existing parallel routes — `Stream.parallel(n)` and the `Parallel` op — read the
source in the running process and ship each finished record to a worker for the ops. Measured on 32
generated records: one core busy of sixteen, 184.5 s. The work had to move into the workers, and
the sink — which holds per-run state: an index counter, a sidecar, a merged descriptor — had to stay
in one process so the files come out as a sequential run writes them.

**Decision.** `DatasetProcessor` takes `workers` (default 1, today's run). Above 1 it sends each
record's INDEX to a spawn worker, which builds `source[i]` and runs the stream's ops on it (the
compiled steps of `linear_steps`, the same kernel as the sequential route); the source and the
steps are pickled once into each worker by the pool's initializer. The running process yields the
results in index order to the sink. At most `2 × workers` records are being built or waiting: the
next index is handed out only when the oldest result has been yielded. A source without `len()` and
`[i]`, a stream-level op (a worker cannot start workers) and a `chunk_size` are refused before the
first record, each naming the setting that resolves it — never a silent fallback to one core.

Rejected: dispatching indices from `Stream.parallel` (it would change what every existing caller
pickles — the whole source instead of each record — and its contract); a `workers` flag on the
`recordstream run` CLI (a run's shape lives in its config: one config, three front doors);
parallel sinks (their per-run state would need merging).

**Consequences.** Output is identical to the sequential run — measured on 390 generated files, every
one byte for byte the same — because each record depends only on its index and the sink sees the
same order. The cost is per worker: each imports its packages afresh (a few seconds) and holds the
record it builds, so N is chosen by a record's peak memory (a 4.1 GB generator record: 8 workers on a
64 GB machine, not 16). A source whose `[i]` and iteration disagree would write different records;
the sources here agree.

**Example.**

```yaml
runnable: !class:recordstream.processing.DatasetProcessor
  workers: 8
  stream: !class:recordstream.core.stream.Stream
    source: !class:my_package.TrafficSource {count: 1000, seed: 7}
  sink: !class:recordstream.storage.hdf5.HDF5Sink {path: ./runs/traffic.h5}
```

```text
32 records: 184.5 s one at a time, 32.4 s on 8 workers, 26.4 s on 16 — identical records
```

**What you may change.** The in-flight bound (`2 × workers`), the refusal wording, more cases
refused up front. What must hold: the sink stays in the running process and receives the records in
index order; a worker builds a record from its index alone; `workers: 1` is the sequential route,
untouched. Usage: [runnable.md](runnable.md#a-dataset-run-on-several-processes-datasetprocessorworkersn).

**Amendment (2026-10-21): `start` resumes a run.** A generator run of thousands of records that stops part way
(a machine out of memory, a session ended) used to be resumable only by a sink that skips what it holds — every record
before it was built again to be thrown away (7248 replayed captures, about an hour, to reach the 564 missing). Since
record `i` is `source[i]` whatever the run, `DatasetProcessor(start=N)` builds `source[N:]` through a `RangeSource`
over a copy of the stream: the same records at those indices, sequential or on workers, the processor's own stream
untouched. Rejected: a skip predicate on the sink (the record is built before it is asked), a `start` on each source
(every source would need it). Example: `DatasetProcessor(stream=Stream(source), sink=sink, start=7248, workers=2)`.
What you may change: nothing about which records are built — `source[N:]`, in order. Pin:
`tests/test_processing_start.py`.

**Amendment (2026-10-30): `stop` ends the slice.** A consuming project wanted a quick run of a config's first records
(20 replayed captures to look at) without a second source spelling or a count in each source. `stop: N` is the other
end of the same `RangeSource`: `source[start:stop]`, `None` the source's end; a stop at or before the start builds
nothing, past the end builds to the end. The plan names `stop` only when it is set, so a run to the end plans as before
— a workflow comparing plans sees no change. Rejected: a `max_records` count (a resumed run's count would move with its
start). Example: `DatasetProcessor(stream=Stream(source), sink=sink, stop=20)`. What you may change: nothing about
which records are built. Pin: `tests/test_processing_stop.py`.

**Amendment (2026-10-22): `workers: auto` and the memory guard.** A fixed count is sized for one machine: the
signal-detection sets said 8 for a 64 GB machine (a record peaks at 4.1 GB in its worker), and on an 18 GB machine 8
such workers beside another run drove it past 80 GB. The count is now measured on the records and held to while the
run goes. Each worker measures what a record took (`recordstream.resources.measure`): peak resident memory above
what it held before the record (a lifetime peak, so a later, smaller record reads high: the plan errs large; on
Linux `VmHWM`, the worker's own, because `ru_maxrss` there starts a spawned worker at its parent's peak — a 200 MB
record measured 1.18 GB in CI, 2026-11-26), the MPS driver's memory added where the GPU shares the machine's memory (1 GB on MPS adds about 80 MB to the
resident size), CPU over wall time, CUDA's peak and free memory. The running process plans with the largest of each
(`WorkerGovernor`): the building records' peaks × 1.25, plus the footprint of each worker not started yet, within
free memory − a reserve of 2 GB or 10 %; with `auto` also within the cores and the GPU. What the started workers hold
is already missing from free memory and is never charged again: charging every started worker the largest footprint
measured (one worker keeps a big record's memory, the others do not) planned one record at a time with 4.4 GB free and
0.5 GB records (the bluetooth quickstart, 2026-10-23), where four fit. `auto` ramps from one record instead of probing first, so no
record is built twice. The pool is created at the ceiling (`auto`: the core count) and the count is enforced by when
records are handed out — a process pool cannot resize, a hand-out can. Free memory is read every 0.5 s while
records build. Under the reserve no record starts; under it with at most one building, the run ends its workers and
raises `OutOfMemory` — waiting could not make room.
Rejected: a separate probe phase (it builds records twice or throws them away); killing a worker of several to make
room (its record would be built again); limiting a fixed count by the cores (that count is the user's call on CPU);
`OMP_NUM_THREADS=1` in the workers (it changes speed — measured, not set); the same governor for `Stream.parallel`,
`FlowGraph.parallel` and the `Parallel` op in this change (`TASKS.md`). Consequences: `psutil` is a core dependency
(no stdlib call reads free memory on macOS); output stays byte for byte that of one at a time (10 generated 5G NR
records compared). Ending a worker mid-record reads the pool's private `_processes` until Python 3.14's
`terminate_workers()`.

**Amendment 2026-12-01: the loop waits on what still builds; every route starts its workers with the ops.** Measured
on 32 SigMF recordings at 8 workers (a curaitor dataset read): the loop waited on every record handed out, and
`concurrent.futures.wait(FIRST_COMPLETED)` returns at once when any of them is done — records built ahead of the
first made it spin (729 407 plans asked in 9.6 s) and hold the pool's own thread off the workers' results, so 1.2
records built at a time — over all 123 recordings 48.3 s, 5.2 s waiting on the records still building (16.1 s on
one process). The three other routes shipped the compiled ops with every record, which gave every record a fresh copy
of a stateful op and sent a heavy op again and again (an op holding 20 MB over 200 records: 1.3 s, 1.1 s handed to
each worker once by the pool's initializer, as this route already did; the 123 recordings: 4.8 s either way). All four now start a worker with
`flow.execute._start_graph_worker`. Rejected: making a stateful op's values those of one process (which worker runs
which record follows the timing; only one process gives one sequence) — a consumer keeps its default at one worker.
Example:

```text
Building 10 record(s), workers: auto — 1 worker builds record 0 to measure it.
workers: auto → 2 (memory: 4.2 GB free − 2.0 GB reserve, 1.0 GB a record + 0.3 GB a worker; cores: 12 at 1.0 each)
```

What you may change: the reserve, the margin, the GPU share, the monitor interval. What must hold: `workers: 1`
stays the untouched sequential route; the count never rises above the one asked for; no record starts under the
reserve. Pins: `tests/test_resources.py`, `tests/test_processing_workers.py::TestAuto`, `::TestTheMemoryGuard`.

## 29. A number written with its unit is a node that IS the number (`Quantity`, 2026-10-09)

**Context.** A setting a person types is often a rate or a frequency, written with its unit — `250k`, `2.5 MSa/s` —
while the class it configures takes a plain `float` (Hz). The draws already read such numbers (`parse_quantity`,
§24), but only inside a `Grid`; a graph had no way to hand a step `2.5 MSa/s`. Reading units in every step would
restate the rule per class; reading them in the configuration layer would make confluid a second language (the root
ruling "a configuration utility, not a compiler").

**Decision.** The reading is a NODE: `Quantity(value, kind)` is a `float` subclass whose value is
`parse_quantity(value)`. A `!ref:` to it hands a number setting the number itself, validated like any number — no new
spelling, no attribute reference (confluid refuses `!ref:node.output`), no change to the class that takes it. A visual
editor shows a value node whose class IS a scalar with an output of that scalar's type, so the wire meets a number
setting. `kind` names the KIND (`rate`, `frequency`, `time`) — never the unit the number is in, which stays in the
value (the 2026-10-07 ruling on `Grid`): the units of a kind are one
scale (`Hz` and `Sa/s` both 1/s), and the refusal is what a kind buys (`5 ms` typed as a rate). A builder FUNCTION
returning the float was measured first: confluid builds it, but a visual editor's document model resolves classes only,
so it could neither draw nor set it.

**Consequences.** Every number setting of every graph can take a written unit without its class changing. The
reading happens in `__new__` (a float's value is fixed when it is made) — a pure function of two settings, so the
node stays cheap to build. A `Quantity` is a float everywhere a float is read; its `value` and `unit` stay readable.

**Example.**

```python
import confluid
document = confluid.load("rate:\n  _target_: Quantity\n  value: 2.5 MSa/s\n  kind: rate\n"
                         "taker:\n  _target_: RateTaker\n  rate:\n    _ref_: rate\n")
document["taker"].rate            # 2500000.0
Quantity(value="5 ms", kind="rate")
# DrawSpecError: Quantity: '5 ms' is a time — a rate is written in Hz, Sa/s, S/s or with no unit (250k, 2.5 MSa/s)
```

**What you may change.** More kinds (a level in dBm), more units `parse_quantity` reads, the refusal's words. What must
hold: the node IS the number (no wrapper a setting would have to unwrap), one reading rule (`parse_quantity`), a
number with no unit is taken as it is. Pins: `tests/test_quantity.py`.


## 30. A named device the machine lacks falls back to its best one (`ModelPredict.device`, 2026-10-15)

**Context.** A pipeline document carrying `ModelPredict` names where its model runs, and the document is run on
machines other than the one it was written on: written on a CUDA box as `device: cuda`, it was refused on a Mac with
`ModelPredict: device 'cuda' is not available on this machine — available: cpu, mps`, and the only way through was to
edit the document for each machine.

**Decision.** The device is resolved once, on the first torch model: a named device the machine has is used as
written; `auto`, or a named one it lacks, takes the machine's best (cuda, then mps, then cpu). A fallback from a NAMED
device logs one INFO line naming both. The `device` setting itself keeps its value. A refusal was rejected because a
prediction is the same answer on any device: running on another one costs speed, never correctness, while a refusal
stops the whole pipeline. A training loop is a different case — one that takes a device at its word keeps a benchmark
from moving devices silently — and is not this op's concern.

**Consequences.** A document runs on any machine without an edit. `cpu` is always present, so an explicit `cpu` (to
compare against a GPU run, or to keep a GPU free) is never moved. The log line is the record that a run used another
device than the document names.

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

**What you may change.** The order among accelerators, the words of the log line. What must hold: a device the machine
has is used as written, the setting is never rewritten, and a missing device never stops the pipeline. Pins:
`tests/test_ops_predict.py::TestTheDeviceIsSelectableAndLimitedToTheMachine`.

## 31. A set difference compares one key, decided once (`DifferenceSource`, 2026-10-15)

**Context.** A test set must never reach training, and the two live as separate datasets: a curated test set copied
out of a pool of recordings, the pool itself feeding a training run. Nothing combined two sources other than end to
end (`ConcatSource`); leaving the test set out meant a hand-kept exclude list beside each run, which drifts the moment
the test set changes.

**Decision.** `DifferenceSource(source, remove, key, compare)` keeps the records of `source` whose `key` no record of
`remove` carries. ONE key, compared one of three closed ways — as it is, by the file name a path ends in, or by that
name less its extension — because the cases met are a path (the same file), a copy in another folder, and a file
converted on its way into the other set (`x.pickle` → `x.json`). A domain whose "same record" is something else (every
window of one recording) writes that name into an entry with a source of its own and compares it as a value; the
alternatives — a regex knob, a predicate, a list of keys combined — were rejected as a language growing inside a
view. The keys are read through `project` (a listing of recordings answers without decoding a sample) and the kept
indices decided once, on first use, like `RangeSource`'s.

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
the closed `compare`, both sides read through their projections, a record without the key refused by its index, and
the kept records in `source`'s order. Pins: `tests/test_difference_source.py`.

## 32. A workflow is planned before it runs; its steps run configs in processes of their own (2026-10-29)

**Context.** The multi-step jobs a consuming project runs — refuse when an input folder is empty or the disk is too
small, delete an output folder unless it holds this layout's marker, then run a dozen configs in turn — lived in
shell scripts: environment knobs, `set -e`, a `DRY_RUN=1` branch per step, and a Python steps module per project
repeating the same subprocess runner, settings parser and dry-run planner. The combinators (`Sequence`,
`Conditional`, `Switch`) could chain runnables but not refuse early, empty a folder safely, run a config the way a
person does, or say what they would do.

**Decision.** The steps are runnables of the one document. `Require` refuses, `ReplaceFolder` empties once behind a
marker, `RunConfig` runs `recordstream run <config> --scope s key=value` in a process of its own — its memory freed
when it ends, its exit status the workflow's, its command one a person could type. Every runnable MAY answer
`plan() -> Plan`, a JSON-safe description (checks, actions, commands, numbers, nested plans); `Sequence` plans every
step and makes every check before its first step runs, and `recordstream run --dry-run` prints the plan instead of
running. A `RunConfig` is planned by its own process's dry run (`--plan-format json`, the last JSON line of what it
printed), so the checks of the config it runs — an empty folder, a sink that cannot say where it stopped — count
before anything starts. Resume moved into the run: `DatasetProcessor(start="resume")` asks the sink's
`resume_index()` when the run starts, so a config resumes whoever runs it. Rejected: running a config in-process
(its overrides would need liquifai's private override machinery, and a plan read one way and run another drifts);
a `dry_run` setting broadcast into every class (every runnable would need the parameter); a loop or template step
for "one RunConfig per set" (a language inside the config — the configuration-utility ruling); a planned-once cache
(a nested workflow is planned again by its own process when it runs).

**Consequences.** A whole multi-step job is one config, its dry run exact. Each `RunConfig` costs one extra process
before the workflow starts (its dry run, about a second or two), and a nested workflow is planned by its parent and
again by itself. A step whose inputs an earlier step writes must say `checked_first: false`. Every step is built
before the first runs — construction is cheap by the lazy-construction rule, so only a class breaking it notices.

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
```

```text
$ recordstream run workflow.yaml        # labels/ is empty
Error: [2/2] labels: FilesSource: pattern '*.json' matched no files under 'labels' (…) — run: fetch the labels first
```

**What you may change.** The plan's line layout and wording; which conditions exist. What must hold: a `Plan` stays
JSON-safe and round-trips; every check is made before the first step runs (unless `checked_first: false`); a dry
run changes nothing and exits 1 exactly when a real run would stop; `RunConfig` hands `config` to `recordstream run`
as written; `ReplaceFolder` never empties a root, the home folder, a path holding an unfilled `${…}`, or a folder
whose parent is missing. Pins: `tests/test_workflow_steps.py`, `tests/test_cli_dry_run.py`,
`tests/test_processing_resume.py`; usage: [workflow.md](workflow.md), [runnable.md](runnable.md).

**Amendment (2026-10-30): a named inner sequence, and the environment a run needs.** *Context:* a consuming
project's step-by-step command was replaced by workflow configs. One of its choices was made of several runs (an
option's three picture runs, their val runs, then a check of the folder they wrote), and `only` picked single steps
by name; its training needed a CUDA allocator setting in the process's environment, which a config cannot write.
*Decision:* `Sequence` takes a `name` (and a `title`), so a whole inner sequence is ONE step an outer `only` picks;
`RunConfig` takes `environment`, each variable set for its process only where the running environment leaves it
unset — a machine's own value wins — and the dry run is asked in that same environment, its plan naming what is set.
*Consequences:* the process environment of a run is part of the document and shows in `--dry_run`; a variable the
machine sets already is never overridden, so a per-machine `.env` stays the last word.

```yaml
runnable: !class:recordstream.workflow.Sequence
  only: !ref:options
  steps:
    - !class:recordstream.workflow.Sequence
      name: c
      steps:
        - !class:recordstream.workflow.RunConfig {config: pictures/c1.yaml}
        - !class:recordstream.workflow.RunConfig {config: pictures/c2.yaml}
    - !class:recordstream.workflow.RunConfig
      name: train
      config: train.yaml
      environment: {PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"}
```

*What you may change:* how the plan shows the environment. What must hold: a variable already set is never replaced;
the plan and the run see one environment.

**Amendment (2026-11-03): a key the workflow does not use reaches its runs.** `recordstream run standardize.yaml
--show_progress` was dropped without a word: only a key the workflow's author wired in (`settings: {runnable.workers:
"${standardize.workers}"}`) reached a step, and a workflow listing a knob per setting of its runs limits the options
of every run to the ones its author remembered. The user asked for the typed key to reach the runs and to show in `--help`
and TAB, accepting the second spelling the configuration-utility ruling would otherwise bar. It stays ONE rule:

* *The verdict is confluid's.* `cli.run` builds the runnable inside `confluid.collect_report()` (the report liquifai's
  own check sees is empty in a `flow_mode="manual"` command, which builds in its body) and asks
  `liquifai.overrides.unused_overrides`: a key no object of the workflow took. A key whose head the workflow's
  document declares (`standardize.*`), and the command's own parameters (`dry_run`, `plan_format`), are the
  workflow's, whatever the report says. A runnable without `forward_flags` has no run to hand a key to: each key
  nothing took is WARNED about (`Override 'zzz' matched nothing and was ignored`, liquifai's own message) — a plain
  `recordstream run` used to drop it without a word, because the runnable is built in the command's body, after
  liquifai's own check ran on an empty report. A key the document declares is never judged, so overriding a line of
  the file nothing reads is no typo; a key a `!lazy:` object takes counts as taken (checked on a real training config:
  `--max_epochs`, `--lr` silent, `--zzz` warned). A liquifai older than the verdict leaves every key as it was.
* *The delivery is the run's own rule.* `Sequence`, `Conditional` and `Switch` pass the keys to their steps
  (`forward_flags`, flowing a deferred step once); a `RunConfig` appends them, `key=value`, AFTER its `settings` in the
  command it plans and runs — the same command, so `--dry_run` shows what runs. The child process applies them
  by its one rule, unchanged: a bare `workers=3` reaches the processor's `workers` and beats the author's
  `runnable.workers=auto` before it (measured: a bare key beats an addressed one for the same parameter, in either
  typed order).
* *Limits, documented.* A key a workflow object takes is its own; `--scope` stays the author's `scopes:` knob;
  `+key`/`~key` are not handed on; a dotted key under `runnable` addresses the workflow; a typo goes to every run.

`RunConfig` gains `forward: bool = True` (a run held to its `settings`). `--help` and TAB list the runs' options after the
workflow's own through the `liquifai.config_refs` entry point recordstream registers for `RunConfig.config` (liquifai
`docs/architecture.md` §13). Pins: `tests/test_workflow_steps.py` (the forwarding group), `tests/test_cli_forwarded_flags.py`.

## 33. Which files of a dataset a run reads is one selection (`FileSelection`, 2026-10-30)

**Context.** Each config reading a dataset's files limited them its own way — a catalog's `max_cases_per_dir` inside
a domain indexer, a glob here, an index range there — and a quick run of one meant a different knob in each. The user
asked for one shared part "where we limit which records in the datasets are being processed or rendered", with
`max_folders_per_set` (quick: 5) and the depth traversed.

**Decision.** `FileSelection` is a source over several folders (`sets`): each listed by `pattern` (the `FilesSource`
glob and exclude rules, lifted into `glob_files` / `excluded_by` so the two share them), hidden folders and consumed
companions left out, then limited by `max_depth`, `max_folders_per_set`, `max_files_per_folder` and `max_files`, in
that order. A set is any `os.PathLike`, asked when first listed. The listing is memoised on the settings and the sets'
folders (a dataset of thousands of files is not listed per record — unlike `FilesSource`, whose root is re-listed per
access by its own rule). `select(sets)` answers `(file, set)` pairs of other folders under the same limits, for a run
that reads a copy of its sets. A domain's runnable takes the selection, never a limit knob of its own.

**Consequences.** `FilesSource` keeps its rule (no filter knob); the selection is the place for limits. The settings
are the selection's own parameters, so a config naming them as top-level keys hands a command line's
`max_files_per_folder=3` to it by name.

**Example.**

```python
FileSelection(sets=["/data/A/1.0", "/data/B/2.0"], pattern="**/*.json", max_folders_per_set=5, max_files_per_folder=20)
```

**What you may change.** Add a limit (a parameter, its place in `_limited`, a test). Not a limit on `FilesSource`, and
not a re-listing per record.

**Amendment 2026-10-31: `max_subfolders_per_folder`.** A quick run (`max_folders_per_set: 5`) of a dataset of three
families of folders read the first five folders in name order — every one of the first two families, none of the
third — because the folder limit counts the folders holding a file, at any depth, in one list. The user read "5" as
five at each level. `max_subfolders_per_folder` is that reading, beside the folder limit rather than replacing it (a
config that meant the first five folders keeps them): each folder, from the set down, keeps its own files and its
first N subfolders with a selected file below them, applied after `max_depth` and before `max_folders_per_set`. On
that dataset a quick run read 11 folders of the three families instead of 5 of two; on datasets of one level of
folders it reads what the folder limit read.

```python
FileSelection(sets=["/data/A/1.0"], pattern="**/*.json", max_subfolders_per_folder=5, max_files_per_folder=20)
```

## 34. A group of files is one record, and the file it gives is counted in shared memory (`GroupedFilesSource`, 2026-11-25)

**Context.** A dataset with many near-copies trains on the copies: 854 measured pictures hold 48 groups of copies, the
largest of 72. Keeping one picture per group (87 left) throws the other 767 away. The user asked for the groups as
folders, a source that takes a group folder as ONE record, and "a different record out of this group for each epoch";
for a validation run, one fixed file per group — the first, or a seeded random one.

**The problem.** No source is told which epoch it is, so "another file per epoch" must be counted by the source. A
count kept in the object fails under a loader's workers. Measured with torch's `DataLoader`, 6 groups of 4 files, 4
epochs, the file taken per epoch:

| loader | count in the object | count in shared memory |
| --- | --- | --- |
| no workers | 0, 1, 2, 3 | 0, 1, 2, 3 |
| 2 workers, restarted per epoch | **0, 0, 0, 0** | 0, 1, 2, 3 |
| 2 workers, kept alive | 0, 1, 2, 3 (without shuffling only) | 0, 1, 2, 3 |

A worker restarted per epoch gets a fresh copy of the source, so the count starts at zero: every epoch trains on the
first file and nothing says so.

**Decision.** `GroupedFilesSource` lists `root` once, takes a folder whose name starts with `prefix` as one record
and keeps one count per record in a `multiprocessing.Array` of the `spawn` context (its lock can be taken by a
spawned and by a forked worker). `pick: next` reads and raises the count under the lock; `first` and `seeded` count
nothing (`seeded` is `random.Random(f"{seed}:{place}")`, so it needs no state to be the same everywhere). Such an
array travels only to a process being STARTED, so `__getstate__` hands it over when a worker is being started
(listing first, so the count exists before it leaves) and otherwise drops listing and count: a plain pickled copy
counts on its own. `len()` creates the count too, which a loader asks for before it forks.

`GroupedFilesSink` writes the layout: a record's file copied under `path`, into `<prefix><group>/` when the record
carries the group entry, its place under `root` kept so a class folder stays a class folder.

**Consequences.** The count needs no trainer and no epoch signal; a read that is not part of an epoch (one record
read to check the dataset) moves one group one file on. A source sent to a worker through a queue, not at its start,
counts per worker. Measured on the 854 pictures through a shuffling `DataLoader`, 4 epochs: every one of the 41
groups of four or more files gave four different files, in all three loader setups.

**What you may change.** Add a `pick`. Not a count kept in the object, and not an epoch read from a trainer.

**Amendment 2026-11-25: a groups file, for a dataset that cannot move (`GroupedSource`).** The measured dataset is a
detection dataset: a label file per picture in a folder beside the pictures, an annotation file listing file names,
and a metadata row per picture path. All three name a picture by its flat place, and its source lists that one
folder, so a picture moved into a group folder is lost to all of them. The grouping belongs to the records, not to
the files: `GroupedSource(source, groups, pick, seed)` wraps any indexable source and reads which records stand for
each other from `{"records": N, "groups": [[i, j, …], …]}` (`GroupsFileSink` writes it, counting the records of a
run). The pick and its shared count are one mixin, `_PickOfGroup`, under both sources. The file holds indices, so a
source of another length is refused; a `project` walk answers with each group's first record and counts nothing.
Measured on the same 854 pictures through a shuffling `DataLoader` over the detection source, 3 epochs, workers
restarted and kept alive: 87 records per epoch, every one of the 43 groups of three or more gave three different
pictures, each with its boxes. Not an index the user edits by hand, and never a key match per record: a domain that
needs one writes the groups file from its own notion of "the same record".

## 35. A record has an id that survives every view (`record_ids`, `IdentifiedSource`, 2026-11-27)

**Context.** A record was found by its place in a source. Everything kept ABOUT records by the applications built
on this package — predictions, embeddings, analysis results, thumbnails — was keyed by that place, or by a name
each application made up for itself, and no two of them agreed on one. A place also changes meaning under a view:
record 3 of a validation split is not record 3 of the dataset.

**Decision.** An id is `<dataset>#<key>`. The dataset is the source's `dataset_uri` (§13), else the folder it reads
(`root`, as a `file://` URI), else its `name` — the folder before the name, because two sources left at one default
name read two datasets. The key
is the source's own name for the record when it has one — the opt-in `SupportsRecordKeys.record_keys()`, one cheap
listing, as `FilesSource.paths()` is — and the record's place in the ROOT source when it has none.
`record_ids(source)` walks wrappers as `dataset_uri` does, and follows a view through its `indices` (or `matches`),
so a view never needs code of its own to keep its source's ids. `IdentifiedSource` writes the id into the record as
a plain entry (`record_id`), which is how the record model carries anything (§1): no container, no side channel. A
record made from another is named `<parent>@<region>` and carries `parent_id`.

**Consequences.** Ids are plain text and never parsed: the parent link is the `parent_id` entry, not something
read back out of the id. An id that is a place holds only while the source does not change; `has_record_keys` says
which sort a source gives, so a consumer can warn. A stream with ops is counted as its own records, since ops may
drop or add some; the id has to be put in the record below the ops.

*Amendment 2026-11-30.* A source that reads a dataset defined elsewhere — `ConfigStreamSource`, a config's
`train_set` — answers `record_ids()` with that dataset's ids. Unnamed, it was `#0`, `#1`, … in every config, and one
`Derive` store over a config's `train_set` and `val_set` answered `val_set` with `train_set`'s rows (measured: 10
where the files hold 200). Read with the stream's ops it takes the ids of the source under them: a stream read by
place makes record `i` from its source's record `i`, and an op that drops it raises rather than shift the rest. An
op that makes several records of one leaves no ids by place, so the stream is named as any stream is.

**What you may change.** Give another source `record_keys()`. Give a new view `indices`. Not an id computed from a
record's content (it would read every record to name it), and not a second entry name for the id.

*Amendment 2026-12-01: a drawn dataset is named by what draws it.* A `DrawSource` had no `dataset_uri`, so its
records were `#0`, `#1`, … whatever drew them. Measured before the change: two seeds' records were both `#0` … `#4`,
and a `Derive` step handed the second seed's records the first seed's kept values. Its `dataset_uri` is
`draw:<generator class>/<hash of the dumped generator, draws and seed>` — never `count`, which changes no record —
so record 5 is `draw:Traffic/…#5` and two draws never share an id. Values kept under the earlier ids are computed
once more. Pin: `tests/test_draw_source.py::TestARecordIsNamedByWhatDrawsIt`.

## 36. What is computed from a record is kept by what computed it (`DerivedStore`, `Derive`, 2026-11-27)

**Context.** Values computed from records were cached in several places, each with a key of its own: a record's
place and a graph file's time, a hash of the record's content, a hash of built graphs. A file's time says a file
was touched, not that the values changed; a content hash reads every record again to find its values.

**Decision.** One store, three names: the producer, the output, the record id (§35). The producer is
`producer_hash(ops, files)` — the ops as the document they build from (`confluid.dump(…, qualified=True)`, every
setting listed) and the content of the files that decide the values. A table is an index and append-only `.npz`
shards; values go through `io.py`, the one serializer. `Derive` is the composing op: its inner ops run for a record
only when an output is missing, through `_apply_op` like every composing op.

**Consequences.** Nothing is ever stale, and nothing is ever overwritten by a changed setting: old producers stay
until `remove`d, so the store grows, and `producers()` is how a caller sees what to remove. A producer that cannot
be written as a document is refused outright — a silent placeholder would keep two different producers under one
name. Hashing a weights file reads it whole, once per run.

**What you may change.** Add a way to read a table. Not a key that includes a file's time, not a default root, and
not a second serializer beside `io.py`.

## 37. A step that moves the raster writes where it moved it (`recordstream.frames`, 2026-11-27)

**Context.** `ResizeDetection` worked out its two scale factors, scaled the boxes it was given, and kept
neither factor nor the size it started from. A model fed the resized picture answered in that picture's pixels
with no way back; `ModelPredict(frame=)` recovers the way from two rasters' sizes, which is right for a
stretch and wrong for a pad or a crop. Pooling a feature map over a labelled box needs the same way forwards.

**Decision.** The record carries a `Frames` item under `frames`: per named frame, the mapping from the frame of
the record as stored into it, as a scale and an offset per axis. A frame-changing op composes its own step
after what is there (`add_step`). The record model already says where such a fact goes: on a value or under a
plain key (§1) — so it travels through every later step, a sink and a worker with no side channel. One scale
and one offset per axis is closed under composition and inversion and covers resize, crop, pad and letterbox.

**Consequences.** A mapping exists only where a step wrote one; a consumer that finds none must refuse or
check, never assume a stretch. A rotation or a warp is outside the form and writes none. `ResizeDetection`
writes its step only when asked (`frame`), so no existing record gains an entry.

**What you may change.** Have another geometry op write its step. Not a matrix form for the sake of rotations
no op here performs, and not a mapping derived from two rasters' sizes.

## 38. A record is drawn in two steps: a payload, then its colours (`recordstream.payloads`, `ImageView`, 2026-11-28)

**Context.** `value_to_image` (`ops/image.py`) takes a value to coloured pixels in one call. An
application that wanted another colour range, the numbers under the pointer, or the boxes on the picture had to
write the first half of that call again, and three places did — this package's tracer and two applications built on
it — each with its own answer to the same questions. Measured on 2026-11-28 with the same records through all
three:

| question | the three answers |
| --- | --- |
| is `Image(layout="CHW")` of shape (3, 8, 3) 8 high or 3 high | 8 high, 3 high, 8 high |
| is a bare array of shape (4, 8, 10) 8 high or 4 high | no picture, 8 high, 4 high |
| where do boxes stating `canvas=(96, 128)` lie when no picture is that size | not drawn; stretched over the default picture; flipped by 96 and not scaled |
| where do boxes stating no canvas lie | not drawn; the default picture; the default picture |
| is a plane of float32 a picture or values | (not asked); values; values — the two that asked agreed on all nine kinds tried |

One of them also kept two orders at once: its stored preview was coloured and then made smaller, and the same
picture under another colour range was made smaller and then coloured.

**Decision.** Split the call. A drawing view (`ImageView.render`) answers a PAYLOAD — a `Raster`: the pixels or the
measured values before any colour, the two axes its cells lie on, the plane's range, and the sets of boxes lying on
it as `Overlay`s — and the payload is coloured afterwards (`Raster.rgb(colormap, low, high)`). `describe_record`
answers, per entry, what both steps and every viewer need: the raster's size, the classes a value carries, and the
picture a set of boxes lies on.

The pixels stay the one renderer's. `render(record).rgb(colormap)` is byte for byte
`value_to_image(value, colormap=colormap, max_size=0)`, with three differences taken on purpose:

1. an `Image` declaring `CHW` is read planes first — a declaration beats a reading of the shape;
2. a plane larger than the asked size is made smaller BEFORE it is coloured, and its range stays the whole plane's —
   values are averaged as values, and a thumbnail, a preview and another range then share one scale;
3. a value with no raster is refused (`ViewError`) — a card showing a `repr` is not a picture of the record.

Where a set of boxes lies is one rule: a stated `canvas` → the first picture of that size; a canvas of no picture →
the default picture, stretched (`Overlay.into`, a `FrameMap` of §37); no canvas → the default picture, pixel for
pixel. An overlay keeps its boxes as the set states them and maps them when asked (`placed()`), so a table of the
boxes and a drawing of them read one object.

**Consequences.** Held against the two applications' own functions on 2026-11-28 — 20 small test pictures, the 29
pictures of a public detection set's test split (CPPE-5) with their boxes, 200 MNIST digits and 40 generated planes
of values up to 1400 px with boxes, 329 pictures in all, bounded at 512 px: 294 came out byte for byte; the 35 that
did not were every plane larger than the bound and nothing else (difference 2 above; on planes of noise at most 85
of 255 in a pixel, 1.6 to 4.4 on average per picture); "picture or values" agreed on all 329; the rows and the frame of all 69 sets of boxes
were identical. One further difference showed: a plane within the bound that holds a NaN keeps it in `Raster.data`,
where the application folded it to the plane's minimum before keeping it — the drawing is the same, a statistic
over the data must skip what is not finite.

Which way an array's planes run is now asked in two places that must agree: `ops.image._render_rgb` (the pixels)
and `describe.raster_size` / `raster_of` (the shape, and the array before colouring). They are held equal by tests
over every kind of value, not by sharing code: the renderer's branch cannot answer for a shape alone, and
describing must read no pixel.

`ImageView` is a configurable class with two settings and no discovery category; there is no registry of views and
no dataset-level `describe` yet. The tracer's picture (`flow/picture.py`) is left as it is: its question is
stricter — may a debugger show this value without guessing — and it draws through `value_to_image` already.

**Example.**

```python
from recordstream import ImageView, describe_record

describe_record(record)["boxes"].frame            # 'image' — the picture this set of boxes lies on
raster = ImageView().render(record, size=512)     # rendered once
raster.rgb("viridis")                             # coloured over the plane's own range
raster.rgb("viridis", low=-90.0, high=-40.0)      # coloured again over another, nothing rendered
[overlay.rows() for overlay in raster.overlays]   # each set's boxes, a row per box
```

**What you may change.** Add a payload when a view needs one (a series, a table), another view beside `ImageView`,
a setting on a view. Not a colormap or a range on a view (that is the second step), not a second colormap table or
quantizer, and not a fourth reading of an array's planes: change the renderer's and `describe.py`'s together.

---

## 39. A score cut is a step after the model's, not a setting of it (`CutScores`, 2026-11-28)

**Context.** A detector's wrapper cuts its own answer at a score threshold, so the threshold is a setting of the step
that runs the model. Everything that step writes then depends on it — the prediction, but also the raw answer and a
feature map tapped inside the model — and whoever names data by the steps that made it (a derived store's producer,
a model package's stage) names two cuts as two different feature maps holding the same numbers. Measured on a
packaged torchvision detector on 2026-11-28, at two thresholds: two ids for the feature map and two for the raw
answer.

**Decision.** The cut is a step of its own, placed after the model's: `CutScores(field, threshold)` keeps the rows of
a `Boxes` that score at least the threshold — boxes, labels, scores and every `extras` value with one row per box,
each in the form it came in — and leaves the prediction handed in untouched. The model's step answers every box it
finds.

**Consequences.** Another cut changes the prediction and nothing before it: on that package the feature map's and
the raw answer's ids are equal at both cuts and the prediction is the same boxes as the wrapper's own cut gave. The
raw answer holds every box, not the kept ones. The scores are compared as they are stored (64-bit), a wrapper
compares in its tensor's precision: a score equal to the threshold's 32-bit rounding can land on the other side.
`ModelPredict` gains no parameter for it — one more setting of that step would be the same defect.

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
    op: !class:recordstream.ops.predict.CutScores {field: predictions, threshold: 0.5}
    from: detect
outputs: cut
```

**What you may change.** Add another reading of "enough" (a threshold per class) as a setting of this op, or another
postprocessing step beside it. Not a cut inside `ModelPredict`, and not a step that rewrites what the model's step
wrote (its raw answer, its taps): those are the model's, and a later step may only add to the record.

---

## 40. A box is a derived record, and its id has one spelling (`BoxesToRecords`, 2026-11-28)

**Context.** Records are one per picture, and an analysis of the objects in them needs one row per box. Before this,
the many lived as an `[N, C]` array on the picture's record, and whoever wanted a row per box named the boxes itself.
One consumer already did, and kept vectors in a derived store under `<record id>@<set>.<index>`; a second naming
written elsewhere would have given one box two ids in one store.

**Decision.** `BoxesToRecords` is the step that makes a record per box, on `derive`: a box's record holds its one-row
`Boxes`, its row of each entry named in `rows`, the entries named in `keep` and the two ids. The id is
`<the record's id>@<entry>.<place>` — the spelling already in use — and it is stated once, in `docs/sources.md`. It is
an `EXPANDS` op, so the kernel runs the steps after it once per box; nothing new in the engine.

Amended 2026-11-29: the spelling is also written once in code. Three places formatted `<entry>.<place>` by hand
and one split it by hand, in two projects, held together only by the sentence above. `box_region(entry, place)`
writes the part after the `@` and `split_box_region(region)` reads it back (`recordstream.record_id`); the step
and every consumer call them. No id changed: measured on the entries `target`, `model.rfdetr_a` and `v2.1`, the
three writers gave one id and it read back as its entry and place before and after. The reader takes ASCII digits
only, so a region that is no box's reads as `None` and never raises.

Amended 2026-11-30: the cut of a box out of its set is written once too. A reader of a model's detections that wants
ONE box of a picture (the one that scores highest) needs the one-row `Boxes` a box's record holds, but no record:
the picture it reads may carry no id. `box_rows(boxes)` (`recordstream.ops.structure`) gives each box as that one-row
`Boxes`, and the step builds its records from it, so the two cannot drift. No record changed: the step's tests pass
as they were. Measured on 2026-11-30 on one detector's answer of six boxes: `box_rows` gave six boxes equal to the
boxes of the six records the step made, and the highest-scoring one was read from a picture that carried no id.

**Consequences.** A box is an ordinary record with a parent, so the level of an analysis is whatever the chain of
parents says. The picture's payload does not ride in every box's record: a box reaches it through `parent_id`, and a
config that wants an entry beside the box names it in `keep`. A pipeline holding the step can only be iterated. The
id is a place in the set: it holds while the picture's boxes and their order do. Measured on 2026-11-28 on three
pictures holding 2, 1 and 0 boxes: three records, none for the empty picture.

**Example.**

```python
from recordstream.ops.structure import BoxesToRecords

first, second = BoxesToRecords(boxes="target", rows={"box_latent": "latent"})(picture)
first["record_id"]     # 'file:///data/pictures#a/1.png@target.0'
second["parent_id"]    # 'file:///data/pictures#a/1.png'
sorted(first)          # ['box', 'latent', 'parent_id', 'record_id']
```

**What you may change.** Give a set of boxes that carries ids of its own a setting that names them instead of the
place. Not the spelling of a place (`<entry>.<place>`), and not a second op that names boxes another way.

## 41. A file under a named root is named by the root, not by how it was read (`rooted_id`, 2026-11-28)

**Context.** A record's id was `<dataset>#<key>`, the dataset being the folder the source reads. That names how a
file was REACHED. Measured on one file, `captures/site_a/one.iq`, read three ways: from the folder
(`file://…/captures#site_a/one.iq`), from the folder inside it (`file://…/captures/site_a#one.iq`) and from a list
of files (`files#…/captures/site_a/one.iq`) — three ids, each holding the machine's absolute path, so three more on
the next machine. Two applications that each kept rows by record id shared none unless both read the dataset the
same way on the same machine.

```python
# DATA_ROOT=/Volumes/store/data, and on another machine DATA_ROOT=/mnt/data
record_ids(FilesSource(root="$DATA_ROOT/captures", pattern="**/*.iq"))[0]     # '$DATA_ROOT#captures/site_a/one.iq'
record_ids(FilesSource(root="$DATA_ROOT/captures/site_a"))[0]                 # '$DATA_ROOT#captures/site_a/one.iq'
record_ids(FilesSource(files=[".../captures/site_a/one.iq"]))[0]              # '$DATA_ROOT#captures/site_a/one.iq'
```

**Decision.** A file under a set root variable (`ROOT_VARS`: `PROJECT_ROOT`, `DATA_ROOT`, `MODEL_ROOT`) is named
`$NAME#<its path under the root>`; the longest root wins; a file under none keeps `<dataset>#<key>`. The variables
and the `$NAME` spelling are the ones a run's manifest already writes a path with, so a manifest and a record id
name a file the same way. The id holds the variable's name, never its value: that is what makes it the same on two
machines, and it is why a machine that does not set the variable names the file by its folder again.

**What was weighed.** The file's absolute path: one id however it is read, and another on the next machine or after
a mount point changes. The file's content hash: the same wherever the file is and whatever it is called, but naming
a record would read every file (the rule since §35 is that asking for ids reads no record), and two copies would be
one record. A marker file in each dataset's folder: no variable to set, but every dataset has to be given one.

**Cost.** Folders are resolved to follow a link, one `resolve()` per listed folder, never per file; no file is
opened. Rows kept under a file's earlier id are not found under the new one.

**What you may change.** Add a variable to `ROOT_VARS`. Give another source that names its records by file the
same rule through `rooted_ids`. Not the spelling, not the value of a variable in an id, and not a root found by
reading a file. Sources that number their records by place still name the dataset by the folder read; a rule for
them is its own decision.

## 42. A dataset is described from one record, and a drawing view is a role (`describe`, `views_for`, 2026-11-28)

**Context.** `describe_record` (§38) says what ONE record holds. An application that opens a dataset asks the same
of the dataset — which dataset is this, how many records, what does each hold, which of its entries can be drawn and
by what — before it shows anything. The pieces existed, each behind its own call: `dataset_uri` (§13), `len()`,
`class_names`, and `produces` (§26), which only some sources declare and a stream with ops never does. Measured on
2026-11-28: a Hugging Face source of MNIST declares `{image: Image, class: Label}`; a stream of a public detection
set through two ops declares nothing, and only its first record says it carries a set of boxes on its picture,
stated in 1088 by 1920 pixels. Reading that record took 5 ms and 396 ms.

**Decision.** `describe(source)` assembles a `DatasetSpec`: `identity` (`dataset_uri`), `length` (`len()`, `None`
when the dataset can only be walked), `class_names` (the first the chain of `.source` carries) and `fields` — the
FIRST record's, by `describe_record`. One record is read, by its index where the source has one, else by walking to
it; a dataset without records answers its `produces` as types alone. An iterator is refused: reading it would lose
the record read.

A drawing view becomes a ROLE (§25): `@configurable(category="view")` on a `View`, which says which entries it
draws (`draws(field)`, asked of a `Field`, never of a record) and draws one (`render`). `views_for(fields)` asks
every class registered under the category. A view is found the way a source and an op are found, so a discovery
service lists views with no call of its own, and a package ships a view the way it ships any class.

**Consequences.** The fields are the first record's: a dataset whose records differ is described as its first one
is, and the page says so. A dataset behind a stream of ops is described as the ops leave it, which costs running
them on one record. `views_for` sees the classes registered so far: a package's views are there once the package is
imported or its entry points are loaded, which stays the caller's choice, as for every other category. `draws`
takes a predicate over a field, not a list of item types, because a bare array of two dimensions has a picture and
its type alone does not say so.

**Example.**

```python
from recordstream import describe, views_for

spec = describe(stream)                 # one record read
spec.identity, spec.length              # ('hf://datasets/ylecun/mnist?split=test', 10000)
views_for(spec.fields)                  # {'image': [ImageView]}
```

**What you may change.** Add an attribute to `DatasetSpec` that a source already answers without a read. Add a view.
Not a second record read to "check" the first, not a walk of the dataset inside `describe`, and not a registry of
views beside the category.


## 43. A kept value is on disk when it is put, and `Derive` asks its ops every record (2026-11-28)

**Context.** Two things `Derive` did were wrong, both measured. A table wrote its values every 256 or on `close()`,
and nothing closes an op when a run ends — not a stream walked to its end, not `DatasetProcessor.run()`: of 300
records computed, 256 were on disk and 44 were never written. And `Derive` named its producer once: after
`value = 9` was set on a built op that had kept 7 for a record, that record still read 7, and a new record's 9 went
under the earlier name — one table holding two settings.

```python
table.put("d#1", vector)                                  # on disk now, in pending.<pid>.<token>.bin
DerivedStore(root=same).table(producer, "embedding").get("d#1")     # another process reads it, no flush between
```

**Decision.** A value is appended to the writer's own pending file when it is put; every `FLUSH_EVERY` pending
values, and on `flush()`, they are packed into a shard as before and the file is removed, together with what
earlier writers left pending. `Derive` asks its ops what they are before every record and makes the producer's name
again when their text changed.

**What was weighed.** Telling ops that a run ended: the engine has no such signal, a stream read by index has no
end, and a worker process would need its own; the store would still lose rows to a kill. Flushing on every put
with the shard layout: one shard and one rewritten index per value. For the settings: asking once per run (no
signal says a run began), or a cheaper fingerprint of the ops' attributes (it misses a setting inside a nested
object, and rows of two settings under one name are wrong data, not slow data).

**Cost, measured.** An append: 16 µs for a number, 26 µs for 1,024 floats, 0.4 ms for a 0.8 MB feature map. Asking
the ops, on every record: writing them as text took 0.08 ms for one small op and 0.3 ms for a model step holding a
detector, nearly all of it in the YAML writer. So the question is asked through the key of their document
(`confluid.dump_key`, amended 2026-11-29): the document the text is written from, one step before it is written.
Two equal keys mean the same text, and the text is written — and compared, as before — only when the key changed.
With that a kept record is read in 24 µs with one small op wrapped and in 56 µs with five, and the question for the
model step takes 71 µs; a read took 1.5 µs before `Derive` asked at all. A pass over 10,000 kept records takes 0.2
to 0.8 s where it took 15 ms.

**Limit, measured 2026-11-29.** The question is answered by the document confluid writes for an op. For a
`@configurable` class that is its attributes as they are now. For a plain class built from a config (`!class:`) it
is the arguments the object was built with: with `channel` set from 1 to 2 on such an op the text still said
`channel: 1`, the name did not change, a record already kept read channel 1's value and a new record's value went
under channel 1's name. `Derive` does not detect that. An op whose settings change after it is built has to be
`@configurable`; a plain class built in Python is refused as before.

**What you may change.** How often pending values are packed (`FLUSH_EVERY`). Not the order — a pending file is
removed only after the shard and the index hold its values — and not the per-record question, unless a signal that
settings changed exists and is proven to miss nothing. The key is the same question in a cheaper form, not such a
signal; a walk of the ops' attributes is neither (it missed one list held in two slots, and a class whose text a
registered spelling writes). A file replaced under the same name while a process runs is
still not noticed (`files` are hashed when the name is made), and two processes writing one table at once are not
supported; both are their own decisions.


## 44. A part of a picture is the whole picture resampled over it, and a mask's cells are the raster's (2026-11-28)

**Context.** A viewer that pans and zooms asks for a part of a picture at the size of its window, and lays a mask of
class ids over it. `ImageView.render` (§38) drew the whole picture, bounded. The application that already serves
such parts does it with one resize of the whole array, the part as its box, and samples the mask at the centres of
the window's cells; its y axis grows upward.

**Decision.** `render(record, extent=, size=)`. `extent` is `(x0, y0, x1, y1)` in the stored picture's pixels, y
downward, as a `Boxes` states its boxes; `size` is a number (the longest side, never enlarged) or `(width, height)`
(exactly that many cells). A part is ONE resize of the whole array with the part as its box — never a crop resized:
the cells at the part's edge read the pixels beyond it, so two neighbouring parts meet without a seam. A part of
values keeps the whole plane's range, so every part of one picture is on one colour scale. An extent with no area
or reaching outside the picture is refused: the viewer knows the picture's size and asks for the part inside.

A `Mask` of class ids lies on a picture by the rule of §38 for a set of boxes (its own size its canvas), and is an
`Overlay` of `kind` `mask`. Its `cells` are taken on the RASTER's grid — each raster cell the mask cell under its
centre, nearest, a centre on a boundary the cell starting there — so they line up with the picture cell for cell at
any size and extent, and two class ids are never mixed. Its rows are the classes the whole mask holds with their
share: the legend, whatever part is drawn.

**Consequences.** Held against that application's own functions on 2026-11-28, its rows flipped (300 by 480
picture, 5 extents by 4 sizes): parts of a colour picture, of a grey one and of a plane of values 20 of 20 byte for
byte each; the cells of a mask of the picture's size 19 of 20 and of one a quarter its size 20 of 20; the legend
identical. The one mask tile differed in one row whose cells' centres lay exactly on a boundary between two mask
rows (y = 125.0): the rule here takes the row starting there, the other's upward arithmetic rounded to the row
before. A cell that is not finite is read as the nearest end of the range before a part is resampled (§38's rule
for a smaller picture); the other spreads it over the neighbouring cells.

A part reads the whole plane each time: its range, and the resize's own copy of it. A viewer serving many parts of
one very large picture pays that per part (the amendment below lets it hold the picture instead). A mask of several
planes, uneven mask rows and cells centred on their positions are a domain's and are not drawn here.

**Example.**

```python
tile = ImageView().render(record, extent=(100, 50, 340, 200), size=(256, 160))
tile.data.shape                         # (160, 256, 3)
tile.x.start, tile.x.step               # (100.0, 0.9375)
[o.kind for o in tile.overlays]         # ['boxes', 'mask'] — the mask's cells: (160, 256)
```

**What you may change.** Add a resampling choice as a setting of the view. Not a crop resized (the seam comes
back), not a mask interpolated, and not a range read from the part.

### Amendment: a caller drawing many parts holds the picture (2026-12-01)

**Context.** Every part read the WHOLE picture again: the plane's range, a second check for missing cells, and the
copy PIL resizes from. Measured on a 24-megapixel picture, one 512 × 512 part: a plane of values 8.2 ms (the range
3.2, the second check 1.3, the copy 2.7, the resize 0.4), one with missing cells 33.1 ms (its gaps filled over the
whole plane each time), a colour picture 8.4 ms (the copy 6.9, the resize 1.0), a grey one 1.0 ms (its copy shares
the memory). A viewer serving tiles pays that for every tile.

**Decision.** `ImageView.held(record)` reads the picture once — the entry's raster, its plane's range, where its
boxes and masks lie — and answers a `HeldPicture`, whose `render(size=, extent=)` answers what
`ImageView.render(record, size=, extent=)` answers. The resize's copy is made on the first part asked and kept.
`ImageView.render` is `held(record).render(...)`: one path, so the two cannot differ. The view still keeps no
state; the caller keeps the held picture for as long as it draws parts of it. Rejected: cutting a window around the
part before resizing it — a colour part 7 times faster, but 1 493 of 2 000 random colour parts came out different
(PIL rounds the box's coordinates differently once they are moved) and parts of values by up to 1.3e-3; and the
range handed in as an argument, which saves the range and not the copy, most of a colour part's cost.

**Consequences.** Measured on the same picture, 300 random parts each compared with `render`'s: values 8.2 → 0.46
ms, values with missing cells 33.1 → 0.49 ms, colour 8.4 → 1.17 ms, grey 1.0 → 0.56 ms, every part byte for byte;
held in 11, 40, 8 and 2 ms. The kept copy costs four bytes a pixel for a colour picture (PIL keeps three planes in
four bytes) or a plane of values (PIL copies it), none for a grey picture. A held picture is the record as it was
when held: a part drawn after its arrays changed may show them as they were.

**Example.**

```python
picture = ImageView().held(record)                              # the range read, nothing resized yet
picture.render()                                                # = ImageView().render(record)
tile = picture.render(extent=(100, 50, 340, 200), size=(256, 160))  # the copy made once; each part only resized
```

**What you may change.** Where a caller keeps a held picture and when it lets it go. Not a cache inside the view (a
view keeps no state), and not a part that differs from `render`'s.

## 45. A kept row carries the name of what it was made from (`MadeFrom`, 2026-11-29)

**Context.** `Derive` names its rows by its inner ops and `files`. A step that keeps a row computed from ANOTHER kept
row was right only when it held the earlier step inside its own `ops`. Across a step that makes
several records of one that cannot be written: `BoxesToRecords` cannot be inside a `Derive`, which keeps one record's
values under that record's id. So a step kept per box was named by its own ops alone. Measured on 2026-11-29 with
two boxes whose vectors are `[3, 4]` and `[6, 8]`: lengths 5 and 10; with the model's `scale` set to 10 the model
ran again and the per-box step did not — it read 5 and 10 where the truth was 50 and 100.

**Decision.** The record carries the name. Every record a `Derive` hands on, computed or read, carries
`made_from: MadeFrom(<the name its values are kept under>)`; `derive()` hands a parent's entry to the record it
makes; and a `Derive` adds the name the arriving record carries to its own
(`producer_hash("<own name> made from <carried name>")`). A record that carries none is named as before, so every
row kept before this is still found. The entry is an object and no text: both programs that list a record's
entries as its values skip an object (as they skip `frames`) and would have shown a text as a value of the record.

Rejected: naming the earlier step in the later one's config (`after:`) — forgotten once, the rows are stale again
with nothing to say so. Rejected: a `Derive` that holds the one-to-many step and keeps each new record under its own
id — it would have to list a record's children to read them back, a second index for the same thing. Rejected:
only a record made from another adds its parent's name — two `Derive`s at one level would stay independent, and the
stale read would stay for whoever did not nest them.

**Consequences.** Two `Derive`s in a row are named in a row whether or not the second reads the first: change the
first and the second computes again, and two programs share a step's rows only where the kept steps before it are
the same. A step before a `Derive` that is in no `Derive`, and a step that builds a new record without `derive()`,
are not seen. The name can differ from one record to the next, so a `Derive` holds one set of tables per name it
has met; the chained name is made from the two names as text, so no weights file is read again. Reading a kept
record costs what it did: 48.5 µs before and 47.4 µs after with one small op wrapped, 83.3 and 80.8 µs with five,
measured in one process. A one-to-many op among a `Derive`'s `ops`, and a record whose own data has an entry
called `made_from`, are refused in words.

**Example.**

```python
kept = Derive(ops=[Embed(scale=1.0)], outputs=["box_latent"], store=store)          # per picture
per_box = Derive(ops=[Length(field="latent")], outputs=["length"], store=store)     # per box
boxes = list(Stream(source=[picture], ops=[kept, BoxesToRecords(rows={"box_latent": "latent"}), per_box]))
boxes[0]["made_from"]            # MadeFrom(name='…'): the per-box op AND what the picture's values came from
kept.producer                    # follows no keeping step: producer_hash([Embed(scale=1.0)]), as before
```

**What you may change.** Let a `Derive` name the entries it reads, so that it follows only the steps that wrote
them. Not a `Derive` named by its own ops alone, not the entry as a text, and not a second place that chains the
names: `Derive._ready` is the one.

## 46. What is no picture says what it is, and a dataset is summarized as one of them (`Series`, `Scatter`, `Table`, 2026-11-29)

**Context.** A drawing view answers a `Raster` (§38). Everything that is no picture — a spectrum, a histogram, a
map of points, a table of counts, a confusion matrix — reached its reader as a bare mapping of arrays, and the
reader told them apart by shape. One page's rule was: the first two arrays are the plot, the rising one is the axis,
and where neither rises they are points. That rule was run on five payloads on 2026-11-29: a spectrum with rising
frequencies was a line; the same spectrum with its frequencies falling was drawn as points; one whose level
happened to rise was a line with the level along the axis; four constellation points listed in the order of their
first coordinate were a line, and in another order points. Three of five wrong, and nothing in the data was wrong.
Seventeen such shapes were counted across four programs, each with a drawing of its own.

**Decision.** Three more payloads beside `Raster` and `Overlay`, each saying what it is: `Series` (the positions
`x`, in any order, and one or more named lines of that length), `Scatter` (an id per point, two or three
coordinates, optionally a value per point) and `Table` (named columns of one length, or a matrix with a label per
row and per column). A payload that cannot be what it says is refused where it is built (`PayloadError`), so a
wrong one never reaches a reader. `payload_json` writes each as ONE plain-JSON form naming its kind under `payload`;
`payload_from_json` reads it back.

A **summary** is the first thing that answers them: a class registered under the category `summary` that reads one
entry of every record and folds a dataset into a payload — `ClassCounts` a `Table`, `Histogram` a `Series`,
`BoxSizes` a `Scatter`. It mirrors a view: `reads(field)` where a view has `draws(field)`, `summaries_for` where
there is `views_for`, settings as constructor parameters.

**What was weighed.** A tag added to the mappings in use (`{"kind": "series", "freqs_hz": …}`): the reader still
has to find which array is the axis. One `Chart` type with a `kind`: its fields would be the union of the three,
most of them unused at a time, and the refusals could not be stated. `Raster.kind` and `Overlay.kind` already mean
something else (a picture or values; boxes or a mask), so the three are told apart by their class and, in the JSON
form, by `payload`. A summary as an op in a stream: an op sees one record, and a fold needs the walk.

**Consequences.** In the JSON form lines and columns are lists, because a reader may sort a mapping's keys (a
script engine does, for names that look like numbers); a number that is not finite is `null`, since JSON has no
word for it. A `Raster` has no JSON form — its cells go as a picture. A summary reads through
`projection.project` with the one entry it names, so a source that can leave pictures undecoded does. `BoxSizes`
names a point as `BoxesToRecords` names the record of that box (`derived_id`, `box_region`), so a point leads to
its box. `Histogram` holds every number it reads before it bins them: one float a record.

Not done here: no program draws these payloads yet, and none of the seventeen shapes is replaced — each is its
own change, in the program that builds it.

**Example.**

```python
ClassCounts(entry="boxes").summarize(pictures).rows()
# [{'class': 'cat', 'boxes': 2, 'records': 2}, {'class': 'dog', 'boxes': 4, 'records': 3},
#  {'class': 'bird', 'boxes': 0, 'records': 0}]
payload_json(BoxSizes(entry="boxes").summarize(pictures))["payload"]        # 'scatter'
```

**What you may change.** Add a summary, or a field a payload needs to be drawn without guessing (`Series.step` is
one: the width of the bins its values count). Not a second JSON form for a payload, not bare arrays handed to a
reader, and not a payload built without its checks.

## 47. Which box a record is, is read by its parent's id (`box_of`, 2026-11-30)

**Context.** A consumer that scores records needed to know whether a record is a box's record (`BoxesToRecords`), and
of which set: a metric that matches the boxes of a picture with each other gives another value read one box at a
time (measured 2026-11-30: 0.5 per picture, 1.0 per box for two annotated boxes under one detection), so it must
refuse a box's record. The region a box is named by was written by `box_region` and read by `split_box_region`, but
nothing gave the part after the `@` of a record's id. A consumer would have cut it with an `rpartition` of its own,
which the record-id rule forbids, and which is wrong where a file's own name holds an `@`.

**Decision.** `box_of(record)` in `record_id.py`: the record's id must begin with `derived_id(<its parent_id>, "")`,
and the rest is read by `split_box_region`. A record without both ids, one whose id does not begin with its parent's,
and a region that names no box all answer `None`. The id alone is never cut.

**Consequences.** The one spelling stays here: `derived_id` writes it, `split_box_region` and `box_of` read it. A
box's record made by anything but `derive` (and so without `parent_id`) is not known as a box.

**Example.**

```python
boxes = BoxesToRecords(boxes="target")({"record_id": "d#k1", "target": Boxes(boxes=[[0, 0, 2, 2], [1, 1, 3, 3]])})
box_of(boxes[1])                         # ('target', 1)
box_of({"record_id": "d#photo@target.2"})   # None: no parent, so the id is not cut
```

**What you may change.** A record kind beside boxes, read the same way. Not a reading of the id without its parent's.

## 48. A record's parts are made by the graph their set's type names (`part_records`, 2026-11-30)

**Context.** A record may hold parts: a picture its boxes, a capture its regions, a region the bursts inside it. A
reader that shows one part — an app's view of one box, a tool that draws a record — needs the part as a record of its
own, with a picture of its own. Each reader had its own rule: one cut a box out of the record's picture by reading
where the box lay — a box stated in pixels, or a domain's region carrying its pixel box and its picture's size under
`extras`, a convention a domain wrote for that one reader — another drew no part at all. A third kind of part, or a
third level (the bursts of a region), would have needed a third rule in every reader. The user's rulings (2026-11-30): a part is extracted by a graph that returns it, the graph belongs to the
project that owns the data, the readers only include it — "do not write project specific code, only implement a
mechanism to include it" — and it works for any hierarchical representation, not image and boxes alone.

**Decision.**

- **The set's type names its graph.** A class attribute `part_graph` — a path beside the module that sets it, or an
  absolute one — and `part_graph_reads`, the graph's setting that takes the set's entry. The package that owns the
  type writes both; recordstream keeps no list of graphs and no registry: the type itself is asked, as a drawing
  view is found by its category and never by a list.
- **One run, `part_records(record, entry)`.** The graph is loaded with `{<part_graph_reads>: entry}` laid over it —
  confluid's own broadcasting, one precedence rule — fed the one record, and run in two steps: its ops up to and
  including the first that makes several records of one make the parts' records; the rest run once per part, so a
  part that fails fails alone, its reason kept. A part is kept under the place its id names
  (`<record id>@<entry>.<place>`, `derive` with `box_region`), never by its place among what the graph made.
- **One reader at any depth.** `read_record` already read a record the stream's own ops made, at any depth. It now
  goes one `@` at a time: what the stream's ops make of the listed record is theirs; below the deepest record they
  made that the id begins with, each `@` is one level of parts made by `part_records` with that level's set's type's
  graph. No second function answers "the record of this id"; the rule for the listed record an id starts from is
  `listed_root`, public, so a reader that only needs the listed record asks it instead of matching ids.
- **`Boxes` names recordstream's own graph** (`graphs/box.yaml`, package data): `CutBoxes`, one record per box
  (`BoxesToRecords`' records) given the pixels its box covers — placed by `describe_record`'s rule for the picture a
  set lies on, cut by `Raster.outlined`'s cell rule from `describe.raster_of`'s raster. Nothing new decides where a
  box is or which pixels it covers.

**Consequences.** A reader shows a part with no rule of its own: it asks `part_records` or `read_record`. A domain
whose regions are not pixels ships the graph that turns one into a record (its samples cut out, a spectrogram drawn)
and names it on its type; the readers change nothing. A type that names no graph has no parts, refused in words. The
graph is loaded on every call: a reader that shows many parts of one record asks `part_records` once and keeps the
records. A part a graph makes is named by the set's entry, so a set renamed between two reads names other parts.

**Example.**

```python
parts = part_records({"record_id": "pictures#3", "image": Image(picture), "target": Boxes(...)}, "target")
parts.records[0]["record_id"], parts.records[0]["image"].shape     # ('pictures#3@target.0', (24, 16, 3))
read_record(captures, "$DATA_ROOT#a.sigmf-meta@regions.2@bursts.0")  # two levels of parts, each by its type's graph
```

**What you may change.** Another step in a type's graph, another type naming a graph, a reader asking for parts.
Not a rule of a part in a reader, not a list of graphs kept beside the types, not a second reader of an id.

## 49. Tags are kept beside the data, by id, one file per machine, lines only added (2026-12-01)

**Context.** A person reviewing a dataset, or a step scoring one, wants to say something ABOUT a thing — this record is
`hard`, this box is `ambiguous`, this dataset is a `benchmark` — and to find the things said so later, in another
program. The thing cannot hold it: a Hub dataset cannot be written to, a file is the original, and a tag written into
a record's file would leak into everything that reads it. Several programs show the same data at once (a curation
app, an annotation app) and each may tag; the data folder is synced between machines by a tool that compares sizes.
The user's choice (2026-12-01): one store of tags, shared by every program, keyed by the ids recordstream already
gives — never a store per app.

**Decision.**

- **A tag is a word kept for an id.** The ids are the ones that exist: `dataset_uri` for a dataset, `<dataset>#<key>`
  for a record, `<record id>@<entry>.<place>` for a part. The store knows no level; the three never meet. A tag is one
  word (`TAG_WORD`), because a filter reads a comma or a space as the end of a word.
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
- **One shared folder, and a dataset named on every machine** (user approval 2026-12-01). Programs that share tags
  name `SHARED_FOLDER` (`$DATA_ROOT/tags`), never a copy of the text; a folder naming an unset variable is refused, as
  it would otherwise be made under its literal name where the program runs. A folder of files has no `dataset_uri`,
  and its `file://` place differs per machine, so a dataset's tags are kept under `dataset_id`: the `dataset_uri`, else
  the folder named by its root (`$DATA_ROOT#captures`), else its place. Record ids are left as they are: giving
  `FilesSource` a `dataset_uri` would have changed every id a store keeps.

**Consequences.** A tag set in one program is seen by the next read of every other, on every machine after a sync.
The files only grow; a removed tag is a line, so a record's history is one search of the folder. A tag whose record
was renamed stays under the old id until something lists it. A box is named by its place in its set, so a set a
person edits renumbers its boxes: a program that lets a person edit boxes must move their tags when it writes the
set, never leave them under the old places.

**Example.**

```python
store = TagStore(folder="$DATA_ROOT/tags", by="review")
store.add(["$DATA_ROOT#captures/a/1.png", "$DATA_ROOT#captures/a/1.png@target.2"], "suspect")
list(TaggedSource(source=FilesSource(root="$DATA_ROOT/captures"), store="$DATA_ROOT/tags", having=["suspect"]))
```

**What you may change.** Another reader of the store, another word rule only together with the filter that reads it.
Not a tag written into a record's data, not a file rewritten, not a store per program, not a tag kept for a place.

## 50. A kernel has an implementation per backend, and a track picks one (`recordstream.compute`, 2026-12-04)

**Context.** Every op ran on the CPU. A GPU was reachable only by writing an op a second time for a framework and
naming that second class in the graph, so the graph decided the hardware and a machine without that hardware could
not run it. Measured 2026-12-04 on an Apple M-series machine (torch 2.13 on its GPU, complex64, results equal to
scipy's within 9e-7), the whole call each time, input from host memory and result back in it:

| call | scipy, 8 threads | torch on the GPU |
|---|---|---|
| one FFT of 4 194 304 samples | 33 ms | 1.8 ms |
| 512 FFTs of 65 536 samples in one call | 14 ms | 11 ms (2.7 ms of it computing) |
| one FFT of 16 384 samples | 0.03 ms | 0.3 ms |
| the first GPU call of a process | — | 73 ms |

So a GPU wins by a wide margin on a large call, barely on a batch whose transfer dominates, and loses on a small
one. Which backend is right depends on the call's size and on the machine, never on the op alone. A profile of one
analysis workload the same day put 48 % of its time in three inner functions of ops that are thousands of lines
long: the op is too coarse a unit to implement once per framework.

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
  least 10 % faster (measured 2026-12-04: torch on the CPU read 1 % faster than numpy at some sizes, inside the
  timing's noise). Calibration is an explicit command (user choice
  2026-12-04), never timings taken on the first real calls: those would slow the first runs and vary with the
  data.
- **Data stays in host memory between kernels.** An implementation moves its input in and its result back. That
  costs a transfer per call, and buys two things: every implementation is interchangeable with the reference, and
  a timing that includes the transfer makes the fastest backend per kernel also the fastest path through a chain.
- **The reference is the truth.** `calibrate` compares each backend's result with the reference before timing it
  and stores no timing for one that disagrees; `parity(kernel)` gives a test the same comparison.
- **A failing implementation falls back once, visibly**: the next backend runs the call, the error is in
  `usage().fallbacks`. `RECORDSTREAM_COMPUTE_STRICT=1` raises instead.
- **Unset, the machine's track is `measured`, and without a table that is the reference.** A machine that never
  calibrated computes exactly what it computed before this record.

**Consequences.**

- A graph runs on any machine: a backend the machine lacks is passed over.
- The gain of a kernel is bounded by the share of time it holds, and a kernel called many times with small inputs
  gains nothing until its caller hands it the batch. Finding kernels is profiling work, per package.
- A chain of kernels pays a transfer at each one. A node that must stay on the device registers its own
  implementation; data resident on a device BETWEEN nodes is not offered.
- A track is held per thread and task (`contextvars`): a thread or a worker process started inside a step starts
  on the machine's track.
- `compute` is a reserved step key: an op with a constructor parameter of that name cannot be written in a `flow:`.
- `import recordstream` still imports no framework: a probe runs when a track first names its backend.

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
compiler where the machine has it and the kernel an implementation for it, else on the reference.

**What you may change.** Add a backend (`register_backend`) or a kernel's implementation freely. Keep: the
reference on `cpu` for every kernel; host memory at a kernel's boundary; one precedence rule (the nearest track
replaces, nothing merges); no timing stored for a backend that disagrees with the reference; no framework imported
by `import recordstream`. Offering device-resident data between nodes, or lazy calibration, is a new decision.

## 51. A model's step writes what is inside the model, a row per record, and one place calls the model (`ModelPredict(raw=, taps=)`, `forward`, recorded 2026-12-04)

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
  feature map.
- The op's parameters are only ever appended, never inserted: a saved node of a visual editor holds its settings
  in their order.

**Consequences.** A prediction and an analysis read one forward. A tapped model that splits a batch runs one record
at a time. The raw answer and the taps are the model's step's own: a later step may add to the record, never
rewrite them (§39).

**Example.**

```python
step = ModelPredict(model=detector, kind="detection", output="predictions", raw="answer",
                    taps={"feature_map": "backbone.layer4"})
sorted(step({"image": picture}))                 # ['answer', 'feature_map', 'image', 'predictions']
output, tapped = step.forward(batch, gradients=True)   # the model's tensors, the graph kept
```

**What you may change.** Another thing the step writes, appended as a parameter. Not a second place that calls the
model, not a tapped row guessed for a record, and not a parameter inserted before an existing one. Pins:
`tests/test_ops_predict.py::TestTheRawOutputAndTheTaps`, `::TestATapGivesOneRowPerRecord`,
`::TestAModelThatResizesInsideItselfSaysWhere`, `::test_frame_is_appended_last`.

## 52. A graph's settings file is read here, and its nodes are named without an editor (`recordstream.flow.settings`, 2026-12-04)

**Context.** A graph names the parameters a person tunes in its `app:` block, and the values they change are kept in
`<graph>.settings.yaml` beside it. The code that reads that file — which line names which node, what is refused, how
the two are loaded together — lived in a visual editor's package. So every program that RUNS a graph with its
settings had to install and import the editor: a viewer's panes, a curation app, a test of a shipped graph. And the
check of each line needed the editor's whole drawing model (sockets, wires, positions) only to learn three things per
node: its name, its class and its parameters. A graph could not be run with its settings from a script, a command
line or an agent's tool without the editor.

**Decision.**

- The settings file's rules are recordstream's: `recordstream.flow.settings` (`settings_path`, `declared_settings`,
  `read_settings`, `set_setting`, `composed`, `load_graph`, `SettingsError`), with the YAML text patcher they use
  (`recordstream.flow.yamltext`). They moved whole; no rule changed.
- `setting_nodes(graph)` reads the nodes off the document itself (`confluid.load(until="document")`): one node per
  `!class:` marker, named as `Tracer` names it, with the constructor parameters a value is typed into. A parameter
  another node is wired into is none of them — by name (`WIRED_SLOTS`, the engine grammar), by annotation (an item
  or a configurable class), or because the document puts a marker or a reference there. Nothing is built.
- `load_graph` checks the settings file against those nodes, then loads graph and settings as one document by
  confluid's `include:` rule.
- The class a short name stands for is found by `recordstream.flow.classes.resolve_target`, one entry point at a
  time. It moved with the node listing, so one process keeps one list of entry points still to import.
- A visual editor keeps its own node list (it draws from its model) and pins it equal to `setting_nodes`.

**Measured 2026-12-04.** On every graph file of the workspace that holds a node (335 files)
`setting_nodes` answered the same names, classes and parameters, in the same order, as the editor's model; none
differed.

**Consequences.** A graph runs with its settings wherever recordstream is installed. PyYAML is a declared
dependency. The naming rules exist twice (here and in an editor's model), held equal by the editor's test; a change
here that the editor does not follow fails there.

**Example.**

```python
from recordstream.flow.settings import load_graph, setting_nodes

[node.name for node in setting_nodes(graph)]     # ['numbers', 'stream']
load_graph(graph, settings)["numbers"].stop      # 5 — count.settings.yaml holds `numbers.stop: 5`
```

**What you may change.** How a value is spelled on its line, and a further way to name a node that confluid's own
broadcast delivers to exactly that node. Not: a setting written into the graph, a second precedence rule beside
`include:`, a line that names nothing left to a warning, or a node listing that builds the graph's objects. Pins:
`tests/test_flow_settings.py`, `tests/test_short_name_lookup.py`.

**Amendment 2026-12-04 — a graph runs on one record by four functions (`recordstream.flow.session`).**
`describe_graph`, `run_graph`, `rerun_node` and `set_setting` are the calls a script or a tool makes; each is a few
lines over what exists: `setting_nodes` and `read_settings` to describe, `load_graph` and `Tracer.run` to run,
`Tracer.rerun_from` to rerun, the text patcher to set. A value for one run is a settings line laid over the file in
memory (`load_graph(text=)`), so it is named, checked and delivered exactly as a line of the file is, and nothing is
written. The record is a record, or a file read through the format registry (`ReadFile`). The module changes a
settings file only through these four. Pins:
`tests/test_flow_session.py`.

**Amendment 2026-12-04 — the model and the edits of a graph are here too (`recordstream.flow.document`).** The class
`Graph` holds the texts of a graph's files, derives the drawing model (nodes with typed sockets, wires, located
problems) and carries every edit: a parameter, a step, a card, a wire, a rename, the subgraph edits. Each edit
patches the YAML text, is derived and checked, and is refused unchanged when it adds a problem. They moved here from
an editor's document class, which keeps what only an editor has — the undo history, the saved baseline, the layout
file — as a subclass. The two meet in hooks `Graph._commit` calls after an edit passed its check (`_accepted`,
`_renamed`, `_members_shifted`, `_members_reordered`, with `_places`, `_fresh_settings`, `_derived` and `_one_edit`
around them); in `Graph` they do nothing. `Graph.write()` compares with the disk at that moment and keeps no
baseline. Not here: a history, a drawing's positions, a web import. Pins: `tests/test_flow_graph.py`,
`tests/test_flow_document_*.py`.

**Amendment 2026-12-04 — the graph itself is changed by one call an edit (`flow.session`).** `set_param`,
`add_step`, `remove_step`, `add_node`, `add_wire`, `remove_wire` and `rename_node` each open the graph as a `Graph`,
make one of its edits, write the files it changed and answer plain JSON: the `files` written and the `node` the edit
names. They hold no rule: what is refused, and in which words, is `Graph`'s. A call is whole — the graph is read
from disk, changed and written, with nothing held between two calls — so a tool needs no session object to edit.
A rename is refused while a line of the settings file names the old node, as `Graph` refuses it. Pins:
`tests/test_flow_session_edits.py`.

## 53. The graph session is served to an AI client as tools, one per function (`recordstream-mcp`, 2026-12-04)

**Context.** A graph can be described, run on one record and changed by eleven functions (`flow.session`, §52). An
AI client reaches a program through MCP tools. The tools for graphs were planned inside a visual editor, which a
client would then have to start and keep running to change one line of a YAML file.

**Decision.** `recordstream/mcp_server.py` is an MCP server (`liquifai.mcp.LLMSafeMCPServer`) started as the console
script `recordstream-mcp`, behind the extra `recordstream[mcp]`. It registers one tool per function of
`flow.session`, with the function's arguments and answer. Three things are the server's own. A run is kept by id
(`run-1`, …; the last eight), because a tool call cannot carry a run object. Every tool answers what its function
raises as `{"error": <the function's words>}`, so a model reads the located refusal and corrects its call.
`run_graph` takes the record as `record` or as `file`, two arguments of one type each, because a union in a schema
is refused by strict clients.

**Consequences.** A graph is changed by a client with nothing running but the server, in the environment that has
the graph's classes. The server holds no graph between two calls and no rule of an edit. Runs are lost when the
server stops. The MCP SDK is installed by the extra only, and `import recordstream` never reaches it.

**What you may change.** The number of runs kept, and a tool for a function added to `flow.session`. Not: a rule
of an edit or of a run in this module, a tool that raises, an argument with two types, or state on disk. Pins:
`tests/test_mcp_server.py`.

## 54. The Rust crate follows the Python kernel, name by name and word by word (`rust/recordstream`, 2026-12-04)

**Context.** A graph of analysis steps was timed on one record (a two-step graph over a capture of 120,000
samples, 2026-12-04): loading the graph took 2 ms, its first step 1 µs, its second 163 ms, of which 83% in one
function called about 2,000 times per record, each call a handful of small numpy calls. The engine costs almost
nothing; the time is the interpreter's, inside an op. An op written in Rust needs a record to take and a kernel to
run in, and a graph that runs with no Python needs both on the Rust side.

**Decision.** `rust/recordstream` holds the record model and the step kernel: `Record` (an ordered map), `Value`
(nothing, a truth value, a number, a text, a list, a mapping, an `Array`, an `Item`), `resolve_entry` with Python's
rule, the `Op` trait, and `Flow` over `FlowStep`s with `from`, `merge_from`, `bind` and `outputs`. Every reference
is checked in `Flow::new`, before the first record, and each refusal Python words is written in the same words. The
crate is its own Cargo workspace under `rust/`, imports no Python and is not loaded by the package.

Three things differ, on purpose. An op names the parameters it takes, so a `bind` to another is refused where
Python sets any attribute. A `bind` to an entry a record lacks names the step and the keys where Python raises a
bare `KeyError`. A branch gets a copy of the record that shares its arrays and items where Python makes a deep
copy: an op takes its record by value and cannot change what another branch holds.

**Consequences.** A graph means the same on both sides, and a message reads the same whichever side ran it. The
crate grows by what a graph needs next: reading a `flow:` document needs the configuration loader in Rust; the
tracer, subgraphs, expanding steps, workers, compute tracks, sources and storage are not there. Two kernels now
hold one grammar, so a change to the grammar is a change to both, and only the tests of each side hold them
together.

**What you may change.** The value kinds an `Array` or a `Value` holds, and what the crate implements next. Not:
a grammar or a refusal that differs from Python's without a row in `docs/rust.md`, a Python import in the crate, or
a domain's item in it. Pins: `rust/recordstream/tests/`.
