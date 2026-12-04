# The model boundary: datasets in, predictions out

RecordStream owns the data on both sides of a model: the dataset a trainer consumes, and the
prediction it emits. This page covers the three surfaces that sit on that boundary.

## `ensure_record_dataset` — normalize a wired dataset slot

A config can wire a dataset slot to a `Stream`, another torch `Dataset`, a bare source, or a plain
list of records. Normalize once, and the rest of the pipeline (target detection, label encoding,
collate, metrics) can assume record items unconditionally:

```python
from recordstream import RecordSource, ensure_record_dataset

dataset = ensure_record_dataset(self.train_set)   # -> a map-style Dataset of records
```

A `Stream` comes back **as-is** — identity matters, because a label-encoding Stream carries its
`class_names` and re-wrapping would lose it. Anything else is wrapped in a `Stream`, which makes it
both map-style and record-yielding.

`RecordSource` is the contract it enforces (`Dataset | Iterable[Record]`), named once so a consumer
annotates `Optional[Lazy[RecordSource]]` instead of inventing its own union.

## Prediction-output contracts (`recordstream.outputs`)

What a model's eval-mode `forward` returns, declared as typed dicts so metrics, sinks and
visualizers read known keys instead of guessing whether a tensor is logits, probabilities, or
argmax'd class ids:

| Contract | Keys |
|---|---|
| `ClassificationOutput` | `logits` `[B, C]`, `probs` `[B, C]`, `class_idx` `[B]` |
| `DetectionOutput` | `boxes` `[N, 4]` xyxy absolute pixels, `scores` `[N]`, `labels` `[N]` |
| `SegmentationOutput` | `logits` `[B, C, H, W]`, `probs` `[B, C, H, W]`, `mask` `[B, H, W]` |
| `RestorationOutput` | `image` `[B, C, H, W]` — the restored image, in the input's value range |

That guess is not hypothetical: two independently-written detector wrappers agree that `boxes` is
xyxy in absolute pixels only because `DetectionOutput` says so.

`RestorationOutput` carries **one** key while the others carry three, and that asymmetry is the
contract doing its job rather than an unfinished row. The other tasks emit something that needs
interpreting — `logits` are not `probs` are not `class_idx` — whereas an image-to-image model emits
the answer directly, so the thing a consumer needs told is exactly that: the array under `image` is
a picture in the input's units, not logits to be softmaxed and not a residual to be added back.
`restoration_output()` therefore transforms nothing; it exists so every backend spells the wrapping
identically. The residual is deliberately absent — it is `input - image`, and a key a consumer can
compute is a second place for the two to disagree.

Each contract is **generic in the array type**, so the same declaration describes a torch run and a
numpy/TF/JAX one:

```python
from recordstream import ClassificationOutput

def predict(self, x) -> ClassificationOutput[np.ndarray]: ...   # a non-torch backend
```

A bare `ClassificationOutput` means "whatever array type". The **builders** are the only torch part
— `softmax` and `argmax` are library calls, not type declarations:

```python
from recordstream import classification_output

def predict_step(self, batch, batch_idx):
    return classification_output(self(x))     # logits -> the full contract
```

Detection deliberately has no builder: its boxes come from the detector's own interface, so the
dict is built inline at the call site rather than invented from logits.

## What the model itself answered (`ModelPredict`'s `raw` and `taps`)

`recordstream.ops.predict.ModelPredict` runs a model on each record and writes the prediction as a record entry
(a `Label`, `Boxes`, a class mask, an image or an `Embedding`, by `kind`). Two settings write more of the same
forward beside it, for a step that needs the numbers behind the prediction: the scores of every class, or the
output of a layer inside the model.

| setting | default | what it writes |
| --- | --- | --- |
| `raw` | `""` (nothing) | under the entry it names, the model's own output for the record, before it is turned into the prediction |
| `taps` | `{}` (nothing) | `{entry: module path}` — under each entry, the output of that module inside the model, as an array |

`raw` is an array when the model answers one (a classifier's row of scores, one value per class). It is a mapping
of arrays when the model answers a mapping or an object: a detector's `boxes`, `scores` and `labels`.

```python
import numpy as np
from recordstream.ops.predict import ModelPredict

def model(batch):                                    # one row of scores per record
    return np.array([[0.1, 2.0]] * len(batch))

out = ModelPredict(model=model, kind="classification", raw="logits")({"image": np.zeros((8, 12))})
out["predict"].value      # 1 — the class, as without `raw`
out["logits"]             # array([0.1, 2. ]) — what the model answered for this record
```

`taps` names modules by their dotted path in the model (`backbone.layer4`, or `body.0` for the first module of a
`Sequential` called `body`). The model must be a torch module: the path is the one its `get_submodule` takes.

```python
import torch
from recordstream.ops.predict import ModelPredict

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(6, 4))
        self.head = torch.nn.Linear(4, 2)

    def forward(self, batch):
        return self.head(self.body(batch))

op = ModelPredict(model=Net(), kind="classification", device="cpu", taps={"latent": "body"})
first, second = op.predict_batch([{"image": torch.zeros((2, 3))}, {"image": torch.ones((2, 3))}])
first["latent"].shape     # (4,) — the record's own row of what `body` gave
```

In a config the same two settings are lines of the step:

```yaml
- !class:recordstream.ops.predict.ModelPredict
    model: !class:<your model wrapper> {checkpoint_path: runs/checkpoints/last.ckpt}
    kind: classification
    raw: logits
    taps: {latent: backbone.layer4}
```

A tap is refused, naming it, when:

- the model has no `get_submodule` (it is not a torch module) — leave `taps` empty for it;
- the path names no module of the model;
- the model's forward did not run the module;
- the model ran the module several times for one batch, each time on part of it, so its rows cannot be matched to
  the records — run that step one record at a time (`batch_size: 1`).

`ModelPredict.forward(batch, gradients=False)` is one forward without records: it takes the batch in the model's
own form and returns `(output, tapped)` as the model's tensors. With `gradients=True` the forward keeps its graph,
so the output or a tap can be differentiated with respect to the batch. `loaded_model()` returns the model as
every forward runs it: built, in eval mode, on the op's device.

## Predictions sinks (`recordstream.predictions`)

A predict/test loop calls `predictions_sink.write(prediction, metadata)` once per record and
`close()` at the end. `PredictionsSink` is that contract as a `@runtime_checkable` Protocol —
annotate the slot with it rather than `Any`, so a use site can't call `.write` on something that is
still a deferred marker.

`ClassificationPredictionsSink` is the classification implementation: read `probs` / `class_idx`,
resolve the class id to a label, build a top-k list, and thread a record through your ops.

```yaml
predictions_sink: !class:recordstream.predictions.ClassificationPredictionsSink
  class_names: !ref:class_id_to_label      # {0: "bird", 1: "cat", ...}
  top_k: 5
  confidence_threshold: 0.0                 # skip predictions below this top-1 probability
  ops:
    - !class:recordstream.ops.sink.RecordSinkOp
      sink: !class:mypkg.JsonSink() { path: ./predictions }
```

Each written record carries the original metadata plus `predicted_class_id`,
`predicted_class_label`, `predicted_confidence` and `predicted_top_k`, under a single `"metadata"`
key. Diagnostics identify a record by its **ordinal** in the run — the sink is modality-neutral, so
it never assumes a metadata key exists.

Like every configurable here it is **zero-arg constructible**: `ops` is required to *run*, not to
*build*, so the non-empty check fires on the first `write` rather than in `__init__`.

### Why this is a second sink protocol

`recordstream.storage.base.DataSink` takes a whole record (`write(record)`) and is what
`RecordSinkOp` adapts into an op chain. A predictions sink instead receives the model's output plus
the metadata of the record it came from, and builds the record itself — the two halves arrive
separately because a model emits a batch while the sink contract is per-record. Keep the two
distinct; collapsing them is tracked as a deliberate decision, not something to do by drift.
