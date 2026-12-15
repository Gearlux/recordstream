"""Run a task model over records — inference as ONE op in a pipeline.

This is what lets a graph (or any config) CARRY its inference: a source, its
preprocessing, and a ``ModelPredict`` op wired to a project's model wrapper compose
into one runnable pipeline — a viewer executes it per record and reads the stamped
fields back as layers, and the same document runs offline with ``recordstream run``.
The op lives here (not in a viewer or a project package) because it is fully generic:
the model is any callable ``model(batch)``, duck-typed — no torch import of its own.
"""

from dataclasses import replace
from typing import Annotated, Any, Dict, List, Literal, Optional, get_args

import numpy as np
from annotated_types import Interval
from confluid import configurable
from loggair import get_logger

from recordstream.algorithm import Algorithm, returns
from recordstream.items import Boxes, Embedding, Label
from recordstream.matching import ANY_TYPE

logger = get_logger(__name__)

#: What a model's output means — how it is stamped back onto the record.
PredictKind = Literal["classification", "detection", "segmentation", "restoration", "embedding"]

#: Where a torch model runs. ``auto`` picks the best AVAILABLE device (cuda > mps > cpu);
#: a named one runs there when this machine has it, else on the machine's best device.
DeviceName = Literal["auto", "cpu", "cuda", "mps"]


def available_devices() -> "list[str]":
    """The torch devices THIS machine can run — always ``cpu``, plus what probes true.

    Imports torch to probe, so call it only on a path that already involves a torch model
    (the op resolves its device lazily, on the first record, and only for a model that has
    a ``.to``).
    """
    devices = ["cpu"]
    try:
        import torch

        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
    except ImportError:
        pass
    return devices


#: The fields an output OBJECT (not an array, not a mapping) is read by when its raw form is asked for.
_RAW_FIELDS = ("logits", "probs", "boxes", "scores", "labels", "mask", "image")


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)  # type: ignore[no-any-return]


def _nth(out: Any, index: int) -> Any:
    """Element ``index`` of a batched output (a sequence, a batched array, or a mapping of batched arrays)."""
    if isinstance(out, (list, tuple)):
        return out[index]
    if isinstance(out, dict):
        return {k: (v[index] if hasattr(v, "__len__") and len(v) > index else v) for k, v in out.items()}
    if hasattr(out, "shape") and len(out.shape) > 0:
        return out[index]
    return out


def _first(out: Any) -> Any:
    return _nth(out, 0)


def _rows(out: Any) -> Optional[int]:
    """How many rows a batched output holds — a sequence's length, an array's first dimension — or ``None`` for
    one that is read by name (a mapping) or has no rows at all."""
    if isinstance(out, (list, tuple)):
        return len(out)
    shape = getattr(out, "shape", None)
    return int(shape[0]) if shape is not None and len(shape) > 0 else None


def _fields(out: Any, *names: str) -> Any:
    """``out[name]`` / ``out.name`` for the first name present."""
    for name in names:
        if isinstance(out, dict) and name in out:
            return out[name]
        if hasattr(out, name):
            return getattr(out, name)
    raise ValueError(f"model output carries none of {names} (got {type(out).__name__})")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / exp.sum(axis=-1, keepdims=True), dtype=np.float64)


def _image_hw(value: Any) -> "tuple[int, int]":
    """The (H, W) of an image field — HWC, HW, or CHW (1/3 channels first)."""
    arr = _to_numpy(value)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        return int(arr.shape[1]), int(arr.shape[2])
    return int(arr.shape[0]), int(arr.shape[1])


@configurable(category="op")
class ModelPredict:
    """Run a task model on ONE record and stamp its prediction as a record field.

    The model is any callable ``model(batch)`` — typically a project's checkpointed
    wrapper. Its real work (build the network, load the checkpoint) happens in its
    ``solidify()``, called lazily on the first record, so constructing this op is free.
    What gets stamped follows the field conventions a viewer reads back as layers:

    - ``classification``: ``output`` = the predicted class as a :class:`~recordstream.items.Label`
      (output shape ``[1, C]`` probs/logits, or a mapping/object with ``probs``/``logits``);
    - ``detection``: ``output`` = a :class:`~recordstream.items.Boxes` (per-image
      ``boxes``/``scores``/``labels``, pixel xyxy), its ``classes`` the model's ``class_names`` when it names them
      (the names its labels index, so the vocabulary travels with the boxes);
    - ``segmentation``: ``<output>_mask`` = an int class mask ``[H, W]`` (argmax over
      ``[C, H, W]`` logits when needed);
    - ``restoration``: ``output`` = the restored image array (channels-first is moved last);
    - ``embedding``: ``output`` = the record's row as an :class:`~recordstream.items.Embedding` (an encoder's one
      vector per record; a row that is no vector is refused).

    Args:
        model: The callable model (a checkpointed wrapper; solidified on first use).
        kind: What the model's output means — ``classification`` / ``detection`` /
            ``segmentation`` / ``restoration`` / ``embedding``.
        key: Record field fed to the model.
        output: Record field stamped with the prediction (``segmentation`` stamps
            ``<output>_mask``).
        device: Where a torch model runs — ``auto`` (default) picks the best available
            (cuda > mps > cpu); a named one is used when this machine has it, else the
            machine's best device is (said once in the log), so a pipeline written on a
            CUDA box runs on a machine without one. ``cpu`` is always present, so it is
            never moved to a GPU. Ignored for a model without a ``.to``.
        score: Classification only — record field the CONFIDENCE (max probability) is
            ADDED under, as a ``Label``. ``""`` disables it. Declared AFTER ``device``
            on purpose: canvas widget values are POSITIONAL, so a new parameter is
            APPENDED — inserting one mid-signature shifts every later widget on a saved
            canvas converted by a not-yet-restarted editor (measured: ``device: score``).
        batch_size: How many records a batching RUNNER may hand :meth:`predict_batch` per
            forward. ``0`` (default) = no opinion — the runner's own default decides;
            set it on the node to pin this model's limit. Appended last (see ``score``).
        frame: Detection only — the record entry whose SIZE the stamped boxes map to.
            A model fed a resized copy (a DETR postprocesses to its own square) answers in
            model space; naming the ORIGINAL image here scales boxes and canvas back to it.
            ``""`` keeps the input's own frame. Appended last (widget order rule).
        raw: Record field the model's RAW output for the record is written under, before it is turned into
            the stamped prediction: the row of scores a classifier gave, a detector's own mapping. ``""``
            (default) writes none. Appended last (widget order rule).
        taps: Record field -> the dotted path of a module INSIDE the model (``backbone.layer4``), whose output
            for the record is written under that field as an array. A torch model only (its
            ``get_submodule`` / ``register_forward_hook``); empty (default) taps nothing. Appended last.
            A batch's rows are matched to its records, so a model that runs the module on PART of a batch (a
            call per picture size) is refused for a batch, naming the tap: run such a step one record at a
            time (``batch_size: 1``).
        model_frame: The name of the frame the NETWORK saw each picture in, for a model that resizes inside
            itself. When set, the model's ``last_frames()`` — one ``(sx, sy, ox, oy)`` per record of the forward
            just run, from the picture it was handed into the one its network saw — is written into the
            record's ``frames`` entry (``recordstream.frames``). Blank (default) writes none. Appended last.
    """

    def __init__(
        self,
        model: Any = None,  # any callable model wrapper — naming a real type would force a torch-shaped import
        kind: PredictKind = "classification",
        key: str = "image",
        output: str = "predict",
        device: DeviceName = "auto",
        score: str = "score",
        batch_size: int = 0,
        frame: str = "",
        raw: str = "",
        taps: Optional[Dict[str, str]] = None,
        model_frame: str = "",
    ) -> None:
        if kind not in get_args(PredictKind):
            raise ValueError(f"ModelPredict kind must be one of {get_args(PredictKind)}, got {kind!r}")
        if device not in get_args(DeviceName):
            raise ValueError(f"ModelPredict device must be one of {get_args(DeviceName)}, got {device!r}")
        self.model = model
        self.kind = kind
        self.key = key
        self.output = output
        self.score = score
        self.device = device
        self.batch_size = int(batch_size)
        self.frame = frame
        self.raw = raw
        self.taps: Dict[str, str] = dict(taps) if taps else {}
        self.model_frame = model_frame
        self._tapped: Dict[str, Any] = {}
        self._tap_calls: Dict[str, int] = {}  # per tap, how often its module ran in the last forward
        self._ready: Any = None
        self._resolved_device: str = ""

    @property
    def produces(self) -> Dict[str, str]:
        """The entries written: the prediction as its ``kind`` stamps it, the score, the raw output and the taps."""
        kinds = {"classification": "Label", "detection": "Boxes", "embedding": "Embedding"}
        entry = f"{self.output}_mask" if self.kind == "segmentation" else self.output
        written = {entry: kinds.get(self.kind, ANY_TYPE)}
        if self.kind == "classification" and self.score:
            written[self.score] = "Label"
        written.update({name: ANY_TYPE for name in (self.raw, *self.taps) if name})
        return written

    @property
    def resolved_device(self) -> str:
        """The device the model was moved to — this machine's, resolved on the first record — or ``""`` before the
        first record and for a model with no ``.to`` (which runs wherever it puts itself). What an evaluation records
        as the device its times were measured on."""
        return self._resolved_device

    def _resolve_device(self) -> str:
        """The concrete device for THIS machine — resolved once, on the first torch model.

        A named device the machine lacks falls back to the machine's best one rather than
        refusing: a prediction is the same answer on any device, and a pipeline document is
        run on machines other than the one it was written on.
        """
        if not self._resolved_device:
            devices = available_devices()
            if self.device in devices:
                self._resolved_device = self.device
            else:
                self._resolved_device = "cuda" if "cuda" in devices else ("mps" if "mps" in devices else "cpu")
                if self.device != "auto":
                    logger.info(
                        f"ModelPredict: device {self.device!r} is not available on this machine — "
                        f"running on {self._resolved_device}"
                    )
        return self._resolved_device

    def _model(self) -> Any:
        if self._ready is None:
            model = self.model
            if model is None:
                raise ValueError("ModelPredict needs 'model' (a callable model wrapper)")
            if hasattr(model, "solidify") and callable(model.solidify):
                # a BUILD hook, never a replacement: a wrapper's solidify() may return its
                # inner network (RF-DETR's does), but the WRAPPER is the callable — adopting
                # the return value bypassed its pre/post-processing (measured: the raw DETR
                # dict reached the debatcher instead of per-image detections)
                model.solidify()
            if hasattr(model, "eval") and callable(model.eval):
                model.eval()
            if hasattr(model, "to") and callable(model.to):
                model.to(self._resolve_device())
            self._hook_taps(model)
            self._ready = model
        return self._ready

    def _hook_taps(self, model: Any) -> None:
        """Hook each tapped module once, so every forward leaves its output in ``_tapped`` by record field."""
        for field, path in self.taps.items():
            finder = getattr(model, "get_submodule", None)
            if not callable(finder):
                raise ValueError(
                    f"ModelPredict: taps name modules of a torch model, and {type(model).__name__} has no "
                    "get_submodule — leave `taps` empty for it"
                )
            try:
                module = finder(path)
            except AttributeError as missing:
                raise ValueError(
                    f"ModelPredict: tap {field!r} names the module {path!r}, which {type(model).__name__} does not "
                    f"have ({missing})"
                ) from missing

            def keep(_module: Any, _inputs: Any, output: Any, field: str = field) -> None:
                self._tapped[field] = output
                self._tap_calls[field] = self._tap_calls.get(field, 0) + 1

            module.register_forward_hook(keep)

    def _call(self, batch: Any, gradients: bool = False) -> Any:
        model = self._model()
        try:
            import torch  # noqa: F401
        except ImportError:
            return model(batch)
        with torch.set_grad_enabled(gradients):
            if self._resolved_device:
                if hasattr(batch, "to"):
                    batch = batch.to(self._resolved_device)
                elif isinstance(batch, list):
                    # a detection batch is a LIST of tensors — each rides to the device
                    batch = [v.to(self._resolved_device) if hasattr(v, "to") else v for v in batch]
            return model(batch)

    def loaded_model(self) -> Any:
        """The model as every forward of this op runs it: built (``solidify``), in eval mode, on the op's device,
        its tapped modules hooked. Built on the first call, the same object from then on."""
        return self._model()

    def forward(self, batch: Any, gradients: bool = False) -> "tuple[Any, Dict[str, Any]]":
        """ONE forward of the model on a batch already in the model's own form, nothing converted.

        What :meth:`predict_batch` runs, without reading records or writing any: the caller hands the batch the
        model takes (a stacked tensor; a list of tensors for a detector) and gets the model's own output and
        what each tapped module gave, as the model's tensors. With ``gradients`` the forward keeps its graph, so
        the caller may differentiate the output, or a tap, with respect to the batch.

        Args:
            batch: The model's input for several records.
            gradients: Keep the forward's graph (torch autograd); off = as a prediction runs.

        Returns:
            ``(output, tapped)`` — the model's output, and record entry -> the tapped module's output.
        """
        self._tapped, self._tap_calls = {}, {}
        try:
            out = self._call(batch, gradients)
            tapped = dict(self._tapped)
        finally:
            self._tapped = {}
        absent = [field for field in self.taps if field not in tapped]
        if absent:
            raise ValueError(
                f"ModelPredict: the model's forward did not run the tapped module(s) of {absent} "
                f"({[self.taps[field] for field in absent]})"
            )
        return out, tapped

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return self.predict_batch([record])[0]

    def predict_batch(self, records: "list[Dict[str, Any]]") -> "list[Dict[str, Any]]":
        """ONE forward over a chunk of records, each stamped with its own row of the output.

        The batching runner's entry point — and :meth:`__call__` is a batch of one, so the
        per-record and batched paths cannot drift. The chunk SIZE is the caller's business
        (see ``batch_size``); this method batches whatever it is handed.
        """
        if not records:
            return []
        for record in records:
            if self.key not in record:
                raise ValueError(f"ModelPredict: record has no field {self.key!r} (fields: {sorted(record)})")
        values = [record[self.key] for record in records]
        # DETECTION models take a LIST of per-image tensors — the torchvision convention
        # (FasterRCNN, DETR wrappers); everything else gets the stacked batch.
        batch = list(values) if self.kind == "detection" else self._stack(values)
        out, tapped_now = self.forward(batch)
        self._refuse_taps_of_part_of_the_batch(tapped_now, len(records))
        steps = self._model_frames(len(records))
        stamped: "list[Dict[str, Any]]" = []
        for index, record in enumerate(records):
            if self.kind == "classification":
                label, confidence = self._classification(out, index)
                one = {**record, self.output: label}
                if self.score:
                    one[self.score] = confidence
            elif self.kind == "detection":
                one = {**record, self.output: self._detection(out, record[self.key], index, record)}
            elif self.kind == "segmentation":
                one = {**record, f"{self.output}_mask": self._segmentation(out, index)}
            elif self.kind == "embedding":
                one = {**record, self.output: self._embedding(out, index)}
            else:
                one = {**record, self.output: self._restoration(out, index)}
            if self.raw:
                one[self.raw] = self._raw(out, index)
            for field, tapped in tapped_now.items():
                one[field] = _to_numpy(_nth(tapped, index))
            if steps is not None:
                from recordstream.frames import add_step

                one = add_step(one, self.model_frame, steps[index])
            stamped.append(one)
        return stamped

    def _refuse_taps_of_part_of_the_batch(self, tapped: Dict[str, Any], count: int) -> None:
        """A tapped output is matched to the records by its rows, and holds only the module's LAST call: when
        the model ran the module several times for one batch, each on part of it, the rows belong to some of
        the records and nothing says which. Refused here, before a record is handed another record's row."""
        for field, output in tapped.items():
            calls, rows = self._tap_calls.get(field, 1), _rows(output)
            if calls > 1 and rows is not None and rows != count:
                raise ValueError(
                    f"ModelPredict: tap {field!r} ({self.taps[field]}) gave {rows} row(s) for a batch of {count} "
                    f"record(s) — the model ran that module {calls} times for this batch, each on part of it, so "
                    "its rows cannot be matched to the records. Run this step one record at a time "
                    "(batch_size: 1)."
                )

    def _model_frames(self, count: int) -> "Optional[list[tuple[float, float, float, float]]]":
        """What the model says of the forward just run: per record, the step into the frame its network saw."""
        if not self.model_frame:
            return None
        asked = getattr(self._model(), "last_frames", None)
        if not callable(asked):
            raise ValueError(
                f"ModelPredict: model_frame {self.model_frame!r} asks the model where its network saw each picture, "
                f"and {type(self.model).__name__} has no last_frames() — leave `model_frame` blank for it"
            )
        steps = [(float(sx), float(sy), float(ox), float(oy)) for sx, sy, ox, oy in asked()]
        if len(steps) != count:
            raise ValueError(
                f"ModelPredict: {type(self.model).__name__}.last_frames() answered {len(steps)} frame(s) for "
                f"{count} record(s)"
            )
        return steps

    def _raw(self, out: Any, index: int) -> Any:
        """The model's own output for record ``index``: an array, or a mapping of arrays for a model that gives one."""
        one = _nth(out, index)
        if isinstance(one, dict):
            return {name: _to_numpy(value) for name, value in one.items()}
        if hasattr(one, "shape") or isinstance(one, (int, float, list, tuple)):
            return _to_numpy(one)
        named = {name: getattr(one, name) for name in _RAW_FIELDS if getattr(one, name, None) is not None}
        if not named:
            raise ValueError(f"ModelPredict: cannot write the raw output of a {type(one).__name__} under {self.raw!r}")
        return {name: _to_numpy(_nth(value, index)) for name, value in named.items()}

    def _stack(self, values: "list[Any]") -> Any:
        """One batch from the records' inputs — ragged shapes fail naming the fix."""
        try:
            if hasattr(values[0], "detach"):
                import torch

                return torch.stack(list(values))
            return np.stack([np.asarray(value) for value in values])
        except (RuntimeError, ValueError) as exc:
            shapes = sorted({tuple(np.asarray(_to_numpy(value)).shape) for value in values})
            raise ValueError(
                f"ModelPredict: the records under {self.key!r} do not stack into one batch "
                f"(shapes: {shapes}) — resize before the model so every record arrives in ONE shape"
            ) from exc

    def _classification(self, out: Any, index: int = 0) -> "tuple[Label, Label]":
        values = out
        if isinstance(out, dict) or (not hasattr(out, "shape") and hasattr(out, "probs")):
            values = _fields(out, "probs", "logits")
        scores = _to_numpy(_nth(values, index)).astype(np.float64).reshape(-1)
        if scores.min() < 0.0 or scores.sum() > 1.0001:
            scores = _softmax(scores)
        index = int(np.argmax(scores))
        return Label(index), Label(float(scores[index]))

    def _detection(self, out: Any, image: Any, index: int = 0, record: Optional[Dict[str, Any]] = None) -> Boxes:
        first = _nth(out, index)
        boxes = _to_numpy(_fields(first, "boxes")).reshape(-1, 4)
        scores = _to_numpy(_fields(first, "scores")).reshape(-1) if _has(first, "scores") else np.ones(len(boxes))
        labels = (
            _to_numpy(_fields(first, "labels")).reshape(-1).astype(int)
            if _has(first, "labels")
            else np.zeros(len(boxes), dtype=int)
        )
        canvas = _image_hw(image)
        if self.frame:
            frame_value = (record or {}).get(self.frame)
            if frame_value is None:
                raise ValueError(
                    f"ModelPredict: frame entry {self.frame!r} is not in the record "
                    f"(entries: {sorted(record or {})}) — it names the image the boxes map back to"
                )
            frame_hw = _image_hw(frame_value)
            sx = frame_hw[1] / canvas[1] if canvas[1] else 1.0
            sy = frame_hw[0] / canvas[0] if canvas[0] else 1.0
            boxes = boxes * np.array([sx, sy, sx, sy], dtype=float)
            canvas = frame_hw
        return Boxes(
            boxes=boxes.tolist(), labels=labels.tolist(), scores=scores.tolist(), canvas=canvas, classes=self._names()
        )

    def _names(self) -> Optional[List[str]]:
        """The names the model gives its classes (``class_names``, in label order), or ``None`` when it gives none."""
        names = getattr(self._ready if self._ready is not None else self.model, "class_names", None)
        if callable(names):
            names = names()
        if not isinstance(names, (list, tuple)) or not names:
            return None
        return [str(name) for name in names]

    def _segmentation(self, out: Any, index: int = 0) -> np.ndarray:
        values = out
        if isinstance(out, dict) or (not hasattr(out, "shape") and (hasattr(out, "mask") or hasattr(out, "logits"))):
            values = _fields(out, "mask", "logits", "probs")
        arr = _to_numpy(_nth(values, index))
        return np.argmax(arr, axis=0).astype(np.int64) if arr.ndim == 3 else arr.astype(np.int64)

    def _embedding(self, out: Any, index: int = 0) -> Embedding:
        row = _to_numpy(_nth(out, index))
        if row.ndim != 1:
            raise ValueError(
                f"ModelPredict: kind embedding writes one vector per record, and the model gave {tuple(row.shape)} for "
                "a record — pool it inside the model, or tap the module that gives the vector (taps)"
            )
        return Embedding(row)

    def _restoration(self, out: Any, index: int = 0) -> np.ndarray:
        values = out
        if isinstance(out, dict) or (not hasattr(out, "shape") and hasattr(out, "image")):
            values = _fields(out, "image")
        arr = _to_numpy(_nth(values, index))
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.moveaxis(arr, 0, -1)
        return arr


def _has(out: Any, name: str) -> bool:
    return (isinstance(out, dict) and name in out) or hasattr(out, name)


def _kept(values: Any, keep: np.ndarray) -> Any:
    """The rows of a per-box value that ``keep`` marks, in the form the value came in: a list stays a list, an
    array (or a tensor) what it was."""
    if isinstance(values, (list, tuple)):
        return [value for value, kept in zip(values, keep) if kept]
    return values[keep]


@configurable(category="op", group="model")
class CutScores(Algorithm):
    """Keep the boxes of a prediction that score at least a threshold — the score cut, as a step of its own.

    A detector's own cut is a setting of the step that runs the detector, so everything that step writes depends
    on it: the prediction, the raw output, a feature map tapped inside the model. Placed AFTER that step, this op
    cuts the prediction alone — the model answers everything it finds, and another threshold changes nothing the
    model's step wrote.

    The entry is replaced by a ``Boxes`` of the kept rows: boxes, labels, scores and every ``extras`` value that
    holds one row per box, each in the form it came in (a list stays a list, an array an array). Its ``canvas``,
    its ``classes`` and what ``extras`` says of the whole set stay. The prediction handed in is left as it was.

    Args:
        threshold: A box scoring under this is dropped; a box scoring exactly this is kept.

    Example::

        flow:
          detect:
            op: !class:recordstream.ops.predict.ModelPredict {model: ..., kind: detection}
          cut:
            op: !class:recordstream.ops.predict.CutScores {threshold: 0.5}
            from: detect
    """

    threshold: Annotated[float, Interval(ge=0.0, le=1.0)] = 0.5

    @returns("predict")
    def compute(self, predict: Boxes) -> Boxes:
        """Keep the rows that score enough.

        Args:
            predict: The prediction: boxes with scores (the entry ``ModelPredict`` writes).

        Returns:
            The kept rows, in the entry the prediction was read from.
        """
        if predict.scores is None:
            raise ValueError("CutScores: the boxes carry no scores, so there is nothing to cut them by")
        keep = _to_numpy(predict.scores).reshape(-1) >= self.threshold
        extras = {
            name: (_kept(value, keep) if _rows(value) == len(keep) else value) for name, value in predict.extras.items()
        }
        return replace(
            predict,
            boxes=_kept(predict.boxes, keep),
            labels=None if predict.labels is None else _kept(predict.labels, keep),
            scores=_kept(predict.scores, keep),
            extras=extras,
        )


__all__ = ["CutScores", "DeviceName", "ModelPredict", "PredictKind", "available_devices"]
