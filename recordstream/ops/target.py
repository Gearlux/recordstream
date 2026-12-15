"""Target-shaping transforms over plain-dict records.

* :class:`EncodeTarget` / :class:`DecodeTarget` map a class-name ``Label`` to a class-id
  ``Label`` and back through an explicit lookup ``mapping`` — the declarative analogue of
  scikit-learn's ``LabelEncoder``. The mapping is pinned in config, NOT fitted, so
  train / eval / predict share one identical ordering.
* :class:`CocoToTorchVisionDetection` turns a HuggingFace / COCO ``objects`` annotation
  (``{bbox, category}``) into a torchvision detection target rendered as a
  :class:`~recordstream.Boxes` item.
* :class:`MasksToDetectionBoxes` derives detection boxes from a segmentation ``Mask``.
* :class:`RelabelBoxes` renames a box set's classes by name (patterns allowed), dropping the boxes of a class
  mapped to nothing.

The detection conversions are the modality-neutral, image-detection counterparts of
a signal package's domain-specific region ops. The encoded target value is written verbatim; wrap
it into a framework tensor downstream (e.g. a collate function) when a loss needs one.
"""

import fnmatch
from dataclasses import replace
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Union, cast

import numpy as np
from confluid import configurable

from recordstream.algorithm import Algorithm, returns
from recordstream.frames import FRAMES, Frames, add_step
from recordstream.items import Boxes, Image, Label, Mask, MultiLabel, NDArrayItem, item_data, with_data
from recordstream.matching import EntryMatch

#: COCO / HuggingFace bounding-box layouts (all in absolute pixels). Closed set so a typo
#: fails at the call site and UIs / form-specs enumerate the choices.
BBoxFormat = Literal["xywh", "xyxy", "cxcywh"]


def _lookup(value: Any, mapping: Dict[Any, Any], ignore_unknown: bool, default: Any, op_name: str) -> Any:
    """Return ``mapping[value]``, or ``default`` when missing and ``ignore_unknown``.

    A plain module-level function shared by :class:`EncodeTarget` / :class:`DecodeTarget`.
    """
    if value in mapping:
        return mapping[value]
    if ignore_unknown:
        return default
    record_keys = list(mapping)[:8]
    suffix = "..." if len(mapping) > 8 else ""
    raise KeyError(
        f"{op_name}: value {value!r} not in mapping (keys: {record_keys}{suffix}). "
        "Pass ignore_unknown=True to substitute `default` instead."
    )


def _shaped(label: Any, mapping: Optional[Dict[Any, Any]], ignore_unknown: bool, default: Any, op_name: str) -> Any:
    """``label`` (a ``Label`` or ``MultiLabel``) with its value, or each of its values, looked up in ``mapping``."""
    if not mapping:
        raise ValueError(f"{op_name}: mapping must contain at least one entry.")
    if isinstance(label, MultiLabel):
        values = [_lookup(one, mapping, ignore_unknown, default, op_name) for one in label.values]
        return MultiLabel(values, classes=label.classes)
    return Label(_lookup(label.value, mapping, ignore_unknown, default, op_name), classes=label.classes)


def coco_to_detection(
    objects: Any,
    bbox_key: str = "bbox",
    category_key: str = "category",
    bbox_format: BBoxFormat = "xywh",
    label_offset: int = 0,
) -> Dict[str, Any]:
    """Convert a COCO / HuggingFace ``objects`` mapping to ``{"boxes": [N,4] xyxy, "labels": [N]}`` tensors.

    Each box is, by COCO convention, ``[x, y, w, h]`` in absolute pixels; ``category`` is an
    integer class id. An empty annotation yields empty ``[0,4]`` / ``[0]`` tensors (the
    negative-example contract torchvision detectors accept).
    """
    import torch

    if not isinstance(objects, dict):
        raise TypeError(
            f"coco_to_detection: expected a COCO/HF objects mapping "
            f"(a dict with {bbox_key!r}/{category_key!r}); got {type(objects).__name__}."
        )
    raw_boxes = objects.get(bbox_key) or []
    raw_labels = objects.get(category_key) or []

    if len(raw_boxes):
        boxes = torch.as_tensor(raw_boxes, dtype=torch.float32).reshape(-1, 4)
        if bbox_format == "xywh":  # COCO: top-left + size
            x, y, w, h = boxes.unbind(-1)
            boxes = torch.stack([x, y, x + w, y + h], dim=-1)
        elif bbox_format == "cxcywh":  # center + size
            cx, cy, w, h = boxes.unbind(-1)
            boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
        # "xyxy": already in the output layout
    else:
        boxes = torch.zeros((0, 4), dtype=torch.float32)

    if len(raw_labels):
        labels = torch.as_tensor(list(raw_labels), dtype=torch.int64).reshape(-1) + label_offset
    else:
        labels = torch.zeros((0,), dtype=torch.int64)

    return {"boxes": boxes, "labels": labels}


def masks_to_detection(
    mask: Any,
    label: int = 1,
    connected: bool = False,
    min_area: int = 1,
    connectivity: int = 4,
) -> Dict[str, Any]:
    """Derive ``{"boxes": [N,4] xyxy, "labels": [N]}`` tensors from a 2-D integer segmentation mask.

    ``connected=False`` (default) — an instance mask: each distinct non-zero pixel value is
    one object. ``connected=True`` — binarize then split into connected components. Every box
    gets class id ``label``. An empty mask yields empty ``[0,4]`` / ``[0]`` tensors.
    """
    import torch

    if hasattr(mask, "convert"):  # PIL image (e.g. an 'L' instance mask)
        mask = np.array(mask)
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise TypeError(
            f"masks_to_detection: expected a 2-D segmentation mask; got shape {getattr(mask, 'shape', None)}."
        )

    boxes: list = []
    if connected:
        from recordstream.ops.numpy import connected_component_boxes

        for x0, y0, x1, y1 in connected_component_boxes(mask != 0, min_area, connectivity):
            boxes.append((float(x0), float(y0), float(x1), float(y1)))
    else:
        for value in np.unique(mask):
            if int(value) == 0:
                continue
            ys, xs = np.where(mask == value)
            if int(ys.size) < min_area:
                continue
            boxes.append((float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)))

    if boxes:
        boxes_t = torch.tensor(boxes, dtype=torch.float32)
        labels_t = torch.full((len(boxes),), label, dtype=torch.int64)
    else:
        boxes_t = torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.zeros((0,), dtype=torch.int64)
    return {"boxes": boxes_t, "labels": labels_t}


@configurable(category="op", group="structure")
class EncodeTarget(Algorithm):
    """A class-NAME ``Label`` → a class-ID ``Label``.

    Maps the raw class name a :class:`~recordstream.Label` holds to its class id through the config-pinned
    ``mapping`` — the declarative ``LabelEncoder`` analogue. The result is a new
    :class:`~recordstream.Label` (carrying the source label's ``classes`` vocabulary) in the entry it was read from.
    To keep the name as well, copy the entry first (``CopyField``).

    Args:
        mapping: Lookup from raw label name → class id, e.g. ``{"DJI AVATA2": 2, ...}``. Must be non-empty.
        ignore_unknown: When ``False`` (default), raise on a label missing from ``mapping``; when
            ``True``, substitute ``default``.
        default: Value written for an unknown label when ``ignore_unknown=True`` (default ``0``).
    """

    mapping: Optional[Dict[Any, Any]] = None
    ignore_unknown: bool = False
    default: Any = 0

    @returns("label")
    def compute(self, label: Union[Label, MultiLabel]) -> Union[Label, MultiLabel]:
        """Look the class name up.

        Args:
            label: The label holding a class name, or several.

        Returns:
            The label with what the mapping gives, in the entry it was read from.
        """
        return cast(
            Union[Label, MultiLabel], _shaped(label, self.mapping, self.ignore_unknown, self.default, "EncodeTarget")
        )


@configurable(category="op", group="structure")
class DecodeTarget(Algorithm):
    """A class-ID ``Label`` → a class-NAME ``Label`` (inverse of :class:`EncodeTarget`).

    Maps the class id a :class:`~recordstream.Label` holds back to its label name through
    ``mapping`` — the readback half used in prediction / reporting. The result is a new
    :class:`~recordstream.Label` in the entry it was read from.

    Args:
        mapping: Lookup from class id → label name, e.g. ``{2: "DJI AVATA2", ...}``. Must be non-empty.
        ignore_unknown: When ``False`` (default), raise on an id missing from ``mapping``; when
            ``True``, substitute ``default``.
        default: Value written for an unknown id when ``ignore_unknown=True`` (default ``None``).
    """

    mapping: Optional[Dict[Any, Any]] = None
    ignore_unknown: bool = False
    default: Any = None

    @returns("label")
    def compute(self, label: Union[Label, MultiLabel]) -> Union[Label, MultiLabel]:
        """Look the class id up.

        Args:
            label: The label holding a class id, or several.

        Returns:
            The label with what the mapping gives, in the entry it was read from.
        """
        return cast(
            Union[Label, MultiLabel], _shaped(label, self.mapping, self.ignore_unknown, self.default, "DecodeTarget")
        )


@configurable(category="op", group="structure")
class CocoToTorchVisionDetection(Algorithm):
    """A COCO / HF ``objects`` annotation → a target ``Boxes``.

    Rewrites a HuggingFace / COCO ``objects`` mapping (as a source hands it over: a
    :class:`~recordstream.Label` around it) to the torchvision detection target, riding as a
    :class:`~recordstream.Boxes` item (``boxes`` = the ``[N, 4]`` float32 xyxy tensor, ``labels`` = the ``[N]`` int64
    class-id tensor). An empty annotation yields empty ``[0,4]`` / ``[0]``
    tensors (the negative-example contract).

    Args:
        bbox_key: Key in the objects mapping holding per-box coordinates (default ``"bbox"``).
        category_key: Key holding the per-box integer class ids (default ``"category"``).
        bbox_format: Box layout in pixels — ``xywh`` (COCO, default), ``xyxy``, or ``cxcywh``; output is xyxy.
        label_offset: Added to each class id (default ``0``). Set ``1`` to reserve class ``0`` for background.
    """

    bbox_key: str = "bbox"
    category_key: str = "category"
    bbox_format: BBoxFormat = "xywh"
    label_offset: int = 0

    @returns("target")
    def compute(self, objects: Union[Label, Any], image: Optional[Union[Image, Any]] = None) -> Boxes:
        """Read the annotation as boxes.

        Args:
            objects: The annotation: a mapping of box rows and their class ids.
            image: The picture it annotates; its size is the boxes' ``canvas``.

        Returns:
            The boxes, as corners in the picture's pixels.
        """
        from recordstream.ops.image import image_frame

        value = objects.value if isinstance(objects, Label) else item_data(objects)
        target = coco_to_detection(value, self.bbox_key, self.category_key, self.bbox_format, self.label_offset)
        return Boxes(
            boxes=target["boxes"], labels=target["labels"], canvas=None if image is None else image_frame(image)
        )


@configurable(category="op", group="structure")
class MasksToDetectionBoxes(Algorithm):
    """A segmentation ``Mask`` → a target ``Boxes``.

    Reads a 2-D integer mask and derives one tight ``[x0,y0,x1,y1]`` box per object, as a
    :class:`~recordstream.Boxes` item on the mask's own canvas. An empty mask yields empty ``[0,4]`` / ``[0]`` tensors.

    Args:
        label: Foreground class id assigned to every derived box (default ``1``; class 0 = background).
        connected: True = connected-components on a binary mask; False (default) = each non-zero value is one instance.
        min_area: Drop objects whose mask area (in pixels) is below this (default ``1``).
        connectivity: Connected-components neighborhood when ``connected=True`` — ``4`` or ``8`` (default ``4``).
    """

    label: int = 1
    connected: bool = False
    min_area: int = 1
    connectivity: int = 4

    @returns("target")
    def compute(self, mask: Union[Mask, Any]) -> Boxes:
        """Box the mask's objects.

        Args:
            mask: The mask.

        Returns:
            One box per object.
        """
        data = item_data(mask)
        if not isinstance(data, np.ndarray):
            raise TypeError(f"MasksToDetectionBoxes: expected an np.ndarray mask, got {type(data).__name__}")
        target = masks_to_detection(data, self.label, self.connected, self.min_area, self.connectivity)
        return Boxes(boxes=target["boxes"], labels=target["labels"], canvas=(int(data.shape[0]), int(data.shape[1])))


@configurable(category="op", group="structure", role="preprocess")
class ResizeDetection(Algorithm):
    """Resize an image AND scale its detection-target boxes in ONE coupled step.

    The detection twin of the joint image+mask draw: a fixed-input-size detector needs the image
    resized, and a resize that moved the pixels without moving the boxes would silently train on
    misplaced targets. Resizes the image (PIL or a uint8 HWC/2-D array) to ``(height, width)``
    (bilinear, PIL), and scales its :class:`~recordstream.Boxes` by the same factors — torch boxes
    stay torch, numpy stays numpy. The resized ``Boxes`` records the new frame in ``canvas``.

    Ops that need no fixed size (torchvision detectors resize internally) simply omit this op —
    it exists for the detectors that require pre-sized square inputs.

    Args:
        width: Target width in pixels; required at use (validated lazily, ``0`` = unset).
        height: Target height in pixels; required at use (validated lazily, ``0`` = unset).
        frame: The name of the frame the resized image is in (``model``). When set, the mapping from the frame the
            image came in is written into the record's ``frames`` entry (``recordstream.frames``), so a box can be
            taken back to the picture as stored. Blank (default) writes none.
    """

    width: int = 0
    height: int = 0
    frame: str = ""

    def _resize_image(self, payload: Any) -> Any:
        from PIL import Image as PILImage

        if hasattr(payload, "convert"):  # PIL
            return payload.resize((self.width, self.height), PILImage.Resampling.BILINEAR)
        array = np.asarray(payload)
        if array.dtype != np.uint8:
            raise TypeError(
                f"ResizeDetection: expected a PIL image or a uint8 array as its image; "
                f"got dtype {array.dtype}. Run it BEFORE any float conversion (e.g. before Scale or ToType)."
            )
        resized = PILImage.fromarray(array).resize((self.width, self.height), PILImage.Resampling.BILINEAR)
        return np.array(resized)

    @staticmethod
    def _scale_boxes(boxes: Any, sx: float, sy: float) -> Any:
        """Scale ``[N, 4]`` xyxy boxes by per-axis factors, preserving the array framework."""
        from recordstream._compat import is_torch_tensor

        if is_torch_tensor(boxes):
            import torch

            return boxes * torch.tensor([sx, sy, sx, sy], dtype=boxes.dtype)
        return np.asarray(boxes, dtype=np.float64).reshape(-1, 4) * np.array([sx, sy, sx, sy])

    def match_entries(self, available: Mapping[str, str]) -> EntryMatch:
        found = super().match_entries(available)
        entry = (self.keys or {}).get("frames", FRAMES)
        return found._replace(writes={**found.writes, entry: "*"}) if self.frame else found

    @returns("image", "target", "frames")
    def compute(
        self,
        image: Union[Image, Any],
        target: Optional[Boxes] = None,
        frames: Optional[Frames] = None,
    ) -> Tuple[Union[Image, Any], Optional[Boxes], Optional[Frames]]:
        """Resize the picture and what lies on it.

        Args:
            image: The picture (PIL or a uint8 array).
            target: Its boxes; a record without them has its picture resized alone.
            frames: The mappings earlier steps wrote.

        Returns:
            image: The resized picture.
            target: The boxes, scaled, on the new canvas.
            frames: The mappings with ``frame`` added; unchanged where ``frame`` is blank.
        """
        from recordstream.ops.image import image_frame

        if self.width < 1 or self.height < 1:
            raise ValueError(f"ResizeDetection needs positive width/height (got {self.width}x{self.height}).")
        payload = item_data(image)
        came_in = image_frame(image)
        if came_in is None:
            raise ValueError(
                f"ResizeDetection: the value given as its image is not one (got {type(payload).__name__}) — it has no "
                "raster to resize."
            )
        sx, sy = float(self.width) / float(came_in[1]), float(self.height) / float(came_in[0])
        resized = self._resize_image(payload)
        if self.frame:
            held = {} if frames is None else {FRAMES: frames}
            frames = cast(Frames, add_step(held, self.frame, (sx, sy, 0.0, 0.0))[FRAMES])
        if target is not None:
            # An EMPTY target is re-framed too. Scaling no boxes is a no-op, but leaving the
            # canvas behind would make a negative example the ONE record in a set whose frame is
            # unknown — and a frame check that silently skips exactly the records with nothing
            # to check is a check that reports a clean bill for the wrong reason.
            boxes = self._scale_boxes(target.boxes, sx, sy) if len(target.boxes) else target.boxes
            target = replace(target, boxes=boxes, canvas=(self.height, self.width))
        return with_data(image, resized) if isinstance(image, NDArrayItem) else resized, target, frames


#: What ``RelabelBoxes`` does with a box whose class no name of its ``mapping`` matches.
Unmapped = Literal["keep", "drop", "refuse"]


@configurable(category="op", group="structure")
class RelabelBoxes(Algorithm):
    """A box set's classes renamed BY NAME — the class remapping a dataset tool offers, as a step.

    Each box's class name (its label, or the name its id has in the set's ``classes``) is looked up in ``mapping``:
    a name there exactly, else the first key that matches it as a shell pattern (``802.11*``, ``UNK_*``). It is renamed
    to the value, or DROPPED when the value is empty (``null`` or ``""``): its box, label, score and every ``extras``
    value holding one row per box lose that row. A name no key matches is kept as it is, dropped or refused
    (``unmapped``).

    The result is a ``Boxes`` whose ``classes`` are the names the mapping gives, in the mapping's order, then the
    names kept as they were, in the vocabulary's order — the same for every record of one vocabulary — and whose
    labels number into them (labels that were names stay names). Its ``canvas`` and what ``extras`` says of the whole
    set stay. Two vocabularies made one (a detector's against an evaluation set's) is a step on each side.

    YAML — a detector's fine names folded into an evaluation set's coarse ones, its background class dropped:

    .. code-block:: yaml

        - !class:recordstream.ops.target.RelabelBoxes
          keys: {target: predictions}
          mapping: {"802.11*": WLAN, "BLE*": BTE, background: null}

    Args:
        mapping: Each class name, or shell pattern, → its new name; an empty name drops the boxes of the class.
        classes: The names the boxes' ids stand for, for boxes that carry none (``Boxes.classes`` wins): a list in id
            order, or the mapping a box step numbered them by (``{name: id}``; several names of one id: the first).
        unmapped: A name no key matches: ``keep`` it, ``drop`` its boxes, or ``refuse`` the record (``KeyError``).
        missing_ok: A record without the boxes passes through unchanged; else it is refused.
    """

    mapping: Optional[Dict[str, Optional[str]]] = None
    classes: Optional[Union[List[str], Dict[str, int]]] = None
    unmapped: Unmapped = "keep"
    missing_ok: bool = False

    def _names(self) -> Dict[str, Optional[str]]:
        """``mapping`` with its names as text and an empty new name as ``None``."""
        return {str(k): (str(v) if v not in (None, "") else None) for k, v in (self.mapping or {}).items()}

    def renamed(self, name: str) -> Tuple[bool, Optional[str]]:
        """Whether a key matches ``name``, and its new name (``None``: dropped)."""
        names = self._names()
        if name in names:
            return True, names[name]
        for key, value in names.items():
            if fnmatch.fnmatchcase(name, key):
                return True, value
        return False, name

    def vocabulary(self, names: List[str]) -> List[str]:
        """The classes of a set of the vocabulary ``names``: the mapping's names, then those kept as they were."""
        out = [name for name in self._names().values() if name is not None]
        if self.unmapped == "keep":
            out += [name for name in names if not self.renamed(name)[0]]
        return list(dict.fromkeys(out))

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        if self.missing_ok and (self.keys or {}).get("target", "target") not in record:
            return record
        return super().__call__(record)

    @returns("target")
    def compute(self, target: Boxes) -> Boxes:
        """Rename the classes.

        Args:
            target: The box set.

        Returns:
            The boxes under their new names, in the entry they were read from.
        """
        from recordstream.ops.predict import _kept, _rows

        found = target
        names_of = list(found.classes or (_names_by_id(self.classes) if self.classes else []))
        labels = [] if found.labels is None else list(np.asarray(_numpy(found.labels)).reshape(-1).tolist())
        as_names = bool(labels) and all(isinstance(label, str) for label in labels)
        named: List[str] = []
        for label in labels:
            if isinstance(label, str):
                named.append(label)
            elif 0 <= int(label) < len(names_of):
                named.append(names_of[int(label)])
            else:
                raise ValueError(
                    f"RelabelBoxes: class id {int(label)} has no name — the boxes carry "
                    f"{len(names_of)} class names; give the names their ids stand for (classes)"
                )
        new_names: List[Optional[str]] = []
        for name in named:
            matched, renamed = self.renamed(name)
            if not matched and self.unmapped == "refuse":
                raise KeyError(f"RelabelBoxes: no name of the mapping matches the class {name!r}")
            new_names.append(renamed if matched or self.unmapped == "keep" else None)
        vocabulary = self.vocabulary(names_of + [name for name in named if name not in names_of])
        keep = np.array([name is not None for name in new_names], dtype=bool)
        count = len(keep) if labels else (_rows(found.boxes) or 0)
        if not labels:
            keep = np.ones(count, dtype=bool)
        extras = {
            name: (_kept(value, keep) if _rows(value) == count else value) for name, value in found.extras.items()
        }
        kept_names = [name for name in new_names if name is not None]
        relabelled = replace(
            found,
            boxes=_kept(found.boxes, keep),
            labels=(
                None
                if found.labels is None
                else (kept_names if as_names else [vocabulary.index(n) for n in kept_names])
            ),
            scores=None if found.scores is None else _kept(found.scores, keep),
            extras=extras,
            classes=vocabulary,
        )
        return relabelled


def _names_by_id(classes: Union[List[str], Dict[str, int]]) -> List[str]:
    """A vocabulary as names in id order: a list as it is, a ``{name: id}`` mapping by its ids (an id no name has is its
    number; several names of one id: the first)."""
    if not isinstance(classes, dict):
        return [str(name) for name in classes]
    by_id: Dict[int, str] = {}
    for name, number in classes.items():
        by_id.setdefault(int(number), str(name))
    return [by_id.get(i, str(i)) for i in range(max(by_id) + 1)] if by_id else []


def _numpy(values: Any) -> Any:
    """``values`` as numpy (a tensor detached to the cpu), a list as it is."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return values


__all__ = [
    "EncodeTarget",
    "DecodeTarget",
    "CocoToTorchVisionDetection",
    "MasksToDetectionBoxes",
    "RelabelBoxes",
    "ResizeDetection",
    "coco_to_detection",
    "masks_to_detection",
]
