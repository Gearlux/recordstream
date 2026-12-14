"""A detector trained on PIECES of its pictures, run over a whole one — slid over it, its finds made one answer.

A picture far larger than a model's input (a waterfall, an aerial view, a microscope slide) is trained on in pieces:
:class:`~recordstream.ops.crop.RandomCropDetection` cuts them at random,
:class:`~recordstream.sources.piece.PieceSource` side by side. Predicting takes the whole picture:
:func:`piece_starts` says where the pieces lie, overlapping so that what one piece's edge cuts lies whole in the
next, and :func:`merge_piece_predictions` makes the pieces' finds one answer on the picture. :class:`SlidingDetector`
does both around a detector and IS one — the model of a predict step or of an evaluation — so nothing that calls a
model knows that it slides.

numpy only; torch is imported where pictures are cut, which are the model's tensors by then.
"""

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from confluid import configurable

__all__ = ["PieceFill", "SlidingDetector", "merge_piece_predictions", "piece_starts"]

#: What a piece reaching past a short picture is padded with: the picture's median per channel, or a number.
PieceFill = Union[Literal["median"], float]


def _array(value: Any) -> np.ndarray:
    """A tensor or an array as a numpy array (on the CPU)."""
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def piece_starts(size: int, piece: int, overlap: float) -> List[int]:
    """Where the pieces of one picture axis start: every ``piece * (1 - overlap)`` pixels from 0, the last placed to
    end at the axis's end — one piece at 0 when the axis is no longer than a piece.

    >>> piece_starts(1000, 504, 0.5)
    [0, 252, 496]
    """
    if size <= piece:
        return [0]
    step = max(1, int(round(piece * (1.0 - overlap))))
    starts = list(range(0, size - piece + 1, step))
    if starts[-1] != size - piece:
        starts.append(size - piece)
    return starts


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = float(width * height)
    union = float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / union  # both boxes have area here, so the union does


def _clipped(box: np.ndarray, frame: np.ndarray) -> np.ndarray:
    return np.array([max(box[0], frame[0]), max(box[1], frame[1]), min(box[2], frame[2]), min(box[3], frame[3])])


def merge_piece_predictions(
    pieces: Sequence[Dict[str, Any]],
    starts: Sequence[Tuple[int, int]],
    piece_hw: Tuple[int, int],
    picture_hw: Tuple[int, int],
    *,
    merge_iou: float = 0.5,
    score_threshold: float = 0.0,
) -> Dict[str, np.ndarray]:
    """A detector's answers on the pieces of one picture → ONE answer on the whole picture.

    Each piece's finds (``{"boxes"`` xyxy, ``"scores"``, ``"labels"``, optionally ``"masks"`` ``[N, h, w]}`` in the
    piece's own pixels) are moved to the picture by their piece's ``(top, left)`` start and cut back to the picture —
    a find wholly in a short picture's padding is dropped, as is one under ``score_threshold``. Two finds of
    DIFFERENT pieces are the same thing when they share a label and, inside the stretch both pieces cover, their
    boxes overlap by at least ``merge_iou`` (IoU): a thing crossing a piece's edge is cut there, but the shared
    stretch holds the same part of it in both pieces. The rule is applied transitively — a thing through eleven
    pieces is one find — and a merged find is the union of its boxes and masks, with the best score. Finds of one
    piece are never merged (they are the model's own answer). The order is the first member's: piece by piece, each
    piece's finds as the model gave them.
    """
    piece_h, piece_w = piece_hw
    height, width = picture_hw
    picture = np.array([0.0, 0.0, float(width), float(height)])
    boxes: List[np.ndarray] = []
    scores: List[float] = []
    labels: List[int] = []
    owners: List[int] = []
    masks: List[Optional[Tuple[int, int, np.ndarray]]] = []
    has_masks = False
    for index, (found, (top, left)) in enumerate(zip(pieces, starts)):
        found_boxes = _array(found.get("boxes", np.zeros((0, 4)))).reshape(-1, 4).astype(float)
        found_scores = _array(found.get("scores", np.zeros(len(found_boxes)))).reshape(-1)
        found_labels = _array(found.get("labels", np.zeros(len(found_boxes)))).reshape(-1)
        found_masks = found.get("masks")
        mask_arr = _array(found_masks).astype(bool) if found_masks is not None else None
        has_masks = has_masks or mask_arr is not None
        for k, box in enumerate(found_boxes):
            if float(found_scores[k]) < score_threshold:
                continue
            moved = _clipped(box + np.array([left, top, left, top], dtype=float), picture)
            if moved[2] <= moved[0] or moved[3] <= moved[1]:
                continue  # wholly in the padding
            boxes.append(moved)
            scores.append(float(found_scores[k]))
            labels.append(int(found_labels[k]))
            owners.append(index)
            masks.append((top, left, mask_arr[k]) if mask_arr is not None else None)
    frames = [
        _clipped(np.array([left, top, left + piece_w, top + piece_h], dtype=float), picture) for top, left in starts
    ]
    parent = list(range(len(boxes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if owners[i] == owners[j] or labels[i] != labels[j]:
                continue
            shared = _clipped(frames[owners[i]], frames[owners[j]])
            if shared[2] <= shared[0] or shared[3] <= shared[1]:
                continue
            if _iou(_clipped(boxes[i], shared), _clipped(boxes[j], shared)) >= merge_iou:
                parent[root(j)] = root(i)
    groups: Dict[int, List[int]] = {}
    for i in range(len(boxes)):
        groups.setdefault(root(i), []).append(i)
    ordered = sorted(groups.values(), key=lambda members: members[0])
    out: Dict[str, np.ndarray] = {
        "boxes": np.array(
            [
                [
                    min(boxes[m][0] for m in g),
                    min(boxes[m][1] for m in g),
                    max(boxes[m][2] for m in g),
                    max(boxes[m][3] for m in g),
                ]
                for g in ordered
            ],
            dtype=np.float32,
        ).reshape(-1, 4),
        "scores": np.array([max(scores[m] for m in g) for g in ordered], dtype=np.float32),
        "labels": np.array([labels[g[0]] for g in ordered], dtype=np.int64),
    }
    if has_masks:
        canvas = np.zeros((len(ordered), height, width), dtype=bool)
        for n, group in enumerate(ordered):
            for m in group:
                held = masks[m]
                if held is None:
                    continue
                top, left, local = held
                rows, cols = min(local.shape[0], height - top), min(local.shape[1], width - left)
                canvas[n, top : top + rows, left : left + cols] |= local[:rows, :cols]
        out["masks"] = canvas
    return out


@configurable(category="value", task="detection", role="model")
class SlidingDetector:
    """A detector slid over each picture in overlapping pieces, its finds merged into one answer per picture.

    The contract is a detector's own — ``model(images) -> [{boxes, scores, labels}]``, boxes xyxy in the picture's
    pixels, ``masks`` when the model gives them — so it stands wherever the detector would, a
    :class:`~recordstream.ops.predict.ModelPredict` (``kind: detection``) first of all::

        - !class:recordstream.ops.predict.ModelPredict
          kind: detection
          model: !class:recordstream.sliding.SlidingDetector
            height: 819
            width: 819
            model: !class:<your detector> {checkpoint_path: best.pth}

    A picture is a float tensor ``[C, H, W]`` (:class:`~recordstream.ops.torch.ToTensor`), of any size; one shorter than
    a piece is padded. Its pieces go to the model in ONE call, a picture at a time.

    A merged find's box is the union of its members', so finds scoring low must not join one that scores high:
    ``score_threshold`` drops them BEFORE the merge. Cut the answer at a higher confidence afterwards as you like — the
    score of a merged find is its best member's.

    Args:
        model: The detector, trained on pieces of ``height`` x ``width``.
        height: A piece's height in pixels; ``0`` (default): the picture's own.
        width: A piece's width in pixels; ``0`` (default): the picture's own.
        overlap: The share of a piece its neighbour covers again (0.5: half); the last piece ends at the picture's end.
        merge_iou: Two finds of neighbouring pieces with one label are one when, inside the stretch both pieces cover,
            their boxes overlap by this IoU.
        score_threshold: A find scoring under this is dropped before the merge (0: the detector's own cut decides).
        fill: What a piece reaching past a short picture is padded with: ``median`` (default) the picture's median per
            channel, as a crop for training pads; a number, that value in the model's input scale.
    """

    def __init__(
        self,
        model: Any = None,  # any callable detector — naming a real type would force a torch-shaped import
        height: int = 0,
        width: int = 0,
        overlap: float = 0.5,
        merge_iou: float = 0.5,
        score_threshold: float = 0.0,
        fill: PieceFill = "median",
    ) -> None:
        if isinstance(fill, str) and fill != "median":
            raise ValueError(f"SlidingDetector: fill {fill!r} is neither 'median' nor a number")
        self.model = model
        self.height = int(height)
        self.width = int(width)
        self.overlap = float(overlap)
        self.merge_iou = float(merge_iou)
        self.score_threshold = float(score_threshold)
        self.fill: PieceFill = fill
        self._device: str = ""

    @property
    def class_names(self) -> Any:
        """The detector's class names, in label order; ``None`` for one that names none."""
        return getattr(self.model, "class_names", None)

    def _asked(self, name: str, *args: Any) -> None:
        method = getattr(self.model, name, None)
        if callable(method):
            method(*args)

    def solidify(self) -> None:
        """Build the detector, where it has a build step."""
        self._asked("solidify")

    def eval(self) -> "SlidingDetector":
        self._asked("eval")
        return self

    def to(self, device: str) -> "SlidingDetector":
        """Move the detector to ``device``; its pieces follow it there."""
        self._asked("to", device)
        self._device = str(device)
        return self

    def _pieces(self, picture: Any) -> Tuple[List[Any], List[Tuple[int, int]], Tuple[int, int]]:
        """The picture's pieces, where each starts (``(top, left)``) and their size."""
        import torch

        height, width = int(picture.shape[-2]), int(picture.shape[-1])
        piece_h, piece_w = self.height or height, self.width or width
        if self.fill == "median":
            fill = picture.reshape(picture.shape[0], -1).median(dim=1).values.reshape(-1, 1, 1)
        else:
            fill = torch.full((picture.shape[0], 1, 1), float(self.fill), dtype=picture.dtype, device=picture.device)
        pieces, starts = [], []
        for top in piece_starts(height, piece_h, self.overlap):
            for left in piece_starts(width, piece_w, self.overlap):
                piece = fill.expand(picture.shape[0], piece_h, piece_w).clone()
                cut = picture[:, top : top + piece_h, left : left + piece_w]
                piece[:, : cut.shape[1], : cut.shape[2]] = cut
                pieces.append(piece.to(self._device) if self._device else piece)
                starts.append((top, left))
        return pieces, starts, (piece_h, piece_w)

    def __call__(self, images: Sequence[Any]) -> List[Dict[str, np.ndarray]]:
        if self.model is None:
            raise ValueError("SlidingDetector needs 'model' (the detector it slides over each picture)")
        answers = []
        for picture in images:
            pieces, starts, size = self._pieces(picture)
            answers.append(
                merge_piece_predictions(
                    self.model(pieces),
                    starts,
                    size,
                    (int(picture.shape[-2]), int(picture.shape[-1])),
                    merge_iou=self.merge_iou,
                    score_threshold=self.score_threshold,
                )
            )
        return answers
