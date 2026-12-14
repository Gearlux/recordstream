"""A detector trained on pieces of its pictures, run over a whole one (``recordstream.sliding``): where the pieces lie
(``piece_starts``), how their finds become one answer (``merge_piece_predictions``) and the model that does both
(``SlidingDetector``), which any step calling a detector takes in the model's place.

The stand-in model "finds" each painted rectangle of a piece exactly, so what is measured is the cut and the merge."""

from typing import Any, Dict, List, Sequence

import numpy as np
import pytest

from recordstream.items import Image
from recordstream.ops.predict import ModelPredict
from recordstream.sliding import SlidingDetector, merge_piece_predictions, piece_starts

torch = pytest.importorskip("torch")

PIECE = 504


@pytest.mark.parametrize(
    "size, starts",
    [
        (3000, [0, 252, 504, 756, 1008, 1260, 1512, 1764, 2016, 2268, 2496]),
        (1000, [0, 252, 496]),
        (1008, [0, 252, 504]),
        (504, [0]),
        (100, [0]),
    ],
)
def test_the_pieces_overlap_by_half_and_the_last_ends_at_the_pictures_end(size: int, starts: List[int]) -> None:
    assert piece_starts(size, PIECE, 0.5) == starts


def _find(box: Sequence[float], score: float = 0.9, label: int = 0) -> Dict[str, Any]:
    return {
        "boxes": torch.tensor([list(box)], dtype=torch.float32),
        "scores": torch.tensor([score]),
        "labels": torch.tensor([label]),
    }


def test_two_finds_merge_from_the_set_overlap_on_and_the_score_is_the_best() -> None:
    """Pieces at rows 0 and 252: two finds of rows 260-400 whose columns overlap by IoU 0.43 (0-100 and 57-100) in the
    shared stretch merge at 0.4, not at 0.5; the merged find keeps the best score."""
    pieces = [_find([0, 260, 100, 400], 0.6), _find([57, 8, 100, 148], 0.8)]
    starts = [(0, 0), (252, 0)]
    kept = merge_piece_predictions(pieces, starts, (PIECE, PIECE), (1000, PIECE), merge_iou=0.5)
    assert len(kept["boxes"]) == 2
    merged = merge_piece_predictions(pieces, starts, (PIECE, PIECE), (1000, PIECE), merge_iou=0.4)
    assert merged["boxes"].tolist() == [[0.0, 260.0, 100.0, 400.0]]
    assert merged["scores"].tolist() == [pytest.approx(0.8)]


def test_a_find_under_the_score_cut_takes_no_part_in_a_merge() -> None:
    pieces = [_find([0, 260, 100, 400], 0.2), _find([0, 8, 100, 148], 0.8)]
    merged = merge_piece_predictions(
        pieces, [(0, 0), (252, 0)], (PIECE, PIECE), (1000, PIECE), merge_iou=0.5, score_threshold=0.5
    )
    assert merged["boxes"].tolist() == [[0.0, 260.0, 100.0, 400.0]]
    assert merged["scores"].tolist() == [pytest.approx(0.8)]


def test_a_piece_answered_without_masks_adds_no_mask_to_the_merged_find() -> None:
    with_mask = {**_find([0, 260, 100, 400]), "masks": torch.zeros((1, PIECE, PIECE), dtype=torch.bool)}
    with_mask["masks"][0, 260:400, 0:100] = True
    merged = merge_piece_predictions(
        [with_mask, _find([0, 8, 100, 148])], [(0, 0), (252, 0)], (PIECE, PIECE), (1000, PIECE)
    )
    assert merged["masks"].shape == (1, 1000, PIECE) and int(merged["masks"].sum()) == 140 * 100


class Lit:
    """Finds the one lit rectangle of a piece (none: no find), and writes down what it was handed."""

    class_names = ["lit"]

    def __init__(self) -> None:
        self.calls: List[List[Any]] = []
        self.ready: List[Any] = []

    def solidify(self) -> None:
        self.ready.append("built")

    def eval(self) -> "Lit":
        self.ready.append("eval")
        return self

    def to(self, device: str) -> "Lit":
        self.ready.append(device)
        return self

    def __call__(self, images: List[Any]) -> List[Dict[str, Any]]:
        self.calls.append([image.cpu().clone() for image in images])
        answers = []
        for image in images:
            rows, cols = np.nonzero(image[0].cpu().numpy() > 0.5)
            box = [[cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]] if len(rows) else np.zeros((0, 4))
            answers.append({"boxes": np.asarray(box, float), "scores": [0.9] * len(box), "labels": [0] * len(box)})
        return answers


def _picture(width: int, lit: Sequence[int], height: int = 8, dark: float = 0.0) -> Any:
    x0, y0, x1, y1 = lit
    picture = torch.full((3, height, width), dark)
    picture[:, y0:y1, x0:x1] = 1.0
    return picture


def test_a_whole_picture_is_answered_from_its_pieces_in_one_call_of_the_model() -> None:
    """A rectangle across four pieces of a 40-wide picture comes out as ONE find, on the picture's own pixels."""
    model = Lit()
    (found,) = SlidingDetector(model=model, height=8, width=16)([_picture(40, (5, 2, 33, 6))])
    assert [tuple(piece.shape) for piece in model.calls[0]] == [(3, 8, 16)] * 4 and len(model.calls) == 1
    assert found["boxes"].tolist() == [[5.0, 2.0, 33.0, 6.0]] and found["labels"].tolist() == [0]


def test_several_pictures_are_answered_each_from_its_own_pieces() -> None:
    slid = SlidingDetector(model=Lit(), height=8, width=16)
    wide, short = slid([_picture(40, (5, 2, 33, 6)), _picture(10, (1, 1, 4, 3))])
    assert wide["boxes"].tolist() == [[5.0, 2.0, 33.0, 6.0]]
    assert short["boxes"].tolist() == [[1.0, 1.0, 4.0, 3.0]], "its one piece padded"


@pytest.mark.parametrize("fill, padded", [("median", 0.25), (0.0, 0.0)])
def test_a_short_picture_is_padded_with_its_median_or_the_number_named(fill: Any, padded: float) -> None:
    model = Lit()
    SlidingDetector(model=model, height=8, width=16, fill=fill)([_picture(10, (1, 1, 2, 2), dark=0.25)])
    ((piece,),) = model.calls
    assert torch.all(piece[:, :, 10:] == padded)


def test_a_size_left_out_is_the_pictures_own() -> None:
    model = Lit()
    SlidingDetector(model=model, width=16)([_picture(40, (5, 2, 33, 6), height=11)])
    assert {tuple(piece.shape) for piece in model.calls[0]} == {(3, 11, 16)}


def test_the_predict_step_takes_it_in_the_models_place() -> None:
    """Built, put in eval mode, moved and asked for its class names as the model itself."""
    model = Lit()
    step = ModelPredict(model=SlidingDetector(model=model, height=8, width=16), kind="detection", device="cpu")
    out = step({"image": _picture(40, (5, 2, 33, 6))})["predict"]
    assert model.ready == ["built", "eval", "cpu"]
    assert np.asarray(out.boxes).tolist() == [[5.0, 2.0, 33.0, 6.0]] and out.classes == ["lit"]
    assert tuple(out.canvas) == (8, 40)


def test_a_fill_that_is_neither_median_nor_a_number_is_refused() -> None:
    from confluid.validation import override_init_mode

    with override_init_mode("off"), pytest.raises(ValueError, match="fill 'mean' is neither 'median' nor a number"):
        SlidingDetector(fill="mean")  # type: ignore[arg-type]


def test_without_a_model_it_says_so() -> None:
    with pytest.raises(ValueError, match="SlidingDetector needs 'model'"):
        SlidingDetector(height=8, width=8)([Image(np.zeros((8, 8, 3), np.uint8))])
