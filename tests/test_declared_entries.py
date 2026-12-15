"""The steps whose entry names are settings say which entries they write, so a graph draws them as outputs and the
check before a run knows them (an ``Algorithm`` after one of them reads the entry by its name)."""

from typing import Any, Dict

import pytest

from recordstream.ops.contract import check_chain
from recordstream.ops.image import StitchImages
from recordstream.ops.numpy import Threshold
from recordstream.ops.predict import CutScores, ModelPredict
from recordstream.ops.structure import CopyField, PutField, RenameField


@pytest.mark.parametrize(
    ("op", "written"),
    [
        (RenameField(src="a", dst="b"), {"b": "*"}),
        (CopyField(src="a", dst="b"), {"b": "*"}),
        (PutField(key="level", value=1.0), {"level": "Label"}),
        (StitchImages(fields=["a"], output="both"), {"both": "Image"}),
        (ModelPredict(), {"predict": "Label", "score": "Label"}),
        (ModelPredict(kind="detection", raw="raw"), {"predict": "Boxes", "raw": "*"}),
        (ModelPredict(kind="segmentation"), {"predict_mask": "*"}),
        (ModelPredict(kind="embedding", taps={"map": "backbone"}), {"predict": "Embedding", "map": "*"}),
        (RenameField(), {}),
        (CopyField(), {}),
        (PutField(), {}),
    ],
)
def test_a_step_says_which_entries_it_writes(op: Any, written: Dict[str, str]) -> None:
    assert op.produces == written


def test_the_check_before_a_run_follows_them() -> None:
    check_chain(
        [RenameField(src="picture", dst="plane"), Threshold(keys={"array": "plane"})], provided={"picture": "Image"}
    )
    check_chain([ModelPredict(kind="detection"), CutScores()], provided={"image": "Image"})
