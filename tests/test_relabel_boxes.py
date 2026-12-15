"""``RelabelBoxes``: a box set's classes renamed by name — one vocabulary folded into another, as a step."""

from typing import Any, Dict, Optional

import numpy as np
import pytest

from recordstream.items import Boxes
from recordstream.ops.target import RelabelBoxes


def _record(**boxes: Any) -> Dict[str, Any]:
    made = Boxes(
        boxes=[[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3], [3, 3, 4, 4]],
        labels=[0, 1, 2, 3],
        scores=[0.9, 0.8, 0.7, 0.6],
        classes=["802.11ax", "802.11b", "BLE", "UND"],
        extras={"snr": [1.0, 2.0, 3.0, 4.0], "source": "test"},
        **boxes,
    )
    return {"target": made}


class TestRenaming:
    def test_names_and_patterns_rename_and_the_labels_number_into_the_new_classes(self) -> None:
        out = RelabelBoxes(mapping={"802.11*": "WLAN", "BLE": "BTE"})(_record())["target"]
        assert out.classes == ["WLAN", "BTE", "UND"]
        assert out.labels == [0, 0, 1, 2] and out.scores == [0.9, 0.8, 0.7, 0.6]

    def test_an_exact_name_wins_over_a_pattern_and_the_first_pattern_wins(self) -> None:
        op = RelabelBoxes(mapping={"802.*": "first", "802.11*": "second", "802.11b": "exact"})
        out = op(_record())["target"]
        assert [out.classes[i] for i in out.labels][:2] == ["first", "exact"]

    def test_a_class_mapped_to_nothing_loses_its_boxes_and_their_rows(self) -> None:
        out = RelabelBoxes(mapping={"UND": None, "BLE": ""})(_record())["target"]
        assert out.boxes == [[0, 0, 1, 1], [1, 1, 2, 2]] and out.scores == [0.9, 0.8]
        assert out.extras == {"snr": [1.0, 2.0], "source": "test"}
        assert out.classes == ["802.11ax", "802.11b"] and out.labels == [0, 1]

    def test_names_no_key_matches_are_kept_dropped_or_refused(self) -> None:
        mapping: Dict[str, Optional[str]] = {"BLE": "BTE"}
        assert RelabelBoxes(mapping=mapping, unmapped="drop")(_record())["target"].labels == [0]
        with pytest.raises(KeyError, match="802.11ax"):
            RelabelBoxes(mapping=mapping, unmapped="refuse")(_record())

    def test_the_vocabulary_is_the_same_for_every_record_of_one_vocabulary(self) -> None:
        op = RelabelBoxes(mapping={"BLE": "BTE"})
        few = _record()
        few["target"].labels, few["target"].boxes = [3], [[0, 0, 1, 1]]
        few["target"].scores, few["target"].extras = [0.5], {}
        assert op(few)["target"].classes == op(_record())["target"].classes == ["BTE", "802.11ax", "802.11b", "UND"]


class TestTheNames:
    def test_boxes_without_a_vocabulary_are_named_by_classes(self) -> None:
        record = {"predictions": Boxes(boxes=[[0, 0, 1, 1]], labels=np.array([1]), scores=[0.4])}
        out = RelabelBoxes(keys={"target": "predictions"}, mapping={"dog": "animal"}, classes=["cat", "dog"])(record)
        assert out["predictions"].classes == ["animal", "cat"] and out["predictions"].labels == [0]

    def test_the_names_may_be_the_mapping_a_box_step_numbered_them_by(self) -> None:
        record = {"target": Boxes(boxes=[[0, 0, 1, 1], [0, 0, 2, 2]], labels=[2, 0])}
        out = RelabelBoxes(mapping={"UDF": "UNK"}, classes={"LTE": 0, "UNK": 1, "UDF": 2, "UND": 2})(record)["target"]
        assert [out.classes[i] for i in out.labels] == ["UNK", "LTE"]

    def test_an_id_without_a_name_is_refused(self) -> None:
        record = {"target": Boxes(boxes=[[0, 0, 1, 1]], labels=[4])}
        with pytest.raises(ValueError, match="class id 4"):
            RelabelBoxes(mapping={"a": "b"})(record)

    def test_labels_that_are_names_stay_names(self) -> None:
        record = {"target": Boxes(boxes=[[0, 0, 1, 1], [0, 0, 2, 2]], labels=["UDF", "LTE"])}
        out = RelabelBoxes(mapping={"UDF": "UNK"})(record)["target"]
        assert out.labels == ["UNK", "LTE"] and out.classes == ["UNK", "LTE"]


class TestTheRecord:
    def test_the_boxes_handed_in_are_left_as_they_were(self) -> None:
        record = _record()
        RelabelBoxes(mapping={"UND": None})(record)
        assert record["target"].labels == [0, 1, 2, 3] and len(record["target"].boxes) == 4

    def test_a_record_without_the_field_is_refused_unless_missing_is_ok(self) -> None:
        with pytest.raises(ValueError, match="nor another entry of type Boxes"):
            RelabelBoxes()({"image": 1})
        assert RelabelBoxes(missing_ok=True)({"image": 1}) == {"image": 1}
        other = {"predictions": Boxes(boxes=[[0, 0, 1, 1]], labels=[0], classes=["UND"])}
        assert RelabelBoxes(missing_ok=True, mapping={"UND": None})(other) == other  # another entry's boxes are not its

    def test_an_unknown_unmapped_rule_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unmapped"):
            RelabelBoxes(unmapped="ignore")  # type: ignore[arg-type]

    def test_it_builds_with_no_argument(self) -> None:
        assert RelabelBoxes().mapping is None
