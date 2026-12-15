"""What an app asks of the ops of a graph it ran over records it keeps (``recordstream.folds``).

``folded`` folds the numbers an op declares it folds (a :class:`~recordstream.folds.Folds`: its ``produces`` and its
``fold``) over the records an app keeps; ``kept_readers`` names the ops that read an editable entry from INSIDE an op
that keeps what its ops computed (a ``Derive``), whose answer an edit of that entry would never reach. The ops here are
synthetic: a two-number record metric written as a recordstream ``Algorithm``, and plain ops.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

from recordstream.algorithm import Algorithm, returns
from recordstream.folds import Folds, folded, kept_readers
from recordstream.items import Record
from recordstream.ops.derive import Derive
from recordstream.storage.derived import DerivedStore


class Recall(Algorithm):
    """Found and missed boxes of one record; folded into a recall.

    Args:
        predictions: What the model found.
        target: The truth.
        found: Boxes found.
        missed: Boxes missed.
    """

    @returns("found", "missed")
    def compute(self, predictions: list, target: list) -> Tuple[int, int]:
        """One record's ``found`` and ``missed``.

        Args:
            predictions: What the model found.
            target: The truth.

        Returns:
            found: Boxes found.
            missed: Boxes missed.
        """
        return len(set(predictions) & set(target)), len(set(target) - set(predictions))

    @property
    def truth(self) -> str:
        return str((self.keys or {}).get("target", "target"))

    def fold(self, rows: List[Mapping[str, Any]]) -> Dict[str, Any]:
        found = sum(row["found"] for row in rows)
        total = found + sum(row["missed"] for row in rows)
        return {"recall": found / total if total else math.nan, "label": "not a number"}


class Model:
    """Stands for a model: writes ``predictions``."""

    consumes = {"input": "Image"}
    produces = {"predictions": "list"}

    def __call__(self, record: Record) -> Record:
        return {**record, "predictions": [1, 2]}


def test_a_metric_meets_the_protocol_and_a_plain_op_does_not() -> None:
    assert isinstance(Recall(), Folds)
    assert not isinstance(Model(), Folds)


class TestFolded:
    def test_the_kept_numbers_are_folded_by_the_metrics_own_output_names(self) -> None:
        metric = Recall(keys={"found": "small_found", "missed": "small_missed"})
        kept = [{"small_found": 3, "small_missed": 1}, {"small_found": 0, "small_missed": 0}, {"other": 1}]

        assert folded([Model(), metric], kept) == [
            {"metric": "Recall", "name": "recall", "value": 0.75, "records": 2}
        ], "a record lacking the numbers is left out; a fold value that is no number is not listed"

    def test_a_metric_inside_another_ops_list_is_found(self, tmp_path: Path) -> None:
        derive = Derive(
            store=DerivedStore(root=str(tmp_path / "kept")), outputs=["predictions"], ops=[Model(), Recall()]
        )

        assert folded([derive], [{"found": 1, "missed": 1}])[0]["value"] == 0.5

    def test_a_fold_that_is_not_finite_is_none(self) -> None:
        assert folded([Recall()], [{"found": 0, "missed": 0}])[0]["value"] is None

    def test_every_metric_gives_its_values_in_the_graphs_order(self) -> None:
        first, second = Recall(keys={"found": "a_found", "missed": "a_missed"}), Recall()
        kept = [{"a_found": 1, "a_missed": 0, "found": 0, "missed": 1}]

        assert [one["value"] for one in folded([second, Model(), first], kept)] == [0.0, 1.0]

    def test_no_metric_and_no_numbers_give_nothing(self) -> None:
        assert folded([Model()], [{"found": 1, "missed": 0}]) == []
        assert folded([Recall()], [{"other": 1}]) == []


class TestKeptReaders:
    def test_an_op_reading_the_truth_inside_a_keeping_op_is_named(self, tmp_path: Path) -> None:
        derive = Derive(store=DerivedStore(root=str(tmp_path / "kept")), outputs=["found"], ops=[Model(), Recall()])

        named = kept_readers([derive])

        assert [(one["op"], one["target"], one["keeper"]) for one in named] == [("Recall", "target", "Derive")]
        assert "Keep the model's answer in the Derive and put Recall after it" in named[0]["why"]

    def test_the_truth_is_read_through_the_ops_keys(self, tmp_path: Path) -> None:
        metric = Recall(keys={"target": "annotations"})
        derive = Derive(store=DerivedStore(root=str(tmp_path / "kept")), outputs=["found"], ops=[Model(), metric])

        assert [one["target"] for one in kept_readers([derive])] == ["annotations"]

    def test_an_op_after_the_keeping_op_or_reading_no_truth_is_not_named(self, tmp_path: Path) -> None:
        derive = Derive(store=DerivedStore(root=str(tmp_path / "kept")), outputs=["predictions"], ops=[Model()])

        assert kept_readers([derive, Recall()]) == []

    def test_a_nested_keeping_op_names_the_nearest_keeper(self, tmp_path: Path) -> None:
        inner = Derive(store=DerivedStore(root=str(tmp_path / "a")), outputs=["predictions"], ops=[Model()])
        outer = Derive(store=DerivedStore(root=str(tmp_path / "b")), outputs=["found"], ops=[inner, Recall()])

        assert [one["op"] for one in kept_readers([outer])] == ["Recall"]

    def test_an_op_that_holds_ops_and_keeps_nothing_names_none(self) -> None:
        class Holds:
            def __init__(self, ops: List[Any]) -> None:
                self.ops = ops

        assert kept_readers([Holds([Model(), Recall()])]) == []

    def test_every_kept_reader_is_named_in_the_graphs_order(self, tmp_path: Path) -> None:
        first, second = Recall(keys={"target": "a"}), Recall(keys={"target": "b"})
        derive = Derive(
            store=DerivedStore(root=str(tmp_path / "kept")), outputs=["found"], ops=[Model(), first, second]
        )

        assert [one["target"] for one in kept_readers([derive])] == ["a", "b"]
