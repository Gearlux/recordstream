"""An item of a domain's own that holds classes — annotated stretches, where this package knows pictures' boxes — says
so (``HoldsClasses``), and is selected, shared out and taken in turns by them as a set of boxes is."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pytest

from recordstream.ops.keep_where import KeepWhere
from recordstream.sources import DatasetSplit, FilterSource, InterleavedSource, WhereSource
from recordstream.summaries import classes_held


@dataclass
class Stretches:
    """Labelled stretches of a recording: an item this package knows nothing of."""

    labels: Optional[List[str]] = None

    def classes_held(self) -> Optional[List[Any]]:
        return self.labels


RECORDS: List[Dict[str, Any]] = [
    {"file": "0", "found": Stretches(["wlan", "lte"])},
    {"file": "1", "found": Stretches(["lte"])},
    {"file": "2", "found": Stretches([])},
    {"file": "3"},
]


def files(records: Any) -> List[str]:
    return [record["file"] for record in records]


def test_its_classes_are_the_ones_it_answers() -> None:
    assert classes_held(RECORDS[0]["found"]) == ["wlan", "lte"]
    assert classes_held(Stretches()) is None
    assert classes_held(object()) is None


def test_a_filter_and_a_condition_keep_the_records_holding_one() -> None:
    assert files(FilterSource(source=RECORDS, key="found", values="lte")) == ["0", "1"]
    assert files(WhereSource(source=RECORDS, where={"entry": "found", "is": "wlan"})) == ["0"]
    assert files(WhereSource(source=RECORDS, where={"entry": "found", "matches": "l*"})) == ["0", "1"]
    assert files(WhereSource(source=RECORDS, where={"entry": "found", "present": True})) == ["0", "1", "2"]
    assert KeepWhere(where={"entry": "found", "is": "wlan"}).keep(RECORDS[0])


def test_its_classes_take_turns_and_are_shared_out() -> None:
    records = [{"file": str(n), "found": Stretches(["b" if n >= 8 else "a"])} for n in range(10)]
    assert files(InterleavedSource(source=records, key="found", per_class=1))[:4] == ["0", "8", "1", "9"]
    split = DatasetSplit(source=records, val_fraction=0.5, seed=1, balance="found")
    assert len([name for name in files(split.val) if int(name) >= 8]) == 1


def test_one_that_names_no_class_is_refused_by_its_classes() -> None:
    records = [{"file": "0", "found": Stretches()}]
    with pytest.raises(ValueError, match="record 0's 'found' carry no labels"):
        FilterSource(source=records, key="found", values="lte").indices
