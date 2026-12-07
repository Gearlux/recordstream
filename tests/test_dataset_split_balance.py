"""``DatasetSplit(balance=<entry>)``: every part gets its share of every class — a record counted for the rarest
class it holds, a class too small to share kept in train, the same parts for the same seed, and a misspelled entry
refused by name."""

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import pytest

from recordstream.items import Boxes, Label, Record
from recordstream.sources.split import DatasetSplit


def _labelled(counts: Dict[str, int]) -> List[Record]:
    """Records ``{n, class}``: ``counts[name]`` of each class, one class after the other."""
    names = list(counts)
    records: List[Record] = []
    for name in names:
        for _ in range(counts[name]):
            records.append({"n": len(records), "class": Label(names.index(name), classes=names)})
    return records


def _boxed(held: Sequence[Optional[List[int]]], classes: List[str]) -> List[Record]:
    """Records ``{n, target}``: a box per class id of ``held[n]``; ``None`` is a record without the entry."""
    records: List[Record] = []
    for n, labels in enumerate(held):
        record: Record = {"n": n}
        if labels is not None:
            record["target"] = Boxes(boxes=[[0, 0, 4, 4]] * len(labels), labels=list(labels), classes=classes)
        records.append(record)
    return records


def _parts(records: List[Record], **settings: Any) -> Dict[str, List[Record]]:
    split = DatasetSplit(source=records, seed=7, **settings)
    return {"train": list(split.train), "val": list(split.val), "test": list(split.test)}


def _classes(part: List[Record]) -> Counter:  # type: ignore[type-arg]
    return Counter(record["class"].classes[record["class"].value] for record in part)


def test_every_part_gets_its_share_of_every_class() -> None:
    parts = _parts(_labelled({"a": 100, "b": 10}), val_fraction=0.2, test_fraction=0.1, balance="class")
    assert _classes(parts["train"]) == {"a": 70, "b": 7}
    assert _classes(parts["val"]) == {"a": 20, "b": 2}
    assert _classes(parts["test"]) == {"a": 10, "b": 1}


def test_without_balance_a_rare_class_may_miss_a_part() -> None:
    """Why the setting exists: the plain shuffle of the same records leaves ``b`` out of a part for some seed."""
    records = _labelled({"a": 100, "b": 3})
    missed = [
        seed
        for seed in range(20)
        if "b" not in _classes(list(DatasetSplit(source=records, val_fraction=0.3, seed=seed).val))
    ]
    assert missed
    for seed in range(20):
        split = DatasetSplit(source=records, val_fraction=0.3, seed=seed, balance="class")
        assert _classes(list(split.val))["b"] == 1 and _classes(list(split.train))["b"] == 2


def test_the_parts_hold_every_record_once() -> None:
    records = _labelled({"a": 31, "b": 17, "c": 5})
    parts = _parts(records, val_fraction=0.25, test_fraction=0.15, balance="class")
    seen = sorted(record["n"] for part in parts.values() for record in part)
    assert seen == list(range(len(records)))


def test_the_same_seed_gives_the_same_parts_and_another_seed_other_ones() -> None:
    records = _labelled({"a": 40, "b": 20})
    first = _parts(records, val_fraction=0.25, balance="class")
    again = _parts(records, val_fraction=0.25, balance="class")
    assert [r["n"] for r in first["val"]] == [r["n"] for r in again["val"]]
    other = DatasetSplit(source=records, val_fraction=0.25, seed=8, balance="class")
    assert [r["n"] for r in other.val] != [r["n"] for r in first["val"]]


def test_a_class_of_one_record_stays_in_train() -> None:
    parts = _parts(_labelled({"a": 20, "b": 1}), val_fraction=0.5, balance="class")
    assert _classes(parts["train"])["b"] == 1 and "b" not in _classes(parts["val"])


def test_small_classes_together_still_fill_the_held_out_share() -> None:
    """Ten classes of 3 records at 20%: each rounds to 1 or 0, the parts together hold the share asked."""
    parts = _parts(_labelled({f"c{i}": 3 for i in range(10)}), val_fraction=0.2, balance="class")
    assert len(parts["val"]) == 6 and len(parts["train"]) == 24
    assert all(count >= 2 for count in _classes(parts["train"]).values())  # no class leaves train


def test_a_record_of_several_classes_counts_for_its_rarest() -> None:
    """30 records hold class 0 alone, 10 hold class 0 AND class 1: the 10 are cut as class 1's, 8 and 2."""
    records = _boxed([[0]] * 30 + [[0, 1]] * 10, ["common", "rare"])
    parts = _parts(records, val_fraction=0.2, balance="target")
    rare = [record["n"] for record in parts["val"] if record["n"] >= 30]
    assert len(rare) == 2 and len(parts["val"]) == 8


def test_records_without_a_class_are_shared_as_a_group_of_their_own() -> None:
    """Ten pictures without boxes and ten not labelled yet (no entry) among 20 with one: 2 of the 20 held out."""
    records = _boxed([[0]] * 20 + [[]] * 10 + [None] * 10, ["drone"])
    parts = _parts(records, val_fraction=0.2, balance="target")
    assert sum(1 for record in parts["val"] if record["n"] < 20) == 4
    assert sum(1 for record in parts["val"] if record["n"] >= 20) == 4


def test_an_entry_no_record_holds_is_refused_by_name() -> None:
    split = DatasetSplit(source=_labelled({"a": 4}), val_fraction=0.5, seed=1, balance="clas")
    with pytest.raises(ValueError, match="balance='clas'.*no record has that entry.*class"):
        len(split.val)


def test_an_entry_that_holds_no_classes_is_refused() -> None:
    split = DatasetSplit(source=_labelled({"a": 4}), val_fraction=0.5, seed=1, balance="n")
    with pytest.raises(ValueError, match="balance='n'.*int.*boxes or a label"):
        len(split.val)


def test_balance_without_a_fraction_changes_nothing() -> None:
    records = _labelled({"a": 4, "b": 2})
    assert [r["n"] for r in DatasetSplit(source=records, balance="class").train] == [0, 1, 2, 3, 4, 5]


def test_it_is_a_setting_of_the_config() -> None:
    import confluid

    made = confluid.load(
        "!class:recordstream.sources.split.DatasetSplit {val_fraction: 0.5, seed: 3, balance: class, split: val}"
    )
    made.source = _labelled({"a": 6, "b": 2})
    assert _classes(list(made)) == {"a": 3, "b": 1}
