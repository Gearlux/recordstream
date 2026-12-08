"""``DatasetSplit(group=<entry or entry.field>)``: records that belong together stay in ONE part — the shares counted
in records, a part never left empty while a group can be spared, with ``balance`` every class shared out in whole
groups, and what cannot be grouped refused by name."""

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pytest

from recordstream.items import Label, Record
from recordstream.sources.split import DatasetSplit

NAMES = ["a", "b", "c"]


@dataclass(frozen=True)
class Origin:
    """Where a record came from: what a field of an entry is read off."""

    pack: Optional[str] = None


def _records(packs: Dict[str, int], classes: Optional[Dict[str, str]] = None) -> List[Record]:
    """``packs[name]`` records per pack, each ``{n, pack, origin, class}``; ``classes[name]`` the pack's class."""
    records: List[Record] = []
    for pack, count in packs.items():
        for _ in range(count):
            name = (classes or {}).get(pack, "a")
            records.append(
                {
                    "n": len(records),
                    "pack": pack,
                    "origin": Origin(pack=pack),
                    "class": Label(NAMES.index(name), classes=NAMES),
                }
            )
    return records


def _parts(records: List[Record], seed: int = 7, **settings: Any) -> Dict[str, List[Record]]:
    split = DatasetSplit(source=records, seed=seed, **settings)
    return {"train": list(split.train), "val": list(split.val), "test": list(split.test)}


def _packs(part: List[Record]) -> Counter:  # type: ignore[type-arg]
    return Counter(str(record["pack"]) for record in part)


def test_a_group_is_never_divided_over_two_parts() -> None:
    records = _records({f"p{i}": 10 for i in range(10)})
    for seed in range(10):
        parts = _parts(records, seed=seed, val_fraction=0.2, test_fraction=0.1, group="pack")
        held = [set(_packs(part)) for part in parts.values()]
        assert not (held[0] & held[1]) and not (held[0] & held[2]) and not (held[1] & held[2])
        assert {part: len(found) for part, found in parts.items()} == {"train": 70, "val": 20, "test": 10}


def test_the_plain_shuffle_of_the_same_records_divides_the_groups() -> None:
    """Why the setting exists."""
    parts = _parts(_records({f"p{i}": 10 for i in range(10)}), val_fraction=0.2)
    assert set(_packs(parts["train"])) & set(_packs(parts["val"]))


def test_the_parts_hold_every_record_once() -> None:
    records = _records({"p0": 3, "p1": 17, "p2": 8, "p3": 1, "p4": 11})
    parts = _parts(records, val_fraction=0.3, test_fraction=0.2, group="pack")
    assert sorted(record["n"] for part in parts.values() for record in part) == list(range(len(records)))


def test_the_shares_are_counted_in_records_not_in_groups() -> None:
    """Ten packs of 10 and one of 100, val 25%: about 50 records, never a quarter of the packs."""
    records = _records({**{f"p{i}": 10 for i in range(10)}, "big": 100})
    for seed in range(10):
        val = _parts(records, seed=seed, val_fraction=0.25, group="pack")["val"]
        assert len(val) == 50, seed


def test_a_field_of_an_entry_names_the_group() -> None:
    records = _records({f"p{i}": 5 for i in range(6)})
    by_field = _parts(records, val_fraction=0.5, group="origin.pack")
    by_entry = _parts(records, val_fraction=0.5, group="pack")
    assert [r["n"] for r in by_field["val"]] == [r["n"] for r in by_entry["val"]]


def test_the_same_seed_gives_the_same_parts() -> None:
    records = _records({f"p{i}": 4 for i in range(8)})
    first = _parts(records, val_fraction=0.25, group="pack")
    again = _parts(records, val_fraction=0.25, group="pack")
    assert [r["n"] for r in first["val"]] == [r["n"] for r in again["val"]]
    assert any(
        [r["n"] for r in _parts(records, seed=seed, val_fraction=0.25, group="pack")["val"]]
        != [r["n"] for r in first["val"]]
        for seed in range(8, 12)
    )


def test_a_part_is_never_left_empty_while_a_group_can_be_spared() -> None:
    """Three packs of 100, val 10%: no pack is near 30 records, yet val gets one whole pack."""
    for seed in range(6):
        parts = _parts(_records({"p0": 100, "p1": 100, "p2": 100}), seed=seed, val_fraction=0.1, group="pack")
        assert len(parts["val"]) == 100 and len(parts["train"]) == 200


def test_the_smallest_group_is_the_one_spared() -> None:
    parts = _parts(_records({"p0": 100, "p1": 40, "p2": 100}), val_fraction=0.05, group="pack")
    assert _packs(parts["val"]) == {"p1": 40}


def test_fewer_groups_than_parts_is_refused_saying_how_many() -> None:
    split = DatasetSplit(source=_records({"p0": 5, "p1": 5}), val_fraction=0.2, test_fraction=0.2, seed=1, group="pack")
    with pytest.raises(ValueError, match="group='pack'.*2 groups.*test"):
        len(split.test)


def test_a_record_without_the_entry_is_a_group_of_its_own() -> None:
    records = _records({"p0": 6, "p1": 6})
    loose: List[Record] = [{"n": 12 + place} for place in range(8)]
    parts = _parts(records + loose, val_fraction=0.2, group="pack")
    assert len(parts["val"]) == 4 and all("pack" not in record for record in parts["val"])


def test_with_balance_every_class_is_shared_out_in_whole_groups() -> None:
    packs = {**{f"a{i}": 10 for i in range(10)}, **{f"b{i}": 10 for i in range(5)}}
    classes = {name: name[0] for name in packs}
    for seed in range(6):
        parts = _parts(_records(packs, classes), seed=seed, val_fraction=0.2, group="pack", balance="class")
        val = _packs(parts["val"])
        assert (
            sum(1 for pack in val if pack.startswith("a")) == 2 and sum(1 for pack in val if pack.startswith("b")) == 1
        )
        assert not set(val) & set(_packs(parts["train"]))


def test_with_balance_a_class_of_one_group_stays_in_train() -> None:
    packs = {"a0": 10, "a1": 10, "a2": 10, "a3": 10, "b0": 10}
    parts = _parts(_records(packs, {name: name[0] for name in packs}), val_fraction=0.25, group="pack", balance="class")
    assert "b0" in _packs(parts["train"]) and len(parts["val"]) == 10


def test_with_balance_one_group_per_class_is_refused_with_the_reason() -> None:
    packs = {"a0": 10, "b0": 10, "c0": 10}
    split = DatasetSplit(
        source=_records(packs, {name: name[0] for name in packs}),
        val_fraction=0.3,
        seed=1,
        group="pack",
        balance="class",
    )
    with pytest.raises(ValueError, match="group='pack'.*train keeps one group of every class"):
        len(split.val)


def _scarce() -> List[Record]:
    """Twelve classes of two packs of five records: train keeps a pack of each, so twelve packs can be held out."""
    names = [f"c{n}" for n in range(12)]
    return [
        {"pack": f"{name}-{half}", "class": Label(place, classes=names)}
        for place, name in enumerate(names)
        for half in ("x", "y")
        for _ in range(5)
    ]


def test_scarce_groups_are_shared_between_val_and_test_by_their_shares() -> None:
    """Val asked three times what test is: neither part takes every group that can be held out."""
    for seed in range(5):
        parts = _parts(_scarce(), seed=seed, val_fraction=0.6, test_fraction=0.2, balance="class", group="pack")
        val, test = len(_packs(parts["val"])), len(_packs(parts["test"]))
        assert val + test == 12 and 8 <= val <= 10 and 2 <= test <= 4
        assert len({record["class"].value for record in parts["train"]}) == 12


def test_parts_asked_alike_get_alike_of_scarce_groups() -> None:
    for seed in range(5):
        parts = _parts(_scarce(), seed=seed, val_fraction=0.4, test_fraction=0.4, balance="class", group="pack")
        assert len(_packs(parts["val"])) == len(_packs(parts["test"])) == 6


def test_an_entry_no_record_holds_is_refused_by_name() -> None:
    split = DatasetSplit(source=_records({"p0": 2, "p1": 2}), val_fraction=0.5, seed=1, group="pak")
    with pytest.raises(ValueError, match="group='pak'.*no record has an entry 'pak'.*pack"):
        len(split.val)


def test_a_field_the_entry_does_not_have_is_refused_naming_it() -> None:
    split = DatasetSplit(source=_records({"p0": 2, "p1": 2}), val_fraction=0.5, seed=1, group="origin.packet")
    with pytest.raises(ValueError, match="group='origin.packet'.*Origin.*no 'packet'"):
        len(split.val)


def test_an_entry_that_is_no_plain_value_is_refused_asking_for_a_field() -> None:
    split = DatasetSplit(source=_records({"p0": 2, "p1": 2}), val_fraction=0.5, seed=1, group="origin")
    with pytest.raises(ValueError, match="group='origin'.*Origin.*field"):
        len(split.val)


def test_group_without_a_fraction_changes_nothing() -> None:
    records = _records({"p0": 2, "p1": 2})
    assert [r["n"] for r in DatasetSplit(source=records, group="pack").train] == [0, 1, 2, 3]


def test_it_is_a_setting_of_the_config() -> None:
    import confluid

    made = confluid.load(
        "!class:recordstream.sources.split.DatasetSplit {val_fraction: 0.5, seed: 3, group: origin.pack, split: val}"
    )
    made.source = _records({f"p{i}": 3 for i in range(4)})
    assert sorted(_packs(list(made)).values()) == [3, 3]
