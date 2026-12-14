"""``DistinctSource`` — the first record of every value of some entries, decided without reading a record whole."""

from typing import Any, Dict, Iterator, List

import pytest

from recordstream.record_id import record_ids
from recordstream.sources import ConcatSource, DistinctSource

PART = [{"file": "a", "start": 0}, {"file": "a", "start": 5}]
WHOLE = [{"file": "a", "start": 0}, {"file": "a", "start": 5}, {"file": "b", "start": 0}, {"start": 0}, {"start": 0}]


class _Cuts:
    """An indexable source whose full read decodes a payload and whose twin knows the rest."""

    def __init__(self, name: str, records: List[Dict[str, Any]]) -> None:
        self.name, self.records, self.reads = name, records, 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.reads += 1
        return {"payload": f"{self.name}{index}", **self.records[index]}

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return (self[index] for index in range(len(self)))

    def for_projection(self) -> List[Dict[str, Any]]:
        return list(self.records)


def test_of_two_datasets_holding_the_same_cuts_each_is_kept_once_the_first_one() -> None:
    part, whole = _Cuts("part", PART), _Cuts("whole", WHOLE[:3])
    merged = DistinctSource(ConcatSource([part, whole]), by=["file", "start"])
    assert len(merged) == 3 and part.reads + whole.reads == 0
    assert [record["payload"] for record in merged] == ["part0", "part1", "whole2"]
    assert record_ids(merged) == [record_ids(ConcatSource([part, whole]))[i] for i in (0, 1, 4)]


def test_every_entry_named_has_to_agree_and_none_named_keeps_every_record() -> None:
    assert DistinctSource(_Cuts("w", WHOLE), by=["file"]).indices == [0, 2, 3]
    assert len(DistinctSource(_Cuts("w", WHOLE))) == len(WHOLE)


def test_an_entry_no_record_carries_and_a_value_that_cannot_be_compared_are_refused() -> None:
    with pytest.raises(ValueError, match="no record carries 'fiel'"):
        len(DistinctSource(_Cuts("w", WHOLE), by=["fiel"]))
    with pytest.raises(TypeError, match="record 0's 'x' is list"):
        len(DistinctSource([{"x": [1]}], by=["x"]))
