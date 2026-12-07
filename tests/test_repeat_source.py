"""``RepeatSource``: every record of a source ``times`` times over, each copy under an id of its own."""

from typing import Any, Dict, List

import pytest

from recordstream.record_id import record_ids
from recordstream.sources import RepeatSource
from recordstream.sources.repeat import RepeatSource as FromItsModule


class Letters:
    """Three records, each naming itself."""

    name = "letters"

    def __init__(self) -> None:
        self.read: List[int] = []

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.read.append(index)
        return {"letter": "abc"[index]}

    def record_keys(self) -> List[str]:
        return ["a", "b", "c"]


def test_it_is_exported_from_the_sources_package() -> None:
    assert RepeatSource is FromItsModule


def test_one_time_is_the_source_as_it_is() -> None:
    repeated = RepeatSource(source=Letters())
    assert len(repeated) == 3
    assert [record["letter"] for record in repeated] == ["a", "b", "c"]
    assert record_ids(repeated) == record_ids(Letters())


def test_the_whole_source_is_read_again_for_each_time() -> None:
    repeated = RepeatSource(source=Letters(), times=3)
    assert len(repeated) == 9
    assert [record["letter"] for record in repeated] == list("abcabcabc")
    assert repeated[4]["letter"] == "b"


def test_each_copy_has_an_id_of_its_own_and_the_first_keeps_the_records() -> None:
    ids = record_ids(RepeatSource(source=Letters(), times=2))
    assert ids[:3] == record_ids(Letters())
    assert ids[3:] == [f"{one}~1" for one in record_ids(Letters())]
    assert len(set(ids)) == 6


def test_a_record_read_again_says_which_copy_it_is() -> None:
    repeated = RepeatSource(source=Letters(), times=3)
    assert ["copy" in record for record in repeated][:3] == [False, False, False]  # the first time: as it is read
    assert [record.get("copy") for record in repeated] == [None, None, None, 1, 1, 1, 2, 2, 2]
    assert repeated[7] == {"letter": "b", "copy": 2}
    projected = RepeatSource(source=Letters(), times=2).project(["letter"])
    assert [record["letter"] for record in projected] == list("abcabc")


def test_nothing_is_read_at_construction() -> None:
    letters = Letters()
    RepeatSource(source=letters, times=4)
    assert letters.read == []


@pytest.mark.parametrize("times", [0, -1])
def test_fewer_than_one_time_is_refused_at_use(times: int) -> None:
    repeated = RepeatSource(source=Letters(), times=times)
    with pytest.raises(ValueError, match="times"):
        len(repeated)


def test_a_source_that_cannot_be_indexed_is_refused_at_use() -> None:
    with pytest.raises(TypeError, match="RepeatSource"):
        len(RepeatSource(source=iter([1, 2])))
