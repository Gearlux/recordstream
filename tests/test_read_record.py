"""Reading ONE record again by its id (``recordstream.record_id.read_record``) — also a record made from another
(``derive``: a box of a picture, a burst of a capture), which no source lists. A derived id is read from its root
record: the record the source lists whose id the derived one starts with (then ``@``), run alone through the stream's
ops, the record of that id kept. The stream asked is left as it was."""

from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

import pytest

from recordstream import JoinTransform
from recordstream.core.stream import Stream
from recordstream.items import Boxes
from recordstream.ops.structure import BoxesToRecords
from recordstream.record_id import read_record, record_ids
from recordstream.sources.files import FilesSource
from recordstream.sources.identified import IdentifiedSource

CAPTURES = 3


class _GiveBoxes:
    """Give a record two boxes under ``entry`` (labels 0 and 1 of ``LTE``, ``5GNR``); keeps the id of every record it
    was handed, in order."""

    def __init__(self, entry: str = "target") -> None:
        self.entry = entry
        self.seen: List[str] = []

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        self.seen.append(str(record["record_id"]))
        found = Boxes(
            boxes=[[0.0, 0.0, 4.0, 4.0], [6.0, 6.0, 12.0, 10.0]],
            labels=[0, 1],
            classes=["LTE", "5GNR"],
            canvas=(16, 16),
        )
        return {**record, self.entry: found}


class _JoinParts(JoinTransform):
    """Join the records made from one parent into one named by it again, as many boxes as records."""

    def stream(self, records: Iterable[Optional[Dict[str, Any]]]) -> Iterator[Optional[Dict[str, Any]]]:
        held: List[Dict[str, Any]] = []
        for record in records:
            assert record is not None
            if held and held[-1]["parent_id"] != record["parent_id"]:
                yield self._joined(held)
                held = []
            held.append(record)
        if held:
            yield self._joined(held)

    def _joined(self, held: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"record_id": held[0]["parent_id"], "joined": [record["record_id"] for record in held]}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for index in range(CAPTURES):
        (tmp_path / f"c{index}.txt").write_text(str(index))
    return tmp_path


def _stream(folder: Path, *ops: Any) -> Stream:
    return Stream(source=IdentifiedSource(source=FilesSource(root=str(folder), pattern="*.txt")), ops=list(ops))


class TestARecordMadeFromAnotherIsReadFromItsRoot:
    def test_a_box_is_read_again_from_its_picture_alone(self, folder: Path) -> None:
        given = _GiveBoxes()
        stream = _stream(folder, given, BoxesToRecords(boxes="target"))
        ids = record_ids(stream.source)
        found = read_record(stream, f"{ids[1]}@target.1")
        assert found["record_id"] == f"{ids[1]}@target.1" and found["parent_id"] == ids[1]
        assert list(found["box"].labels) == [1]
        assert given.seen == [ids[1]]  # one record read and run, never the others

    def test_a_third_level_is_read_again_the_same_way(self, folder: Path) -> None:
        stream = _stream(
            folder, _GiveBoxes(), BoxesToRecords(boxes="target"), _GiveBoxes("symbols"), BoxesToRecords(boxes="symbols")
        )
        ids = record_ids(stream.source)
        wanted = f"{ids[2]}@target.1@symbols.0"
        found = read_record(stream, wanted)
        assert found["record_id"] == wanted and found["parent_id"] == f"{ids[2]}@target.1"

    def test_the_stream_asked_is_left_as_it_was(self, folder: Path) -> None:
        stream = _stream(folder, _GiveBoxes(), BoxesToRecords(boxes="target"))
        source = stream.source
        read_record(stream, f"{record_ids(source)[0]}@target.0")
        assert stream.source is source
        assert len(list(stream)) == 2 * CAPTURES


class TestARecordTheSourceListsIsReadByItsPlace:
    def test_it_is_the_record_the_stream_gives_at_that_place(self, folder: Path) -> None:
        stream = _stream(folder, _GiveBoxes())
        ids = record_ids(stream.source)
        assert read_record(stream, ids[2]) == stream[2]


class TestAnIdOfNoRecordIsRefused:
    def test_a_box_its_picture_does_not_hold(self, folder: Path) -> None:
        stream = _stream(folder, _GiveBoxes(), BoxesToRecords(boxes="target"))
        root = record_ids(stream.source)[0]
        with pytest.raises(KeyError) as refused:
            read_record(stream, f"{root}@target.7")
        assert f"{root}@target.7" in str(refused.value) and "target.0" in str(refused.value)  # names what it holds

    def test_an_id_no_source_record_starts(self, folder: Path) -> None:
        stream = _stream(folder, _GiveBoxes(), BoxesToRecords(boxes="target"))
        with pytest.raises(KeyError, match="nowhere"):
            read_record(stream, "file:///nowhere#c0.txt@target.0")


class TestARecordJoinedOfSeveralIsReadFromTheWholeStream:
    """A step that makes one record of several has no one source record to run alone: the stream is walked."""

    def _parts(self, folder: Path) -> Stream:
        """Six parts of three pictures, as records of their own, then joined by picture."""
        parts = list(_stream(folder, _GiveBoxes(), BoxesToRecords(boxes="target")))
        return Stream(source=parts, ops=[_JoinParts()])

    def test_it_is_the_record_the_step_made_of_all_its_parts(self, folder: Path) -> None:
        ids = record_ids(_stream(folder).source)
        found = read_record(self._parts(folder), ids[1])
        assert found == {"record_id": ids[1], "joined": [f"{ids[1]}@target.0", f"{ids[1]}@target.1"]}

    def test_a_part_that_went_into_one_is_no_record_of_the_stream(self, folder: Path) -> None:
        """Never the one part joined alone: the stream holds no such record."""
        stream = _stream(folder, _GiveBoxes(), _KeepParent(), _JoinParts())
        listed = record_ids(stream.source)[0]
        with pytest.raises(KeyError, match="no record _JoinParts joins is"):
            read_record(stream, listed)


class _KeepParent:
    """Name every record by one parent, so a joining step makes one record of them all."""

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return {**record, "parent_id": "every picture"}
