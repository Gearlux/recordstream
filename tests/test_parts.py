"""The parts of a record, made by the graph the type of a set names (``recordstream.parts``), and read again at any
depth (``read_record``).

A set whose type names a graph (``part_graph``) can be taken apart: the graph is handed ONE record and makes a record
per part, each named ``<record id>@<set>.<place>``. recordstream's own ``Boxes`` names a graph that cuts each box's
picture (``CutBoxes``); the made-up types here name graphs this module writes, so a hierarchy of three levels — a
record, its bands, the bursts of each band — is read part by part.
"""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from recordstream import Boxes, ExpandTransform, Image, Label
from recordstream.core.stream import Stream
from recordstream.frames import FRAMES
from recordstream.ops.image import CutBoxes
from recordstream.ops.structure import BoxesToRecords
from recordstream.parts import PartError, part_graph, part_records, parts_of
from recordstream.record_id import RECORD_ID, NoSuchRecord, box_region, derive, listed_root, read_record, record_ids
from recordstream.sources.identified import IdentifiedSource

MODULE = __name__

PICTURE = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)


class Bands(Boxes):
    """A made-up set of bands: its parts are made by the graph a test writes."""

    part_graph = ""
    part_graph_reads = "boxes"


class Bursts(Boxes):
    """A made-up set of bursts, the parts of one band."""

    part_graph = ""
    part_graph_reads = "boxes"


class BurstsOfTheBand:
    """A band's record gets its bursts: two, one cell each, side by side from the band's top left corner."""

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        x0, y0 = (float(value) for value in np.asarray(record["box"].boxes).reshape(-1)[:2])
        bursts = np.array([[x0, y0, x0 + 1, y0 + 1], [x0 + 1, y0, x0 + 2, y0 + 1]])
        return {**record, "bursts": Bursts(boxes=bursts, canvas=record["box"].canvas)}


class FailOnTheSecond:
    """Fails on the record of the second part, and only there."""

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        if str(record[RECORD_ID]).endswith(".1"):
            raise ValueError("this part cannot be drawn")
        return record


class EverySet(ExpandTransform):
    """Makes a record of every box of the sets ``a`` and ``b`` — a host's own graph, taking any set it knows."""

    def __init__(self, names: "List[str] | None" = None) -> None:
        self.names = list(names or ["a", "b"])

    def expand(self, record: Dict[str, Any]) -> List[Dict[str, Any]]:
        made = []
        for name in self.names:
            for place, _ in enumerate(np.asarray(record[name].boxes).reshape(-1, 4)):
                made.append(derive(record, box_region(name, place), {"set": name}))
        return made


class NamesAnother(ExpandTransform):
    """Makes one record named for a set ``z`` its record does not hold."""

    def expand(self, record: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [derive(record, box_region("z", 0))]


def _graph(folder: Path, name: str, ops: str) -> str:
    """A part graph: a Stream of ``ops`` delivered through a contract, as a host's graph is."""
    path = folder / f"{name}.yaml"
    path.write_text(
        "stream: !class:recordstream.core.stream.Stream\n"
        "  ops:\n"
        f"{ops}"
        "contract: !class:recordstream.ops.contract.GraphContract\n"
        f"  name: {name}\n"
        "  inputs: {records: Stream}\n"
        "  outputs: {stream: Stream}\n"
        "  delivered:\n"
        "    stream: !ref:stream\n"
    )
    return str(path)


def _picture_record(**sets: Any) -> Dict[str, Any]:
    return {RECORD_ID: "pictures#3", "image": Image(PICTURE), **sets}


class TestTheGraphIsNamedByTheSetsType:
    def test_a_set_of_boxes_names_recordstreams_own_graph_beside_its_module(self) -> None:
        found = part_graph(Boxes(boxes=np.zeros((0, 4))))
        assert found is not None and found.name == "box.yaml" and found.parent.name == "graphs" and found.is_file()

    def test_a_type_naming_no_graph_has_no_parts(self) -> None:
        assert part_graph(Label(1)) is None
        with pytest.raises(PartError, match=r"'class' holds a Label, which names no part graph \(part_graph\)"):
            part_records({RECORD_ID: "d#0", "class": Label(1)}, "class")

    def test_an_absolute_path_is_read_as_it_is(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(Bands, "part_graph", str(tmp_path / "bands.yaml"))
        assert part_graph(Bands(boxes=np.zeros((0, 4)))) == tmp_path / "bands.yaml"


class TestThePartsOfARecord:
    def test_each_box_is_a_record_of_its_own_named_by_its_place_its_picture_cut_to_it(self) -> None:
        record = _picture_record(target=Boxes(boxes=np.array([[2, 1, 6, 5], [0, 0, 3, 3]]), canvas=(8, 10)))
        parts = part_records(record, "target")
        assert sorted(parts.records) == [0, 1] and parts.failed == {}
        first, second = parts.records[0], parts.records[1]
        assert first[RECORD_ID] == "pictures#3@target.0" and second[RECORD_ID] == "pictures#3@target.1"
        assert np.array_equal(np.asarray(first["image"]), PICTURE[1:5, 2:6])
        assert np.array_equal(np.asarray(second["image"]), PICTURE[0:3, 0:3])

    def test_the_set_asked_for_is_the_one_taken_apart(self) -> None:
        record = _picture_record(
            target=Boxes(boxes=np.array([[0, 0, 2, 2]]), canvas=(8, 10)),
            found=Boxes(boxes=np.array([[4, 4, 8, 6], [1, 1, 2, 2]]), canvas=(8, 10)),
        )
        parts = part_records(record, "found")
        assert [part[RECORD_ID] for part in parts.records.values()] == ["pictures#3@found.0", "pictures#3@found.1"]
        assert np.array_equal(np.asarray(parts.records[0]["image"]), PICTURE[4:6, 4:8])

    def test_a_box_stated_on_another_canvas_is_cut_where_it_lies_on_the_picture(self) -> None:
        # stated on a 16 x 20 canvas, half again the picture's size: [4, 2, 12, 10] lies at [2, 1, 6, 5]
        record = _picture_record(target=Boxes(boxes=np.array([[4, 2, 12, 10]]), canvas=(16, 20)))
        assert np.array_equal(np.asarray(part_records(record, "target").records[0]["image"]), PICTURE[1:5, 2:6])

    def test_a_box_part_of_a_pixel_wide_takes_every_pixel_it_touches(self) -> None:
        record = _picture_record(target=Boxes(boxes=np.array([[2.5, 1.2, 5.1, 4.0]]), canvas=(8, 10)))
        assert np.array_equal(np.asarray(part_records(record, "target").records[0]["image"]), PICTURE[1:4, 2:6])

    def test_a_box_outside_the_picture_has_a_record_and_no_picture(self) -> None:
        record = _picture_record(target=Boxes(boxes=np.array([[20, 20, 24, 24]]), canvas=(8, 10)))
        part = part_records(record, "target").records[0]
        assert part[RECORD_ID] == "pictures#3@target.0" and "image" not in part

    def test_its_box_is_stated_on_its_own_cut_picture(self) -> None:
        record = _picture_record(target=Boxes(boxes=np.array([[2.5, 1.2, 5.1, 4.0]]), canvas=(8, 10)))
        part = part_records(record, "target").records[0]
        # cut from column 2 and row 1: the box moves by that much, on a 3 x 4 picture
        assert part["box"].canvas == (3, 4)
        assert np.allclose(np.asarray(part["box"].boxes), [[0.5, 0.2, 3.1, 3.0]])

    def test_a_box_stated_on_another_canvas_is_stated_on_its_cut_picture_in_its_pixels(self) -> None:
        record = _picture_record(target=Boxes(boxes=np.array([[4, 2, 12, 10]]), canvas=(16, 20)))
        part = part_records(record, "target").records[0]
        assert part["box"].canvas == (4, 4) and np.allclose(np.asarray(part["box"].boxes), [[0, 0, 4, 4]])

    def test_the_box_and_the_ids_travel_with_its_record(self) -> None:
        record = _picture_record(target=Boxes(boxes=np.array([[2, 1, 6, 5]]), labels=np.array([4]), canvas=(8, 10)))
        part = part_records(record, "target").records[0]
        assert part["parent_id"] == "pictures#3" and part["box"].labels.tolist() == [4]

    def test_a_record_without_its_id_is_refused_in_words(self) -> None:
        record = {"image": Image(PICTURE), "target": Boxes(boxes=np.array([[0, 0, 1, 1]]), canvas=(8, 10))}
        with pytest.raises(PartError, match="carries no 'record_id'"):
            part_records(record, "target")

    def test_an_entry_the_record_does_not_hold_is_refused_naming_the_ones_it_holds(self) -> None:
        with pytest.raises(PartError, match=r"holds no 'target' \(it holds: image, record_id\)"):
            part_records(_picture_record(), "target")


class TestAPartThatFailsFailsAlone:
    def test_the_others_are_made_and_its_reason_kept(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        ops = (
            "    - !class:recordstream.ops.structure.BoxesToRecords {boxes: target}\n"
            f"    - !class:{MODULE}.FailOnTheSecond {{}}\n"
        )
        monkeypatch.setattr(Bands, "part_graph", _graph(tmp_path, "failing", ops))
        record = _picture_record(bands=Bands(boxes=np.array([[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3]])))
        parts = part_records(record, "bands")
        assert sorted(parts.records) == [0, 2]
        assert parts.failed == {1: "this part cannot be drawn"}


class TestEveryPartAGivenGraphMakes:
    def test_one_run_gives_the_parts_of_every_set_by_its_entry(self, tmp_path: Path) -> None:
        import confluid

        graph = confluid.load(_graph(tmp_path, "every", f"    - !class:{MODULE}.EverySet {{}}\n"))
        record = {
            RECORD_ID: "d#1",
            "a": Boxes(boxes=np.array([[0, 0, 1, 1], [1, 1, 2, 2]])),
            "b": Boxes(boxes=np.array([[2, 2, 3, 3]])),
        }
        parts = parts_of(record, graph)
        assert sorted(parts) == ["a", "b"]
        assert sorted(parts["a"].records) == [0, 1] and list(parts["b"].records) == [0]
        assert parts["b"].records[0][RECORD_ID] == "d#1@b.0"

    def test_a_record_naming_a_set_the_record_does_not_hold_is_refused(self, tmp_path: Path) -> None:
        import confluid

        graph = confluid.load(_graph(tmp_path, "another", f"    - !class:{MODULE}.NamesAnother {{}}\n"))
        with pytest.raises(PartError, match=r"names no part of a set d#1 holds — its record_id is 'd#1@z.0'"):
            parts_of({RECORD_ID: "d#1", "a": Boxes(boxes=np.array([[0, 0, 1, 1]]))}, graph)


class TestCuttingBoxes:
    def test_the_crop_is_a_frame_of_its_own_when_named(self) -> None:
        record = _picture_record(target=Boxes(boxes=np.array([[2, 1, 6, 5]]), canvas=(8, 10)))
        (part,) = CutBoxes(boxes="target", frame="part")(record)
        assert part[FRAMES].into("part") == (1.0, 1.0, -2.0, -1.0)

    def test_blank_writes_no_frame(self) -> None:
        record = _picture_record(target=Boxes(boxes=np.array([[2, 1, 6, 5]]), canvas=(8, 10)))
        (part,) = CutBoxes(boxes="target")(record)
        assert FRAMES not in part

    def test_a_record_without_boxes_gives_no_record(self) -> None:
        assert CutBoxes(boxes="target")(_picture_record(target=Boxes(boxes=np.zeros((0, 4)), canvas=(8, 10)))) == []

    def test_it_makes_records_of_one(self) -> None:
        assert issubclass(CutBoxes, ExpandTransform)


class Pictures:
    """Two pictures, each with two boxes."""

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if not 0 <= index < 2:
            raise IndexError(index)
        return {
            "image": Image(PICTURE + index),
            "target": Boxes(boxes=np.array([[2, 1, 6, 5], [0, 0, 3, 3]]), canvas=(8, 10)),
            "bands": Bands(boxes=np.array([[0, 0, 4, 2], [5, 3, 9, 6]]), canvas=(8, 10)),
            "file": f"{index}.png",
        }


def _stream(ops: "List[Any] | None" = None) -> Stream:
    return Stream(source=IdentifiedSource(source=Pictures()), ops=list(ops or []))


class TestARecordIsReadAgainAtAnyDepth:
    def test_a_part_the_datasets_steps_never_cut_is_made_by_its_sets_graph(self) -> None:
        stream = _stream()
        root = record_ids(stream.source)[1]
        found = read_record(stream, f"{root}@target.0")
        assert found[RECORD_ID] == f"{root}@target.0"
        assert np.array_equal(np.asarray(found["image"]), (PICTURE + 1)[1:5, 2:6])

    def test_three_levels_a_record_its_bands_and_the_bursts_of_a_band(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bands = "    - !class:recordstream.ops.structure.BoxesToRecords {boxes: bands}\n" + (
            f"    - !class:{MODULE}.BurstsOfTheBand {{}}\n"
        )
        monkeypatch.setattr(Bands, "part_graph", _graph(tmp_path, "bands", bands))
        bursts = "    - !class:recordstream.ops.structure.BoxesToRecords {boxes: bursts}\n"
        monkeypatch.setattr(Bursts, "part_graph", _graph(tmp_path, "bursts", bursts))
        stream = _stream()
        root = record_ids(stream.source)[0]
        burst = read_record(stream, f"{root}@bands.1@bursts.1")
        assert burst[RECORD_ID] == f"{root}@bands.1@bursts.1" and burst["parent_id"] == f"{root}@bands.1"
        # band 1 starts at (5, 3): its second burst is the cell to the right of that corner
        assert np.asarray(burst["box"].boxes).tolist() == [[6.0, 3.0, 7.0, 4.0]]

    def test_a_part_the_datasets_own_steps_cut_is_theirs(self) -> None:
        stream = _stream([BoxesToRecords(boxes="target", keep=["file"])])
        root = record_ids(stream.source)[1]
        found = read_record(stream, f"{root}@target.1")
        assert found["file"] == "1.png" and "image" not in found  # the stream's own record, not the graph's

    def test_a_set_the_record_does_not_hold_is_no_such_record(self) -> None:
        stream = _stream()
        root = record_ids(stream.source)[0]
        with pytest.raises(NoSuchRecord, match=r"holds no 'nothing'"):
            read_record(stream, f"{root}@nothing.0")

    def test_a_place_the_set_does_not_hold_is_no_such_record(self) -> None:
        stream = _stream()
        root = record_ids(stream.source)[0]
        with pytest.raises(NoSuchRecord, match=r"@target.5"):
            read_record(stream, f"{root}@target.5")

    def test_a_part_its_graph_failed_on_is_no_such_record_with_the_reason(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ops = (
            "    - !class:recordstream.ops.structure.BoxesToRecords {boxes: target}\n"
            f"    - !class:{MODULE}.FailOnTheSecond {{}}\n"
        )
        monkeypatch.setattr(Bands, "part_graph", _graph(tmp_path, "failing", ops))
        stream = _stream()
        root = record_ids(stream.source)[0]
        with pytest.raises(NoSuchRecord, match="this part cannot be drawn"):
            read_record(stream, f"{root}@bands.1")


class TestTheListedRecordAnIdBeginsWith:
    @pytest.mark.parametrize(
        ("record_id", "root"),
        [
            ("d#1", "d#1"),
            ("d#1@x.1", "d#1"),
            ("d#1@x.0@y.1", "d#1@x.0"),  # the longest listed id it begins with, then @
            ("d#10@a.1", "d#10"),  # never d#1: the id must go on with an @
            ("d#1x", None),
            ("e#1", None),
        ],
    )
    def test_the_longest_listed_id_it_begins_with_then_an_at(self, record_id: str, root: "str | None") -> None:
        assert listed_root(["d#1", "d#1@x.0", "d#10"], record_id) == root
