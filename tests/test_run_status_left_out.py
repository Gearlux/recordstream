"""The list of what a run left out, kept beside its status file: ``out/x.left-out/`` for ``out/x.run.json``
(``RunStatus``, ``recordstream.left_out.LeftOutList``) — its rows, and the records it names read back as a dataset."""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import confluid
import pytest
from loguru import logger

from recordstream.core import Stream
from recordstream.items import Record
from recordstream.left_out import LEFT_OUT_FILE, LeftOut, LeftOutList, forget_left_out, left_out_folder, read_left_out
from recordstream.processing import DatasetProcessor
from recordstream.record_id import RECORD_ID, record_ids
from recordstream.runnable import ProgressReporting
from recordstream.sources import DatasetSplit, IdentifiedSource, RepeatSource, SelectedRecordsSource, WhereSource
from recordstream.transform import ExpandTransform
from recordstream.workflow import RunStatus, Sequence

NUMBERS = {"a": [1], "b": [1, 5, 2], "c": [], "d": [3]}


@confluid.configurable(category="source")
class NamedNumbers:
    """Records named by the keys of ``numbers``, each holding its own list of numbers."""

    def __init__(self, numbers: Optional[Dict[str, List[int]]] = None) -> None:
        self.numbers = numbers or {}

    def record_keys(self) -> List[str]:
        return list(self.numbers)

    def __len__(self) -> int:
        return len(self.numbers)

    def __getitem__(self, index: int) -> Record:
        if not 0 <= index < len(self):
            raise IndexError(index)
        return {"numbers": list(self.numbers.values())[index]}

    def __iter__(self) -> Iterator[Record]:
        for index in range(len(self)):
            yield self[index]


class Parts(ExpandTransform):
    def expand(self, record: Record) -> List[Record]:
        kept = {key: value for key, value in record.items() if key != "numbers"}
        return [{**kept, "n": n} for n in record["numbers"]]


class Under:
    def __call__(self, record: Record) -> Record:
        if record["n"] > 4:
            raise ValueError(f"Under: {record['n']} is over 4")
        return record


class Marked:
    """A part's own id, as a step that makes records of a record writes it, then a step over the whole stream."""

    def stream(self, records: Iterator[Optional[Record]]) -> Iterator[Optional[Record]]:
        for record in records:
            yield None if record is None else {**record, RECORD_ID: f"{record[RECORD_ID]}@{record['n']}"}


class Ends:
    """A sink that ends the run with ``error`` at its first record of number ``at``."""

    def __init__(self, error: BaseException, at: int) -> None:
        self.error = error
        self.at = at

    def write(self, record: Record) -> None:
        if record["n"] == self.at:
            raise self.error

    def flush(self) -> None:
        pass


def processor(numbers: Dict[str, List[int]], sink: Any = None, ops: Optional[List[Any]] = None) -> DatasetProcessor:
    stream = Stream(source=NamedNumbers(numbers), ops=ops or [Parts(), Under()])
    return DatasetProcessor(stream=stream, sink=sink, workers=1)


def status(tmp_path: Path) -> Dict[str, Any]:
    return dict(json.loads((tmp_path / "x.run.json").read_text(encoding="utf-8")))


def run(step: Any, tmp_path: Path) -> Path:
    """Run ``step`` under a status file ``x.run.json``; the folder its list lies in."""
    RunStatus(step=step, path=str(tmp_path / "x.run.json")).run()
    return tmp_path / "x.left-out"


def names(folder: Path) -> List[str]:
    return [one.rsplit("#")[-1] for one in record_ids(SelectedRecordsSource(folder=str(folder)))]


def test_the_list_lies_beside_the_status_file() -> None:
    assert left_out_folder("out/x.run.json") == Path("out/x.left-out")
    assert left_out_folder("out/status.json") == Path("out/status.left-out")


def test_a_run_keeps_its_rows_and_counts_them(tmp_path: Path) -> None:
    folder = run(processor(NUMBERS), tmp_path)
    rows = read_left_out(folder)
    assert [(row.record.rsplit("#")[-1], row.place, row.part, row.step, row.why) for row in rows] == [
        ("b", 1, (2,), "Under", "5 is over 4"),
        ("c", 2, (), "Parts", "it makes no record of this one"),
    ]
    assert status(tmp_path)["left_out"] == 2 and status(tmp_path)["status"] == "success"
    assert names(folder) == ["b", "c"]


def test_the_status_counts_them_while_the_run_goes(tmp_path: Path) -> None:
    seen: List[int] = []

    class Looks(Ends):
        def write(self, record: Record) -> None:
            seen.append(status(tmp_path).get("left_out", 0))

    run(processor({"a": [1], "b": [5], "c": [2]}, sink=Looks(ValueError(), 0)), tmp_path)
    assert seen == [0, 1]


def test_a_recording_with_two_parts_left_out_is_one_record_of_the_list(tmp_path: Path) -> None:
    folder = run(processor({"a": [1], "b": [5, 6, 1]}), tmp_path)
    assert len(read_left_out(folder)) == 2
    assert names(folder) == ["b"]


def test_a_run_of_several_parts_keeps_one_list_each_read_as_one(tmp_path: Path) -> None:
    folder = run(Sequence(steps=[processor(NUMBERS), processor({"e": [9, 1]})]), tmp_path)
    assert sorted(one.name for one in folder.iterdir()) == ["1", "2", LEFT_OUT_FILE]
    assert names(folder) == ["b", "c", "e"]


def test_the_list_names_records_of_the_dataset_not_of_a_selection_or_a_copy(tmp_path: Path) -> None:
    kept = WhereSource(NamedNumbers({name: [1, 5] for name in "abcd"}), where={"entry": "numbers", "present": True})
    part = DatasetSplit(kept, split="train", val_fraction=0.25, seed=1)
    stream = Stream(source=RepeatSource(part, times=2), ops=[Parts(), Under()])
    folder = run(DatasetProcessor(stream=stream, workers=1), tmp_path)
    assert len(read_left_out(folder)) == 6
    text = (folder / "1" / "selected.yaml").read_text(encoding="utf-8")
    assert "WhereSource" not in text and "DatasetSplit" not in text and "RepeatSource" not in text
    assert sorted(names(folder)) == sorted(one.rsplit("#")[-1] for one in record_ids(part))


def test_the_next_run_replaces_the_list(tmp_path: Path) -> None:
    assert run(processor(NUMBERS), tmp_path).is_dir()
    assert not run(processor({"a": [1]}), tmp_path).exists()
    assert "left_out" not in status(tmp_path)


def test_a_file_a_person_put_there_is_kept(tmp_path: Path) -> None:
    folder = run(processor(NUMBERS), tmp_path)
    (folder / "notes.txt").write_text("look at b")
    (folder / "1" / "mine.txt").write_text("mine")
    forget_left_out(folder)
    assert sorted(str(one.relative_to(folder)) for one in folder.rglob("*")) == ["1", "1/mine.txt", "notes.txt"]
    forget_left_out(tmp_path / "never.left-out")  # a folder that is not there


@pytest.mark.parametrize("ending", [ValueError("the disk is full"), KeyboardInterrupt()])
def test_a_run_that_fails_keeps_its_list_readable_as_a_dataset(ending: BaseException, tmp_path: Path) -> None:
    with pytest.raises(type(ending)):
        run(processor(NUMBERS, sink=Ends(ending, at=3)), tmp_path)
    assert status(tmp_path)["status"] in ("failed", "stopped") and status(tmp_path)["left_out"] == 2
    assert names(tmp_path / "x.left-out") == ["b", "c"]


def test_a_run_nothing_fits_keeps_its_list(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="none of the 2 records fits"):
        run(processor({"a": [5], "b": [6]}), tmp_path)
    assert status(tmp_path)["status"] == "failed" and names(tmp_path / "x.left-out") == ["a", "b"]


def test_a_line_is_on_disk_as_soon_as_it_is_added(tmp_path: Path) -> None:
    rows = LeftOutList(tmp_path / "x.left-out")
    row = LeftOut(step="Under", why="é is over 4", part=(2, 1), record="d#b", place=1)
    rows.add(row, NamedNumbers(NUMBERS))
    assert read_left_out(tmp_path / "x.left-out") == [row]


def test_a_last_line_cut_short_is_passed_over(tmp_path: Path) -> None:
    folder = run(processor(NUMBERS), tmp_path)
    with (folder / LEFT_OUT_FILE).open("a", encoding="utf-8") as lines:
        lines.write('{"record": "d#z", "pla')
    assert len(read_left_out(folder)) == 2


def test_no_list_is_no_rows(tmp_path: Path) -> None:
    assert read_left_out(tmp_path / "x.left-out") == []


def test_a_list_that_cannot_be_written_never_stops_the_run(tmp_path: Path) -> None:
    (tmp_path / "x.left-out").write_text("a file where the folder goes")
    said: List[str] = []
    sink = logger.add(lambda message: said.append(str(message)), level="WARNING")
    try:
        run(processor(NUMBERS), tmp_path)
        logger.complete()
    finally:
        logger.remove(sink)
    assert status(tmp_path)["status"] == "success" and status(tmp_path)["left_out"] == 2
    assert len([line for line in said if "x.left-out" in line]) == 1


def test_a_run_that_leaves_nothing_out_makes_no_folder(tmp_path: Path) -> None:
    assert not run(processor({"a": [1]}), tmp_path).exists()


def test_records_named_after_a_step_over_the_whole_stream_are_read_back_from_their_source(tmp_path: Path) -> None:
    stream = Stream(source=IdentifiedSource(NamedNumbers(NUMBERS)), ops=[Parts(), Marked(), Under()])
    folder = run(DatasetProcessor(stream=stream, workers=1), tmp_path)
    rows = read_left_out(folder)
    assert [(row.record.rsplit("#")[-1], row.place) for row in rows] == [("b@5", None), ("c", 2)]
    assert names(folder) == ["b", "c"]  # the record the part is of: the source holds no "b@5"


def test_a_status_in_a_workflow_hands_the_rows_on(tmp_path: Path) -> None:
    rows: List[LeftOut] = []
    kept = RunStatus(step=processor(NUMBERS), path=str(tmp_path / "x.run.json"))
    around = Sequence(steps=[kept])
    around.set_left_out_listener(lambda row, of: rows.append(row))
    around.run()
    assert rows == read_left_out(tmp_path / "x.left-out") and len(rows) == 2


def test_a_step_that_leaves_nothing_out_of_its_own_is_run_as_before(tmp_path: Path) -> None:
    class Plain(ProgressReporting):
        def run(self) -> None:
            self._report_progress(3, 3)

    assert not run(Plain(), tmp_path).exists() and status(tmp_path)["records"] == 3
