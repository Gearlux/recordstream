"""``KeepWhere``: the records of a running pipeline that meet conditions on their entries — ``WhereSource``'s
conditions, answered for one record at a time, on what the steps before it wrote."""

from typing import Any, Dict, List

import pytest

from recordstream import Boxes, Label, Pipeline, Stream
from recordstream.formats import ABSENT, STAND_IN
from recordstream.ops.keep_where import KeepWhere
from recordstream.processing import DatasetProcessor
from recordstream.sources import WhereSource
from recordstream.transform import FilterTransform

CLASSES = ["drone", "controller"]

RECORDS: List[Dict[str, Any]] = [
    {"file": "a/1.png", "class": Label("cat"), "target": Boxes(boxes=[[0, 0, 1, 1]], labels=[0], classes=CLASSES)},
    {"file": "a/2.png", "class": Label("dog"), "target": Boxes(boxes=[[0, 0, 1, 1]], labels=[1], classes=CLASSES)},
    {"file": "b/3.png", "class": Label("dog")},
    {"file": "b/4.png", "class": Label("cow"), "target": Boxes(boxes=[], labels=[], classes=CLASSES)},
]

CONDITIONS: List[Dict[str, Any]] = [
    {"entry": "class", "is": ["cat", "cow"]},
    {"entry": "file", "matches": "b/*"},
    {"entry": "target", "is": "controller"},
    {"entry": "target", "present": True},
    {"entry": "target", "present": False},
    {"all": [{"entry": "class", "is": "dog"}, {"not": {"entry": "file", "matches": "b/*"}}]},
    {"any": [{"entry": "class", "is": "cat"}, {"not": {"entry": "target", "present": True}}]},
]


def files(records: Any) -> List[str]:
    return [record["file"] for record in records]


@pytest.mark.parametrize("where", CONDITIONS)
def test_it_keeps_the_records_the_source_keeps(where: Dict[str, Any]) -> None:
    kept = files(Stream(source=RECORDS, ops=[KeepWhere(where=where)]))
    assert kept == files(WhereSource(source=RECORDS, where=where))
    assert 0 < len(kept) < len(RECORDS)


def test_a_record_kept_is_handed_on_as_it_is() -> None:
    assert KeepWhere(where={"entry": "class", "is": "cat"})(RECORDS[0]) is RECORDS[0]


def test_no_condition_keeps_every_record() -> None:
    assert files(Stream(source=RECORDS, ops=[KeepWhere()])) == files(RECORDS)


def test_it_is_a_filter_a_host_lists_as_a_preprocessing_step() -> None:
    from confluid import get_registry

    assert isinstance(KeepWhere(), FilterTransform)
    assert "KeepWhere" in get_registry().list_classes(category="op", role="preprocess")


def test_it_reads_what_the_steps_before_it_wrote() -> None:
    class Name:
        def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
            return {**record, "folder": record["file"][0]}

    steps = Pipeline(transforms=[Name(), KeepWhere(where={"entry": "folder", "is": "b"})])
    assert files(Stream(source=RECORDS, ops=[steps])) == ["b/3.png", "b/4.png"]


def test_a_value_no_record_holds_keeps_none_and_refuses_nothing() -> None:
    """One record at a time, nobody knows what the others hold: a run that keeps nothing says so itself."""
    assert files(Stream(source=RECORDS, ops=[KeepWhere(where={"entry": "class", "is": "horse"})])) == []


def test_conditions_written_wrong_are_refused_naming_the_step() -> None:
    step = KeepWhere(where={"all": [{"entry": "class"}]})
    with pytest.raises(ValueError, match=r"KeepWhere: where\.all\[0\]: one of is, matches, present"):
        step(RECORDS[0])
    with pytest.raises(ValueError, match="KeepWhere: where"):
        step.check()
    KeepWhere(where=CONDITIONS[5]).check()


def test_conditions_changed_after_a_record_are_the_ones_used() -> None:
    step = KeepWhere(where={"entry": "class", "is": "cat"})
    assert step.keep(RECORDS[0])
    step.where = {"entry": "class", "is": "dog"}
    assert not step.keep(RECORDS[0])


def test_a_run_counts_the_dropped_records_as_no_refusal(tmp_path: Any) -> None:
    from recordstream.storage.directory import DirectorySink

    records = [{"file": one["file"], "class": one["class"]} for one in RECORDS]
    run = DatasetProcessor(
        stream=Stream(source=records, ops=[KeepWhere(where={"entry": "class", "is": "dog"})]),
        sink=DirectorySink(path=str(tmp_path / "out")),
        workers=1,
    )
    run.run()
    assert not getattr(run, "left_out", None)
    assert len(list((tmp_path / "out").iterdir())) == 2


class TestOverACheapTwin:
    """A walk for some entries runs the steps over a source's cheap twin: an entry the twin marks or does not mention is
    no answer, and the record is read in full before it is kept or dropped."""

    class _Archive:
        def __init__(self, records: List[Dict[str, Any]], twins: List[Dict[str, Any]]) -> None:
            self.records, self.twins, self.reads = records, twins, 0

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, index: int) -> Dict[str, Any]:
            self.reads += 1
            return dict(self.records[index])

        def for_projection(self) -> List[Dict[str, Any]]:
            return self.twins

    def _walked(self, twins: List[Any], where: Dict[str, Any], *, inside: bool = False) -> Any:
        source: Any = self._Archive(RECORDS, [{"file": one["file"], **twin} for one, twin in zip(RECORDS, twins)])
        step: Any = KeepWhere(where=where)
        kept = files(Stream(source=source, ops=[Pipeline(transforms=[step]) if inside else step]).project(("file",)))
        return kept, source.reads

    @pytest.mark.parametrize("inside", [False, True])
    @pytest.mark.parametrize("present", [True, False])
    def test_an_entry_known_to_be_absent_is_not_there(self, present: bool, inside: bool) -> None:
        twins = [{"target": RECORDS[0]["target"]}, {"target": RECORDS[1]["target"]}, {"target": ABSENT}]
        kept, reads = self._walked(
            [*twins, {"target": RECORDS[3]["target"]}], CONDITIONS[3 if present else 4], inside=inside
        )
        assert kept == (["a/1.png", "a/2.png", "b/4.png"] if present else ["b/3.png"])
        assert reads == 0, "the twin knew every answer"

    @pytest.mark.parametrize("inside", [False, True])
    def test_an_entry_only_marked_is_read(self, inside: bool) -> None:
        kept, reads = self._walked([{"class": STAND_IN}] * 4, {"entry": "class", "is": "dog"}, inside=inside)
        assert kept == ["a/2.png", "b/3.png"] and reads == 4

    def test_an_entry_the_twin_does_not_mention_is_read(self) -> None:
        kept, reads = self._walked([{}] * 4, {"entry": "class", "is": "dog"})
        assert kept == ["a/2.png", "b/3.png"] and reads == 4

    def test_a_run_that_writes_ids_keeps_the_records_the_step_keeps(self, tmp_path: Any) -> None:
        import yaml

        from recordstream.storage.selected import SELECTED_FILE, SelectedRecordsSink

        source: Any = self._Archive(RECORDS, [{"file": one["file"]} for one in RECORDS])
        stream = Stream(source=source, ops=[KeepWhere(where=CONDITIONS[4])])
        sink = SelectedRecordsSink(path=str(tmp_path), source=["kept by its test"])
        DatasetProcessor(stream=stream, sink=sink, workers=1, show_progress=False).run()
        assert yaml.safe_load((tmp_path / SELECTED_FILE).read_text())["ids"] == ["#2"]
