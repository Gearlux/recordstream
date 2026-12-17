"""Dataset summaries — a fold over a dataset's records that answers a payload (``recordstream.summaries``)."""

import json
from typing import Any, Collection, Dict, Iterator, List, cast

import numpy as np
import pytest
from confluid.registry import get_registry

from recordstream import RECORD_ID, Boxes, Label, Stream, describe
from recordstream.ops.contract import GraphContract
from recordstream.payloads import Scatter, Series, Table, payload_json
from recordstream.sources.range import RangeSource
from recordstream.summaries import BoxSizes, ClassCounts, Histogram, Summary, SummaryError, summaries_for

CLASSES = ["cat", "dog", "bird"]


def _records() -> List[Dict[str, Any]]:
    """Four pictures: six boxes — two cats, four dogs, no bird — and one picture without a box."""

    def boxes(rows: List[List[int]], labels: List[int]) -> Boxes:
        return Boxes(boxes=rows, labels=labels, classes=CLASSES)

    return [
        {"boxes": boxes([[0, 0, 10, 20], [5, 5, 25, 15]], [0, 1]), "label": Label(0, CLASSES), "score": 0.1},
        {"boxes": boxes([[0, 0, 4, 4]], [1]), "label": Label(1, CLASSES), "score": 0.2},
        {"boxes": boxes([], []), "label": Label(1, CLASSES), "score": 0.8},
        {
            "boxes": boxes([[2, 2, 12, 8], [0, 0, 30, 30], [1, 1, 3, 5]], [1, 1, 0]),
            "label": Label(0, CLASSES),
            "score": 0.9,
        },
    ]


class _Source:
    """An indexable dataset named ``set``; its records are named by their place."""

    dataset_uri = "set"

    def __init__(self, records: List[Dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if not 0 <= index < len(self.records):
            raise IndexError(index)
        return {"image": np.zeros((40, 40, 3), dtype=np.uint8), **self.records[index]}


class _Projecting(_Source):
    """A source that can hand out some entries only, and notes which were asked for."""

    def __init__(self, records: List[Dict[str, Any]]) -> None:
        super().__init__(records)
        self.asked: List[Collection[str]] = []
        self.read_in_full = 0

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.read_in_full += 1
        return super().__getitem__(index)

    def project(self, keys: Collection[str]) -> Iterator[Dict[str, Any]]:
        self.asked.append(set(keys))
        for record in self.records:
            yield {key: record[key] for key in keys if key in record}


class TestClassCounts:
    def test_the_boxes_of_each_class_and_the_records_holding_one(self) -> None:
        table = ClassCounts(entry="boxes").summarize(_Source(_records()))
        assert isinstance(table, Table)
        assert table.columns == {"class": ["cat", "dog", "bird"], "boxes": [2, 4, 0], "records": [2, 3, 0]}

    def test_a_label_counts_the_records_of_each_class(self) -> None:
        table = ClassCounts(entry="label").summarize(_Source(_records()))
        assert table.columns == {"class": ["cat", "dog", "bird"], "records": [2, 2, 0]}

    def test_without_class_names_the_labels_are_counted_as_they_are_in_their_own_order(self) -> None:
        records = [
            {"boxes": Boxes(boxes=[[0, 0, 1, 1], [0, 0, 2, 2]], labels=["dog", "cat"])},
            {"boxes": Boxes(boxes=[[0, 0, 1, 1]], labels=["dog"])},
        ]
        table = ClassCounts(entry="boxes").summarize(_Source(records))
        assert table.columns == {"class": ["cat", "dog"], "boxes": [1, 2], "records": [1, 2]}

    def test_boxes_without_labels_are_refused(self) -> None:
        with pytest.raises(SummaryError, match=r"the boxes of record 0 under 'boxes' carry no labels"):
            ClassCounts(entry="boxes").summarize(_Source([{"boxes": Boxes(boxes=[[0, 0, 1, 1]])}]))

    def test_first_names_the_place_of_the_first_record_holding_each_class(self) -> None:
        boxes = ClassCounts(entry="boxes", first=True).summarize(_Source(_records()))
        assert boxes.columns["class"] == ["cat", "dog", "bird"] and boxes.columns["first"] == [0, 0, None]
        label = ClassCounts(entry="label", first=True).summarize(_Source(_records()))
        assert label.columns["first"] == [0, 1, None]

    def test_first_counts_the_places_of_records_without_the_entry(self) -> None:
        records: List[Dict[str, Any]] = [{}, {"label": Label(3)}, {"label": Label(1)}]
        assert ClassCounts(entry="label", first=True).summarize(_Source(records)).columns == {
            "class": [1, 3],
            "records": [1, 1],
            "first": [2, 1],
        }

    def test_it_keeps_the_places_of_the_records_without_the_entry(self) -> None:
        records: List[Dict[str, Any]] = [{}, {"label": Label(3)}, {}, {"label": Label(1)}]
        counts = ClassCounts(entry="label")
        counts.summarize(_Source(records))
        assert counts.left_out == [0, 2]
        counts.summarize(_Source(records[1:2]))
        assert counts.left_out == []  # of the last walk alone

    def test_it_tells_how_many_records_it_read_after_each(self) -> None:
        records: List[Dict[str, Any]] = [{}, {"label": Label(3)}, {"label": Label(1)}]
        told: List[int] = []
        ClassCounts(entry="label").summarize(_Source(records), told=told.append)
        assert told == [1, 2, 3]

    def test_first_is_written_as_json_with_none_for_a_class_no_record_holds(self) -> None:
        written = payload_json(ClassCounts(entry="boxes", first=True).summarize(_Source(_records())))
        assert written["columns"][-1] == {"name": "first", "values": [0, 0, None]}


class TestHistogram:
    def test_the_records_falling_into_each_bin_of_a_number(self) -> None:
        series = Histogram(entry="score", bins=4).summarize(_Source(_records()))
        assert isinstance(series, Series)
        assert series.x.tolist() == pytest.approx([0.1, 0.3, 0.5, 0.7]) and series.step == pytest.approx(0.2)
        assert {name: line.tolist() for name, line in series.lines.items()} == {"records": [2, 0, 0, 2]}
        assert (series.x_label, series.y_label) == ("score", "records")

    def test_a_number_that_is_not_finite_is_left_out(self) -> None:
        numbers: List[Any] = [0.1, float("nan"), 0.9, np.float32(0.5)]
        records = [{"score": number} for number in numbers]
        series = Histogram(entry="score", bins=2).summarize(_Source(records))
        assert int(series.lines["records"].sum()) == 3

    def test_a_value_that_is_no_number_is_refused_with_its_record(self) -> None:
        with pytest.raises(
            SummaryError, match=r"record 1 holds a str under 'score' — a histogram counts one number a record"
        ):
            Histogram(entry="score").summarize(_Source([{"score": 0.1}, {"score": "high"}]))

    def test_a_number_held_in_a_label_that_names_no_classes_is_counted(self) -> None:
        records = [{"brightness": Label(0.1)}, {"brightness": Label(0.9)}, {"brightness": Label(np.float32(0.5))}]
        series = Histogram(entry="brightness", bins=2).summarize(_Source(records))
        assert series.lines["records"].tolist() == [1, 2] and series.x_label == "brightness"

    def test_a_label_that_names_its_classes_is_a_class_and_no_number(self) -> None:
        with pytest.raises(SummaryError, match=r"record 0 holds a Label under 'label' — a histogram counts one number"):
            Histogram(entry="label").summarize(_Source(_records()))
        with pytest.raises(SummaryError, match=r"record 0 holds a Label under 'kind' — a histogram counts one number"):
            Histogram(entry="kind").summarize(_Source([{"kind": Label("dog")}]))

    def test_no_bins_is_refused(self) -> None:
        with pytest.raises(SummaryError, match="bins must be 1 or more, got 0"):
            Histogram(entry="score", bins=0).summarize(_Source(_records()))


class TestBoxSizes:
    def test_a_point_per_box_named_by_the_box(self) -> None:
        scatter = BoxSizes(entry="boxes").summarize(_Source(_records()))
        assert isinstance(scatter, Scatter)
        assert scatter.ids == [
            "set#0@boxes.0",
            "set#0@boxes.1",
            "set#1@boxes.0",
            "set#3@boxes.0",
            "set#3@boxes.1",
            "set#3@boxes.2",
        ]
        assert scatter.x.tolist() == [10.0, 20.0, 4.0, 10.0, 30.0, 2.0] and scatter.y.tolist() == [
            20.0,
            10.0,
            4.0,
            6.0,
            30.0,
            4.0,
        ]
        assert scatter.value == ["cat", "dog", "dog", "dog", "dog", "cat"]
        assert (scatter.x_label, scatter.x_unit, scatter.y_label, scatter.y_unit) == ("width", "px", "height", "px")
        assert scatter.value_label == "class"

    def test_a_record_that_carries_its_id_is_named_by_it(self) -> None:
        records = [{**record, RECORD_ID: f"$DATA_ROOT#pictures/{place}.png"} for place, record in enumerate(_records())]
        scatter = BoxSizes(entry="boxes").summarize(_Source(records))
        assert scatter.ids[:3] == [
            "$DATA_ROOT#pictures/0.png@boxes.0",
            "$DATA_ROOT#pictures/0.png@boxes.1",
            "$DATA_ROOT#pictures/1.png@boxes.0",
        ]

    def test_boxes_without_labels_have_no_value(self) -> None:
        scatter = BoxSizes(entry="boxes").summarize(_Source([{"boxes": Boxes(boxes=[[0, 0, 3, 5]])}]))
        assert scatter.value is None and scatter.x.tolist() == [3.0] and scatter.y.tolist() == [5.0]


class TestASummaryRunsOnWhatItIsHanded:
    def test_a_part_of_a_dataset_is_summarized_as_that_part_with_the_whole_datasets_ids(self) -> None:
        part = RangeSource(_Source(_records()), start=2)
        assert ClassCounts(entry="boxes").summarize(part).columns["boxes"] == [1, 2, 0]
        assert BoxSizes(entry="boxes").summarize(part).ids == ["set#3@boxes.0", "set#3@boxes.1", "set#3@boxes.2"]

    def test_only_the_entry_it_needs_is_read(self) -> None:
        source = _Projecting(_records())
        ClassCounts(entry="boxes").summarize(source)
        Histogram(entry="score").summarize(source)
        assert source.asked == [{"boxes"}, {"score"}] and source.read_in_full == 0

    def test_an_entry_no_record_holds_is_refused_with_what_the_first_holds(self) -> None:
        refusal = r"no record has an entry 'nope' — record 0 has: boxes, image, label, score"
        with pytest.raises(SummaryError, match=refusal):
            ClassCounts(entry="nope").summarize(_Source(_records()))

    def test_an_entry_of_another_kind_is_refused(self) -> None:
        with pytest.raises(SummaryError, match=r"record 0 holds a float under 'score' — BoxSizes reads a set of boxes"):
            BoxSizes(entry="score").summarize(_Source(_records()))

    def test_every_answer_has_a_json_form(self) -> None:
        source = _Source(_records())
        answers = [ClassCounts(entry="boxes"), Histogram(entry="score"), BoxSizes(entry="boxes")]
        forms = [payload_json(summary.summarize(source)) for summary in answers]
        assert [form["payload"] for form in forms] == ["table", "series", "scatter"]
        json.dumps(forms, allow_nan=False)


def _half_labelled() -> List[Dict[str, Any]]:
    """Four pictures, the second and the last not labelled yet: they carry no boxes, no label and no score."""
    labelled = _records()
    return [labelled[0], {}, labelled[3], {}]


class TestARecordWithoutTheEntryIsLeftOut:
    def test_the_boxes_and_the_labels_of_the_records_that_hold_them_are_counted(self) -> None:
        source = _Source(_half_labelled())
        boxes = ClassCounts(entry="boxes").summarize(source)
        assert boxes.columns == {"class": ["cat", "dog", "bird"], "boxes": [2, 3, 0], "records": [2, 2, 0]}
        assert ClassCounts(entry="label").summarize(source).columns == {"class": CLASSES, "records": [2, 0, 0]}

    def test_a_number_is_spread_over_the_records_that_hold_it(self) -> None:
        series = Histogram(entry="score", bins=2).summarize(_Source(_half_labelled()))
        assert series.lines["records"].tolist() == [1, 1]

    def test_a_box_is_named_by_its_records_place_in_the_whole_dataset(self) -> None:
        scatter = BoxSizes(entry="boxes").summarize(_Source(_half_labelled()))
        assert scatter.ids == [f"set#0@boxes.{box}" for box in range(2)] + [f"set#2@boxes.{box}" for box in range(3)]

    def test_a_record_a_cheap_answer_leaves_the_entry_out_of_is_never_read_whole(self) -> None:
        source = _Projecting(_half_labelled())
        assert ClassCounts(entry="boxes").summarize(source).columns["boxes"] == [2, 3, 0]
        assert source.read_in_full == 0

    def test_an_entry_no_record_holds_is_still_refused(self) -> None:
        with pytest.raises(SummaryError, match=r"no record has an entry 'boxes' — record 0 has: image"):
            ClassCounts(entry="boxes").summarize(_Source([{}, {}]))


class TestAnEntryTheGraphsContractDeclares:
    """A dataset with nothing labelled yet: no record holds the entry, and the graph's contract says a record may
    carry it. That is no misspelling, so a summary answers what it counted — nothing — where it refuses any other
    entry no record holds."""

    def _nothing_labelled(self, class_names: Any = None) -> Stream:
        record = {"boxes": "Optional[Boxes]", "label": "Optional[Label]"}
        root = GraphContract(name="pictures", gives={"dataset": {"from": "stream", "record": record}})
        stream = Stream(source=cast(Any, _Source([{}, {}, {}])), class_names=class_names)
        return cast(Stream, root.bound({"stream": stream}).stream())

    def test_its_classes_are_counted_as_none(self) -> None:
        stream = self._nothing_labelled(CLASSES)
        boxes = ClassCounts(entry="boxes").summarize(stream)
        assert boxes.columns == {"class": CLASSES, "boxes": [0, 0, 0], "records": [0, 0, 0]}
        assert ClassCounts(entry="label").summarize(stream).columns == {"class": CLASSES, "records": [0, 0, 0]}

    def test_a_dataset_naming_no_classes_has_no_row(self) -> None:
        boxes = ClassCounts(entry="boxes").summarize(self._nothing_labelled())
        assert boxes.columns == {"class": [], "boxes": [], "records": []}
        assert json.loads(json.dumps(payload_json(boxes)))["payload"] == "table"

    def test_its_boxes_are_no_points(self) -> None:
        assert BoxSizes(entry="boxes").summarize(self._nothing_labelled()).ids == []

    def test_an_entry_the_contract_does_not_declare_is_still_refused(self) -> None:
        with pytest.raises(SummaryError, match=r"no record has an entry 'boxs' — record 0 has: image"):
            ClassCounts(entry="boxs").summarize(self._nothing_labelled())

    def test_the_dataset_is_offered_the_summaries_of_the_declared_entries(self) -> None:
        allowed = summaries_for(describe(self._nothing_labelled()).fields)
        assert allowed == {"boxes": [BoxSizes, ClassCounts], "label": [ClassCounts, Histogram]}


class TestWhichSummariesADatasetAllows:
    def test_each_entry_a_summary_reads_names_its_summaries_and_the_rest_are_left_out(self) -> None:
        allowed = summaries_for(describe(_Source(_records())).fields)
        assert allowed == {"boxes": [BoxSizes, ClassCounts], "label": [ClassCounts], "score": [Histogram]}

    def test_a_label_that_names_no_classes_may_be_a_number_or_a_class(self) -> None:
        records = [{"brightness": Label(0.25), "label": Label(0, CLASSES)}]
        allowed = summaries_for(describe(_Source(records)).fields)
        assert allowed == {"brightness": [ClassCounts, Histogram], "label": [ClassCounts]}

    def test_a_dataset_without_boxes_is_offered_none_for_them(self) -> None:
        records = [{"label": Label(0, CLASSES), "name": "a.png"}]
        assert summaries_for(describe(_Source(records)).fields) == {"label": [ClassCounts]}

    def test_a_summary_named_for_an_entry_summarizes_it(self) -> None:
        source = _Source(_records())
        for entry, summaries in summaries_for(describe(source).fields).items():
            for summary in summaries:
                assert isinstance(summary(entry=entry).summarize(source), (Series, Scatter, Table)), (entry, summary)

    def test_a_summary_is_found_by_its_category(self) -> None:
        assert {"BoxSizes", "ClassCounts", "Histogram"} <= get_registry().list_classes(category="summary")

    def test_a_summary_that_reads_nothing_and_folds_nothing_says_so(self) -> None:
        assert Summary.reads(describe(_Source(_records())).fields["boxes"]) is False
        with pytest.raises(NotImplementedError, match="Summary folds nothing itself"):
            Summary(entry="boxes").summarize(_Source(_records()))

    def test_a_class_in_the_category_that_cannot_say_what_it_reads_is_refused_by_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class Lost:
            pass

        registry = get_registry()
        listed, found = registry.list_classes, registry.get_class

        def with_lost(**kwargs: Any) -> Any:
            names = listed(**kwargs)
            return names | {"Lost"} if kwargs.get("category") == "summary" else names

        monkeypatch.setattr(registry, "list_classes", with_lost)
        monkeypatch.setattr(registry, "get_class", lambda name, **kw: Lost if name == "Lost" else found(name, **kw))
        with pytest.raises(SummaryError, match=r"Lost is registered as a summary and has no reads\(field\)"):
            summaries_for(describe(_Source(_records())).fields)
