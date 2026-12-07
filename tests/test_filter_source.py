"""``FilterSource`` — the records of a source whose entry holds one of some values, or that carry the entry at all."""

from typing import Any, Dict, Iterator, List, Optional

import pytest

from recordstream import Boxes, Label, MultiLabel, Stream
from recordstream.formats import ABSENT, STAND_IN
from recordstream.ops.structure import RenameField
from recordstream.projection import project
from recordstream.record_id import has_record_keys, record_ids
from recordstream.sources import DifferenceSource, FilterSource, IdentifiedSource


class _Archive:
    """An indexable source whose full read decodes a payload, and whose cheap twin knows each record's other entries.

    ``reads`` counts the full reads; the twin answers ``animal`` and ``boxes`` (or ``ABSENT``) without one.
    """

    name = "zoo"

    def __init__(self, records: List[Dict[str, Any]]) -> None:
        self.records = records
        self.reads: List[int] = []

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.reads.append(index)
        return {"payload": f"DECODED {index}", **self.records[index]}

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return (self[index] for index in range(len(self)))

    def record_keys(self) -> List[str]:
        return [f"r{index}" for index in range(len(self))]

    def for_projection(self) -> List[Dict[str, Any]]:
        return [
            {"payload": STAND_IN, "animal": record["animal"], "boxes": record.get("boxes", ABSENT)}
            for record in self.records
        ]


def _animals(*names: str, boxed: Optional[List[int]] = None) -> _Archive:
    records: List[Dict[str, Any]] = [{"animal": Label(name)} for name in names]
    for place in boxed or []:
        records[place]["boxes"] = [place]
    return _Archive(records)


class TestTheRecordsKept:
    def test_a_record_whose_entry_holds_one_of_the_values_is_kept_in_the_sources_order(self) -> None:
        source = _animals("cat", "dog", "cat", "bird")
        kept = FilterSource(source=source, key="animal", values=["cat", "bird"])
        assert [r["animal"].value for r in kept] == ["cat", "cat", "bird"]
        assert kept.indices == [0, 2, 3] and len(kept) == 3
        assert kept[1]["payload"] == "DECODED 2" and kept[-1]["payload"] == "DECODED 3"
        with pytest.raises(IndexError):
            kept[3]

    def test_one_value_may_be_written_alone(self) -> None:
        kept = FilterSource(source=_animals("cat", "dog"), key="animal", values="dog")
        assert [r["animal"].value for r in kept] == ["dog"]

    def test_drop_missing_keeps_the_records_that_carry_the_entry(self) -> None:
        kept = FilterSource(source=_animals("cat", "dog", "cat", boxed=[1, 2]), key="boxes", drop_missing=True)
        assert kept.indices == [1, 2]
        assert [r["boxes"] for r in kept] == [[1], [2]]

    def test_no_values_and_nothing_dropped_keeps_every_record_and_reads_none(self) -> None:
        """The filter turned off by its settings — a dataset's `values: null` — is the source as it is."""
        source = _animals("cat", "dog", boxed=[0])
        kept = FilterSource(source=source, key="boxes", values=None)
        assert kept.indices == [0, 1] and [r["animal"].value for r in kept] == ["cat", "dog"]
        assert FilterSource(source=source, key="animal", values=[]).indices == [0, 1]
        assert source.reads == [0, 1], "only the two records iterated were read"

    def test_a_record_without_the_entry_holds_none_of_the_values(self) -> None:
        kept = FilterSource(source=_animals("cat", "dog", boxed=[0]), key="boxes", values=[0])
        with pytest.raises(TypeError, match="hashable"):
            len(kept)  # record 0's boxes are a list: never one of the values
        with pytest.raises(ValueError, match="values"):
            FilterSource(source=_animals("cat"), key="boxes", values=[[0]])  # type: ignore[list-item]
        records: List[Dict[str, Any]] = [{"animal": Label("cat")}, {"other": 1}]
        assert FilterSource(source=records, key="animal", values="cat").indices == [0]

    def test_a_value_no_record_holds_is_refused_naming_the_values_held(self) -> None:
        kept = FilterSource(source=_animals("cat", "dog"), key="animal", values=["cat", "dgo"])
        with pytest.raises(ValueError, match=r"'dgo'.*'cat', 'dog'"):
            len(kept)

    def test_no_record_carrying_the_entry_is_an_empty_view_not_an_error(self) -> None:
        assert len(FilterSource(source=_animals("cat", "dog"), key="boxes", drop_missing=True)) == 0


class TestTheRecordsWithoutTheEntry:
    """No setting of its own: the whole less the records ``drop_missing`` keeps, compared by record id."""

    def _without(self, source: Any, key: str) -> DifferenceSource:
        named = IdentifiedSource(source=source)
        return DifferenceSource(
            source=named, remove=FilterSource(source=named, key=key, drop_missing=True), key="record_id"
        )

    def test_they_are_the_whole_less_the_ones_carrying_it_decided_without_a_full_read(self) -> None:
        source = _animals("cat", "dog", "cat", "bird", boxed=[1, 2])
        without = self._without(source, "boxes")
        assert without.indices == [0, 3] and source.reads == []
        assert [record["animal"].value for record in without] == ["cat", "bird"]
        assert [record["record_id"] for record in without] == ["zoo#r0", "zoo#r3"]

    def test_every_record_carrying_it_leaves_none_and_none_carrying_it_leaves_all(self) -> None:
        assert self._without(_animals("cat", "dog", boxed=[0, 1]), "boxes").indices == []
        assert self._without(_animals("cat", "dog"), "boxes").indices == [0, 1]


def _drones() -> List[Dict[str, Any]]:
    """Three pictures' boxes: two drones; a drone and a controller; none."""
    classes = ["drone", "controller"]
    return [
        {"boxes": Boxes(boxes=[[0, 0, 1, 1], [0, 0, 2, 2]], labels=[0, 0], classes=classes)},
        {"boxes": Boxes(boxes=[[0, 0, 1, 1], [1, 1, 2, 2]], labels=[0, 1], classes=classes)},
        {"boxes": Boxes(boxes=[], labels=[], classes=classes)},
    ]


class TestTheClassesASetHolds:
    """A set of boxes, or a multi-label, holds a class when one of its labels is it — named as ``ClassCounts`` names
    it, through the set's own class names."""

    def test_a_set_of_boxes_is_kept_when_one_of_its_boxes_is_of_a_class_asked_for(self) -> None:
        assert FilterSource(source=_drones(), key="boxes", values="controller").indices == [1]
        assert FilterSource(source=_drones(), key="boxes", values=["drone"]).indices == [0, 1]

    def test_labels_without_class_names_are_matched_as_they_are(self) -> None:
        records = [
            {"boxes": Boxes(boxes=[[0, 0, 1, 1]], labels=[3])},
            {"boxes": Boxes(boxes=[[0, 0, 1, 1]], labels=[5])},
        ]
        assert FilterSource(source=records, key="boxes", values=5).indices == [1]

    def test_a_multi_label_is_kept_when_one_of_its_labels_is_asked_for(self) -> None:
        records = [{"tags": MultiLabel(values=[0, 2], classes=["a", "b", "c"])}, {"tags": MultiLabel(values=["b"])}]
        assert FilterSource(source=records, key="tags", values="c").indices == [0]
        assert FilterSource(source=records, key="tags", values="b").indices == [1]

    def test_a_class_no_set_holds_is_refused_naming_the_classes_held(self) -> None:
        with pytest.raises(ValueError, match=r"'remote'.*'controller', 'drone'"):
            len(FilterSource(source=_drones(), key="boxes", values="remote"))

    def test_boxes_carrying_no_labels_are_refused(self) -> None:
        unlabelled = [{"boxes": Boxes(boxes=[[0, 0, 1, 1]])}]
        with pytest.raises(ValueError, match="record 0's 'boxes' carry no labels"):
            len(FilterSource(source=unlabelled, key="boxes", values="drone"))


class TestWhatItReads:
    def test_the_decision_reads_no_record_whole_when_the_source_has_a_cheap_twin(self) -> None:
        source = _animals("cat", "dog", "cat", boxed=[0])
        assert FilterSource(source=source, key="animal", values=["cat"]).indices == [0, 2]
        assert FilterSource(source=source, key="boxes", drop_missing=True).indices == [0]
        assert source.reads == [], "a record was read whole to decide on an entry the twin holds"

    def test_its_twin_is_its_sources_twin_with_the_same_records_kept(self) -> None:
        source = _animals("cat", "dog", "cat")
        kept = FilterSource(source=source, key="animal", values=["cat"])
        twin = kept.for_projection()
        assert len(twin) == len(kept) == 2
        assert [r["animal"].value for r in twin] == ["cat", "cat"] and twin[0]["payload"] is STAND_IN
        assert source.reads == []

    def test_a_stream_over_it_answers_from_the_twin(self) -> None:
        source = _animals("cat", "dog", "cat")
        kept = FilterSource(source=source, key="animal", values=["cat"])
        stream = Stream(source=kept, ops=[RenameField(src="animal", dst="label")])
        assert [r["label"].value for r in project(stream, ("label",))] == ["cat", "cat"]
        assert source.reads == []

    def test_a_walk_of_some_entries_goes_through_the_source(self) -> None:
        source = _animals("cat", "dog", "cat")
        kept = FilterSource(source=source, key="animal", values=["cat"])
        assert [r["animal"].value for r in kept.project(("animal",))] == ["cat", "cat"]
        assert source.reads == []
        assert [r["payload"] for r in kept.project(("payload",))] == ["DECODED 0", "DECODED 2"]


class TestWhatItKeepsOfItsSource:
    def test_the_ids_are_the_sources(self) -> None:
        kept = FilterSource(source=_animals("cat", "dog", "cat"), key="animal", values=["cat"])
        assert record_ids(kept) == ["zoo#r0", "zoo#r2"]
        assert has_record_keys(kept)

    def test_it_declares_what_its_source_produces(self) -> None:
        class Declaring(_Archive):
            produces = ("payload", "animal")

        assert FilterSource(source=Declaring([]), key="animal", drop_missing=True).produces == ("payload", "animal")


class TestWhatItRefuses:
    def test_construction_reads_nothing(self) -> None:
        class Untouchable:
            def __len__(self) -> int:
                raise AssertionError("read at construction")

        FilterSource(source=Untouchable(), key="animal")
        FilterSource()

    def test_no_source(self) -> None:
        with pytest.raises(TypeError, match="source"):
            len(FilterSource(key="animal"))

    def test_no_key(self) -> None:
        with pytest.raises(ValueError, match="key"):
            len(FilterSource(source=_animals("cat"), drop_missing=True))
