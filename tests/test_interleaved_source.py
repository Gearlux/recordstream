"""``InterleavedSource`` — every record of a source, its classes taking turns, a few records at a time."""

import pickle
from typing import Any, Dict, List

import numpy as np
import pytest

from recordstream import Boxes, Label, Stream
from recordstream.ops.structure import RenameField
from recordstream.projection import class_names, project
from recordstream.record_id import has_record_keys, record_ids
from recordstream.sources import IdentifiedSource, InterleavedSource, PickedSource
from tests.test_filter_source import _animals, _Archive

#: Seven animals; by class: bird at 3, cat at 0 2 4 6, dog at 1 5.
SEVEN = ("cat", "dog", "cat", "bird", "cat", "dog", "cat")
#: SEVEN two at a time: bird 3 · cat 0 2 · dog 1 5, then cat 4 6.
SEVEN_BY_TWO = [3, 0, 2, 1, 5, 4, 6]
SEVEN_BY_TWO_NAMES = ["bird", "cat", "cat", "dog", "dog", "cat", "cat"]


def _seven(per_class: int = 2) -> "tuple[_Archive, InterleavedSource]":
    source = _animals(*SEVEN)
    return source, InterleavedSource(source=source, key="animal", per_class=per_class)


def _pictures(*labels: List[int]) -> List[Dict[str, Any]]:
    """One picture per list of labels, a box per label, the classes named ``controller`` and ``drone``."""
    names = ["controller", "drone"]
    return [{"boxes": Boxes(boxes=[[0, 0, 4, 4]] * len(held), labels=held, classes=names)} for held in labels]


class TestTheOrder:
    def test_classes_take_turns_per_class_records_at_a_time(self) -> None:
        _, view = _seven(per_class=2)
        assert view.indices == SEVEN_BY_TWO and len(view) == 7
        assert [r["animal"].value for r in view] == SEVEN_BY_TWO_NAMES
        assert view[0]["payload"] == "DECODED 3"

    def test_class_ids_take_turns_in_ascending_order(self) -> None:
        source = _Archive([{"animal": Label(value)} for value in (0, 1, 0, 2, 1, 0)])
        assert InterleavedSource(source=source, key="animal", per_class=1).indices == [0, 1, 3, 2, 4, 5]

    def test_numpy_class_ids_take_turns_as_numbers_not_as_text(self) -> None:
        """Twelve classes held as numpy integers, one record each, last class first: id 2 comes before id 10."""
        source = [{"animal": Label(np.int64(value))} for value in range(11, -1, -1)]
        assert InterleavedSource(source=source, key="animal", per_class=1).indices == list(range(11, -1, -1))

    def test_torch_class_ids_are_one_class_per_id(self) -> None:
        """A tensor hashes by the object, so each record's ``tensor(0)`` would be a class of its own."""
        torch = pytest.importorskip("torch")
        source = [{"animal": Label(torch.tensor(value))} for value in (0, 1, 0, 1, 0, 1)]
        assert InterleavedSource(source=source, key="animal", per_class=1).indices == [0, 1, 2, 3, 4, 5]

    def test_a_per_class_covering_every_class_lists_the_records_class_by_class(self) -> None:
        _, view = _seven(per_class=10)
        assert view.indices == [3, 0, 2, 4, 6, 1, 5]

    def test_a_picture_holding_several_classes_is_listed_once_at_its_first_turn(self) -> None:
        pictures = _pictures([1], [0, 1], [0], [1])  # drone · controller and drone · controller · drone
        assert InterleavedSource(source=pictures, key="boxes", per_class=1).indices == [1, 0, 2, 3]

    def test_records_holding_no_class_come_last_in_the_sources_order(self) -> None:
        records = [{"animal": Label("cat")}, {"animal": None}, {"animal": Label("dog")}, {}, {"animal": Label("cat")}]
        assert InterleavedSource(source=records, key="animal", per_class=1).indices == [0, 2, 4, 1, 3]
        drone = Boxes(boxes=[[0, 0, 4, 4]], labels=[0], classes=["drone"])
        empty = Boxes(boxes=[], labels=[], classes=["drone"])
        pictures = [{"boxes": drone}, {"boxes": empty}, {"boxes": drone}]
        assert InterleavedSource(source=pictures, key="boxes", per_class=1).indices == [0, 2, 1]

    @pytest.mark.parametrize("per_class", [1, 2, 3, 10])
    def test_every_record_is_listed_once(self, per_class: int) -> None:
        _, view = _seven(per_class=per_class)
        assert sorted(view.indices) == list(range(7))

    def test_the_order_is_kept_once_decided(self) -> None:
        source, view = _seven()
        before = list(view.indices)
        source.records[3]["animal"] = Label("zebra")
        assert view.indices == before


class TestWhatItKeepsOfItsSource:
    def test_each_row_keeps_its_sources_id(self) -> None:
        source, view = _seven()
        assert record_ids(view) == [record_ids(source)[place] for place in view.indices]
        assert record_ids(view)[0] == "zoo#r3" and has_record_keys(view)

    def test_a_record_found_by_the_id_a_row_shows_is_that_row(self) -> None:
        source, view = _seven()
        picked = PickedSource(source=source, ids=[record_ids(view)[0]])
        assert picked[0]["payload"] == view[0]["payload"] == "DECODED 3"
        assert IdentifiedSource(source=view)[0]["record_id"] == "zoo#r3"

    def test_it_declares_what_its_source_produces(self) -> None:
        class Declaring(_Archive):
            produces = ("payload", "animal")

        assert InterleavedSource(source=Declaring([]), key="animal").produces == ("payload", "animal")

    def test_it_carries_its_sources_class_names_reading_no_record(self) -> None:
        class Named(_Archive):
            class_names = ("bird", "cat", "dog")

        source = Named([{"animal": Label(value)} for value in (0, 0, 1)])
        view = InterleavedSource(source=source, key="animal")
        assert view.class_names == ["bird", "cat", "dog"]
        assert class_names(view) == ["bird", "cat", "dog"]
        assert source.reads == [] and view._indices is None

    def test_a_source_without_class_names_leaves_it_without(self) -> None:
        assert InterleavedSource(source=_animals("cat"), key="animal").class_names == []
        assert InterleavedSource(source=Stream(source=_animals("cat")), key="animal").class_names == []
        assert InterleavedSource().class_names == []


class TestWhatItReads:
    def test_the_order_is_decided_from_the_twin_reading_no_record_whole(self) -> None:
        source, view = _seven()
        assert view.indices == SEVEN_BY_TWO
        assert source.reads == []

    def test_a_walk_of_some_entries_goes_through_the_source(self) -> None:
        source, view = _seven()
        assert [r["animal"].value for r in view.project(("animal",))] == SEVEN_BY_TWO_NAMES
        assert source.reads == []

    def test_a_stream_over_it_answers_from_the_twin(self) -> None:
        source, view = _seven()
        stream = Stream(source=view, ops=[RenameField(src="animal", dst="label")])
        assert [r["label"].value for r in project(stream, ("label",))] == SEVEN_BY_TWO_NAMES
        assert source.reads == []

    def test_it_pickles_and_lists_the_same_order(self) -> None:
        _, undecided = _seven()
        assert pickle.loads(pickle.dumps(undecided)).indices == SEVEN_BY_TWO


class TestWhatItRefuses:
    def test_construction_reads_nothing(self) -> None:
        class Untouchable:
            def __len__(self) -> int:
                raise AssertionError("read at construction")

        InterleavedSource(source=Untouchable(), key="animal")
        assert InterleavedSource()._indices is None

    def test_no_source(self) -> None:
        with pytest.raises(TypeError, match="indexable source"):
            len(InterleavedSource(key="animal"))

    def test_no_key(self) -> None:
        with pytest.raises(ValueError, match="'key' is required"):
            len(InterleavedSource(source=_animals("cat"), key=""))

    @pytest.mark.parametrize("per_class", [0, -1, 1.5, True, "3"])
    def test_per_class_must_be_a_whole_number_of_at_least_one(self, per_class: Any) -> None:
        view = InterleavedSource(source=_animals("cat"), key="animal")
        view.per_class = per_class  # set after building, as a graph editor sets a setting
        with pytest.raises(ValueError, match="per_class must be a whole number of at least 1"):
            len(view)

    def test_a_key_no_record_holds_a_class_in_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no record's 'clas' holds a class"):
            len(InterleavedSource(source=_animals("cat", "dog"), key="clas"))

    def test_a_value_that_cannot_be_compared_is_refused(self) -> None:
        with pytest.raises(TypeError, match="hashable"):
            len(InterleavedSource(source=[{"animal": [0]}], key="animal"))

    def test_boxes_carrying_no_labels_are_refused(self) -> None:
        pictures = [{"boxes": Boxes(boxes=[[0, 0, 4, 4]])}]
        with pytest.raises(ValueError, match="carry no labels"):
            len(InterleavedSource(source=pictures, key="boxes"))


class TestWrittenInAGraph:
    def test_it_round_trips_through_confluid_yaml_and_keeps_the_same_order(self) -> None:
        import confluid

        built = InterleavedSource(source=None, key="animal", per_class=2)
        again = confluid.load(confluid.dump(built, qualified=True))
        assert isinstance(again, InterleavedSource) and (again.key, again.per_class) == ("animal", 2)
        again.source = _animals(*SEVEN)
        assert again.indices == SEVEN_BY_TWO
