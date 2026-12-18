"""Record identity — ``recordstream.record_id`` and ``IdentifiedSource``."""

from pathlib import Path
from typing import Any, Iterator, List

import pytest
from confluid import load

from recordstream import (
    MADE_FROM,
    PARENT_ID,
    RECORD_ID,
    ConcatSource,
    DatasetSplit,
    ExpandTransform,
    IdentifiedSource,
    JoinTransform,
    MadeFrom,
    RangeSource,
    Stream,
    SupportsRecordKeys,
    box_of,
    box_region,
    derive,
    derived_id,
    has_record_keys,
    project,
    record_ids,
    split_box_region,
)
from recordstream.formats import STAND_IN
from recordstream.items import Boxes, Record
from recordstream.ops.structure import BoxesToRecords
from recordstream.record_id import (
    ROOT_VARS,
    SOURCE_ID,
    SOURCE_PART,
    SOURCE_PLACE,
    named_roots,
    rooted_id,
    rooted_path,
    sourced,
)
from recordstream.sources import FilesSource, FilterSource
from recordstream.storage.query import MetadataFilterSource


class _Places:
    """An indexable source with no name for its records."""

    def __init__(self, size: int = 5, uri: str = "") -> None:
        self._size = size
        self.dataset_uri = uri
        self.reads: List[int] = []

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> Any:
        if not 0 <= index < self._size:
            raise IndexError(index)
        self.reads.append(index)
        return {"value": index}

    def __iter__(self) -> Iterator[Any]:
        return (self[index] for index in range(len(self)))


class _Keyed(_Places):
    """The same, with a key of its own per record."""

    def record_keys(self) -> List[str]:
        return [f"k{index}" for index in range(self._size)]


class _Drop:
    def __call__(self, record: Any) -> Any:
        return record if record["value"] % 2 else None


@pytest.fixture(autouse=True)
def no_ambient_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    """No root variable of the machine the suite runs on: an id here is what the test's own settings give."""
    for name in ROOT_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "a").mkdir()
    for name in ("a/1.txt", "a/2.txt", "b.txt"):
        (tmp_path / name).write_text("x")
    return tmp_path


class TestAnIdNamesTheDatasetAndTheRecord:
    def test_a_file_is_named_by_its_path_under_the_root(self, folder: Path) -> None:
        source = FilesSource(root=str(folder), pattern="**/*.txt", name="captures")
        there = folder.resolve().as_uri()  # the folder it reads names the dataset, before the source's name
        assert record_ids(source) == [f"{there}#a/1.txt", f"{there}#a/2.txt", f"{there}#b.txt"]
        assert has_record_keys(source)
        assert isinstance(source, SupportsRecordKeys)

    def test_a_listed_file_is_named_by_the_path_given(self, folder: Path) -> None:
        files = [str(folder / "b.txt"), str(folder / "a" / "1.txt")]
        assert record_ids(FilesSource(files=files, name="dropped")) == [f"dropped#{path}" for path in files]

    def test_two_folders_read_under_one_default_name_share_no_id(self, folder: Path, tmp_path: Path) -> None:
        other = tmp_path / "other"
        other.mkdir()
        (other / "b.txt").write_text("x")
        first, second = FilesSource(root=str(folder)), FilesSource(root=str(other))
        assert first.name == second.name and not set(record_ids(first)) & set(record_ids(second))


class TestAFileUnderANamedRootHasOneId:
    """One file, however it is listed and wherever the root is on this machine."""

    def test_a_file_read_three_ways_has_one_id(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATA_ROOT", str(folder))
        whole = FilesSource(root=str(folder), pattern="**/*.txt")
        part = FilesSource(root=str(folder / "a"), pattern="*.txt")
        listed = FilesSource(files=[str(folder / "b.txt"), str(folder / "a" / "1.txt")], name="dropped")
        assert record_ids(whole) == ["$DATA_ROOT#a/1.txt", "$DATA_ROOT#a/2.txt", "$DATA_ROOT#b.txt"]
        assert record_ids(part) == ["$DATA_ROOT#a/1.txt", "$DATA_ROOT#a/2.txt"]
        assert record_ids(listed) == ["$DATA_ROOT#b.txt", "$DATA_ROOT#a/1.txt"]
        assert has_record_keys(whole) and has_record_keys(part) and has_record_keys(listed)

    def test_it_names_its_file_back_on_the_machine_it_is_read_on(
        self, folder: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATA_ROOT", str(folder))
        (name,) = record_ids(FilesSource(files=[str(folder / "a" / "1.txt")], name="dropped"))
        assert rooted_path(name) == (folder / "a" / "1.txt").resolve()
        assert rooted_path("$MODEL_ROOT#a/1.txt") is None, "a root not set here names no file"
        for other in ("files#/x/1.txt", "d#0", "$DATA_ROOT#", "/x/1.txt"):
            assert rooted_path(other) is None, other

    def test_the_id_does_not_say_where_the_root_is(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        ids = []
        for machine in ("here", "there"):
            root = tmp_path / machine / "data"
            (root / "captures").mkdir(parents=True)
            (root / "captures" / "one.txt").write_text("x")
            monkeypatch.setenv("DATA_ROOT", str(root))
            ids.append(record_ids(FilesSource(root=str(root / "captures"))))
        assert ids[0] == ids[1] == ["$DATA_ROOT#captures/one.txt"]

    def test_a_root_inside_another_names_its_own_files(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATA_ROOT", str(folder))
        monkeypatch.setenv("MODEL_ROOT", str(folder / "a"))
        assert [name for name, _ in named_roots()] == ["MODEL_ROOT", "DATA_ROOT"]  # the longest path first
        source = FilesSource(root=str(folder), pattern="**/*.txt")
        assert record_ids(source) == ["$MODEL_ROOT#1.txt", "$MODEL_ROOT#2.txt", "$DATA_ROOT#b.txt"]

    def test_a_file_outside_every_root_is_named_as_before(
        self, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.setenv("DATA_ROOT", str(elsewhere))
        there = folder.resolve().as_uri()
        source = FilesSource(root=str(folder), pattern="**/*.txt")
        assert record_ids(source) == [f"{there}#a/1.txt", f"{there}#a/2.txt", f"{there}#b.txt"]

    def test_a_list_holding_files_inside_and_outside_a_root_names_each_by_its_own_rule(
        self, folder: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATA_ROOT", str(folder / "a"))
        files = [str(folder / "b.txt"), str(folder / "a" / "1.txt")]
        assert record_ids(FilesSource(files=files, name="dropped")) == [f"dropped#{files[0]}", "$DATA_ROOT#1.txt"]

    def test_a_folder_whose_name_only_starts_like_the_root_is_not_under_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "data").mkdir()
        (tmp_path / "database").mkdir()
        (tmp_path / "database" / "one.txt").write_text("x")
        monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
        roots = named_roots()
        assert rooted_id(tmp_path / "database" / "one.txt", roots) is None
        assert rooted_id(tmp_path / "data", roots) is None  # the root itself is no file under it
        assert rooted_id(tmp_path / "data" / "x" / "one.txt", roots) == "$DATA_ROOT#x/one.txt"

    def test_a_root_given_through_a_link_names_the_files_listed_by_their_real_place(
        self, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        link = tmp_path / "link-to-data"
        link.symlink_to(folder, target_is_directory=True)
        monkeypatch.setenv("DATA_ROOT", str(link))
        assert record_ids(FilesSource(root=str(folder / "a"))) == ["$DATA_ROOT#a/1.txt", "$DATA_ROOT#a/2.txt"]
        assert record_ids(FilesSource(root=str(link / "a"))) == ["$DATA_ROOT#a/1.txt", "$DATA_ROOT#a/2.txt"]

    def test_a_view_keeps_the_ids_of_the_files_it_reads(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATA_ROOT", str(folder))
        source = FilesSource(root=str(folder), pattern="**/*.txt")
        assert record_ids(RangeSource(source, start=1)) == ["$DATA_ROOT#a/2.txt", "$DATA_ROOT#b.txt"]
        assert [record[RECORD_ID] for record in IdentifiedSource(source)][0] == "$DATA_ROOT#a/1.txt"

    def test_an_empty_or_unset_variable_names_no_root(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATA_ROOT", "  ")
        assert named_roots() == []


class TestOtherSourcesAreNamedAsBefore:
    def test_a_dataset_uri_comes_before_a_name(self) -> None:
        source = _Keyed(size=2, uri="hf://datasets/some/set?split=train")
        source.name = "ignored"  # type: ignore[attr-defined]
        assert record_ids(source) == ["hf://datasets/some/set?split=train#k0", "hf://datasets/some/set?split=train#k1"]

    def test_a_source_without_keys_is_named_by_place_and_says_so(self) -> None:
        source = _Places(size=3, uri="mem://set")
        assert record_ids(source) == ["mem://set#0", "mem://set#1", "mem://set#2"]
        assert not has_record_keys(source)

    def test_asking_reads_no_record(self) -> None:
        source = _Places(size=4)
        record_ids(RangeSource(source, start=1))
        assert source.reads == []

    def test_a_source_that_cannot_be_counted_is_refused(self) -> None:
        with pytest.raises(TypeError, match="no record keys and no length"):
            record_ids(iter([{"value": 1}]))


class TestAViewKeepsItsSourcesIds:
    def test_a_range(self) -> None:
        assert record_ids(RangeSource(_Keyed(uri="d"), start=1, stop=3)) == ["d#k1", "d#k2"]

    def test_a_split_and_each_of_its_views(self) -> None:
        split = DatasetSplit(_Keyed(size=10, uri="d"), val_fraction=0.3, seed=7, split="val")
        every = set(record_ids(_Keyed(size=10, uri="d")))
        val, train = record_ids(split), record_ids(split.train)
        assert val == record_ids(split.val)
        assert set(val) | set(train) == every and not set(val) & set(train)
        assert [f"d#k{record['value']}" for record in split] == val

    def test_a_metadata_filter(self) -> None:
        kept = MetadataFilterSource(source=_Keyed(uri="d"), where="value.value >= 3")
        assert record_ids(kept) == ["d#k3", "d#k4"]

    def test_a_concatenation_gives_each_members_ids(self) -> None:
        both = ConcatSource([_Keyed(size=2, uri="a"), _Places(size=2, uri="b")])
        assert record_ids(both) == ["a#k0", "a#k1", "b#0", "b#1"]
        assert not has_record_keys(both)

    def test_a_stream_without_ops_is_its_source(self) -> None:
        assert record_ids(Stream(source=RangeSource(_Keyed(uri="d"), start=4))) == ["d#k4"]

    def test_a_view_over_a_view(self) -> None:
        inner = RangeSource(_Keyed(size=10, uri="d"), start=2)
        assert record_ids(RangeSource(inner, start=3, stop=5)) == ["d#k5", "d#k6"]


class TestIdentifiedSourceWritesTheIdIntoTheRecord:
    def test_a_walk_through_a_view_of_it_reads_no_record_whole(self) -> None:
        """Its twin is the source's twin with the ids written in: a filter over named records asks the index."""

        class _Archive(_Keyed):
            def __getitem__(self, index: int) -> Record:
                raise AssertionError("a record was read whole")

            def for_projection(self) -> List[Record]:
                return [{"n": index, "payload": STAND_IN} for index in range(len(self))]

        named = IdentifiedSource(_Archive(size=4, uri="d"), key="name")
        kept = FilterSource(source=RangeSource(named, start=1), key="n", values=[2])
        assert list(project(Stream(source=kept, ops=[]), ("n", "name"))) == [{"n": 2, "name": record_ids(named)[2]}]
        assert [record["name"] for record in RangeSource(named, start=1).for_projection()] == record_ids(named)[1:]

    def test_each_record_carries_its_id_and_nothing_else_changes(self) -> None:
        source = IdentifiedSource(RangeSource(_Keyed(uri="d"), start=3))
        assert list(source) == [{"value": 3, RECORD_ID: "d#k3"}, {"value": 4, RECORD_ID: "d#k4"}]
        assert source[1][RECORD_ID] == "d#k4" and len(source) == 2

    def test_the_id_survives_ops_that_drop_records(self) -> None:
        stream = Stream(source=IdentifiedSource(_Keyed(uri="d")), ops=[_Drop()])
        assert [record[RECORD_ID] for record in stream] == ["d#k1", "d#k3"]

    def test_the_ids_alone_are_projected_without_a_read(self) -> None:
        inner = _Keyed(size=3, uri="d")
        source = IdentifiedSource(inner)
        assert list(project(source, [RECORD_ID])) == [{RECORD_ID: f"d#k{i}"} for i in range(3)]
        assert inner.reads == []

    def test_other_keys_are_projected_through_the_source(self) -> None:
        source = IdentifiedSource(_Keyed(size=2, uri="d"))
        assert list(project(source, ["value", RECORD_ID])) == [
            {"value": 0, RECORD_ID: "d#k0"},
            {"value": 1, RECORD_ID: "d#k1"},
        ]
        assert list(project(source, ["value"])) == [{"value": 0}, {"value": 1}]

    def test_a_view_over_it_keeps_the_ids(self) -> None:
        source = IdentifiedSource(_Keyed(uri="d"))
        assert record_ids(RangeSource(source, start=4)) == ["d#k4"]
        assert has_record_keys(source) and not has_record_keys(IdentifiedSource(_Places()))

    def test_it_declares_the_entry_it_writes(self, folder: Path) -> None:
        mapped = IdentifiedSource(_Keyed())
        mapped.source.produces = {"value": "int"}
        assert mapped.produces == {"value": "int", RECORD_ID: "str"}
        assert RECORD_ID in IdentifiedSource(FilesSource(root=str(folder))).produces

    def test_it_builds_from_yaml_and_lists_lazily(self, folder: Path) -> None:
        document = f"""
        source: !class:recordstream.sources.identified.IdentifiedSource
          source: !class:recordstream.sources.files.FilesSource
            root: {folder}
            name: captures
        """
        source = load(document)["source"]
        assert source._ids is None
        assert [record[RECORD_ID] for record in source] == [f"{folder.resolve().as_uri()}#b.txt"]

    def test_a_missing_source_is_refused_on_first_use(self) -> None:
        with pytest.raises(TypeError, match="IdentifiedSource requires a source"):
            len(IdentifiedSource())


class TestARecordMadeFromAnother:
    def test_it_is_named_by_its_parent_and_its_region(self) -> None:
        parent = {RECORD_ID: "d#k1", "image": "pixels"}
        child = derive(parent, "box3", {"crop": "pixels"})
        assert child == {"crop": "pixels", RECORD_ID: "d#k1@box3", PARENT_ID: "d#k1"}
        assert derive(child, 0)[PARENT_ID] == derived_id("d#k1", "box3")

    def test_a_parent_without_an_id_is_refused(self) -> None:
        with pytest.raises(KeyError, match="IdentifiedSource"):
            derive({"image": "pixels"}, "box3")

    def test_it_carries_what_its_parents_kept_values_were_made_from(self) -> None:
        kept = MadeFrom("8ea533e0e5c731b0")
        child = derive({RECORD_ID: "d#k1", MADE_FROM: kept, "image": "pixels"}, "box3", {"crop": "pixels"})
        assert child == {"crop": "pixels", RECORD_ID: "d#k1@box3", PARENT_ID: "d#k1", MADE_FROM: kept}
        assert MADE_FROM not in derive({RECORD_ID: "d#k1"}, "box3")

    def test_it_keeps_where_it_lies_in_its_parent(self) -> None:
        child = derive({RECORD_ID: "d#k1"}, "0:8", {"cut": 1}, place={"x": (0, 8), "y": [2.5, 4]})
        assert child[SOURCE_PLACE] == {"x": [0.0, 8.0], "y": [2.5, 4.0]}

    def test_a_place_its_entries_carry_from_the_parent_is_not_its_own(self) -> None:
        parent = {RECORD_ID: "d#k1@0:8", SOURCE_PLACE: {"x": [0.0, 8.0]}}
        assert SOURCE_PLACE not in derive(parent, "target.0", dict(parent))

    @pytest.mark.parametrize(
        "place, words",
        [({"nowhere": (0, 1)}, "names no axis"), ({"x": (2, 1)}, "higher finite high"), ({"x": "ab"}, "two numbers")],
    )
    def test_a_place_that_is_no_stretch_of_an_axis_is_refused(self, place: Any, words: str) -> None:
        with pytest.raises(ValueError, match=words):
            derive({RECORD_ID: "d#k1"}, "0:8", place=place)


class TestAWrittenRecordNamesTheRecordItWasMadeOf:
    def test_a_record_of_the_source_names_itself(self) -> None:
        assert sourced({RECORD_ID: "d#k1", "x": 1}, "d#k1") == {RECORD_ID: "d#k1", "x": 1, SOURCE_ID: "d#k1"}

    def test_a_part_names_the_source_record_the_part_and_where_it_lies(self) -> None:
        cut = derive({RECORD_ID: "d#k1"}, "0:8", place={"x": (0, 8)})
        written = sourced(cut, "d#k1")
        assert (written[SOURCE_ID], written[SOURCE_PART], written[SOURCE_PLACE]) == ("d#k1", "0:8", {"x": [0.0, 8.0]})

    def test_a_part_of_a_part_keeps_no_place_its_source_record_does_not_hold(self) -> None:
        box = derive(derive({RECORD_ID: "d#k1"}, "0:8"), "target.0", place={"x": (1, 2)})
        written = sourced(box, "d#k1")
        assert written[SOURCE_PART] == "0:8@target.0" and SOURCE_PLACE not in written

    def test_what_an_earlier_dataset_wrote_of_its_source_is_replaced(self) -> None:
        stored = {RECORD_ID: "a#k1@0:8", SOURCE_ID: "a#k1", SOURCE_PART: "0:8", SOURCE_PLACE: {"x": [0.0, 8.0]}}
        assert sourced(stored, "b#000003") == {RECORD_ID: "a#k1@0:8", SOURCE_ID: "b#000003"}

    def test_without_the_sources_name_the_records_own_id_is_taken(self) -> None:
        assert sourced({RECORD_ID: "d#k1"}, None)[SOURCE_ID] == "d#k1"
        assert sourced({"x": 1}, None) == {"x": 1}


class TestABoxIsNamedWithinItsRecord:
    def test_it_is_its_entry_a_dot_and_its_place(self) -> None:
        assert box_region("target", 0) == "target.0"
        assert derived_id("d#k1", box_region("predictions", 12)) == "d#k1@predictions.12"

    def test_what_was_written_is_read_back(self) -> None:
        # An entry's own name may hold dots (a model's name, a version): the place is what follows the LAST one.
        for entry in ("target", "model.rfdetr_a", "v2.1"):
            for place in (0, 7, 120):
                assert split_box_region(box_region(entry, place)) == (entry, place)

    @pytest.mark.parametrize("region", ["box3", "target", "target.", ".3", "target.x", "target.-1", "target.²", ""])
    def test_a_region_that_names_no_box_reads_as_none(self, region: str) -> None:
        assert split_box_region(region) is None

    def test_a_boxs_record_says_which_box_of_its_parent_it_is(self) -> None:
        picture = {RECORD_ID: "d#k1", "target": Boxes(boxes=[[0, 0, 2, 2], [1, 1, 3, 3]], labels=[3, 5])}
        first, second = BoxesToRecords(boxes="target")(picture)
        assert (box_of(first), box_of(second)) == (("target", 0), ("target", 1))
        assert box_of(derive(second, box_region("symbols", 4))) == ("symbols", 4)  # a level deeper: its own box

    def test_a_record_that_is_no_box_says_none(self) -> None:
        assert box_of({RECORD_ID: "d#k1"}) is None  # a picture
        assert box_of(derive({RECORD_ID: "d#k1"}, "crop")) is None  # made from one, and no box
        assert box_of({"value": 1}) is None  # no id at all
        # The id alone is never parsed: without its parent's id nothing says where the region begins.
        assert box_of({RECORD_ID: "d#photo@target.2"}) is None


class TestADatasetsId:
    """``dataset_id``: the one name a dataset is tagged under — its ``dataset_uri``, else the folder it reads named by
    its root, else that folder's own place."""

    def test_a_source_with_a_uri_is_named_by_it(self) -> None:
        from recordstream.record_id import dataset_id
        from recordstream.sources import HuggingFaceSource

        hub = HuggingFaceSource(path="stub/set", split="train")
        assert dataset_id(hub) == "hf://datasets/stub/set?split=train"
        assert dataset_id(RangeSource(source=hub, start=1)) == dataset_id(hub), "a view names its dataset"

    def test_a_folder_under_a_named_root_is_named_by_the_root(self, tmp_path: Path, monkeypatch: Any) -> None:
        from recordstream.record_id import dataset_id

        (tmp_path / "captures" / "a").mkdir(parents=True)
        (tmp_path / "captures" / "a" / "1.png").write_bytes(b"x")
        monkeypatch.setenv("DATA_ROOT", str(tmp_path))
        files = FilesSource(root="$DATA_ROOT/captures", pattern="**/*.png")
        assert dataset_id(files) == "$DATA_ROOT#captures"
        assert dataset_id(Stream(source=files)) == "$DATA_ROOT#captures", "a stream names the dataset it reads"
        assert dataset_id(FilesSource(root=str(tmp_path))) == "$DATA_ROOT#", "the root itself"

    def test_a_folder_under_no_root_is_named_by_its_place(self, folder: Path) -> None:
        from recordstream.record_id import dataset_id

        assert dataset_id(FilesSource(root=str(folder))) == folder.resolve().as_uri()

    def test_what_names_no_dataset_is_refused(self) -> None:
        from recordstream.record_id import dataset_id

        with pytest.raises(TypeError, match="names no dataset"):
            dataset_id(ConcatSource(sources=[FilesSource(files=["a.txt"]), FilesSource(files=["b.txt"])]))


class TestWhatNamesAStreamsRecords:
    """``named_by``: a stream's records are named by the source under its ops — record ``i`` is made from record
    ``i`` of the source — unless an op makes several records of one, or one of several."""

    class _Twice(ExpandTransform):
        def expand(self, record: Any) -> List[Any]:
            return [dict(record), dict(record)]

    class _AllInOne(JoinTransform):
        def stream(self, records: Any) -> Iterator[Any]:
            yield {"values": [record["value"] for record in records]}

    def test_a_stream_whose_ops_keep_one_record_each_is_named_by_its_source(self) -> None:
        from recordstream.record_id import named_by

        source = _Places(3)
        assert named_by(Stream(source=source, ops=[lambda record: record])) is source

    def test_a_stream_with_an_op_that_makes_several_is_named_by_itself(self) -> None:
        from recordstream.record_id import named_by

        stream = Stream(source=_Places(3), ops=[self._Twice()])
        assert named_by(stream) is stream

    def test_a_stream_with_an_op_that_joins_several_is_named_by_itself(self) -> None:
        """Three records joined into one: it is not the source's first, and has none of its names."""
        from recordstream.record_id import named_by

        stream = Stream(source=_Places(3), ops=[self._AllInOne()])
        assert named_by(stream) is stream
        with pytest.raises(TypeError, match="_AllInOne"):
            record_ids(stream)

    def test_asked_not_to_go_through_the_ops_the_records_name_themselves(self) -> None:
        from recordstream.record_id import named_by

        stream = Stream(source=_Places(3), ops=[lambda record: record])
        assert named_by(stream, through_ops=False) is stream

    def test_a_source_is_named_by_itself(self) -> None:
        from recordstream.record_id import named_by

        source = _Places(3)
        assert named_by(source) is source
