"""Record identity — ``recordstream.record_id`` and ``IdentifiedSource``."""

import json
from pathlib import Path
from typing import Any, Iterator, List

import numpy as np
import pytest
from confluid import load
from PIL import Image as PILImage

from recordstream import (
    LINEAGE,
    MADE_FROM,
    PARENT_ID,
    RECORD_ID,
    ConcatSource,
    DatasetSplit,
    ExpandTransform,
    IdentifiedSource,
    JoinTransform,
    Lineage,
    LineageStep,
    MadeFrom,
    RangeSource,
    Stream,
    SupportsRecordKeys,
    box_of,
    box_region,
    derive,
    derived_id,
    has_record_keys,
    lineage_of,
    project,
    record_ids,
    split_box_region,
)
from recordstream.formats import STAND_IN
from recordstream.io import decode_record, encode_record
from recordstream.items import Boxes, Record
from recordstream.ops.formats import ReadFile
from recordstream.ops.image import ReadImage
from recordstream.ops.structure import BoxesToRecords
from recordstream.record_id import ROOT_VARS, declare_origin, declared_lineage, named_roots, rooted_id, rooted_path
from recordstream.sides import register_axis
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
        # a record cut from the file names no file there: whoever opens one asks the disk
        cut = rooted_path(f"{name}@0-8")
        assert cut is not None and not cut.exists()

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
        assert {key: child[key] for key in ("crop", RECORD_ID, PARENT_ID)} == {
            "crop": "pixels",
            RECORD_ID: "d#k1@box3",
            PARENT_ID: "d#k1",
        }
        assert set(child) == {"crop", RECORD_ID, PARENT_ID, LINEAGE}  # nothing else of the parent
        assert derive(child, 0)[PARENT_ID] == derived_id("d#k1", "box3")

    def test_a_parent_without_an_id_is_refused(self) -> None:
        with pytest.raises(KeyError, match="IdentifiedSource"):
            derive({"image": "pixels"}, "box3")

    def test_it_carries_what_its_parents_kept_values_were_made_from(self) -> None:
        kept = MadeFrom("8ea533e0e5c731b0")
        child = derive({RECORD_ID: "d#k1", MADE_FROM: kept, "image": "pixels"}, "box3", {"crop": "pixels"})
        assert child[MADE_FROM] == kept
        assert MADE_FROM not in derive({RECORD_ID: "d#k1"}, "box3")


class _Cut:
    """A stand-in op that cuts records: its class is what a step names as what made one."""


class TestARecordCarriesItsWholeTrail:
    def test_each_cut_adds_one_step_oldest_first(self) -> None:
        capture = {RECORD_ID: "$DATA_ROOT#c/1.sigmf-meta", "signal": "iq"}
        window = derive(capture, "0.020:0.040", by=_Cut())
        box = derive(window, box_region("regions", 2), by="Extract")
        part = derive(box, "symbols.0")
        steps = part[LINEAGE].steps
        assert [step.made for step in steps] == [window[RECORD_ID], box[RECORD_ID], part[RECORD_ID]]
        assert [step.parents for step in steps] == [
            ("$DATA_ROOT#c/1.sigmf-meta",),
            (window[RECORD_ID],),
            (box[RECORD_ID],),
        ]
        assert [step.region for step in steps] == ["0.020:0.040", "regions.2", "symbols.0"]
        assert [step.by for step in steps] == [f"{__name__}._Cut", "Extract", None]
        assert part[LINEAGE].roots == ("$DATA_ROOT#c/1.sigmf-meta",)

    def test_a_region_given_as_a_number_is_kept_as_its_text(self) -> None:
        assert derive({RECORD_ID: "d#k1"}, 0)[LINEAGE].steps[0].region == "0"

    def test_a_record_made_of_several_names_every_parent(self) -> None:
        first = derive({RECORD_ID: "d#a"}, "w0")
        second = derive({RECORD_ID: "d#b"}, "w1")
        joined = derive(first, "joined", also=[second, {RECORD_ID: "d#c"}])
        last = joined[LINEAGE].steps[-1]
        assert last.parents == ("d#a@w0", "d#b@w1", "d#c")
        assert joined[PARENT_ID] == "d#a@w0" and joined[RECORD_ID] == "d#a@w0@joined"
        assert [step.made for step in joined[LINEAGE].steps] == ["d#a@w0", "d#b@w1", "d#a@w0@joined"]
        assert joined[LINEAGE].roots == ("d#a", "d#b", "d#c")

    def test_a_parent_in_a_join_without_an_id_is_refused(self) -> None:
        with pytest.raises(KeyError, match="IdentifiedSource"):
            derive({RECORD_ID: "d#a"}, "joined", also=[{"image": "pixels"}])

    def test_a_trail_two_parents_share_is_kept_once(self) -> None:
        window = derive({RECORD_ID: "d#a"}, "w0")
        left, right = derive(window, "l"), derive(window, "r")
        joined = derive(left, "lr", also=[right])
        assert [step.made for step in joined[LINEAGE].steps] == ["d#a@w0", "d#a@w0@l", "d#a@w0@r", "d#a@w0@l@lr"]

    def test_a_listed_record_has_no_trail(self) -> None:
        source = IdentifiedSource(source=_Keyed())
        assert LINEAGE not in source[0]

    def test_the_trail_survives_storage(self) -> None:
        part = derive(derive({RECORD_ID: "d#a"}, "w0", by=_Cut()), "b", also=[{RECORD_ID: "d#b"}])
        back = decode_record(encode_record(part))
        assert back[LINEAGE] == part[LINEAGE]
        assert encode_record(part)[-1].item.payload is None  # attrs only: every storage keeps it as it keeps a Label

    def test_its_rows_are_plain_json_and_read_back(self) -> None:
        part = derive(derive({RECORD_ID: "d#a"}, "w0", by=_Cut()), "b", also=[{RECORD_ID: "d#b"}])
        rows = json.loads(json.dumps(part[LINEAGE].as_json()))
        assert Lineage.from_json(rows) == part[LINEAGE]
        rows[0]["added_later"] = 1  # a field a later version writes is left out by this one
        assert Lineage.from_json(rows) == part[LINEAGE]

    def test_a_box_record_carries_the_op_that_cut_it(self) -> None:
        picture = {RECORD_ID: "d#k1", "target": Boxes(boxes=[[0, 0, 2, 2]], labels=[3])}
        (box,) = BoxesToRecords(boxes="target")(picture)
        assert box[LINEAGE].steps[-1].by == "recordstream.ops.structure.BoxesToRecords"


class TestAStepSaysWhereItLiesInItsParent:
    """``place``: where in its parent a record made from it lies, in the parent's own axes — what a reader outlines
    there. An axis is ``y`` or ``x`` of a box, or a word a domain registered for one (``sides.register_axis``)."""

    def test_the_place_is_kept_on_the_step_and_read_as_a_box(self) -> None:
        cut = derive({RECORD_ID: "d#a"}, "0:400", place={"y": (0.0, 0.004)})
        step = cut[LINEAGE].steps[-1]
        assert step.place == (("y", 0.0, 0.004),)
        assert step.box() == {"y": (0.0, 0.004)}  # the axis it names; x is the whole of the parent

    def test_a_word_a_domain_registered_reads_as_its_axis(self) -> None:
        register_axis("test_depth", "y")
        register_axis("test_width", "x")
        step = derive({RECORD_ID: "d#a"}, "w", place={"test_depth": (2, 5), "test_width": (1, 3)})[LINEAGE].steps[0]
        assert step.box() == {"y": (2.0, 5.0), "x": (1.0, 3.0)}

    def test_a_word_no_one_registered_is_refused(self) -> None:
        with pytest.raises(ValueError, match="register_axis"):
            derive({RECORD_ID: "d#a"}, "w", place={"test_unregistered_word": (0, 1)})

    @pytest.mark.parametrize("span", [(1, 1), (2, 1), (0, float("nan")), (0, float("inf")), (0,), "ab"])
    def test_a_span_that_is_no_stretch_is_refused(self, span: Any) -> None:
        with pytest.raises(ValueError, match="place"):
            derive({RECORD_ID: "d#a"}, "w", place={"y": span})

    def test_a_step_given_none_has_none(self) -> None:
        step = derive({RECORD_ID: "d#a"}, "w")[LINEAGE].steps[0]
        assert step.place == () and step.box() == {}
        assert "place" not in Lineage(steps=(step,)).as_json()[0], "a trail without places is written as before"

    def test_the_place_survives_json_and_storage(self) -> None:
        cut = derive({RECORD_ID: "d#a"}, "0:400", place={"y": (0.0, 0.004), "x": (-1.5, 2)})
        rows = json.loads(json.dumps(cut[LINEAGE].as_json()))
        assert rows[0]["place"] == {"y": [0.0, 0.004], "x": [-1.5, 2.0]}
        assert Lineage.from_json(rows) == cut[LINEAGE]
        assert decode_record(encode_record(cut))[LINEAGE] == cut[LINEAGE]


class _Picture:
    """A format reading ``*.pic`` files, the file's own trail where ``trail`` gives one."""

    name = "pic"

    def __init__(self, trail: Any = None) -> None:
        self.trail = trail

    def matches(self, path: Path) -> bool:
        return path.suffix == ".pic"

    def consumes(self, path: Path) -> bool:
        return False

    def read(self, path: Path, *, mmap: bool = True) -> Record:
        return {"image": path.read_text(), **({LINEAGE: self.trail} if self.trail is not None else {})}


def _read(picture: _Picture, record: Record) -> Record:
    read = ReadFile(formats=[picture])(record)
    assert read is not None
    return read


class TestAFileMadeElsewhereDeclaresWhereItCameFrom:
    """A file a program outside recordstream made says what it was made of: in the file where its format keeps a
    trail, else in a hidden sidecar beside it (``declare_origin`` writes one), read when the file is read."""

    @pytest.fixture
    def made(self, tmp_path: Path, monkeypatch: Any) -> Path:
        monkeypatch.setenv("DATA_ROOT", str(tmp_path))
        (tmp_path / "captures").mkdir()
        (tmp_path / "captures" / "c.iq").write_bytes(b"iq")
        (tmp_path / "pictures").mkdir()
        made = tmp_path / "pictures" / "p.pic"
        made.write_text("pixels")
        return made

    def test_the_sidecar_is_hidden_beside_the_file_and_names_its_parents(self, made: Path) -> None:
        capture = made.parent.parent / "captures" / "c.iq"
        written = declare_origin(made, [capture], region="0:8", by="a script", place={"y": (0.0, 0.5)})
        assert written == made.parent / ".p.pic.lineage.json"
        (step,) = declared_lineage(made).steps  # type: ignore[union-attr]
        assert step == LineageStep(
            made="", parents=("$DATA_ROOT#captures/c.iq",), region="0:8", by="a script", place=(("y", 0.0, 0.5),)
        )
        assert json.loads(written.read_text()) == Lineage(steps=(step,)).as_json(), "the rows a SigMF file keeps"

    def test_a_parent_is_an_id_a_file_under_a_root_or_its_whole_path(self, made: Path, tmp_path: Path) -> None:
        elsewhere = tmp_path.parent / "elsewhere.iq"
        declare_origin(made, ["hf://datasets/x#3", elsewhere])
        assert declared_lineage(made).steps[0].parents == (  # type: ignore[union-attr]
            "hf://datasets/x#3",
            str(elsewhere.resolve()),
        )

    def test_an_earlier_trail_comes_first(self, made: Path) -> None:
        earlier = derive({RECORD_ID: "d#a"}, "w0", by="a cut")[LINEAGE]
        declare_origin(made, ["d#a@w0"], earlier=earlier)
        assert [step.made for step in declared_lineage(made).steps] == ["d#a@w0", ""]  # type: ignore[union-attr]

    def test_reading_the_file_gives_its_record_the_trail(self, made: Path) -> None:
        declare_origin(made, ["d#a"], by="a script")
        record = _read(_Picture(), {"file": str(made), RECORD_ID: "$DATA_ROOT#pictures/p.pic"})
        assert record["image"] == "pixels"
        assert lineage_of(record).steps[0].made == "$DATA_ROOT#pictures/p.pic"

    def test_a_picture_read_by_read_image_gets_it_too(self, made: Path) -> None:
        picture = made.with_suffix(".png")
        PILImage.fromarray(np.zeros((2, 3, 3), np.uint8)).save(picture)
        declare_origin(picture, ["d#a"])
        assert ReadImage()({"file": str(picture)})[LINEAGE].steps[0].parents == ("d#a",)

    def test_the_trail_the_file_keeps_comes_before_a_sidecar(self, made: Path) -> None:
        declare_origin(made, ["d#sidecar"])
        own = Lineage(steps=(LineageStep(made="", parents=("d#in-file",)),))
        assert _read(_Picture(own), {"file": str(made)})[LINEAGE] == own

    def test_a_file_without_one_has_none(self, made: Path) -> None:
        assert declared_lineage(made) is None
        assert LINEAGE not in _read(_Picture(), {"file": str(made)})

    def test_the_sidecar_is_never_listed_as_a_record(self, made: Path) -> None:
        declare_origin(made, ["d#a"])
        assert FilesSource(root=str(made.parent)).paths() == [str(made)]

    def test_a_sidecar_that_does_not_read_is_refused_naming_it(self, made: Path) -> None:
        (made.parent / ".p.pic.lineage.json").write_text("{not json")
        with pytest.raises(ValueError, match=r"\.p\.pic\.lineage\.json"):
            declared_lineage(made)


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
