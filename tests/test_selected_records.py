"""``SelectedRecordsSink`` / ``SelectedRecordsSource``: a run that keeps some records of a source writes only WHICH it
kept — their ids and the source they name — and the folder reads back as those records of that source, nothing copied.

The known source: four files, ``a.txt`` … ``d.txt``, under one folder; a run keeps ``b.txt`` and ``c.txt``.
"""

from pathlib import Path
from typing import Any, Collection, Dict, Iterator, List

import confluid
import pytest
import yaml

from recordstream import Stream, class_names, dataset_uri
from recordstream.ops.keep_where import KeepWhere
from recordstream.processing import DatasetProcessor
from recordstream.record_id import RECORD_ID, ROOT_VARS, derived_id, record_ids
from recordstream.sources import (
    FilesSource,
    IdentifiedSource,
    PickedSource,
    RandomOrderSource,
    RangeSource,
    SelectedRecordsSource,
)
from recordstream.storage.base import DatasetStorage
from recordstream.storage.selected import SELECTED_FILE, SelectedRecordsSink


@pytest.fixture(autouse=True)
def no_ambient_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ROOT_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def files(tmp_path: Path) -> FilesSource:
    folder = tmp_path / "data"
    folder.mkdir()
    for name in ("a.txt", "b.txt", "c.txt", "d.txt"):
        (folder / name).write_text(name)
    return FilesSource(root=str(folder), pattern="*.txt")


def _names(records: List[Dict[str, Any]]) -> List[str]:
    return [Path(str(record["file"])).name for record in records]


def _kept(source: Any) -> Stream:
    """The run's stream: ``b.txt`` and ``c.txt`` of ``source``, each carrying its id."""
    return Stream(source=IdentifiedSource(source=RangeSource(source=source, start=1, stop=3)))


@confluid.configurable(category="source")
class CountedReads:
    """Four records named by key, counting every record read in full (``__getitem__``)."""

    def __init__(self, count: int = 4) -> None:
        self.count = count
        self.reads = 0

    def record_keys(self) -> List[str]:
        return [f"r{place}" for place in range(self.count)]

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.reads += 1
        return {"signal": index}

    def project(self, keys: Collection[str]) -> Iterator[Dict[str, Any]]:
        for index in range(self.count):
            yield {key: index for key in keys if key == "signal"}


class TestARunWritesTheIdsKeptAndTheSourceTheyName:
    def test_the_folder_holds_one_file_of_ids_and_no_record(self, files: FilesSource, tmp_path: Path) -> None:
        folder = tmp_path / "kept"
        DatasetProcessor(stream=_kept(files), sink=SelectedRecordsSink(path=str(folder), source=files), workers=1).run()
        assert sorted(path.name for path in folder.iterdir()) == [SELECTED_FILE]
        written = yaml.safe_load((folder / SELECTED_FILE).read_text())
        assert written["ids"] == record_ids(files)[1:3]
        assert written["source"]["_target_"] == "recordstream.sources.files.FilesSource"

    def test_the_folder_reads_back_as_the_records_kept_of_that_source(self, files: FilesSource, tmp_path: Path) -> None:
        folder = tmp_path / "kept"
        DatasetProcessor(stream=_kept(files), sink=SelectedRecordsSink(path=str(folder), source=files), workers=1).run()
        read = SelectedRecordsSource(folder=str(folder))
        assert len(read) == 2 and _names(list(read)) == ["b.txt", "c.txt"] and _names([read[1]]) == ["c.txt"]
        assert record_ids(read) == record_ids(files)[1:3], "a record keeps its id through the folder"

    def test_a_source_named_from_the_files_own_folder_is_read_where_the_two_were_moved(self, tmp_path: Path) -> None:
        held = tmp_path.resolve() / "held"
        (held / "data").mkdir(parents=True)
        for name in ("a.txt", "b.txt"):
            (held / "data" / name).write_text(name)
        files = FilesSource(root=str(held / "data"), pattern="*.txt")
        sink = SelectedRecordsSink(path=str(held / "kept"), source=files)
        DatasetProcessor(stream=Stream(source=IdentifiedSource(source=files)), sink=sink, workers=1).run()
        file = held / "kept" / SELECTED_FILE
        said = file.read_text()
        assert str(held) in said
        file.write_text(said.replace(str(held), "${here:..}"))
        held.rename(tmp_path / "moved")
        read = SelectedRecordsSource(folder=str(tmp_path / "moved" / "kept"))
        assert _names(list(read)) == ["a.txt", "b.txt"]

    def test_ids_under_a_named_root_read_back_as_written(
        self, files: FilesSource, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An id names its root by its VARIABLE (``$DATA_ROOT#data/b.txt``): reading the folder back keeps the id as
        it was written — the variable is the id's word, never a setting to fill in."""
        monkeypatch.setenv("DATA_ROOT", str(tmp_path))
        folder = tmp_path / "kept"
        DatasetProcessor(stream=_kept(files), sink=SelectedRecordsSink(path=str(folder), source=files), workers=1).run()
        written = yaml.safe_load((folder / SELECTED_FILE).read_text())["ids"]
        assert written == ["$DATA_ROOT#data/b.txt", "$DATA_ROOT#data/c.txt"]
        read = SelectedRecordsSource(folder=str(folder))
        assert record_ids(read) == written and _names(list(read)) == ["b.txt", "c.txt"]

    def test_a_stop_writes_the_ids_of_the_records_it_reached(self, files: FilesSource, tmp_path: Path) -> None:
        folder = tmp_path / "kept"
        DatasetProcessor(stream=_kept(files), sink=SelectedRecordsSink(path=str(folder), source=files), stop=1).run()
        assert yaml.safe_load((folder / SELECTED_FILE).read_text())["ids"] == record_ids(files)[1:2]

    def test_a_run_again_replaces_the_ids(self, files: FilesSource, tmp_path: Path) -> None:
        folder = tmp_path / "kept"
        DatasetProcessor(stream=_kept(files), sink=SelectedRecordsSink(path=str(folder), source=files)).run()
        everything = Stream(source=IdentifiedSource(source=files))
        DatasetProcessor(stream=everything, sink=SelectedRecordsSink(path=str(folder), source=files)).run()
        assert _names(list(SelectedRecordsSource(folder=str(folder)))) == ["a.txt", "b.txt", "c.txt", "d.txt"]


@confluid.configurable(category="source")
class Halves:
    """Two records of each of ``source``'s, named by the record they were cut from."""

    def __init__(self, source: Any = None) -> None:
        self.source = source

    def __len__(self) -> int:
        return 2 * len(self.source)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {**self.source[index // 2], "half": index % 2}

    def record_ids(self) -> List[str]:
        return [derived_id(one, half) for one in record_ids(self.source) for half in (0, 1)]


class TestTheRecordsOfACutOverAFilter:
    """The ids are read back as long as the records are there, whatever the filter below the cut would keep now."""

    def _written(self, source: Any, tmp_path: Path, **settings: Any) -> SelectedRecordsSource:
        sink = SelectedRecordsSink(path=str(tmp_path / "kept"), source=source, **settings)
        DatasetProcessor(stream=Stream(source=source), sink=sink, show_progress=False).run()
        return SelectedRecordsSource(folder=str(tmp_path / "kept"))

    def test_a_file_added_moves_the_range_below_the_cut_and_the_records_are_read_all_the_same(
        self, files: FilesSource, tmp_path: Path
    ) -> None:
        read = self._written(Halves(RangeSource(source=files, start=1, stop=3)), tmp_path)
        (tmp_path / "data" / "0.txt").write_text("0")
        assert _names(list(read)) == ["b.txt", "b.txt", "c.txt", "c.txt"]
        assert record_ids(read) == [derived_id(one, half) for one in record_ids(files)[2:4] for half in (0, 1)]

    def test_an_order_below_the_cut_stays_and_the_runs_own_source_is_left_as_it_is(
        self, files: FilesSource, tmp_path: Path
    ) -> None:
        source = Halves(RandomOrderSource(source=RangeSource(source=files, start=1), seed=3))
        before = record_ids(source)
        self._written(source, tmp_path)
        held = yaml.safe_load((tmp_path / "kept" / SELECTED_FILE).read_text())["source"]
        assert "RandomOrderSource" in str(held) and "RangeSource" not in str(held)
        assert record_ids(source) == before and isinstance(source.source.source, RangeSource)


class TestNoRecordIsReadInFull:
    def test_the_run_reads_only_the_ids_the_sink_reads(self, tmp_path: Path) -> None:
        source = CountedReads()
        folder = tmp_path / "kept"
        sink = SelectedRecordsSink(path=str(folder), source=source)
        DatasetProcessor(stream=_kept(source), sink=sink, workers="auto").run()
        assert source.reads == 0, "a sink that reads only the record id is handed the id, no record built"
        assert yaml.safe_load((folder / SELECTED_FILE).read_text())["ids"] == record_ids(source)[1:3]

    def test_a_stream_without_ops_needs_no_identified_source_for_the_ids(self, tmp_path: Path) -> None:
        source = CountedReads()
        folder = tmp_path / "kept"
        stream = Stream(source=RangeSource(source=source, start=1, stop=3))
        DatasetProcessor(stream=stream, sink=SelectedRecordsSink(path=str(folder), source=source)).run()
        assert source.reads == 0
        assert yaml.safe_load((folder / SELECTED_FILE).read_text())["ids"] == record_ids(source)[1:3]

    def test_a_stream_of_filter_steps_alone_needs_none_either(self, tmp_path: Path) -> None:
        source = CountedReads()
        folder = tmp_path / "kept"
        kept = KeepWhere(where={"not": {"entry": "signal", "is": [1]}})
        stream = Stream(source=RangeSource(source=source, start=1, stop=4), ops=[kept])
        DatasetProcessor(stream=stream, sink=SelectedRecordsSink(path=str(folder), source=source)).run()
        assert yaml.safe_load((folder / SELECTED_FILE).read_text())["ids"] == record_ids(source)[2:]

    def test_a_sink_says_the_entries_it_reads_and_a_dataset_sink_reads_whole_records(self) -> None:
        assert SelectedRecordsSink.reads == (RECORD_ID,)
        assert DatasetStorage.reads == ()

    def test_a_stream_with_ops_still_hands_each_record_its_id(self, files: FilesSource, tmp_path: Path) -> None:
        def marked(record: Dict[str, Any]) -> Dict[str, Any]:
            return {**record, "seen": True}

        stream = Stream(source=IdentifiedSource(source=RangeSource(source=files, start=1, stop=3)), ops=[marked])
        folder = tmp_path / "kept"
        DatasetProcessor(stream=stream, sink=SelectedRecordsSink(path=str(folder), source=files), workers=1).run()
        assert yaml.safe_load((folder / SELECTED_FILE).read_text())["ids"] == record_ids(files)[1:3]


class TestWhatCannotBeWrittenOrReadIsRefused:
    def test_a_record_without_its_id_names_the_source_that_gives_it(self, files: FilesSource, tmp_path: Path) -> None:
        sink = SelectedRecordsSink(path=str(tmp_path / "kept"), source=files)
        with pytest.raises(ValueError, match="IdentifiedSource"):
            sink.write({"file": "a.txt"})

    def test_no_folder_and_no_source_are_refused_at_flush(self, files: FilesSource, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="path"):
            SelectedRecordsSink(source=files).flush()
        with pytest.raises(ValueError, match="source"):
            SelectedRecordsSink(path=str(tmp_path / "kept")).flush()

    def test_a_folder_holding_no_ids_is_refused_naming_the_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match=SELECTED_FILE):
            len(SelectedRecordsSource(folder=str(tmp_path)))
        with pytest.raises(ValueError, match="folder"):
            len(SelectedRecordsSource())

    def test_a_folder_holding_no_ids_is_read_by_the_source_named_for_it(
        self, files: FilesSource, tmp_path: Path
    ) -> None:
        """A version is a folder of ids or of records of its own: one source reads either."""
        own = [{"file": "x"}, {"file": "y"}]
        records = SelectedRecordsSource(folder=str(tmp_path / "records"), otherwise=own)
        assert (len(records), records[1], [record["file"] for record in records]) == (2, {"file": "y"}, ["x", "y"])
        assert list(records.project(["file"])) == own
        sink = SelectedRecordsSink(path=str(tmp_path / "ids"), source=files)
        DatasetProcessor(stream=_kept(files), sink=sink).run()
        kept = SelectedRecordsSource(folder=str(tmp_path / "ids"), otherwise=own)
        assert _names(list(kept)) == ["b.txt", "c.txt"]

    def test_an_id_the_source_no_longer_holds_is_refused_when_read(self, files: FilesSource, tmp_path: Path) -> None:
        folder = tmp_path / "kept"
        DatasetProcessor(stream=_kept(files), sink=SelectedRecordsSink(path=str(folder), source=files)).run()
        Path(files.root, "b.txt").unlink()
        with pytest.raises(LookupError, match="b.txt"):
            list(SelectedRecordsSource(folder=str(folder)))


class TestTheSinkAndTheReaderAreFoundByName:
    def test_the_sink_names_its_reader_and_both_are_registered(self) -> None:
        registry = confluid.get_registry()
        assert issubclass(SelectedRecordsSink, DatasetStorage)
        assert SelectedRecordsSink.read_by == f"{SelectedRecordsSource.__module__}.{SelectedRecordsSource.__qualname__}"
        assert registry.get_class("SelectedRecordsSink") is SelectedRecordsSink
        assert registry.get_class("SelectedRecordsSource") is SelectedRecordsSource

    def test_building_either_touches_nothing_on_disk(self, tmp_path: Path) -> None:
        SelectedRecordsSink(path=str(tmp_path / "kept"))
        SelectedRecordsSource(folder=str(tmp_path / "kept"))
        assert not (tmp_path / "kept").exists()

    def test_the_reader_is_a_pick_of_the_source_named(self, files: FilesSource, tmp_path: Path) -> None:
        folder = tmp_path / "kept"
        DatasetProcessor(stream=_kept(files), sink=SelectedRecordsSink(path=str(folder), source=files)).run()
        assert isinstance(SelectedRecordsSource(folder=str(folder)).selected, PickedSource)


class TestTheOrderARunWroteItsRecordsIn:
    """A run that shuffles (a split's part) writes its ids in that order, and they are read back in the source's; a
    run whose order IS its result says ``ordered``, and they are read back as written."""

    def _run(self, files: FilesSource, folder: Path, **settings: Any) -> None:
        stream = Stream(source=RandomOrderSource(source=files, seed=2))
        sink = SelectedRecordsSink(path=str(folder), source=files, **settings)
        DatasetProcessor(stream=stream, sink=sink, workers=1).run()

    def test_ordered_is_written_and_read_back_in_the_order(self, files: FilesSource, tmp_path: Path) -> None:
        self._run(files, tmp_path / "kept", ordered=True)
        written = yaml.safe_load((tmp_path / "kept" / SELECTED_FILE).read_text())
        assert written["ordered"] is True and written["ids"] != record_ids(files)
        assert record_ids(SelectedRecordsSource(folder=str(tmp_path / "kept"))) == written["ids"]

    def test_without_it_the_file_says_nothing_and_the_sources_order_is_kept(
        self, files: FilesSource, tmp_path: Path
    ) -> None:
        self._run(files, tmp_path / "kept")
        written = yaml.safe_load((tmp_path / "kept" / SELECTED_FILE).read_text())
        assert "ordered" not in written and written["ids"] != record_ids(files)
        assert record_ids(SelectedRecordsSource(folder=str(tmp_path / "kept"))) == record_ids(files)


class TestARunInPartsWritesAFileOfIdsPerPart:
    def test_each_part_writes_its_ids_in_a_folder_of_its_name(self, files: FilesSource, tmp_path: Path) -> None:
        folder = tmp_path / "kept"
        for split, start, stop in (("train", 0, 3), ("val", 3, 4)):
            stream = Stream(source=RangeSource(source=files, start=start, stop=stop))
            DatasetProcessor(stream=stream, sink=SelectedRecordsSink(path=str(folder), source=files, split=split)).run()
        assert sorted(path.name for path in folder.iterdir()) == ["train", "val"]
        assert yaml.safe_load((folder / "val" / SELECTED_FILE).read_text())["ids"] == record_ids(files)[3:4]

    def test_the_folder_reads_back_every_part_and_one_when_it_is_named(
        self, files: FilesSource, tmp_path: Path
    ) -> None:
        folder = tmp_path / "kept"
        for split, start, stop in (("val", 3, 4), ("train", 0, 3)):
            stream = Stream(source=RangeSource(source=files, start=start, stop=stop))
            DatasetProcessor(stream=stream, sink=SelectedRecordsSink(path=str(folder), source=files, split=split)).run()
        every = SelectedRecordsSource(folder=str(folder))
        assert len(every) == 4 and _names(list(every)) == ["a.txt", "b.txt", "c.txt", "d.txt"], "the parts by name"
        assert record_ids(every) == record_ids(files)
        assert _names(list(SelectedRecordsSource(folder=str(folder), split="val"))) == ["d.txt"]


class TestItSaysWhatItReads:
    """A run's manifest asks each source what it reads (``dataset_uri``) as the run starts: a version written as the
    records it kept names its own folder, so the run says which version it trained on."""

    def test_it_names_its_folder_without_reading_it(self, tmp_path: Path) -> None:
        source = SelectedRecordsSource(folder=str(tmp_path / "fire-v3"))  # nothing written there yet
        assert source.dataset_uri == (tmp_path / "fire-v3").resolve().as_uri()
        assert dataset_uri(source) == source.dataset_uri

    def test_a_part_of_a_split_is_named_as_the_split(self, tmp_path: Path) -> None:
        source = SelectedRecordsSource(folder=str(tmp_path / "fire-v3"), split="val")
        assert source.dataset_uri == f"{(tmp_path / 'fire-v3').resolve().as_uri()}?split=val"

    def test_a_variable_in_its_folder_is_filled_in(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DATA_ROOT", str(tmp_path))
        named = SelectedRecordsSource(folder="$DATA_ROOT/fire-v3").dataset_uri
        assert named == (tmp_path / "fire-v3").resolve().as_uri()

    def test_with_no_folder_it_names_none(self) -> None:
        assert SelectedRecordsSource().dataset_uri is None


class TestItCarriesTheClassNames:
    """A training saves its class names beside its model; it reads a version through this source."""

    def test_they_are_the_names_of_the_source_the_ids_are_of(self, files: FilesSource, tmp_path: Path) -> None:
        folder = tmp_path / "kept"
        for split, start, stop in (("train", 0, 3), ("val", 3, 4)):
            stream = Stream(source=RangeSource(source=files, start=start, stop=stop))
            DatasetProcessor(stream=stream, sink=SelectedRecordsSink(path=str(folder), source=files, split=split)).run()
        one, every = SelectedRecordsSource(folder=str(folder), split="train"), SelectedRecordsSource(folder=str(folder))
        assert one.class_names == [] == every.class_names, "a source without names gives none"
        for part in (one.selected, *every.selected.sources):
            part.source.class_names = ["cat", "dog"]
        assert one.class_names == ["cat", "dog"] == every.class_names
        assert class_names(Stream(source=one)) == ["cat", "dog"]

    def test_a_folder_of_records_of_its_own_has_its_readers_names(self, files: FilesSource, tmp_path: Path) -> None:
        files.class_names = ["cat", "dog"]  # type: ignore[attr-defined]
        (tmp_path / "own").mkdir()
        assert SelectedRecordsSource(folder=str(tmp_path / "own"), otherwise=files).class_names == ["cat", "dog"]

    def test_with_nothing_to_read_yet_there_are_none(self, tmp_path: Path) -> None:
        assert SelectedRecordsSource().class_names == []
        assert SelectedRecordsSource(folder=str(tmp_path / "later")).class_names == []
