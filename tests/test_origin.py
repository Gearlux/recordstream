"""A written dataset says what it was made from — ``recordstream.origin`` and the processor that writes it."""

from pathlib import Path
from typing import Any, Dict, Optional

import pytest
import yaml

from recordstream import RECORD_ID, SOURCE_ID, SOURCE_PART, SOURCE_PLACE, DatasetProcessor, IdentifiedSource, Stream
from recordstream.origin import contracted, origin_near, read_origin
from recordstream.processing import Workers
from recordstream.record_id import ROOT_VARS, derive
from recordstream.sources import FilesSource
from recordstream.storage.directory import DirectorySink, DirectorySource
from recordstream.storage.hdf5 import HDF5Sink


class Cut:
    """Cuts the first half of every record: a record made of a part of another."""

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return derive(record, "0:1", {"half": 1}, place={"x": (0, 1)})


class Failing:
    def __call__(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        raise RuntimeError("the step broke")


@pytest.fixture(autouse=True)
def one_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ROOT_VARS:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "data"
    (root / "caps").mkdir(parents=True)
    for name in ("a.txt", "b.txt"):
        (root / "caps" / name).write_text(name)
    monkeypatch.setenv("DATA_ROOT", str(root))
    return root


def _run(source: Any, sink: Any, ops: Any = (), workers: Workers = 1) -> DatasetProcessor:
    processor = DatasetProcessor(stream=Stream(source=source, ops=list(ops)), sink=sink, workers=workers)
    processor.show_progress = False
    processor.run()
    return processor


def _files(root: Path) -> IdentifiedSource:
    return IdentifiedSource(source=FilesSource(root=str(root / "caps"), pattern="*.txt"))


class TestTheOriginFile:
    def test_a_folder_dataset_keeps_it_inside_naming_its_source_and_its_config(self, one_root: Path) -> None:
        _run(_files(one_root), DirectorySink(path=str(one_root / "B")))
        origin = read_origin(one_root / "B")
        assert origin is not None
        assert {key: origin[key] for key in ("from", "ids", "config", "status", "records")} == {
            "from": "$DATA_ROOT#caps",
            "ids": "keys",
            "config": "origin.config.yaml",
            "status": "done",
            "records": 2,
        }
        assert sorted(path.name for path in (one_root / "B").iterdir()) == [
            "000000",
            "000001",
            "origin.config.yaml",
            "origin.yaml",
        ]
        assert len(DirectorySource(path=str(one_root / "B"))) == 2, "the origin files are no records"

    def test_the_config_is_the_processors_complete_dump_with_roots_named(self, one_root: Path) -> None:
        _run(_files(one_root), DirectorySink(path=str(one_root / "B")))
        config = (one_root / "B" / "origin.config.yaml").read_text()
        assert "$DATA_ROOT/caps" in config and str(one_root) not in config
        assert "DatasetProcessor" in yaml.safe_load(config)["_target_"]

    def test_a_one_file_dataset_keeps_it_beside(self, one_root: Path) -> None:
        _run(_files(one_root), HDF5Sink(path=str(one_root / "B.h5")))
        assert (one_root / "B.h5.origin.yaml").is_file() and (one_root / "B.h5.origin.config.yaml").is_file()
        assert read_origin(one_root / "B.h5") == read_origin(one_root / "B.h5.origin.yaml")

    def test_a_run_that_fails_says_so(self, one_root: Path) -> None:
        with pytest.raises(RuntimeError, match="the step broke"):
            _run(_files(one_root), DirectorySink(path=str(one_root / "B")), [Failing()])
        assert (read_origin(one_root / "B") or {})["status"] == "failed"

    def test_it_is_found_from_a_file_of_the_dataset(self, one_root: Path) -> None:
        _run(_files(one_root), DirectorySink(path=str(one_root / "B")))
        record_file = one_root / "B" / "000001" / "fields.json"
        assert origin_near(record_file) == one_root / "B" / "origin.yaml"
        assert origin_near(one_root / "caps" / "a.txt") is None

    def test_a_root_is_written_by_its_name(self, one_root: Path) -> None:
        assert contracted(f"path: {one_root}/caps\nother: {one_root}x") == f"path: $DATA_ROOT/caps\nother: {one_root}x"


class TestEachRecordNamesTheRecordItWasMadeOf:
    def test_a_file_dataset_names_each_record_by_its_file(self, one_root: Path) -> None:
        _run(FilesSource(root=str(one_root / "caps"), pattern="*.txt"), DirectorySink(path=str(one_root / "B")))
        written = list(DirectorySource(path=str(one_root / "B")))
        assert [record[SOURCE_ID] for record in written] == ["$DATA_ROOT#caps/a.txt", "$DATA_ROOT#caps/b.txt"]

    @pytest.mark.parametrize("workers", [1, 2])
    def test_a_part_names_its_source_record_the_part_and_where_it_lies(self, one_root: Path, workers: int) -> None:
        _run(_files(one_root), DirectorySink(path=str(one_root / "B")), [Cut()], workers=workers)
        first = DirectorySource(path=str(one_root / "B"))[0]
        assert (first[SOURCE_ID], first[SOURCE_PART], first[SOURCE_PLACE]) == (
            "$DATA_ROOT#caps/a.txt",
            "0:1",
            {"x": [0.0, 1.0]},
        )

    def test_a_dataset_made_of_a_written_one_is_followed_back_one_dataset_at_a_time(self, one_root: Path) -> None:
        _run(_files(one_root), DirectorySink(path=str(one_root / "B")), [Cut()])
        _run(DirectorySource(path=str(one_root / "B")), DirectorySink(path=str(one_root / "C")))
        assert (read_origin(one_root / "C") or {})["from"] == "$DATA_ROOT#B"
        record = DirectorySource(path=str(one_root / "C"))[1]
        assert record[SOURCE_ID] == "$DATA_ROOT#B/000001"
        assert SOURCE_PART not in record and SOURCE_PLACE not in record, "B's own source is not C's"
        assert record[RECORD_ID] == "$DATA_ROOT#caps/b.txt@0:1", "what B wrote of the record is kept as written"

    def test_a_written_folders_records_are_named_by_their_folder(self, one_root: Path) -> None:
        _run(_files(one_root), DirectorySink(path=str(one_root / "B")))
        from recordstream import record_ids

        assert record_ids(DirectorySource(path=str(one_root / "B"))) == ["$DATA_ROOT#B/000000", "$DATA_ROOT#B/000001"]

    def test_a_source_with_no_name_gives_the_id_its_records_carry(self, one_root: Path) -> None:
        class Named:
            def __len__(self) -> int:
                return 2

            def __getitem__(self, index: int) -> Dict[str, Any]:
                if not 0 <= index < 2:
                    raise IndexError(index)
                return {RECORD_ID: f"capture#{index}"}

        _run(Named(), DirectorySink(path=str(one_root / "B")), [Cut()])
        assert DirectorySource(path=str(one_root / "B"))[1][SOURCE_ID] == "capture#1"
