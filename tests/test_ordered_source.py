"""``OrderedSource`` — every record of a source, the ones a file of ids names first and in the file's order."""

import json
from pathlib import Path
from typing import Any, List

import pytest

from recordstream import Stream
from recordstream.projection import class_names, project
from recordstream.record_id import ROOT_VARS, record_ids
from recordstream.sources import FilesSource, OrderedSource


@pytest.fixture(autouse=True)
def no_ambient_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ROOT_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def files(tmp_path: Path) -> FilesSource:
    folder = tmp_path / "data"
    folder.mkdir()
    for name in ("a", "b", "c", "d"):
        (folder / f"{name}.txt").write_text(name)
    return FilesSource(root=str(folder), pattern="*.txt")


def _names(records: Any) -> List[str]:
    return [Path(str(record["file"])).stem for record in records]


def _listed(tmp_path: Path, ids: Any) -> str:
    file = tmp_path / "order.json"
    file.write_text(json.dumps(ids))
    return str(file)


class TestTheOrder:
    def test_the_records_named_come_first_in_the_files_order_then_the_rest_in_the_sources(
        self, files: FilesSource, tmp_path: Path
    ) -> None:
        ids = record_ids(files)
        view = OrderedSource(source=files, file=_listed(tmp_path, [ids[3], ids[1]]))
        assert _names(view) == ["d", "b", "a", "c"] and len(view) == 4
        assert record_ids(view) == [ids[3], ids[1], ids[0], ids[2]]
        assert _names(project(view, ("file",))) == ["d", "b", "a", "c"]
        assert _names(Stream(source=view)) == ["d", "b", "a", "c"]

    def test_an_id_the_source_no_longer_holds_is_passed_over_and_one_named_twice_is_listed_once(
        self, files: FilesSource, tmp_path: Path
    ) -> None:
        ids = record_ids(files)
        view = OrderedSource(source=files, file=_listed(tmp_path, ["elsewhere#x", ids[2], ids[2]]))
        assert _names(view) == ["c", "a", "b", "d"]

    def test_ids_under_a_named_root_are_read_as_written(
        self, files: FilesSource, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATA_ROOT", str(tmp_path))
        view = OrderedSource(source=files, file=_listed(tmp_path, ["$DATA_ROOT#data/c.txt"]))
        assert _names(view) == ["c", "a", "b", "d"]

    def test_the_file_is_read_once_on_first_use(self, files: FilesSource, tmp_path: Path) -> None:
        view = OrderedSource(source=files, file=str(tmp_path / "later.json"))
        (tmp_path / "later.json").write_text(json.dumps([record_ids(files)[1]]))
        assert _names(view)[0] == "b"
        (tmp_path / "later.json").unlink()
        assert _names(view)[0] == "b"

    def test_it_carries_its_sources_class_names(self, files: FilesSource, tmp_path: Path) -> None:
        files.class_names = ["cat"]  # type: ignore[attr-defined]
        assert class_names(OrderedSource(source=files, file=_listed(tmp_path, []))) == ["cat"]


class TestTheRecordsItDoesNotName:
    def test_they_are_left_out_where_that_is_asked(self, files: FilesSource, tmp_path: Path) -> None:
        ids = record_ids(files)
        view = OrderedSource(source=files, file=_listed(tmp_path, [ids[3], "gone#x", ids[1]]), rest="left_out")
        assert _names(view) == ["d", "b"] and len(view) == 2
        assert record_ids(view) == [ids[3], ids[1]]

    def test_anything_but_last_and_left_out_is_refused(self, files: FilesSource, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="'last' or 'left_out'"):
            len(OrderedSource(source=files, file=_listed(tmp_path, []), rest="first"))  # type: ignore[arg-type]


class TestWhatItRefuses:
    @pytest.mark.parametrize("held", [{"ids": []}, "a", [1, 2]])
    def test_a_file_that_is_no_list_of_ids(self, files: FilesSource, tmp_path: Path, held: Any) -> None:
        with pytest.raises(ValueError, match=r"OrderedSource: .*order\.json is no JSON list of record ids"):
            len(OrderedSource(source=files, file=_listed(tmp_path, held)))

    def test_text_that_is_no_json(self, files: FilesSource, tmp_path: Path) -> None:
        (tmp_path / "order.json").write_text("a\nb\n")
        with pytest.raises(ValueError, match=r"OrderedSource: .*order\.json is no JSON list of record ids"):
            len(OrderedSource(source=files, file=str(tmp_path / "order.json")))

    def test_no_file_and_no_source(self, files: FilesSource) -> None:
        with pytest.raises(ValueError, match="OrderedSource: `file` is empty"):
            len(OrderedSource(source=files))
        with pytest.raises(TypeError, match="OrderedSource.source must be an indexable source"):
            len(OrderedSource(file="x.json"))
