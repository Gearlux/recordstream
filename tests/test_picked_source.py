"""``PickedSource``: the records of a source named by their ids — a part of a dataset chosen by name (the records an
app's filter kept, a slice), read as a dataset of its own.

The known source: three files, ``a/1.txt``, ``a/2.txt`` and ``b.txt``, under one folder.
"""

from pathlib import Path
from typing import List

import pytest

from recordstream import Stream
from recordstream.projection import project
from recordstream.record_id import ROOT_VARS, NoSuchRecord, record_ids
from recordstream.sources import FilesSource, PickedSource


@pytest.fixture(autouse=True)
def no_ambient_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ROOT_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def files(tmp_path: Path) -> FilesSource:
    (tmp_path / "a").mkdir()
    for name in ("a/1.txt", "a/2.txt", "b.txt"):
        (tmp_path / name).write_text("x")
    return FilesSource(root=str(tmp_path), pattern="**/*.txt")


def _names(records: List[dict]) -> List[str]:
    return [Path(str(record["file"])).name for record in records]


class TestTheRecordsNamedAreKeptInTheSourcesOrder:
    def test_the_records_their_ids_and_their_count(self, files: FilesSource) -> None:
        listed = record_ids(files)
        picked = PickedSource(source=files, ids=[listed[2], listed[0]])
        assert len(picked) == 2 and picked.indices == [0, 2]
        assert _names(list(picked)) == ["1.txt", "b.txt"] and _names([picked[1]]) == ["b.txt"]
        assert record_ids(picked) == [listed[0], listed[2]], "the same record has the same id through the pick"

    def test_a_walk_of_some_entries_goes_through_the_sources_own(self, files: FilesSource) -> None:
        listed = record_ids(files)
        walked = list(project(PickedSource(source=files, ids=[listed[1]]), ["file"]))
        assert _names(walked) == ["2.txt"]

    def test_a_stream_over_a_pick_runs_its_ops_on_the_picked_records_alone(self, files: FilesSource) -> None:
        listed = record_ids(files)
        stream = Stream(source=PickedSource(source=files, ids=[listed[0]]))
        assert _names(list(stream)) == ["1.txt"]

    def test_an_id_named_twice_is_one_record_and_none_named_is_no_record(self, files: FilesSource) -> None:
        listed = record_ids(files)
        assert len(PickedSource(source=files, ids=[listed[1], listed[1]])) == 1
        assert len(PickedSource(source=files, ids=[])) == 0


class TestTheRecordsNamedInTheOrderTheyAreNamed:
    def test_as_listed_they_come_in_the_lists_order(self, files: FilesSource) -> None:
        listed = record_ids(files)
        picked = PickedSource(source=files, ids=[listed[2], listed[0], listed[2]], as_listed=True)
        assert picked.indices == [2, 0] and _names(list(picked)) == ["b.txt", "1.txt"]
        assert record_ids(picked) == [listed[2], listed[0]]
        assert _names(list(project(picked, ["file"]))) == ["b.txt", "1.txt"]


class TestWhatCannotBePickedIsRefused:
    def test_an_id_the_source_holds_no_record_of_is_named(self, files: FilesSource) -> None:
        listed = record_ids(files)
        picked = PickedSource(source=files, ids=[listed[0], "elsewhere#c.txt", "elsewhere#d.txt"])
        with pytest.raises(NoSuchRecord, match=r"'elsewhere#c.txt' \(and 1 more\).*its ids are like"):
            len(picked)

    def test_it_builds_with_nothing_and_says_what_it_needs_when_read(self) -> None:
        with pytest.raises(TypeError, match="PickedSource requires a source"):
            len(PickedSource())
