"""``TaggedSource``: a source's records, each carrying its own tags from a tag store — and, asked, only the records that
have (or lack) some tags, picked by id without reading a record.

The known source: three files, ``a/1.txt``, ``a/2.txt`` and ``b.txt``, under one folder.
"""

from pathlib import Path
from typing import Any, Dict, List

import pytest
from confluid import load

from recordstream.projection import project
from recordstream.record_id import ROOT_VARS, box_region, dataset_part, derived_id, record_ids
from recordstream.sources import FilesSource, TaggedSource
from recordstream.storage.tags import TagError, TagStore


@pytest.fixture(autouse=True)
def no_ambient_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ROOT_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def files(tmp_path: Path) -> FilesSource:
    folder = tmp_path / "data"
    (folder / "a").mkdir(parents=True)
    for name in ("a/1.txt", "a/2.txt", "b.txt"):
        (folder / name).write_text("x")
    return FilesSource(root=str(folder), pattern="**/*.txt")


@pytest.fixture
def store(tmp_path: Path) -> str:
    return str(tmp_path / "tags")


class _Counted:
    """Three records the source names ``a``, ``b`` and ``c``; counts every record read."""

    name = "counted"

    def __init__(self) -> None:
        self.reads = 0

    def record_keys(self) -> List[str]:
        return ["a", "b", "c"]

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if not 0 <= index < 3:
            raise IndexError(index)
        self.reads += 1
        return {"value": index}


class _Placed:
    """Three records named only by their place."""

    name = "placed"

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {"value": index}


class TestEachRecordCarriesItsTags:
    def test_a_tagged_record_has_its_tags_and_the_others_none(self, files: FilesSource, store: str) -> None:
        listed = record_ids(files)
        TagStore(folder=store).add(listed[0], ["hard", "ambiguous"])
        tagged = TaggedSource(source=files, store=store)
        records = list(tagged)
        assert [record["tags"] for record in records] == [["hard", "ambiguous"], [], []]
        assert [{k: v for k, v in record.items() if k != "tags"} for record in records] == list(files)
        assert tagged[2] == {**files[2], "tags": []}

    def test_the_records_keep_their_ids_and_their_dataset(self, files: FilesSource, store: str) -> None:
        tagged = TaggedSource(source=files, store=store)
        assert record_ids(tagged) == record_ids(files)

    def test_the_entry_is_named_by_key(self, files: FilesSource, store: str) -> None:
        TagStore(folder=store).add(record_ids(files)[1], "hard")
        assert [record["marks"] for record in TaggedSource(source=files, store=store, key="marks")] == [
            [],
            ["hard"],
            [],
        ]

    def test_a_part_or_a_dataset_tagged_tags_no_record(self, files: FilesSource, store: str) -> None:
        listed = record_ids(files)
        TagStore(folder=store).add([derived_id(listed[0], box_region("target", 0)), dataset_part(files)], "hard")
        assert [record["tags"] for record in TaggedSource(source=files, store=store)] == [[], [], []]

    def test_the_tags_are_read_once_and_again_after_reset(self, files: FilesSource, store: str) -> None:
        tagged = TaggedSource(source=files, store=store)
        assert tagged[0]["tags"] == []
        TagStore(folder=store).add(record_ids(files)[0], "hard")
        assert tagged[0]["tags"] == [], "a source's records do not change while it is read"
        tagged.reset()
        assert tagged[0]["tags"] == ["hard"]

    def test_it_declares_the_entry_it_adds(self, files: FilesSource, store: str) -> None:
        assert "tags" in TaggedSource(source=files, store=store).produces
        source = _Counted()
        source.produces = {"value": "int"}  # type: ignore[attr-defined]
        assert TaggedSource(source=source, store=store).produces == {"value": "int", "tags": "list"}


class TestHavingAndWithoutReadNoRecord:
    @pytest.fixture
    def counted(self, store: str) -> _Counted:
        tags = TagStore(folder=store)
        tags.add(["counted#a", "counted#c"], "hard")
        tags.add("counted#b", "junk")
        return _Counted()

    def test_having_keeps_the_records_that_have_a_tag(self, counted: _Counted, store: str) -> None:
        tagged = TaggedSource(source=counted, store=store, having=["hard"])
        assert len(tagged) == 2 and record_ids(tagged) == ["counted#a", "counted#c"]
        assert counted.reads == 0, "the records are picked by id, none read"
        assert [record["value"] for record in tagged] == [0, 2] and tagged[1] == {"value": 2, "tags": ["hard"]}

    def test_having_several_tags_keeps_a_record_that_has_any_of_them(self, counted: _Counted, store: str) -> None:
        assert len(TaggedSource(source=counted, store=store, having=["hard", "junk"])) == 3

    def test_without_drops_the_records_that_have_a_tag(self, counted: _Counted, store: str) -> None:
        tagged = TaggedSource(source=counted, store=store, without=["junk"])
        assert record_ids(tagged) == ["counted#a", "counted#c"] and counted.reads == 0

    def test_having_and_without_together(self, counted: _Counted, store: str) -> None:
        TagStore(folder=store).add("counted#c", "junk")
        assert record_ids(TaggedSource(source=counted, store=store, having=["hard"], without=["junk"])) == ["counted#a"]

    def test_a_word_that_is_no_tag_is_refused_on_first_use(self, counted: _Counted, store: str) -> None:
        tagged = TaggedSource(source=counted, store=store, having=["Hard"])
        with pytest.raises(TagError, match="'Hard'"):
            len(tagged)


class TestAProjectionOfTheTagsReadsNoRecord:
    def test_the_tags_alone_come_from_the_store(self, store: str) -> None:
        TagStore(folder=store).add("counted#b", "hard")
        source = _Counted()
        assert list(project(TaggedSource(source=source, store=store), ["tags"])) == [
            {"tags": []},
            {"tags": ["hard"]},
            {"tags": []},
        ]
        assert source.reads == 0

    def test_the_other_entries_come_through_the_sources_walk(self, store: str) -> None:
        TagStore(folder=store).add("counted#b", "hard")
        tagged = TaggedSource(source=_Counted(), store=store, having=["hard"])
        assert list(project(tagged, ["value", "tags"])) == [{"value": 1, "tags": ["hard"]}]


class TestRecordsNamedByTheirPlaceAreRefused:
    def test_it_builds_and_refuses_on_first_use_naming_the_dataset(self, store: str) -> None:
        tagged = TaggedSource(source=_Placed(), store=store)
        with pytest.raises(TagError, match="by their place \\('placed#0'"):
            len(tagged)

    def test_a_missing_store_is_refused_on_first_use(self, files: FilesSource) -> None:
        with pytest.raises(TagError, match="folder"):
            list(TaggedSource(source=files))

    def test_a_missing_source_is_refused_on_first_use(self, store: str) -> None:
        with pytest.raises(TypeError, match="TaggedSource requires a source"):
            len(TaggedSource(store=store))


class TestItBuildsFromYaml:
    def test_the_same_records_after_loading(self, files: FilesSource, store: str) -> None:
        TagStore(folder=store).add(record_ids(files)[2], "hard")
        document = f"""
        source: !class:recordstream.sources.tagged.TaggedSource
          store: {store}
          without: [hard]
          source: !class:recordstream.sources.files.FilesSource
            root: {files.root}
            pattern: "**/*.txt"
        """
        loaded = load(document)["source"]
        assert list(loaded) == [{**record, "tags": []} for record in list(files)[:2]]
