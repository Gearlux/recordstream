"""The tag store — ``recordstream.storage.tags``: words said about a dataset, a record or a part, kept beside it."""

import json
import re
from pathlib import Path
from typing import Any, List

import pytest

from recordstream.record_id import box_region, derived_id
from recordstream.storage import tags as tags_module
from recordstream.storage.tags import TagError, TagStore

DATASET = "file:///data/captures"
RECORD = "$DATA_ROOT#captures/a/1.png"
BOX = derived_id(RECORD, box_region("target", 2))


def _lines(folder: Path) -> List[str]:
    return [line for file in sorted(folder.glob("*.jsonl")) for line in file.read_text().splitlines()]


class TestATagIsAWord:
    @pytest.mark.parametrize("word", ["hard", "needs-review", "split:holdout", "v2_clean", "7"])
    def test_a_word_of_lowercase_letters_digits_and_dashes_is_a_tag(self, tmp_path: Path, word: str) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(RECORD, word)
        assert store.tags(RECORD) == [word]

    @pytest.mark.parametrize("word", ["Hard", "two words", "a,b", "", "-lead", "é"])
    def test_anything_else_is_refused_naming_the_word(self, tmp_path: Path, word: str) -> None:
        store = TagStore(folder=str(tmp_path))
        with pytest.raises(TagError, match=re.escape(repr(word))):
            store.add(RECORD, word)
        assert _lines(tmp_path) == []  # nothing of a refused call is written

    def test_an_id_is_a_non_empty_text(self, tmp_path: Path) -> None:
        with pytest.raises(TagError, match="id"):
            TagStore(folder=str(tmp_path)).add("", "hard")


class TestTagsAreAddedAndRemoved:
    def test_a_tag_added_is_read_back_and_a_tag_removed_is_gone(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(RECORD, ["hard", "ambiguous"])
        assert store.tags(RECORD) == ["hard", "ambiguous"]
        store.remove(RECORD, "hard")
        assert store.tags(RECORD) == ["ambiguous"]

    def test_several_ids_are_tagged_in_one_call(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(["d#1", "d#2", "d#3"], "suspect")
        assert store.ids("suspect") == ["d#1", "d#2", "d#3"]
        assert store.tagged() == {"d#1": ["suspect"], "d#2": ["suspect"], "d#3": ["suspect"]}

    def test_an_id_without_tags_has_none(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(RECORD, "hard")
        store.remove(RECORD, "hard")
        assert store.tags(RECORD) == []
        assert store.tags("d#never") == []
        assert store.tagged() == {}

    def test_adding_a_tag_twice_keeps_one_and_writes_one_line(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(RECORD, "hard")
        store.add(RECORD, "hard")
        assert store.tags(RECORD) == ["hard"]
        assert len(_lines(tmp_path)) == 1

    def test_removing_a_tag_never_added_writes_nothing(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.remove(RECORD, "hard")
        assert _lines(tmp_path) == []
        assert not list(tmp_path.glob("*.jsonl"))


class TestEachLevelIsJustAnId:
    def test_a_dataset_a_record_and_its_box_keep_their_own_tags(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(DATASET, "benchmark")
        store.add(RECORD, "hard")
        store.add(BOX, "ambiguous")
        assert store.tags(DATASET) == ["benchmark"]
        assert store.tags(RECORD) == ["hard"]
        assert store.tags(BOX) == ["ambiguous"]

    def test_tagging_a_record_tags_neither_its_box_nor_its_dataset(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(RECORD, "hard")
        assert store.tags(BOX) == []
        assert store.tags(DATASET) == []


class TestEveryChangeIsALineAdded:
    def test_a_change_is_one_line_naming_the_id_the_words_the_time_and_the_writer(self, tmp_path: Path) -> None:
        TagStore(folder=str(tmp_path), by="curaitor").add(["d#1", "d#2"], "suspect")
        lines = [json.loads(line) for line in _lines(tmp_path)]
        assert [(line["id"], line["add"], line["by"]) for line in lines] == [
            ("d#1", ["suspect"], "curaitor"),
            ("d#2", ["suspect"], "curaitor"),
        ]
        assert all(line["at"].endswith("Z") for line in lines)

    def test_a_change_leaves_the_bytes_before_it_as_they_were(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(RECORD, "hard")
        (file,) = tmp_path.glob("*.jsonl")
        before = file.read_bytes()
        store.remove(RECORD, "hard")
        after = file.read_bytes()
        assert after.startswith(before) and len(after) > len(before)


class TestTwoWritersLoseNothing:
    def test_two_stores_on_one_folder_each_add_a_tag_and_a_third_reads_both(self, tmp_path: Path) -> None:
        annotaide = TagStore(folder=str(tmp_path), by="annotaide")
        curaitor = TagStore(folder=str(tmp_path), by="curaitor")
        annotaide.tags(RECORD)  # both have read the folder before either writes
        curaitor.tags(RECORD)
        annotaide.add(RECORD, "hard")
        curaitor.add(RECORD, "suspect")
        assert TagStore(folder=str(tmp_path)).tags(RECORD) == ["hard", "suspect"]


class TestOneFilePerMachine:
    def test_two_machines_write_two_files_and_a_reader_sees_both(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr(tags_module, "_machine", lambda: "alpha")
        TagStore(folder=str(tmp_path)).add(RECORD, "hard")
        monkeypatch.setattr(tags_module, "_machine", lambda: "beta")
        TagStore(folder=str(tmp_path)).add(BOX, "ambiguous")
        assert sorted(file.name for file in tmp_path.glob("*.jsonl")) == ["alpha.jsonl", "beta.jsonl"]
        reader = TagStore(folder=str(tmp_path))
        assert reader.tags(RECORD) == ["hard"] and reader.tags(BOX) == ["ambiguous"]

    def test_the_later_change_wins_whichever_machine_made_it(self, tmp_path: Path, monkeypatch: Any) -> None:
        moments = iter(["2026-12-01T10:00:00.000000Z", "2026-12-01T10:05:00.000000Z"])
        monkeypatch.setattr(tags_module, "_now", lambda: next(moments))
        monkeypatch.setattr(tags_module, "_machine", lambda: "zulu")  # its file sorts LAST, its change is first
        TagStore(folder=str(tmp_path)).add(RECORD, "suspect")
        monkeypatch.setattr(tags_module, "_machine", lambda: "alpha")
        TagStore(folder=str(tmp_path)).remove(RECORD, "suspect")
        assert TagStore(folder=str(tmp_path)).tags(RECORD) == []


class TestAStoreSeesAnotherWritersChange:
    def test_a_tag_another_store_adds_is_in_the_next_read(self, tmp_path: Path) -> None:
        reader = TagStore(folder=str(tmp_path))
        assert reader.tags(RECORD) == []
        TagStore(folder=str(tmp_path)).add(RECORD, "hard")
        assert reader.tags(RECORD) == ["hard"]
        assert reader.ids("hard") == [RECORD]


class TestAnUnfinishedLineIsSkipped:
    def test_a_last_line_without_its_end_is_skipped(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(RECORD, "hard")
        (file,) = tmp_path.glob("*.jsonl")
        with open(file, "a") as handle:
            handle.write('{"at": "2026-12-01T10:00:00.000000Z", "by": "", "id": "d#1", "ad')
        assert TagStore(folder=str(tmp_path)).tags(RECORD) == ["hard"]

    def test_the_next_change_on_that_machine_drops_the_unfinished_line(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(RECORD, "hard")
        (file,) = tmp_path.glob("*.jsonl")
        with open(file, "a") as handle:
            handle.write('{"at": "2026-12-01T10:00:00.000000Z", "id": "d#1", "ad')
        TagStore(folder=str(tmp_path)).add(BOX, "ambiguous")
        assert len(_lines(tmp_path)) == 2
        reader = TagStore(folder=str(tmp_path))
        assert reader.tags(RECORD) == ["hard"] and reader.tags(BOX) == ["ambiguous"]

    def test_a_whole_line_that_cannot_be_read_is_refused_naming_the_file_and_line(self, tmp_path: Path) -> None:
        store = TagStore(folder=str(tmp_path))
        store.add(RECORD, "hard")
        (file,) = tmp_path.glob("*.jsonl")
        with open(file, "a") as handle:
            handle.write("not a change\n")
        with pytest.raises(TagError, match=f"{file.name}:2"):
            TagStore(folder=str(tmp_path)).tags(RECORD)

    def test_a_line_that_neither_adds_nor_removes_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "alpha.jsonl").write_text('{"at": "2026-12-01T10:00:00.000000Z", "id": "d#1"}\n')
        with pytest.raises(TagError, match="alpha.jsonl:1"):
            TagStore(folder=str(tmp_path)).tagged()


class TestNoFolderNoStore:
    def test_a_store_builds_without_a_folder_and_refuses_to_be_used(self) -> None:
        store = TagStore()
        with pytest.raises(TagError, match="folder"):
            store.tags(RECORD)

    def test_a_folder_that_does_not_exist_holds_no_tags_and_is_made_by_a_write(self, tmp_path: Path) -> None:
        folder = tmp_path / "tags"
        store = TagStore(folder=str(folder))
        assert store.tags(RECORD) == [] and store.tagged() == {}
        assert not folder.exists()
        store.add(RECORD, "hard")
        assert folder.is_dir() and store.tags(RECORD) == ["hard"]

    def test_a_folder_is_named_with_its_variables(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setenv("TAGS_HOME", str(tmp_path))
        TagStore(folder="$TAGS_HOME/tags").add(RECORD, "hard")
        assert TagStore(folder=str(tmp_path / "tags")).tags(RECORD) == ["hard"]


class TestAFolderWithAnUnsetVariableIsRefused:
    def test_an_unset_variable_is_named_and_nothing_is_made(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.delenv("TAGS_NOWHERE", raising=False)
        monkeypatch.chdir(tmp_path)
        store = TagStore(folder="$TAGS_NOWHERE/tags")
        with pytest.raises(TagError, match="TAGS_NOWHERE"):
            store.add(RECORD, "hard")
        with pytest.raises(TagError, match="TAGS_NOWHERE"):
            store.tags(RECORD)
        assert list(tmp_path.iterdir()) == [], "no folder named after the variable is made where the program runs"

    def test_the_shared_folder_is_under_the_data_root(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setenv("DATA_ROOT", str(tmp_path))
        TagStore(folder=tags_module.SHARED_FOLDER).add(RECORD, "hard")
        assert (tmp_path / "tags").is_dir()


class TestTheSharedStore:
    """``shared_store(by)``: the one store every program keeps its tags in, kept for the process."""

    def test_it_is_the_shared_folder_and_one_store_per_folder_and_writer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from recordstream.storage.tags import SHARED_FOLDER, shared_store

        monkeypatch.setenv("DATA_ROOT", str(tmp_path / "one"))
        store = shared_store("curaitor")
        assert (store.folder, store.by) == (SHARED_FOLDER, "curaitor")
        assert shared_store("curaitor") is store and shared_store("rederai") is not store
        monkeypatch.setenv("DATA_ROOT", str(tmp_path / "two"))
        assert shared_store("curaitor") is not store, "another DATA_ROOT is another folder"
