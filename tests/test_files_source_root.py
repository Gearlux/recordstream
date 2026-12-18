"""``FilesSource(root=…, pattern=…)`` — listing a FOLDER instead of passing every path.

The list form serves "someone handed me files"; the folder form serves "review this
directory tree", and the glob pattern IS the scope control: ``*`` a folder's own files,
``*/*`` its immediate subdirectories, ``**/*`` everything below, ``one_dir/*`` a single
named subdirectory. There is deliberately no second knob meaning the same thing.
"""

from pathlib import Path
from typing import List

import pytest

from recordstream.sources.files import FilesSource


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    """root/{a,b}/*.dat plus a stray file and a dotfile at the top, as a real capture tree has."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for name in ("one.dat", "two.dat"):
        (tmp_path / "a" / name).write_text(name)
    (tmp_path / "b" / "three.dat").write_text("three")
    (tmp_path / "b" / "notes.txt").write_text("notes")
    (tmp_path / "top.dat").write_text("top")
    (tmp_path / ".DS_Store").write_bytes(b"\x00")
    (tmp_path / "b" / ".hidden").write_text("hidden")
    return tmp_path


def _names(source: FilesSource) -> List[str]:
    return [Path(source[i]["file"]).name for i in range(len(source))]


class TestTheFolderForm:
    def test_the_default_pattern_lists_the_folder_s_own_files(self, tree: Path) -> None:
        assert _names(FilesSource(root=str(tree), formats=[])) == ["top.dat"]

    def test_one_level_down_lists_every_subdirectory(self, tree: Path) -> None:
        """Sorted by full path, so a/ comes before b/ and the order is stable across runs."""
        source = FilesSource(root=str(tree), pattern="*/*", formats=[])
        assert _names(source) == ["one.dat", "two.dat", "notes.txt", "three.dat"]

    def test_a_named_subdirectory_is_the_one_directory_at_a_time_scope(self, tree: Path) -> None:
        assert _names(FilesSource(root=str(tree), pattern="a/*", formats=[])) == ["one.dat", "two.dat"]

    def test_a_suffix_in_the_pattern_selects_the_file_kind(self, tree: Path) -> None:
        assert _names(FilesSource(root=str(tree), pattern="*/*.dat", formats=[])) == [
            "one.dat",
            "two.dat",
            "three.dat",
        ]

    def test_everything_below_the_root(self, tree: Path) -> None:
        assert len(FilesSource(root=str(tree), pattern="**/*.dat", formats=[])) == 4

    def test_dotfiles_are_never_listed(self, tree: Path) -> None:
        """A folder glob picks up .DS_Store, which is not data and fails to decode."""
        for pattern in ("*", "*/*", "**/*"):
            names = _names(FilesSource(root=str(tree), pattern=pattern, formats=[]))
            assert not any(n.startswith(".") for n in names), pattern

    def test_the_origin_files_a_write_keeps_are_never_listed(self, tree: Path) -> None:
        """A folder a sink wrote holds ``origin.yaml`` and its config (``origin.py``), beside a file
        ``<file>.origin.yaml``: what the write kept of where it came from, never a record."""
        for name in ("origin.yaml", "origin.config.yaml"):
            (tree / "a" / name).write_text("dataset: x")
        for name in ("one.dat.origin.yaml", "one.dat.origin.config.yaml"):
            (tree / "a" / name).write_text("dataset: x")
        (tree / "a" / "my_origin.yaml").write_text("mine")  # a person's own file: listed
        assert _names(FilesSource(root=str(tree), pattern="a/*", formats=[])) == [
            "my_origin.yaml",
            "one.dat",
            "two.dat",
        ]

    def test_an_origin_file_named_in_the_list_is_kept(self, tree: Path) -> None:
        """Only a folder's listing leaves them out: a file handed over by name is served as given."""
        (tree / "origin.yaml").write_text("dataset: x")
        assert _names(FilesSource(files=[str(tree / "origin.yaml")], formats=[])) == ["origin.yaml"]

    def test_directories_matched_by_the_glob_are_not_records(self, tree: Path) -> None:
        assert _names(FilesSource(root=str(tree), pattern="*", formats=[])) == ["top.dat"]

    def test_exclude_still_applies_on_top_of_the_scan(self, tree: Path) -> None:
        source = FilesSource(root=str(tree), pattern="*/*", exclude="*.txt", formats=[])
        assert "notes.txt" not in _names(source)

    def test_the_listing_is_sorted_so_reruns_agree(self, tree: Path) -> None:
        source = FilesSource(root=str(tree), pattern="**/*.dat", formats=[])
        assert [Path(source[i]["file"]).as_posix() for i in range(len(source))] == sorted(
            Path(source[i]["file"]).as_posix() for i in range(len(source))
        )


class TestUserAndEnvironmentPaths:
    def test_an_environment_variable_in_the_root_is_expanded(self, tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_DATA_ROOT", str(tree))
        assert _names(FilesSource(root="$TEST_DATA_ROOT", pattern="a/*", formats=[])) == [
            "one.dat",
            "two.dat",
        ]


class TestWhatItRefuses:
    def test_files_and_root_together_are_refused_at_construction(self, tree: Path) -> None:
        with pytest.raises(ValueError, match="not both"):
            FilesSource(files=[str(tree / "top.dat")], root=str(tree))

    def test_a_root_that_is_not_a_directory_says_so(self, tree: Path) -> None:
        source = FilesSource(root=str(tree / "top.dat"), formats=[])
        with pytest.raises(ValueError, match="is not a directory"):
            len(source)

    def test_a_pattern_matching_nothing_names_the_folder_and_the_pattern(self, tree: Path) -> None:
        """A silent empty listing is the failure that looks like a broken pipeline three ops later."""
        source = FilesSource(root=str(tree), pattern="*.nope", formats=[])
        with pytest.raises(ValueError, match=r"matched no files under"):
            len(source)


class TestTheListFormIsUnchanged:
    def test_an_explicit_list_still_works(self, tree: Path) -> None:
        source = FilesSource(files=[str(tree / "top.dat")], formats=[])
        assert _names(source) == ["top.dat"]

    def test_no_root_and_no_files_is_an_empty_source_as_before(self) -> None:
        assert len(FilesSource(formats=[])) == 0

    def test_the_constructor_does_no_io(self, tmp_path: Path) -> None:
        """Zero-arg / lazy: a root that does not exist is only reported on first use."""
        source = FilesSource(root=str(tmp_path / "not-here-yet"), formats=[])
        with pytest.raises(ValueError, match="is not a directory"):
            len(source)


class TestAFileListAssignedAfterConstruction:
    """A consuming workspace may fill ``files`` on a LIVE source — annotaide does exactly
    this to hand a drag-and-drop to the graph's file source. The constructor never sees it,
    so the conflict has to be caught at read time or the drop silently does nothing."""

    def test_assigning_files_to_a_folder_source_is_refused_at_read_time(self, tree: Path) -> None:
        source = FilesSource(root=str(tree), formats=[])
        assert len(source) == 1  # the folder listing, before anything is assigned
        source.files = [str(tree / "a" / "one.dat")]  # what _fill_files_socket does
        with pytest.raises(ValueError, match="cannot also be given a file list"):
            len(source)

    def test_the_message_names_both_halves_of_the_conflict(self, tree: Path) -> None:
        source = FilesSource(root=str(tree), formats=[])
        source.files = [str(tree / "a" / "one.dat"), str(tree / "a" / "two.dat")]
        with pytest.raises(ValueError, match=r"root=.*2 file\(s\) were assigned"):
            len(source)

    def test_clearing_the_root_lets_the_assigned_list_serve(self, tree: Path) -> None:
        source = FilesSource(root=str(tree), formats=[])
        source.files = [str(tree / "a" / "one.dat")]
        source.root = ""
        assert _names(source) == ["one.dat"]


class TestEveryPathAtOnce:
    """``paths()`` — the files the source serves, from ONE listing; ``source[i]`` scans a root folder per access."""

    def test_it_is_what_the_records_name_in_their_order(self, tree: Path) -> None:
        source = FilesSource(root=str(tree), pattern="**/*")
        assert source.paths() == [record["file"] for record in source]

    def test_a_file_list_answers_its_own_files(self, tmp_path: Path) -> None:
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        a.write_text("a")
        b.write_text("b")
        assert FilesSource(files=[str(b), str(a)]).paths() == [str(b), str(a)]

    def test_a_root_folder_is_scanned_once_for_all_of_them(self, tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = FilesSource(root=str(tree), pattern="**/*")
        scans: List[str] = []
        listed = FilesSource._listed

        def counted(self: FilesSource) -> List[str]:
            scans.append(self.root)
            found: List[str] = listed.fget(self)  # type: ignore[attr-defined]
            return found

        monkeypatch.setattr(FilesSource, "_listed", property(counted))
        assert len(source.paths()) == len(source) and scans == [str(tree), str(tree)], "one scan each"

    def test_a_walk_scans_a_root_folder_once(self, tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = FilesSource(root=str(tree), pattern="**/*")
        scans: List[str] = []
        listed = FilesSource._listed

        def counted(self: FilesSource) -> List[str]:
            scans.append(self.root)
            found: List[str] = listed.fget(self)  # type: ignore[attr-defined]
            return found

        monkeypatch.setattr(FilesSource, "_listed", property(counted))
        walked = [record["file"] for record in source]
        assert len(walked) == 5 and scans == [str(tree)], "one scan for the whole walk, not one per record"

    def test_a_file_added_to_the_folder_is_in_the_next_walk(self, tree: Path) -> None:
        source = FilesSource(root=str(tree), pattern="*")
        before = [record["file"] for record in source]
        (tree / "late.txt").write_text("x")
        assert [record["file"] for record in source] == sorted(before + [str(tree / "late.txt")])

    def test_a_file_added_to_the_folder_is_in_the_next_answer(self, tree: Path) -> None:
        source = FilesSource(root=str(tree), pattern="*")
        before = source.paths()
        (tree / "late.txt").write_text("x")
        assert source.paths() == sorted(before + [str(tree / "late.txt")])


class TestAnExcludeWithASlashMatchesThePath:
    """`exclude` is a name glob — `*.tmp` — unless it holds a slash: then it is matched against the path RELATIVE to
    `root` (fnmatch, so `*` crosses folders), and a whole set of captures is held out by its folder: `*/dvb*/*`. A list
    source has no root, so a slashed glob matches the whole path there. Why: a hold-out fold trains on every set but
    one, and a name glob cannot say which folder a file is in."""

    @pytest.fixture()
    def sets(self, tmp_path: Path) -> Path:
        for folder in (
            "wideband/dvb/train",
            "wideband/dvb_rcs2/train",
            "wideband/lte/train",
            "narrowband/airband/train",
        ):
            (tmp_path / folder).mkdir(parents=True)
            (tmp_path / folder / "rec_0.meta").write_text(folder)
        return tmp_path

    @staticmethod
    def _relative(source: FilesSource, root: Path) -> List[str]:
        return [Path(path).relative_to(root).as_posix() for path in source.paths()]

    def test_a_folder_glob_holds_a_set_out(self, sets: Path) -> None:
        source = FilesSource(root=str(sets), pattern="*/*/train/*.meta", exclude="*/dvb*/*", formats=[])
        assert self._relative(source, sets) == ["narrowband/airband/train/rec_0.meta", "wideband/lte/train/rec_0.meta"]

    def test_a_glob_without_a_slash_still_matches_the_name_alone(self, sets: Path) -> None:
        kept = FilesSource(root=str(sets), pattern="*/*/train/*.meta", exclude="rec_1*", formats=[])
        assert len(kept) == 4
        none = FilesSource(root=str(sets), pattern="*/*/train/*.meta", exclude="rec_0.meta", formats=[])
        assert len(none) == 0

    def test_a_slashed_glob_is_anchored_at_the_root(self, sets: Path) -> None:
        """`dvb/*` names a folder AT the root; the dvb sets are one level down, so nothing is held out — write
        `*/dvb*/*`."""
        source = FilesSource(root=str(sets), pattern="*/*/train/*.meta", exclude="dvb/*", formats=[])
        assert len(source) == 4

    def test_the_list_form_matches_the_whole_path(self, sets: Path) -> None:
        files = sorted(str(p) for p in sets.glob("*/*/train/*.meta"))
        source = FilesSource(files=files, exclude="*/dvb*/*", formats=[])
        assert source.paths() == [f for f in files if "/dvb" not in f]

    def test_a_changed_exclude_re_filters_the_listing(self, sets: Path) -> None:
        source = FilesSource(root=str(sets), pattern="*/*/train/*.meta", exclude="*/dvb*/*", formats=[])
        assert len(source) == 2
        source.exclude = "*/lte/*"
        assert self._relative(source, sets) == [
            "narrowband/airband/train/rec_0.meta",
            "wideband/dvb/train/rec_0.meta",
            "wideband/dvb_rcs2/train/rec_0.meta",
        ]


def test_the_shared_walk_skips_hidden_names_at_any_depth_and_linked_folders(tmp_path: Path) -> None:
    """``glob_files`` is the listing every folder-walking source uses: a hidden folder's files are never listed, a
    linked folder is not walked into."""
    from recordstream.sources.files import glob_files

    root = tmp_path / "root"
    for name in ("a.txt", "deep/b.txt", ".sync/c.txt", "deep/.cache/d.txt", "deep/.DS_Store"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "e.txt").write_text("x")
    (root / "linked").symlink_to(elsewhere, target_is_directory=True)

    listed = [Path(file).relative_to(root).as_posix() for file in glob_files(root, "**/*")]
    assert listed == ["a.txt", "deep/b.txt"]
    assert [Path(file).name for file in glob_files(root, "*")] == ["a.txt"]
