"""A run that writes a dataset IN PLACE: ``CloneFolder`` clones the dataset before the run, the run's source reads the
clone, ``SkipDone`` drops the records whose output the sink already holds, and the sink rewrites only what it makes
(``replaced``) — the source dataset stays as it was.

* :class:`~recordstream.workflow.CloneFolder` clones once (copy-on-write where the file system can, else links or a
  copy), keeps a clone it made of the same source, and refuses anything else at its path;
* :func:`~recordstream.storage.base.replaced` writes a file whole in place of another — a link to the source's file is
  replaced, never written through;
* :class:`~recordstream.ops.sink.SkipDone` asks its check — an object of its own, independent of the sink —
  ``done(record)`` and drops what is done; with no check every record passes.
"""

import json
import resource
import stat
from pathlib import Path
from typing import Any, Dict, Iterator, List

import numpy as np
import pytest
from confluid import flow, load

from recordstream import workflow
from recordstream.core import Stream
from recordstream.items import Record
from recordstream.ops.sink import SkipDone
from recordstream.processing import DatasetProcessor
from recordstream.storage.base import DoneCheck, replaced
from recordstream.storage.directory import DirectorySink, DirectorySource
from recordstream.workflow import CloneFolder, Plan, Sequence, WorkflowError, clone_tree


def _dataset(folder: Path, done: Dict[str, str]) -> Path:
    """A dataset of three ``.txt`` records, ``a`` ``b`` ``c``, and the ``.out`` outputs ``done`` names."""
    folder.mkdir()
    (folder / "nested").mkdir()
    for name in ("a", "b"):
        (folder / f"{name}.txt").write_text(name)
    (folder / "nested" / "c.txt").write_text("c")
    for name, text in done.items():
        (folder / f"{name}.out").write_text(text)
    return folder


def _files(folder: Path) -> Dict[str, str]:
    return {str(path.relative_to(folder)): path.read_text() for path in sorted(folder.rglob("*")) if path.is_file()}


class TextFiles:
    """Record ``i`` is ``{"file": <the i-th .txt under folder>}``, listed on first use; ``built`` lists the stems."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.built: List[str] = []

    def _paths(self) -> List[Path]:
        return sorted(self.folder.rglob("*.txt"))

    def __len__(self) -> int:
        return len(self._paths())

    def __getitem__(self, index: int) -> Record:
        path = self._paths()[index]
        self.built.append(path.stem)
        return {"file": str(path)}

    def __iter__(self) -> Iterator[Record]:
        for index in range(len(self)):
            yield self[index]


def shout(record: Record) -> Record:
    """The step whose output is kept: the file's text in capitals."""
    return {**record, "text": Path(record["file"]).read_text().upper()}


def _out(record: Record) -> Path:
    return Path(record["file"]).with_suffix(".out")


class OutputExists:
    """The done check: a record is done when its ``.out`` is beside its file."""

    def done(self, record: Record) -> bool:
        return _out(record).exists()


class OutputsBeside:
    """A sink writing ``<stem>.out`` beside each record's file — replaced, never written into."""

    def __init__(self) -> None:
        self.written: List[str] = []

    def write(self, record: Record) -> None:
        with replaced(_out(record)) as path:
            path.write_text(record["text"])
        self.written.append(Path(record["file"]).stem)

    def flush(self) -> None:
        return None


@pytest.fixture
def no_clone(monkeypatch: pytest.MonkeyPatch) -> None:
    """A file system that clones no file: ``cp`` is not found, so the fallback is taken."""
    monkeypatch.setattr(workflow.shutil, "which", lambda name: None)


class TestCloneTree:
    def test_a_clone_holds_the_source_as_it_is(self, tmp_path: Path) -> None:
        source = _dataset(tmp_path / "source", {"a": "A"})
        how = clone_tree(source, tmp_path / "clone")
        assert how in ("clone", "symlink")  # copy-on-write where this file system has it
        assert _files(tmp_path / "clone") == _files(source)

    def test_without_copy_on_write_each_file_is_a_link_to_the_sources(self, tmp_path: Path, no_clone: None) -> None:
        source = _dataset(tmp_path / "source", {})
        assert clone_tree(source, tmp_path / "clone") == "symlink"
        clone = tmp_path / "clone"
        assert (clone / "nested").is_dir() and not (clone / "nested").is_symlink()  # its own folders
        assert (clone / "nested" / "c.txt").resolve() == (source / "nested" / "c.txt").resolve()
        assert _files(clone) == _files(source)

    def test_the_copy_fallback_copies_whole(self, tmp_path: Path, no_clone: None) -> None:
        source = _dataset(tmp_path / "source", {})
        assert clone_tree(source, tmp_path / "clone", fallback="copy") == "copy"
        assert not (tmp_path / "clone" / "a.txt").is_symlink()
        assert _files(tmp_path / "clone") == _files(source)

    def test_the_none_fallback_fails_and_leaves_nothing(self, tmp_path: Path, no_clone: None) -> None:
        source = _dataset(tmp_path / "source", {})
        with pytest.raises(WorkflowError, match="the fallback is none"):
            clone_tree(source, tmp_path / "clone", fallback="none")
        assert not (tmp_path / "clone").exists()


class TestCloneFolder:
    def test_it_clones_once_and_says_of_what(self, tmp_path: Path) -> None:
        source = _dataset(tmp_path / "source", {})
        step = CloneFolder(source=str(source), path=str(tmp_path / "clone"))
        step.run()
        said = json.loads((tmp_path / "clone" / ".cloned").read_text())
        assert said["of"] == str(source.absolute()) and said["how"] in ("clone", "symlink")
        assert not list(tmp_path.glob(".clone.cloning"))

    def test_a_re_run_keeps_the_clone_and_what_was_written_in_it(self, tmp_path: Path) -> None:
        source = _dataset(tmp_path / "source", {})
        step = CloneFolder(source=str(source), path=str(tmp_path / "clone"))
        step.run()
        (tmp_path / "clone" / "a.out").write_text("A")
        assert step.plan().actions == [f"keep {tmp_path / 'clone'}: it is a clone of {source}"]
        step.run()
        assert (tmp_path / "clone" / "a.out").read_text() == "A"

    def test_a_folder_it_did_not_make_is_refused_never_deleted(self, tmp_path: Path) -> None:
        source = _dataset(tmp_path / "source", {})
        (tmp_path / "other").mkdir()
        (tmp_path / "other" / "keep.txt").write_text("mine")
        step = CloneFolder(source=str(source), path=str(tmp_path / "other"))
        with pytest.raises(WorkflowError, match="not a clone this step made"):
            step.run()
        assert (tmp_path / "other" / "keep.txt").read_text() == "mine"
        assert step.plan().checks[0].ok is False

    def test_a_clone_moved_with_its_source_is_still_its_clone(self, tmp_path: Path) -> None:
        (tmp_path / "held" / "out").mkdir(parents=True)
        source = _dataset(tmp_path / "held" / "source", {})
        CloneFolder(source=str(source), path=str(tmp_path / "held" / "out" / "clone")).run()
        (tmp_path / "held" / "out" / "clone" / "a.out").write_text("A")
        (tmp_path / "held").rename(tmp_path / "moved")
        step = CloneFolder(source=str(tmp_path / "moved" / "source"), path=str(tmp_path / "moved" / "out" / "clone"))
        step.run()
        assert (tmp_path / "moved" / "out" / "clone" / "a.out").read_text() == "A"

    def test_a_clone_of_another_source_is_refused(self, tmp_path: Path) -> None:
        first, second = _dataset(tmp_path / "first", {}), _dataset(tmp_path / "second", {})
        CloneFolder(source=str(first), path=str(tmp_path / "clone")).run()
        with pytest.raises(WorkflowError, match=f"a clone of {first.absolute()}"):
            CloneFolder(source=str(second), path=str(tmp_path / "clone")).run()

    def test_a_clone_inside_its_source_is_refused(self, tmp_path: Path) -> None:
        source = _dataset(tmp_path / "source", {})
        with pytest.raises(WorkflowError, match="lie in one another"):
            CloneFolder(source=str(source), path=str(source / "clone")).run()

    def test_a_clone_interrupted_before_it_was_moved_in_is_made_again(self, tmp_path: Path) -> None:
        source = _dataset(tmp_path / "source", {})
        (tmp_path / ".clone.cloning").mkdir()
        (tmp_path / ".clone.cloning" / "half").write_text("")
        CloneFolder(source=str(source), path=str(tmp_path / "clone")).run()
        assert not (tmp_path / ".clone.cloning").exists() and not (tmp_path / "clone" / "half").exists()

    def test_a_plan_changes_nothing(self, tmp_path: Path) -> None:
        source = _dataset(tmp_path / "source", {})
        plan = CloneFolder(source=str(source), path=str(tmp_path / "clone")).plan()
        assert isinstance(plan, Plan) and plan.actions[0].startswith(f"clone {source} (")
        assert not (tmp_path / "clone").exists()

    def test_it_builds_with_no_settings(self) -> None:
        assert CloneFolder().plan().checks[0].ok is False


class TestReplaced:
    def test_replacing_a_linked_file_leaves_the_sources_as_it_was(self, tmp_path: Path, no_clone: None) -> None:
        source = _dataset(tmp_path / "source", {"a": "old"})
        clone_tree(source, tmp_path / "clone")
        with replaced(tmp_path / "clone" / "a.out") as path:
            path.write_text("new")
        assert (tmp_path / "clone" / "a.out").read_text() == "new"
        assert not (tmp_path / "clone" / "a.out").is_symlink()
        assert (source / "a.out").read_text() == "old"

    def test_a_write_that_fails_replaces_nothing(self, tmp_path: Path) -> None:
        (tmp_path / "a.out").write_text("old")
        with pytest.raises(RuntimeError):
            with replaced(tmp_path / "a.out") as path:
                path.write_text("half")
                raise RuntimeError("stopped")
        assert (tmp_path / "a.out").read_text() == "old"
        assert [path.name for path in tmp_path.iterdir()] == ["a.out"]

    def test_the_file_keeps_the_permissions_of_the_one_it_replaces(self, tmp_path: Path, no_clone: None) -> None:
        source = _dataset(tmp_path / "source", {"a": "old"})
        (source / "a.out").chmod(0o640)
        clone_tree(source, tmp_path / "clone")
        with replaced(tmp_path / "clone" / "a.out") as path:
            path.write_text("new")
        assert stat.S_IMODE((tmp_path / "clone" / "a.out").stat().st_mode) == 0o640

    def test_a_new_file_gets_the_permissions_any_file_made_here_gets(self, tmp_path: Path) -> None:
        (tmp_path / "plain").write_text("made as open makes it")
        with replaced(tmp_path / "new.out") as path:
            path.write_text("new")
        assert stat.S_IMODE((tmp_path / "new.out").stat().st_mode) == stat.S_IMODE((tmp_path / "plain").stat().st_mode)


class TestDirectorySinkReplacesItsFiles:
    """A record written over another: each of its files is written whole beside the one there, then replaces it."""

    def _write(self, folder: Path, value: float, size: int) -> None:
        sink = DirectorySink(folder)
        sink.write({"x": np.full(size, value), "name": f"record {value}"})
        sink.close()

    def test_a_record_written_into_a_clone_of_links_leaves_the_source_as_it_was(
        self, tmp_path: Path, no_clone: None
    ) -> None:
        self._write(tmp_path / "source", 1.0, 4)
        files = [path for path in (tmp_path / "source").rglob("*") if path.is_file()]
        before = {path: path.read_bytes() for path in files}
        clone_tree(tmp_path / "source", tmp_path / "clone")
        self._write(tmp_path / "clone", 2.0, 4)
        assert len(files) == 2 and {path: path.read_bytes() for path in files} == before
        [record] = list(DirectorySource(tmp_path / "clone"))
        assert record["name"] == "record 2.0" and list(record["x"]) == [2.0] * 4

    def test_a_write_that_stops_leaves_the_record_that_was_there(self, tmp_path: Path) -> None:
        """Both files of it: the new ``fields.json`` beside the old arrays is no record either."""
        self._write(tmp_path / "data", 1.0, 4)
        before = {path: path.read_bytes() for path in (tmp_path / "data").rglob("*") if path.is_file()}
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (4096, hard))  # a disk that is full: no file grows past it
        try:
            with pytest.raises(OSError):
                self._write(tmp_path / "data", 2.0, 4000)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        assert {path: path.read_bytes() for path in (tmp_path / "data").rglob("*") if path.is_file()} == before


class TestSkipDone:
    def test_a_done_record_is_dropped_and_another_passes(self) -> None:
        class Odd:
            def done(self, record: Record) -> bool:
                return bool(record["index"] % 2)

        step = SkipDone(check=Odd())
        assert [step({"index": index}) for index in range(3)] == [{"index": 0}, None, {"index": 2}]

    def test_a_check_without_done_is_refused(self) -> None:
        with pytest.raises(ValueError, match="has no done"):
            SkipDone(check=object())({"index": 0})

    def test_with_no_check_every_record_passes(self) -> None:
        assert SkipDone()({"index": 0}) == {"index": 0}

    def test_a_check_is_its_own_object_not_the_sink(self) -> None:
        assert isinstance(OutputExists(), DoneCheck) and not isinstance(OutputsBeside(), DoneCheck)


class TestARunInPlace:
    def _run(self, source: Path, clone: Path) -> tuple:
        files, sink = TextFiles(clone), OutputsBeside()
        Sequence(
            steps=[
                CloneFolder(source=str(source), path=str(clone)),
                DatasetProcessor(
                    stream=Stream(files, ops=[SkipDone(check=OutputExists()), shout]), sink=sink, workers=1
                ),  # built here, to count them
            ]
        ).run()
        return files, sink

    @pytest.mark.parametrize("cloning", ["copy-on-write", "links"])
    def test_only_what_is_not_done_is_built_and_the_source_stays(
        self, tmp_path: Path, cloning: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if cloning == "links":
            monkeypatch.setattr(workflow.shutil, "which", lambda name: None)
        source = _dataset(tmp_path / "source", {"a": "A"})
        before = _files(source)
        _, sink = self._run(source, tmp_path / "clone")
        assert sink.written == ["b", "c"]  # a was done in the source already
        assert _files(source) == before
        assert {name: text for name, text in _files(tmp_path / "clone").items() if name.endswith(".out")} == {
            "a.out": "A",
            "b.out": "B",
            "nested/c.out": "C",
        }
        _, sink = self._run(source, tmp_path / "clone")  # a re-run keeps the clone: nothing left to do
        assert sink.written == []


def test_a_graph_holds_the_clone_the_check_and_the_sink_apart(tmp_path: Path) -> None:
    text = f"""
sink: !class:recordstream.storage.directory.DirectorySink {{ path: {tmp_path / "out"} }}
runnable: !class:recordstream.workflow.Sequence
  steps:
    - !class:recordstream.workflow.CloneFolder {{ source: {tmp_path / "source"}, path: {tmp_path / "clone"} }}
    - !class:recordstream.processing.DatasetProcessor
      sink: !ref:sink
      stream: !class:recordstream.core.stream.Stream
        ops:
          - !class:recordstream.ops.sink.SkipDone {{}}
"""
    (tmp_path / "graph.yaml").write_text(text)
    built: Any = flow(load(str(tmp_path / "graph.yaml")))
    processor: Any = built["runnable"].steps[1]
    assert isinstance(processor, DatasetProcessor) and isinstance(processor.sink, DirectorySink)
    stream: Any = processor.stream
    assert isinstance(stream.ops[0], SkipDone) and stream.ops[0].check is None


class TestARunWhoseSourceTheCloneMakes:
    """A source that refuses a folder that is not there yet — ``FilesSource`` — reads a clone a workflow makes first:
    its ``DatasetProcessor`` says ``checked_first: false``, so the workflow checks it when its turn comes."""

    def _steps(self, source: Path, clone: Path, checked_first: bool) -> Sequence:
        from recordstream.sources.files import FilesSource

        return Sequence(
            steps=[
                CloneFolder(source=str(source), path=str(clone)),
                DatasetProcessor(
                    stream=Stream(FilesSource(root=str(clone), pattern="*.txt"), ops=[shout]),
                    sink=OutputsBeside(),
                    workers=1,
                    checked_first=checked_first,
                ),
            ]
        )

    def test_checked_first_the_missing_clone_stops_the_workflow_before_it_starts(self, tmp_path: Path) -> None:
        source = _dataset(tmp_path / "source", {})
        with pytest.raises(Exception, match="not a directory"):
            self._steps(source, tmp_path / "clone", checked_first=True).run()
        assert not (tmp_path / "clone").exists()

    def test_checked_when_its_turn_comes_it_reads_the_clone(self, tmp_path: Path) -> None:
        source = _dataset(tmp_path / "source", {})
        self._steps(source, tmp_path / "clone", checked_first=False).run()
        assert sorted(path.name for path in (tmp_path / "clone").glob("*.out")) == ["a.out", "b.out"]
        assert not list(source.glob("*.out"))
        assert DatasetProcessor().plan().checked_first is True
