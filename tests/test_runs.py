"""A run names itself (``recordstream.runs``): its manifest beside what a sink wrote, and the step a sink adds."""

import hashlib
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List

import pytest
from confluid import load

from recordstream import LINEAGE, RECORD_ID, Lineage, Stream, derive, lineage_of
from recordstream.processing import DatasetProcessor
from recordstream.record_id import ROOT_VARS
from recordstream.runs import (
    MANIFESTS,
    RUN_VARIABLE,
    contracted,
    current_run,
    current_run_id,
    manifest_near,
    manifests_in,
    run_environment,
    started,
)
from recordstream.storage.directory import DirectorySink, DirectorySource
from recordstream.storage.hdf5 import HDF5Sink, HDF5Source
from recordstream.storage.zarr import ZarrGroupSink, ZarrGroupSource
from recordstream.workflow import RunConfig


@pytest.fixture(autouse=True)
def no_ambient_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUN_VARIABLE, raising=False)
    for name in ROOT_VARS:
        monkeypatch.delenv(name, raising=False)


class Records:
    """Three records named ``d#0`` … ``d#2`` (``named=False``: no id at all)."""

    def __init__(self, named: bool = True) -> None:
        self.named = named

    def __len__(self) -> int:
        return 3

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return (self[index] for index in range(3))

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if not 0 <= index < 3:
            raise IndexError(index)
        record: Dict[str, Any] = {"value": float(index)}
        if self.named:
            record[RECORD_ID] = f"d#{index}"
        return record


class Cut:
    """Makes the half of a record: a record made from another."""

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return derive(record, "half", {"value": record["value"] / 2}, by=self)


class Broken:
    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError("the op is broken")


SINKS: Dict[str, Callable[[Path], Any]] = {
    "directory": lambda folder: DirectorySink(path=folder / "out"),
    "hdf5": lambda folder: HDF5Sink(path=folder / "out.h5"),
    "zarr": lambda folder: ZarrGroupSink(path=folder / "out.zarr"),
}
SOURCES: Dict[str, Callable[[Path], Any]] = {
    "directory": lambda folder: DirectorySource(path=folder / "out"),
    "hdf5": lambda folder: HDF5Source(path=folder / "out.h5"),
    "zarr": lambda folder: ZarrGroupSource(path=folder / "out.zarr"),
}


def _process(folder: Path, kind: str = "directory", ops: Any = None, source: Any = None, workers: int = 1) -> Any:
    sink = SINKS[kind](folder)
    stream = Stream(source=Records() if source is None else source, ops=[Cut()] if ops is None else ops)
    DatasetProcessor(stream=stream, sink=sink, workers=workers).run()
    return sink


def _read(folder: Path, kind: str = "directory") -> List[Dict[str, Any]]:
    with SOURCES[kind](folder) as source:
        return list(source)


class TestARunIsKnownWhileItLasts:
    def test_where_it_was_started_and_to_the_processes_it_starts(self) -> None:
        assert current_run() is None and run_environment() == {}
        with started(config="graph.yaml", settings=["a=1"]) as run:
            assert current_run() is run and current_run_id() == run.id
            assert run_environment() == {RUN_VARIABLE: run.id}
            assert RUN_VARIABLE not in os.environ  # the running process's environment is never changed
            assert (run.config, run.settings, run.within) == ("graph.yaml", ("a=1",), None)
        assert current_run() is None and current_run_id() is None

    def test_two_runs_at_once_in_two_threads_each_know_their_own(self) -> None:
        both = threading.Barrier(2)
        seen: Dict[str, Any] = {}

        def job(name: str) -> None:
            with started(config=name) as run:
                both.wait(timeout=10)  # each is inside its run while the other is
                seen[name] = (run.id, current_run_id(), derive({RECORD_ID: "d#0"}, "half")[LINEAGE].steps[-1].run)

        threads = [threading.Thread(target=job, args=(name,)) for name in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert all(own == named == stamped for own, named, stamped in seen.values())
        assert seen["a"][0] != seen["b"][0]

    def test_a_run_started_within_another_names_it(self) -> None:
        with started() as outer:
            with started() as inner:
                assert inner.within == outer.id and inner.id != outer.id
            assert current_run() is outer

    def test_a_run_started_by_another_process_is_named_as_the_one_it_ran_within(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(RUN_VARIABLE, "parent")
        with started() as run:
            assert run.within == "parent"
        assert os.environ[RUN_VARIABLE] == "parent"
        assert current_run_id() == "parent"  # outside a run of its own, a step names the run that started the process

    def test_a_record_made_in_a_run_names_it(self) -> None:
        with started() as run:
            made = derive({RECORD_ID: "d#0"}, "half")
        assert made[LINEAGE].steps[-1].run == run.id
        assert derive({RECORD_ID: "d#0"}, "half")[LINEAGE].steps[-1].run is None


@pytest.mark.parametrize("kind", sorted(SINKS))
class TestASinkKeepsTheRun:
    def test_its_manifest_lies_beside_what_it_wrote(self, tmp_path: Path, kind: str) -> None:
        _process(tmp_path, kind)
        (manifest,) = manifests_in(tmp_path)
        assert manifest["status"] == "done" and manifest["records"] == 3
        assert manifest["config"] is None and manifest["settings"] == []
        assert "recordstream" in manifest["packages"]

    def test_each_record_it_wrote_says_it_was_written_in_that_run(self, tmp_path: Path, kind: str) -> None:
        _process(tmp_path, kind)
        (manifest,) = manifests_in(tmp_path)
        records = _read(tmp_path, kind)
        assert len(records) == 3
        cut, written = records[1][LINEAGE].steps
        assert cut.made == "d#1@half" and cut.run == manifest["run"] and cut.by == f"{__name__}.Cut"
        assert written.parents == ("d#1@half",) and written.run == manifest["run"]
        assert written.by == f"{type(SINKS[kind](tmp_path)).__module__}.{type(SINKS[kind](tmp_path)).__name__}"
        assert written.made == ""  # the record that holds the trail: named by whoever reads it

    def test_a_listed_record_is_written_with_one_step(self, tmp_path: Path, kind: str) -> None:
        _process(tmp_path, kind, ops=[])
        (written,) = _read(tmp_path, kind)[0][LINEAGE].steps
        assert written.parents == ("d#0",)


def test_the_folder_a_directory_sink_writes_holds_its_records_alone(tmp_path: Path) -> None:
    _process(tmp_path)
    assert sorted(one.name for one in (tmp_path / "out").iterdir()) == ["000000", "000001", "000002"]


class TestTheTrailOfARecordWritten:
    def test_a_record_without_an_id_is_written_without_one(self, tmp_path: Path) -> None:
        _process(tmp_path, ops=[], source=Records(named=False))
        assert all(LINEAGE not in record for record in _read(tmp_path))

    def test_read_back_it_is_named_by_the_record_that_holds_it(self, tmp_path: Path) -> None:
        _process(tmp_path)
        record = _read(tmp_path)[0]
        assert [step.made for step in lineage_of(record).steps] == ["d#0@half", record[RECORD_ID]]
        assert lineage_of({RECORD_ID: "d#9"}) == Lineage()

    def test_it_goes_on_in_the_next_run_from_the_records_it_began_as(self, tmp_path: Path) -> None:
        _process(tmp_path)
        again = tmp_path / "again"
        again.mkdir()
        _process(again, source=DirectorySource(path=tmp_path / "out"))
        trail = _read(again)[0][LINEAGE]
        assert trail.roots == ("d#0",)
        assert len({step.run for step in trail.steps}) == 2  # two runs, each named on its own steps
        assert len(manifests_in(again)) == 1  # each folder keeps the runs that wrote what lies in it

    def test_records_made_on_workers_name_the_run(self, tmp_path: Path) -> None:
        _process(tmp_path, workers=2)
        (manifest,) = manifests_in(tmp_path)
        assert {record[LINEAGE].steps[0].run for record in _read(tmp_path)} == {manifest["run"]}


def test_a_run_that_fails_says_so_in_its_manifest(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="broken"):
        _process(tmp_path, ops=[Broken()])
    (manifest,) = manifests_in(tmp_path)
    assert manifest["status"] == "failed" and manifest["records"] == 0


GRAPH = """stream: !class:recordstream.core.stream.Stream
  source: !class:recordstream.storage.directory.DirectorySource
    path: "{read}"
sink: !class:recordstream.storage.directory.DirectorySink
  path: "{out}"
runnable: !class:recordstream.processing.DatasetProcessor
  stream: !ref:stream
  sink: !ref:sink
"""


def test_recordstream_run_names_its_config_and_the_keys_typed(tmp_path: Path) -> None:
    _process(tmp_path)
    (tmp_path / "copy.yaml").write_text(GRAPH.format(read=tmp_path / "out", out=tmp_path / "copied"))
    done = subprocess.run(
        [sys.executable, "-P", "-m", "recordstream.cli", "run", "copy.yaml", "--runnable.show_progress", "false"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env={key: value for key, value in os.environ.items() if key != RUN_VARIABLE},
    )
    assert done.returncode == 0, done.stderr
    (manifest,) = [one for one in manifests_in(tmp_path) if one["config"] is not None]
    assert manifest["config"] == str((tmp_path / "copy.yaml").resolve())
    assert manifest["settings"] == ["runnable.show_progress=False"]
    assert manifest["records"] == 3


class TestARunKeepsItsCompleteConfig:
    """Beside its manifest, ``<run>/config.yaml``: every setting of what it ran, defaults included, named with its
    digest in the manifest — and run again, it makes the same."""

    def _copied(self, tmp_path: Path) -> Any:
        """A run copying what another wrote; its manifest, and the folder it lies in (beside ``copy/copied``)."""
        _process(tmp_path / "first")
        source = DirectorySource(path=str(tmp_path / "first" / "out"))
        sink = DirectorySink(path=str(tmp_path / "copy" / "copied"))
        DatasetProcessor(stream=Stream(source=source), sink=sink, workers=1).run()
        (manifest,) = manifests_in(tmp_path / "copy")
        return manifest, tmp_path / "copy" / MANIFESTS

    def test_named_in_the_manifest_with_its_digest(self, tmp_path: Path) -> None:
        manifest, kept = self._copied(tmp_path)
        named = manifest["config_dump"]
        assert named["path"] == f"{manifest['run']}/config.yaml"
        text = (kept / named["path"]).read_text()
        assert named["sha256"] == hashlib.sha256(text.encode()).hexdigest()

    def test_every_setting_defaults_included_and_it_loads_as_what_ran(self, tmp_path: Path) -> None:
        manifest, kept = self._copied(tmp_path)
        text = (kept / manifest["config_dump"]["path"]).read_text()
        assert "workers: 1" in text and "overwrite: false" in text  # a setting nobody wrote, as it ran
        processor = load(text)
        assert isinstance(processor, DatasetProcessor) and isinstance(processor.sink, DirectorySink)
        assert Path(processor.sink.path) == tmp_path / "copy" / "copied"

    def test_a_folder_under_a_named_root_is_written_by_its_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATA_ROOT", str(tmp_path))
        manifest, kept = self._copied(tmp_path)
        text = (kept / manifest["config_dump"]["path"]).read_text()
        assert str(tmp_path) not in text and "path: $DATA_ROOT/copy/copied" in text
        assert Path(load(text).sink.path) == tmp_path / "copy" / "copied", "read back where the same root is set"

    def test_a_run_of_what_does_not_dump_keeps_no_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def refused(*_: Any, **__: Any) -> str:
            raise TypeError("cannot be dumped")

        monkeypatch.setattr("confluid.dump", refused)
        _process(tmp_path)
        (manifest,) = manifests_in(tmp_path)
        assert "config_dump" not in manifest and manifest["status"] == "done"
        assert not list((tmp_path / MANIFESTS).glob("*/config.yaml"))

    def test_the_manifests_of_a_folder_are_its_manifests_alone(self, tmp_path: Path) -> None:
        manifest, kept = self._copied(tmp_path)
        assert list(kept.glob("*/config.yaml")) and [one["run"] for one in manifests_in(kept.parent.parent)] == [
            manifest["run"]
        ]

    def test_recordstream_run_keeps_the_whole_config_it_ran(self, tmp_path: Path) -> None:
        _process(tmp_path / "first")
        (tmp_path / "copy.yaml").write_text(
            GRAPH.format(read=tmp_path / "first" / "out", out=tmp_path / "copy" / "out")
        )
        done = subprocess.run(
            [sys.executable, "-P", "-m", "recordstream.cli", "run", "copy.yaml", "--runnable.show_progress", "false"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
            env={key: value for key, value in os.environ.items() if key != RUN_VARIABLE},
        )
        assert done.returncode == 0, done.stderr
        (manifest,) = manifests_in(tmp_path / "copy")
        whole = load((tmp_path / "copy" / MANIFESTS / manifest["config_dump"]["path"]).read_text())
        processor = whole["runnable"] if isinstance(whole, dict) else whole
        assert processor.show_progress is False, "the key typed on the command line, as it ran"


class TestAPathIsWrittenByItsRoot:
    def test_at_a_folder_boundary_only(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
        text = f"a: {tmp_path}/data/x\nb: '{tmp_path}/data'\nc: {tmp_path}/database/y\n"
        assert contracted(text) == f"a: $DATA_ROOT/x\nb: '$DATA_ROOT'\nc: {tmp_path}/database/y\n"

    def test_by_the_nearer_of_two_roots(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("DATA_ROOT", str(tmp_path))
        monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))
        assert contracted(f"m: {tmp_path}/models/a.pt\n") == "m: $MODEL_ROOT/a.pt\n"


def test_a_run_a_workflow_step_starts_names_the_run_it_ran_within(tmp_path: Path) -> None:
    _process(tmp_path)
    (tmp_path / "copy.yaml").write_text(GRAPH.format(read=tmp_path / "out", out=tmp_path / "copied"))
    with started() as outer:
        RunConfig(config=str(tmp_path / "copy.yaml")).run()
    (manifest,) = [one for one in manifests_in(tmp_path) if one["within"] is not None]
    assert manifest["within"] == outer.id and manifest["run"] != outer.id


class TestTheManifestOfARunNearAFileItWrote:
    def test_found_from_a_record_of_any_sink(self, tmp_path: Path) -> None:
        for kind, written in (("directory", "out/000001/x"), ("hdf5", "out.h5"), ("zarr", "out.zarr/x")):
            folder = tmp_path / kind
            folder.mkdir()
            with started() as run:
                _process(folder, kind)
            found = manifest_near(run.id, folder / written)
            assert found is not None and found["run"] == run.id, kind

    def test_none_for_a_run_not_kept_there_or_further_up_than_asked(self, tmp_path: Path) -> None:
        with started() as run:
            _process(tmp_path)
        assert manifest_near("2026-01-01T000000-abcdef", tmp_path / "out" / "000000" / "x") is None
        assert manifest_near(run.id, tmp_path / "out" / "000000" / "x", levels=1) is None
        assert manifest_near("../../etc", tmp_path / "out" / "000000" / "x") is None
