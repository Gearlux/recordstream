"""What a sink writes is its TYPE: every sink of this package is exactly one of the five kinds of ``Storage`` in
``storage/base.py`` — a dataset, annotations, a report, files, or one tool's output — so a host that needs "a sink
that writes a dataset" asks ``issubclass(sink, DatasetStorage)``, never a sink's settings."""

import importlib
import inspect
import pkgutil
from pathlib import Path
from typing import Iterator, List

import pytest

import recordstream.storage
from recordstream.storage.base import (
    AnnotationStorage,
    DatasetStorage,
    FileStorage,
    ReportStorage,
    Storage,
    ToolOutputStorage,
)
from recordstream.storage.directory import DirectorySink
from recordstream.storage.grouped_files import GroupedFilesSink, GroupsFileSink
from recordstream.storage.hdf5 import HDF5Sink
from recordstream.storage.zarr import ZarrBatchSink, ZarrGroupSink

KINDS = (DatasetStorage, AnnotationStorage, ReportStorage, FileStorage, ToolOutputStorage)


def registered_sinks() -> Iterator[type]:
    """Every class of ``recordstream.storage`` registered as a sink (``category="sink"``) — new modules included."""
    for module_info in pkgutil.iter_modules(recordstream.storage.__path__, "recordstream.storage."):
        module = importlib.import_module(module_info.name)
        for _name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and getattr(cls, "__confluid_category__", None) == "sink":
                yield cls


def kinds_of(cls: type) -> List[type]:
    return [kind for kind in KINDS if issubclass(cls, kind)]


def test_every_sink_here_is_exactly_one_kind() -> None:
    found = list(registered_sinks())
    assert len(found) >= 6
    assert {cls.__name__: len(kinds_of(cls)) for cls in found} == {cls.__name__: 1 for cls in found}


@pytest.mark.parametrize(
    ("sink", "kind"),
    [
        (DirectorySink, DatasetStorage),
        (HDF5Sink, DatasetStorage),
        (ZarrGroupSink, DatasetStorage),
        (ZarrBatchSink, DatasetStorage),
        (GroupedFilesSink, FileStorage),
        (GroupsFileSink, ReportStorage),
    ],
)
def test_each_sink_is_the_kind_of_what_it_writes(sink: type, kind: type) -> None:
    assert kinds_of(sink) == [kind]


def test_a_kind_is_a_storage_so_a_run_opens_and_closes_it_and_no_kind_is_another() -> None:
    for kind in KINDS:
        assert issubclass(kind, Storage)
        assert [other for other in KINDS if issubclass(kind, other)] == [kind]


def test_a_sink_that_became_a_storage_still_writes_as_before(tmp_path: Path) -> None:
    sink = GroupsFileSink(path=str(tmp_path / "groups.json"))
    with sink as opened:
        assert opened is sink
        sink.write({"group": 1})
        sink.write({"group": 1})
        sink.flush()
    assert (tmp_path / "groups.json").read_text().startswith('{"records": 2')


def test_every_dataset_sink_here_says_what_reads_its_folder_back() -> None:
    """A dataset sink KNOWS its reader: ``read_by`` names a class that is there, so a host handed a folder a sink
    wrote asks the sink's class what reads it instead of a person."""
    found = [cls for cls in registered_sinks() if issubclass(cls, DatasetStorage)]
    assert len(found) >= 4
    for cls in found:
        module, _, name = cls.read_by.rpartition(".")
        assert module and inspect.isclass(getattr(importlib.import_module(module), name)), cls.__name__
    assert DirectorySink.read_by == "recordstream.storage.directory.DirectorySource"
    assert DatasetStorage.read_by == ""  # a sink that declares none names none
