import json
import os
import secrets
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Dict,
    Iterator,
    Optional,
    Protocol,
    Self,
    Tuple,
    Union,
    runtime_checkable,
)

import numpy as np

from recordstream._compat import is_torch_tensor
from recordstream.items import Record
from recordstream.record_id import LINEAGE, RECORD_ID, LineageStep, _named, lineage_of
from recordstream.runs import current_run_id

if TYPE_CHECKING:
    from recordstream.runs import Run

#: Root-attribute format tag stamped on stores written in the record key-group layout.
TYPED_FORMAT = "typedrecord-v1"

#: Attr/entry name a ``"plain"``-tagged SCALAR record value is stored under (the array
#: payload of a plain value rides the regular ``data`` slot instead).
PLAIN_VALUE = "value"

#: Prefix marking a JSON-encoded structured attr value (list/tuple/dict/None) in plain attrs.
_JSON_MARK = "__json__:"


def require_record_format(found: Any, where: str) -> None:
    """Raise unless ``found`` is the record-layout tag ``"typedrecord-v1"``.

    There is deliberately NO backward compatibility with pre-record layouts: a store whose
    ``recordstream_format`` tag is missing or different was written before the plain-dict
    record model and must be re-generated with a current sink.
    """
    if found == TYPED_FORMAT:
        return
    detail = "no recordstream_format tag" if found is None else f"recordstream_format={found!r}"
    raise ValueError(
        f"{where}: {detail} — expected {TYPED_FORMAT!r}. Pre-record-model datasets are not "
        "readable/appendable; re-generate them with a current sink."
    )


def to_numpy(data: Any) -> Any:
    """Convert a torch tensor to a numpy array for array-storage backends (HDF5 / Zarr).

    Detaches and moves to CPU first so tensors carrying grad or living on a GPU
    convert cleanly. Non-tensor values pass through unchanged.
    """
    if is_torch_tensor(data):
        return data.detach().cpu().numpy()
    return data


def size_text(size: float) -> str:
    """A byte count as ``du -sh`` writes it (``803B``, ``310.0K``, ``1.2G``) — for a sink's ``planned_changes()``."""
    for unit in ("B", "K", "M", "G"):
        if size < 1024:
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}T"


@runtime_checkable
class DataSource(Protocol):
    """Minimum contract for a RecordStream data source."""

    def __iter__(self) -> Iterator[Record]:
        """Iterate over records in the source."""
        ...

    def __len__(self) -> int:
        """Total number of records available."""
        ...


@runtime_checkable
class DataSink(Protocol):
    """Minimum contract for a RecordStream data sink."""

    def write(self, record: Record) -> None:
        """Write a single record to the sink."""
        ...

    def flush(self) -> None:
        """Ensure all pending writes are committed to storage."""
        ...


@runtime_checkable
class DoneCheck(Protocol):
    """What says whether a record's output is already written — asked by
    :class:`~recordstream.ops.sink.SkipDone` before the record is built. It is its own object, independent of the
    sink that writes the record."""

    def done(self, record: Record) -> bool:
        """Whether ``record``'s output is already written."""
        ...


@contextmanager
def replaced(path: Union[str, Path]) -> Iterator[Path]:
    """A file to write in place of ``path``: the caller writes the path this yields, which then REPLACES ``path``
    whole — never a file opened to change it. In a cloned folder (:class:`~recordstream.workflow.CloneFolder`) the
    file at ``path`` may be a link to the source's, and writing into it would write the source; replacing it
    replaces the link alone. Nothing replaces ``path`` when the block raises.

    The file keeps the permissions of the one it replaces — the file a link points at — and a new one gets those any
    file made here gets (the process's umask), never a temporary file's owner-only ones."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    written = _new_beside(target)
    try:
        yield written
        if target.exists():
            os.chmod(written, stat.S_IMODE(target.stat().st_mode))
        os.replace(written, target)
    finally:
        written.unlink(missing_ok=True)


def _new_beside(target: Path) -> Path:
    """An empty file of a name no other file has, beside ``target``, made as ``open`` makes one (mode 0666 less the
    umask) — ``tempfile.mkstemp`` makes it owner-only."""
    while True:
        name = target.with_name(f".{target.name}.{secrets.token_hex(6)}.writing")
        try:
            os.close(os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
        except FileExistsError:
            continue
        return name


# --------------------------------------------------------------------------------------
# The shared attr wire-format for the record key-group layout (HDF5 attrs / Zarr .zattrs
# / directory JSON all speak it): scalars stay native (queryable), array values become
# separate datasets, and structured values (list/tuple/dict/None) ride a JSON string with
# TUPLE TAGGING so a round-trip preserves tuple-ness (Boxes.canvas == (H, W), not [H, W]).
# --------------------------------------------------------------------------------------
def split_attrs(attrs: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split an encoded value's attrs into ``(plain, arrays)`` for storage.

    ``plain`` holds natively-storable scalars/strings plus JSON-marked structured values;
    ``arrays`` holds ndarray/Tensor attr values (stored as their own datasets).
    """
    plain: Dict[str, Any] = {}
    arrays: Dict[str, Any] = {}
    for key, value in attrs.items():
        if isinstance(value, np.ndarray) or is_torch_tensor(value):
            arrays[key] = to_numpy(value)
        elif isinstance(value, np.generic):
            plain[key] = value.item()
        elif isinstance(value, (bool, int, float, str)):
            plain[key] = value
        else:
            plain[key] = _JSON_MARK + json.dumps(_tag_json(value))
    return plain, arrays


def restore_attrs(plain: Dict[str, Any], arrays: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild an encoded value's attrs dict from :func:`split_attrs`' two halves."""
    attrs: Dict[str, Any] = {}
    for key, value in plain.items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bytes):  # h5py may hand string attrs back as bytes
            value = value.decode("utf-8")
        if isinstance(value, str) and value.startswith(_JSON_MARK):
            attrs[key] = _untag_json(json.loads(value[len(_JSON_MARK) :]))
        else:
            attrs[key] = value
    attrs.update(arrays)
    return attrs


def _tag_json(value: Any) -> Any:
    """JSON-safe view of ``value`` with tuples tagged (``{"__tuple__": [...]}``) so they survive."""
    if isinstance(value, tuple):
        return {"__tuple__": [_tag_json(v) for v in value]}
    if isinstance(value, list):
        return [_tag_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _tag_json(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def _untag_json(value: Any) -> Any:
    """Reverse :func:`_tag_json` (restores tuples)."""
    if isinstance(value, dict):
        if set(value.keys()) == {"__tuple__"}:
            return tuple(_untag_json(v) for v in value["__tuple__"])
        return {k: _untag_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_untag_json(v) for v in value]
    return value


class Storage:
    """Base class for storage backends providing context manager support."""

    def open(self) -> Self:
        return self

    def close(self) -> None:
        pass  # pragma: no cover

    def __enter__(self) -> Self:
        # `Self`, not `Storage`: `with HDF5Sink(...) as sink` must keep the concrete
        # backend type so `sink.write(...)` type-checks at the call site.
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


# What a SINK writes is its type: every sink is one of the five below, so a host offering "a sink that writes this
# dataset" asks ``issubclass(sink, DatasetStorage)`` instead of guessing from a sink's settings. Sources stay a plain
# ``Storage``.


class DatasetStorage(Storage):
    """A sink that writes EVERY record it is given, laid out so a source reads its folder back as a dataset.

    ``DirectorySink`` (a folder per record, read back by ``DirectorySource``), ``HDF5Sink``, ``ZarrGroupSink``,
    ``ZarrBatchSink``. A sink of this type may still need records of one kind — a picture and its class, a signal —
    but it writes every one it is given, each as a record of the dataset.

    The sink KNOWS what reads its folder back and says so in :attr:`read_by`, so a host that is handed a folder a
    sink wrote asks the sink's class instead of a person.
    """

    #: The class a graph builds to read back a folder this sink wrote, by its dotted name: a source
    #: (``recordstream.storage.directory.DirectorySource``), or the format a file source reads it through. ``""``
    #: for a sink that declares none.
    read_by: ClassVar[str] = ""
    #: The only entries this sink reads of a record, ``()`` for the whole record. A run hands a sink that names
    #: some the records walked for those entries alone (:func:`recordstream.projection.project`), so a sink that
    #: writes ids (``SelectedRecordsSink``) builds no record in full.
    reads: ClassVar[Tuple[str, ...]] = ()
    #: The entry this sink reads each record AS READ from — what :class:`~recordstream.ops.structure.KeepAsRead`
    #: keeps — to write only what changed since (:func:`~recordstream.ops.structure.as_read_changes`); ``""`` for a
    #: sink that writes every record whole. A host that runs such a sink puts ``KeepAsRead(entry=as_read)`` before
    #: the steps that change the records.
    as_read: ClassVar[str] = ""

    def run_folder(self) -> Optional[Path]:
        """The folder this sink keeps the manifests of the runs that write it in (:mod:`recordstream.runs`): the
        folder it writes, or the one its file lies in. ``None`` (the default) keeps none."""
        return None

    def keep_run(self, run: "Run", status: str, records: int) -> None:
        """Keep ``run``'s manifest in :meth:`run_folder` — the processor's one question about a run, asked when the
        sink is open, then once the run ended (``done``, ``stopped`` or ``failed``) with the records written.

        Args:
            run: The run writing this sink.
            status: How it stands.
            records: How many records it wrote here.
        """
        folder = self.run_folder()
        if folder is not None:
            run.keep(folder, status, records)

    def as_written(self, record: Record) -> Record:
        """``record`` with one more step on its trail (``lineage``): written by this sink, in the current run.

        A sink that keeps a record's entries calls it on each record it writes. The step's ``made`` is ``""``, the
        record that holds the trail, named by whoever reads it (:func:`~recordstream.record_id.lineage_of`); a
        record without an id is written as it is, since nothing could name what it was.
        """
        name = record.get(RECORD_ID)
        if not isinstance(name, str) or not name:
            return record
        step = LineageStep(made="", parents=(name,), by=_named(self), run=current_run_id())
        return {**record, LINEAGE: lineage_of(record).then(step)}


class AnnotationStorage(Storage):
    """A sink that writes the records' ANNOTATIONS back into the recordings they came from — not the records.

    An annotation tool's save: each record names the file it was read from, and the edited boxes go into that file
    (or into a copy of it). What is read back is the recordings, with their annotations.
    """


class ReportStorage(Storage):
    """A sink that writes ONE SUMMARY of the run — a report, a table, a file of groups — not its records.

    ``GroupsFileSink`` (which records stand for each other, as one JSON file). Nothing reads its output back as the
    dataset that was run.
    """


class FileStorage(Storage):
    """A sink that COPIES the files the records name, not the records themselves.

    ``GroupedFilesSink`` (each record's file copied under a folder per group). What is read back is those files.
    """


class ToolOutputStorage(Storage):
    """A sink that writes what ONE source or tool makes, named and laid out from that producer's own entries.

    It is the end of that producer's graph: a record the producer did not make is refused or written over another.
    """
