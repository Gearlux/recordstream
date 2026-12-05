"""``DerivedStore`` — what was computed FROM records, kept by record id and by what computed it.

A prediction, an embedding, a score or a thumbnail is computed from a record by some producer — a chain of ops
with its settings and its weights. The store keeps each such value under three names:

* the **producer**, a hash of what computed it (:func:`producer_hash`): another model, another setting or
  another weights file is another producer, so a value is never stale and no file time is compared;
* the **output**'s name (``embedding``, ``predictions``);
* the **record id** (:mod:`recordstream.record_id`).

On disk a producer is a folder, an output a folder inside it (a *table*), and a table an ``index.json`` plus
numbered ``.npz`` shards, each written once and never changed::

    <root>/<producer>/producer.yaml               what the producer is, for a person
    <root>/<producer>/<output>/index.json         {record id: [shard, row]}
    <root>/<producer>/<output>/000000.npz         the values of one flush
    <root>/<producer>/<output>/pending.<…>.bin    one writer's values not yet in a shard, each appended as it is put

A value is on disk the moment it is put: nothing tells a table that a run ended, so a value never waits for a
flush or a close. A pending file is appended to and never rewritten; a flush packs its values into a shard and
removes it. Values go through :mod:`recordstream.io`, so a typed item comes back as its type. One process writes
a table at a time; any number read it.
"""

import hashlib
import io
import json
import os
import re
import shutil
import struct
import uuid
import zipfile
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from confluid import configurable
from loggair import get_logger

from recordstream._compat import is_torch_tensor
from recordstream.exceptions import RecordstreamError
from recordstream.io import EncodedItem, decode_item, encode_item
from recordstream.storage.base import Storage, _tag_json, _untag_json, restore_attrs, split_attrs, to_numpy

logger = get_logger(__name__)

#: The on-disk layout's name, written in every index; another layout is refused, never guessed at.
DERIVED_FORMAT = "derived-v1"

#: How many pending values a table packs into a shard on its own. Each is on disk before that, in a pending file.
FLUSH_EVERY = 256

_INDEX = "index.json"
_PENDING = "pending"
_PRODUCER_FILE = "producer.yaml"
_MISSING: Any = object()


class DerivedStoreError(RecordstreamError, ValueError):
    """A derived store was asked something it cannot answer: a bad name, another layout, an unstorable value."""


def _file_digest(path: Path) -> str:
    digest = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def producer_text(producer: Any) -> str:
    """What ``producer`` is, as text: a string as it is, anything else as the YAML it builds from.

    Classes are written by their importable path and every setting is listed, so a setting left at its default
    and the same value written out read the same.
    """
    if isinstance(producer, str):
        return producer
    from confluid import dump
    from confluid.dumper import is_dumpable_object
    from confluid.fluid import Fluid

    members = producer if isinstance(producer, (list, tuple)) else [producer]
    for member in members:
        if not isinstance(member, Fluid) and not is_dumpable_object(member):
            raise DerivedStoreError(
                f"DerivedStore: a {type(member).__module__}.{type(member).__qualname__} cannot be written as a "
                "document, so two of them with different settings would be kept under one name. Make the class "
                "@configurable (or build it from a config), or name the producer with a text of your own."
            )
    return dump(producer, qualified=True)


def producer_hash(producer: Any, files: Sequence[Union[str, Path]] = ()) -> str:
    """The name a producer's values are kept under: a hash of what it is and of the files it reads.

    Args:
        producer: The ops (one, a list, any configured object) that compute the values, or a text naming them.
        files: Files whose CONTENT decides the values — a model's weights. Each is hashed whole.

    Example::

        producer_hash([Resize(size=224), Embed(model="resnet18")], files=["weights/resnet18.pt"])
    """
    digest = hashlib.blake2b(digest_size=8)
    digest.update(DERIVED_FORMAT.encode())
    digest.update(b"\0")
    digest.update(producer_text(producer).encode())
    for path in files:
        file = Path(os.path.expanduser(os.path.expandvars(str(path))))
        digest.update(b"\0")
        digest.update(file.name.encode())
        digest.update(b"\0")
        digest.update(_file_digest(file).encode())
    return digest.hexdigest()


def named_files(text: str, folder_files: Sequence[str] = ()) -> List[Path]:
    """The files a producer's text names — the files whose content decides its values, a model's weights — in the
    order first written, each once: every word of the text that is a path to a file on this machine (``$VAR`` and
    ``~`` read as the shell reads them), and every word that is a path to a folder holding one of ``folder_files``,
    as that file. Nothing is read: a caller marks or hashes what it is handed (:func:`producer_hash`'s ``files``).

    Args:
        text: What the producer is, as text (:func:`producer_text`, a config's dump).
        folder_files: The files that stand for a folder named in the text, in the order asked — a model package's
            description file; none: a folder names nothing.

    Example::

        named_files(producer_text(ops))                                  # [Path('/runs/run003/best.pth')]
        named_files(text, folder_files=["package.yaml"])                 # a package folder as its package.yaml
    """
    found: Dict[Path, None] = {}
    for word in re.findall(r"[^\s'\"\[\]{},]+", text):
        if "/" not in word and "\\" not in word:
            continue
        try:
            path = Path(os.path.expanduser(os.path.expandvars(word)))
            if path.is_file():
                found[path] = None
            elif path.is_dir():
                found.update(dict.fromkeys(path / name for name in folder_files if (path / name).is_file()))
        except (OSError, ValueError):
            continue
    return list(found)


def _checked_name(name: str, what: str) -> str:
    if not name or name in (".", "..") or any(sep in name for sep in ("/", "\\", "\0")) or name.startswith("."):
        raise DerivedStoreError(f"DerivedStore: {what} {name!r} must be a plain name — no path, no leading dot.")
    return name


def _encode(value: Any) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """One value as ``(meta, arrays)``: the JSON half and the arrays, the arrays named ``p`` and ``a.<attr>``."""
    encoded = encode_item(value)
    plain, attr_arrays = split_attrs(dict(encoded.attrs))
    meta: Dict[str, Any] = {"type": encoded.type_name, "attrs": plain, "arrays": sorted(attr_arrays)}
    arrays = {f"a.{name}": np.asarray(array) for name, array in attr_arrays.items()}
    payload = encoded.payload
    if payload is None:
        meta["payload"] = "none"
    elif isinstance(payload, (np.ndarray, np.generic)) or is_torch_tensor(payload):
        array = np.asarray(to_numpy(payload))
        if array.dtype == object:
            raise DerivedStoreError("DerivedStore: an array of Python objects cannot be kept; keep numbers.")
        meta["payload"] = "array"
        arrays["p"] = array
    else:
        try:
            meta["json"] = json.loads(json.dumps(_tag_json(payload)))
        except TypeError as exc:
            raise DerivedStoreError(
                f"DerivedStore: a {type(payload).__name__} holding {exc} cannot be kept as one value — "
                "keep each array as an output of its own."
            ) from exc
        meta["payload"] = "json"
    return meta, arrays


def _decode(meta: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> Any:
    attrs = restore_attrs(dict(meta["attrs"]), {name: arrays[f"a.{name}"] for name in meta["arrays"]})
    form = meta["payload"]
    payload: Any = None
    if form == "array":
        payload = arrays["p"]
    elif form == "json":
        payload = _untag_json(meta["json"])
    return decode_item(EncodedItem(type_name=meta["type"], payload=payload, attrs=attrs))


def _pending_entry(record_id: str, meta: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> bytes:
    """One value as an entry of a pending file: its length, then the value as a shard of one row would hold it."""
    buffer = io.BytesIO()
    held = {f"v.{name}": array for name, array in arrays.items()}
    np.savez(buffer, meta=np.array(json.dumps({"id": record_id, "meta": meta})), **held)  # type: ignore[arg-type]
    blob = buffer.getvalue()
    return struct.pack("<Q", len(blob)) + blob


def _read_pending(file: Path) -> Dict[str, Any]:
    """``{record id: value}`` of a pending file, in the order put. An entry cut short — the process that wrote
    it died while it did — ends the reading: what was whole before it is kept."""
    found: Dict[str, Any] = {}
    data = file.read_bytes()
    at = 0
    while at + 8 <= len(data):
        (length,) = struct.unpack_from("<Q", data, at)
        blob = data[at + 8 : at + 8 + length]
        if len(blob) < length:
            break
        try:
            with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
                document = json.loads(str(arrays["meta"]))
                own = {name[2:]: arrays[name] for name in arrays.files if name.startswith("v.")}
                found[document["id"]] = _decode(document["meta"], own)
        except (ValueError, OSError, KeyError, zipfile.BadZipFile) as unreadable:
            logger.debug(f"DerivedStore: {file} holds an entry that cannot be read ({unreadable}); the rest is left")
            break
        at += 8 + length
    return found


class DerivedTable:
    """One output of one producer: a value per record id.

    Made by :meth:`DerivedStore.table`. A value put is ON DISK at once: ``put`` appends it to this writer's
    pending file, so it outlives a process that never flushes or closes — nothing tells a table that a run ended —
    and another process reads it. Every :data:`FLUSH_EVERY` values (and on :meth:`flush`) the pending values are
    packed into one shard, with those an earlier writer left pending.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._rows: Optional[Dict[str, List[int]]] = None
        self._pending: Dict[str, Any] = {}
        self._left: Dict[str, Any] = {}  # what other writers left pending, read with the rows
        self._left_files: List[Path] = []
        self._token = uuid.uuid4().hex[:8]
        self._shards: Dict[int, Tuple[List[Dict[str, Any]], Any]] = {}

    def _own_file(self) -> Path:
        """This writer's pending file: one per process and table object, so two writers never share one."""
        return self.folder / f"{_PENDING}.{os.getpid()}.{self._token}.bin"

    @property
    def rows(self) -> Dict[str, List[int]]:
        """``{record id: [shard, row]}`` of what is packed into shards, read once — and with it, once, what other
        writers left pending."""
        if self._rows is None:
            index = self.folder / _INDEX
            if index.is_file():
                document = json.loads(index.read_text())
                if document.get("format") != DERIVED_FORMAT:
                    raise DerivedStoreError(
                        f"DerivedStore: {index} is laid out as {document.get('format')!r}, not {DERIVED_FORMAT!r}. "
                        "Remove the producer's folder to have it computed again."
                    )
                self._rows = {key: list(place) for key, place in document["rows"].items()}
            else:
                self._rows = {}
            own = self._own_file()
            for file in sorted(self.folder.glob(f"{_PENDING}.*.bin")) if self.folder.is_dir() else []:
                if file != own:
                    self._left.update(_read_pending(file))
                    self._left_files.append(file)
        return self._rows

    def __len__(self) -> int:
        return len(self.ids())

    def __contains__(self, record_id: object) -> bool:
        return record_id in self._pending or record_id in self.rows or record_id in self._left

    def ids(self) -> List[str]:
        """Every record id that has a value: the packed ones first, then the pending ones, each in the order it
        was put."""
        found = dict.fromkeys(self.rows)
        found.update(dict.fromkeys(self._left))
        found.update(dict.fromkeys(self._pending))
        return list(found)

    def missing(self, record_ids: Iterable[str]) -> List[str]:
        """The ids of ``record_ids`` that have no value yet, in their order."""
        return [record_id for record_id in record_ids if record_id not in self]

    def put(self, record_id: str, value: Any) -> None:
        """Keep ``value`` for ``record_id``, on disk at once; a value already kept for it is replaced."""
        if not isinstance(record_id, str) or not record_id:
            raise DerivedStoreError(f"DerivedStore: a record id is a non-empty text, not {record_id!r}.")
        meta, arrays = _encode(value)  # an unstorable value is refused where it is put
        self.rows  # read once what is packed and what earlier writers left pending: they are packed with this one's
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self._own_file(), "ab") as pending:
            pending.write(_pending_entry(record_id, meta, arrays))
        self._pending[record_id] = value
        self._left.pop(record_id, None)  # this value is the later one
        if len(self._pending) + len(self._left) >= FLUSH_EVERY:
            self.flush()

    def get(self, record_id: str, default: Any = _MISSING) -> Any:
        """The value kept for ``record_id``; ``default`` when there is none (a ``KeyError`` without one)."""
        if record_id in self._pending:
            return self._pending[record_id]
        place = self.rows.get(record_id)
        if record_id in self._left:
            return self._left[record_id]
        if place is None:
            if default is _MISSING:
                raise KeyError(record_id)
            return default
        metas, arrays = self._shard(place[0])
        prefix = f"{place[1]}."
        own = {name[len(prefix) :]: arrays[name] for name in arrays.files if name.startswith(prefix)}
        return _decode(metas[place[1]], own)

    def column(self, record_ids: Sequence[str]) -> List[Any]:
        """The values of ``record_ids``, in their order. Every id must have one (ask :meth:`missing` first)."""
        return [self.get(record_id) for record_id in record_ids]

    def array(self, record_ids: Sequence[str]) -> np.ndarray:
        """The values of ``record_ids`` stacked into one array, row ``i`` the value of ``record_ids[i]``."""
        return np.stack([np.asarray(value) for value in self.column(record_ids)])

    def _shard(self, number: int) -> Tuple[List[Dict[str, Any]], Any]:
        held = self._shards.get(number)
        if held is None:
            arrays = np.load(self.folder / f"{number:06d}.npz", allow_pickle=False)
            held = (json.loads(str(arrays["meta"])), arrays)
            self._shards[number] = held
        return held

    def flush(self) -> None:
        """Pack the pending values — this writer's, and what earlier writers left — into one new shard, write the
        index naming them, and remove the pending files they were in. A table that put nothing packs nothing."""
        if not self._pending:
            return
        rows = self.rows
        self.folder.mkdir(parents=True, exist_ok=True)
        number = 1 + max((place[0] for place in rows.values()), default=-1)
        packed = {**self._left, **self._pending}
        metas: List[Dict[str, Any]] = []
        arrays: Dict[str, np.ndarray] = {}
        for row, value in enumerate(packed.values()):
            meta, own = _encode(value)
            metas.append(meta)
            arrays.update({f"{row}.{name}": array for name, array in own.items()})
        shard = self.folder / f"{number:06d}.npz"
        partial = self.folder / f"{number:06d}.partial.npz"
        np.savez(partial, meta=np.array(json.dumps(metas)), **arrays)  # type: ignore[arg-type]
        partial.replace(shard)
        for row, record_id in enumerate(packed):
            rows[record_id] = [number, row]
        index = self.folder / _INDEX
        partial_index = self.folder / (_INDEX + ".partial")
        partial_index.write_text(json.dumps({"format": DERIVED_FORMAT, "rows": rows}))
        partial_index.replace(index)
        for file in [self._own_file(), *self._left_files]:  # only once the shard and the index hold them
            file.unlink(missing_ok=True)
        self._pending, self._left, self._left_files = {}, {}, []

    def close(self) -> None:
        """Flush, and let go of the shards read."""
        self.flush()
        for _metas, arrays in self._shards.values():
            arrays.close()
        self._shards = {}


@configurable
class DerivedStore(Storage):
    """Values computed from records, kept under ``root`` by producer, output name and record id.

    One root serves any number of datasets and producers: a record id names its dataset, and a producer is a
    hash of what computed the value (:func:`producer_hash`).

    YAML::

        store: !class:recordstream.storage.derived.DerivedStore
          root: $RUN_DIR/derived

    Args:
        root: The folder everything is kept under. ``~`` and ``$VAR`` are expanded; created on first write.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, root: str = "") -> None:
        # Lazy / zero-arg: store config only; the folder is read and made on first use.
        self.root = str(root)
        self._tables: Dict[Tuple[str, str], DerivedTable] = {}

    @property
    def folder(self) -> Path:
        """``root`` as a path, ``~`` and ``$VAR`` expanded; refused when empty."""
        if not self.root:
            raise DerivedStoreError("DerivedStore: `root` is empty — name the folder the values are kept under.")
        return Path(os.path.expanduser(os.path.expandvars(self.root)))

    def table(self, producer: str, name: str) -> DerivedTable:
        """The table of output ``name`` of ``producer`` (the same object for the same two names)."""
        key = (_checked_name(producer, "producer"), _checked_name(name, "output"))
        if key not in self._tables:
            self._tables[key] = DerivedTable(self.folder / producer / name)
        return self._tables[key]

    def describe(self, producer: str, text: str) -> None:
        """Write what ``producer`` is beside its tables, for a person reading the folder. Written once."""
        file = self.folder / _checked_name(producer, "producer") / _PRODUCER_FILE
        if not file.is_file():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)

    def producers(self) -> List[Dict[str, Any]]:
        """Every producer kept here: ``{producer, outputs: {name: records}, bytes, description}``, by name."""
        folder = self.folder
        if not folder.is_dir():
            return []
        found: List[Dict[str, Any]] = []
        for entry in sorted(path for path in folder.iterdir() if path.is_dir() and not path.name.startswith(".")):
            outputs = {
                table.name: len(self.table(entry.name, table.name))
                for table in sorted(entry.iterdir())
                if table.is_dir() and ((table / _INDEX).is_file() or any(table.glob(f"{_PENDING}.*.bin")))
            }
            description = entry / _PRODUCER_FILE
            found.append(
                {
                    "producer": entry.name,
                    "outputs": outputs,
                    "bytes": sum(file.stat().st_size for file in entry.rglob("*") if file.is_file()),
                    "description": description.read_text() if description.is_file() else "",
                }
            )
        return found

    def remove(self, producer: str) -> None:
        """Delete everything kept for ``producer``. Its values are computed again when next asked for."""
        _checked_name(producer, "producer")
        for key in [key for key in self._tables if key[0] == producer]:
            self._tables.pop(key).close()
        target = self.folder / producer
        if target.is_dir():
            shutil.rmtree(target)
            logger.info(f"DerivedStore: removed producer {producer} from {self.folder}")

    def flush(self) -> None:
        """Write every table's values held in memory."""
        for table in self._tables.values():
            table.flush()

    def close(self) -> None:
        """Flush and close every table."""
        for table in self._tables.values():
            table.close()
        self._tables = {}


__all__ = [
    "DERIVED_FORMAT",
    "FLUSH_EVERY",
    "DerivedStore",
    "DerivedStoreError",
    "DerivedTable",
    "producer_hash",
    "producer_text",
]
