import json
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterator, List, Optional, Union

import confluid
import numpy as np

from recordstream.io import PLAIN_TYPE, EncodedItem, decode_item, encode_item
from recordstream.items import Record
from recordstream.origin import ORIGIN
from recordstream.storage.base import (
    PLAIN_VALUE,
    TYPED_FORMAT,
    DatasetStorage,
    DataSink,
    DataSource,
    Storage,
    replaced,
    require_record_format,
    restore_attrs,
    split_attrs,
    to_numpy,
)

#: Record-layout filenames inside each per-record directory.
_FIELDS_JSON = "fields.json"
_FIELDS_NPZ = "fields.npz"


# category="sink": surfaced by visual editors as a sink node docking into a DatasetProcessor's sink slot.
@confluid.configurable(category="sink")
class DirectorySink(DatasetStorage, DataSink):
    """
    High-concurrency sink that stores each record in its own directory.
    Perfect for irregular data lengths and massive parallel writing.
    """

    #: What reads a folder this sink wrote back (``DatasetStorage.read_by``).
    read_by = "recordstream.storage.directory.DirectorySource"

    def __init__(self, path: Union[str, Path] = "", overwrite: bool = False, use_npz: bool = True) -> None:
        # Partial / zero-arg: store config only; the directory is created lazily in open().
        self.path = Path(path)
        self.overwrite = overwrite
        self.use_npz = use_npz
        self._counter = 0

    def open(self) -> "DirectorySink":
        if self.overwrite and self.path.exists():
            # In a real app, we'd clear the directory
            pass
        self.path.mkdir(parents=True, exist_ok=True)
        return self

    def write(self, record: Any) -> None:
        """Write a record to its own subdirectory."""
        if not isinstance(record, dict):
            raise TypeError(f"DirectorySink: expected a record dict, got {type(record).__name__}")
        self.open()
        self._write_record(record)

    def origin_path(self) -> Optional[Path]:
        """The origin file of what it writes (``DatasetStorage.origin_path``): inside the folder it writes."""
        return self.path / ORIGIN

    def _write_record(self, record: Record) -> None:
        """One record in the key-group layout: ``fields.json`` + ``fields.npz``.

        ``fields.json`` describes every entry (order, item type, plain attrs — a ``"plain"``
        value's non-array payload rides its ``attrs`` under ``"value"``, JSON-marked when
        structured); ``fields.npz`` carries the array halves — payloads keyed by record key,
        array-valued attrs keyed ``<key>.<attr>``. Every value serializes through the
        :mod:`recordstream.io` codec, so externally-registered item types round-trip with no
        storage edits.
        """
        record_dir = self.path / f"{self._counter:06d}"
        record_dir.mkdir(parents=True, exist_ok=True)

        spec: Dict[str, Any] = {"recordstream_format": TYPED_FORMAT, "fields": []}
        payloads: Dict[str, Any] = {}
        for key, value in record.items():
            encoded = encode_item(value)
            if encoded.type_name == PLAIN_TYPE:
                plain, arrays = split_attrs({PLAIN_VALUE: encoded.payload})
                has_payload = bool(arrays)
                spec["fields"].append(
                    {
                        "key": key,
                        "type": encoded.type_name,
                        "attrs": plain,
                        "array_attrs": [],
                        "has_payload": has_payload,
                    }
                )
                if has_payload:
                    payloads[key] = np.asarray(arrays[PLAIN_VALUE])
                continue
            plain, arrays = split_attrs(encoded.attrs)
            spec["fields"].append(
                {
                    "key": key,
                    "type": encoded.type_name,
                    "attrs": plain,
                    "array_attrs": sorted(arrays),
                    "has_payload": encoded.payload is not None,
                }
            )
            if encoded.payload is not None:
                payloads[key] = np.asarray(to_numpy(encoded.payload))
            for name, attr_value in arrays.items():
                payloads[f"{key}.{name}"] = np.asarray(attr_value)

        with replaced(record_dir / _FIELDS_JSON) as fields:  # both written whole before either replaces its file
            fields.write_text(json.dumps(spec, indent=2))
            if payloads:
                with replaced(record_dir / _FIELDS_NPZ) as arrays_of, arrays_of.open("wb") as file:
                    np.savez(file, **payloads)
        self._counter += 1

    def flush(self) -> None:
        pass  # Filesystem handles immediate writes


@confluid.configurable
class DirectorySource(Storage, DataSource):
    """Read records written by :class:`DirectorySink` (one ``fields.json`` + ``fields.npz`` per record), in order or
    by position.

    The matching source of the sink's record layout (one directory per record, sorted by the
    zero-padded name, so read order matches write order).

    Args:
        path: Root directory written by DirectorySink.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "source"

    def __init__(self, path: Union[str, Path] = "") -> None:
        # Partial / zero-arg: store config only; the directory is scanned lazily on first use.
        self.path = Path(path)
        self._dirs: Optional[List[Path]] = None

    def _record_dirs(self) -> List[Path]:
        """The records' folders as they are now, kept for the reads by position that follow."""
        if not self.path.exists():
            raise FileNotFoundError(f"DirectorySource: {self.path} does not exist")
        self._dirs = sorted(p for p in self.path.iterdir() if p.is_dir() and (p / _FIELDS_JSON).exists())
        return self._dirs

    def __iter__(self) -> Iterator[Record]:
        for record_dir in self._record_dirs():
            yield self._read(record_dir)

    def __len__(self) -> int:
        return len(self._record_dirs())

    def __getitem__(self, index: int) -> Record:
        dirs = self._record_dirs() if self._dirs is None else self._dirs  # one scan, not one per record
        return self._read(dirs[index])  # a list: a negative position counts from the end, one past it raises IndexError

    @property
    def root(self) -> str:
        """The folder it reads: what names its dataset (``record_id.dataset_id``)."""
        return str(self.path)

    def record_keys(self) -> List[str]:
        """Every record's key, its folder's name (``000003``), in record order — one listing (§35)."""
        return [record_dir.name for record_dir in self._record_dirs()]

    def record_ids(self) -> List[str]:
        """Every record's id: ``$NAME#<folder>/<record folder>`` under a named root (§41), else the folder's
        ``file://`` URI and the record folder's name."""
        from recordstream.record_id import dataset_part, rooted_ids

        dirs = self._record_dirs()
        mine = dataset_part(self) + "#"
        return [rooted if rooted is not None else mine + d.name for rooted, d in zip(rooted_ids(dirs), dirs)]

    @staticmethod
    def _read(record_dir: Path) -> Record:
        spec = json.loads((record_dir / _FIELDS_JSON).read_text())
        require_record_format(spec.get("recordstream_format"), "DirectorySource")
        npz_path = record_dir / _FIELDS_NPZ
        payloads = dict(np.load(npz_path, allow_pickle=False)) if npz_path.exists() else {}
        record: Record = {}
        payload: Any
        for entry in spec["fields"]:
            key = entry["key"]
            if entry["type"] == PLAIN_TYPE:
                # A plain value: array payload in the npz, non-array payload restored from the
                # ``value`` attr (see DirectorySink._write_record).
                if entry["has_payload"]:
                    payload = payloads[key]
                else:
                    payload = restore_attrs(dict(entry["attrs"]), {}).get(PLAIN_VALUE)
                record[key] = decode_item(EncodedItem(type_name=PLAIN_TYPE, payload=payload, attrs={}))
                continue
            arrays = {name: payloads[f"{key}.{name}"] for name in entry["array_attrs"]}
            attrs = restore_attrs(dict(entry["attrs"]), arrays)
            payload = payloads[key] if entry["has_payload"] else None
            record[key] = decode_item(EncodedItem(type_name=entry["type"], payload=payload, attrs=attrs))
        return record
