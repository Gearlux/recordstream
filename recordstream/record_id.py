"""Record identity — an id a record keeps wherever it is read from.

A record is found by its place in a source, and a place says nothing once the source is split, sliced or
filtered: record 3 of a validation view is not record 3 of the dataset. Anything kept ABOUT a record — a
prediction, an embedding, a score — needs a handle that names the record itself. This module is that handle,
with the same shape as :mod:`recordstream.uri`: a ``Protocol`` (never a base class) and free functions that
walk a source's wrappers.

An id has two parts, ``<dataset>#<key>``:

* **the dataset** — the source's :func:`~recordstream.uri.dataset_uri`; else, for a source that reads a folder
  (``root``), that folder as a ``file://`` URI; else its ``name``; else nothing;
* **the key** — the source's own name for the record (:class:`SupportsRecordKeys`: a file's path under its
  root), or the record's place in the ROOT source when the source has no name for it.

A FILE under a named root is named by the root instead — ``$DATA_ROOT#captures/a/1.png`` (:func:`rooted_id`,
:data:`ROOT_VARS`): the variable that names the root and the file's path under it. Whichever source lists the
file — the folder, a folder inside it, a list of files — and wherever the root is on a machine, the file has that
one id. A file under no set root keeps the id above.

A view (a split, a range, a difference, a filter) keeps the ids of the source it reads: the walk follows
``.source`` through the view's ``indices`` (or ``matches``), so the same record has the same id in every view.
A concatenation gives each member's ids, end to end.

A record made FROM another (one box of an image, one burst of a capture) is named by its parent's id and a
region, :func:`derived_id`, and carries its parent's id beside its own (:func:`derive`). A record a run WRITES names
the record of the source dataset it was made of (:func:`sourced`, :data:`SOURCE_ID`); the dataset itself says what it
was made from in its origin file (:mod:`recordstream.origin`).

Design notes
------------
* **Asking loads no record.** ``record_keys()`` reads a listing or stored settings, never a payload — the
  one-listing answer, as ``FilesSource.paths()`` is.
* **A place is a key of last resort, and says so.** :func:`has_record_keys` tells a consumer whether the ids
  are the source's own names or places. An id that is a place holds while the source's records and their order
  do not change, and no longer.
* **Ops change what the walk can know.** A stream WITH ops may drop or add records, so its records are counted
  as its own; put :class:`~recordstream.sources.IdentifiedSource` under the ops and the id rides in the record.
* **A root is named by its variable, never by its place.** The folder a source happens to read is how the file
  was reached, and a machine's absolute path is where the data lies today; neither is the file. A root is found
  by resolving folders (a link is followed), never by reading a file, and each listed folder is resolved once.
"""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from recordstream.exceptions import RecordstreamError
from recordstream.items import Record
from recordstream.sides import axis_words

#: The entry a record's id is carried under.
RECORD_ID = "record_id"
#: The entry a derived record carries its parent's id under.
PARENT_ID = "parent_id"
#: The entry a record carries what its kept values were made from under (a :class:`MadeFrom`).
MADE_FROM = "made_from"


@dataclass(frozen=True)
class MadeFrom:
    """What the kept values a record carries were made from: the name a keeping step kept them under.

    A keeping step (:class:`~recordstream.ops.derive.Derive`) writes it into every record it hands on, a record made
    from another carries its parent's (:func:`derive`), and a later keeping step adds it to its own name — so a row
    kept from another kept row is computed again when that one's step changes.

    It is an object and no text, so a program that lists a record's entries as its values does not take it for one
    (the way a record's ``frames`` are not one).

    Args:
        name: The name the values are kept under in their store (a ``Derive``'s producer).
    """

    name: str


#: The entry a written record names the record of the source dataset it was made of under (the id that dataset gives
#: it: a file's path under its root, else its place) — written by :class:`~recordstream.processing.DatasetProcessor`.
SOURCE_ID = "source_id"
#: The entry a written record that is a PART of its source record names that part under: what its id adds to the
#: source record's (``regions.2``, ``target.1``).
SOURCE_PART = "source_part"
#: The entry a record cut from another carries where in that record it lies, ``{axis: [low, high]}`` in the other
#: record's own axes (:func:`derive`'s ``place``).
SOURCE_PLACE = "source_place"


def checked_place(place: Mapping[str, Any]) -> Dict[str, List[float]]:
    """``place`` as a record keeps it, ``{axis: [low, high]}``, checked: every axis ``y``, ``x`` or a word a domain
    registered (:func:`~recordstream.sides.register_axis`), every span a finite stretch, low below high.

    Raises:
        ValueError: An axis no one registered, or a span that is no finite stretch, naming it.
    """
    words = axis_words()
    kept: Dict[str, List[float]] = {}
    for word, span in place.items():
        if word not in ("y", "x") and word not in words:
            raise ValueError(
                f"place: {word!r} names no axis of a box — y, x, or a word its domain registered (register_axis)"
            )
        try:
            low, high = (float(value) for value in span)
        except (TypeError, ValueError):
            raise ValueError(f"place: {word!r} must be two numbers, low and high, not {span!r}") from None
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError(f"place: {word!r} must run from a finite low to a higher finite high, not {span!r}")
        kept[str(word)] = [low, high]
    return kept


def sourced(record: Record, source_id: Optional[str]) -> Record:
    """``record`` as a dataset sink writes it: naming the record of the source dataset it was made of
    (:data:`SOURCE_ID`) — ``source_id``, else the id the record carries — and, where its own id is a part of that
    record's (:func:`derive`), the part (:data:`SOURCE_PART`), with where it lies in it (:data:`SOURCE_PLACE`) when it
    was cut from that record itself. What an earlier dataset wrote of its own source is replaced.

    Args:
        record: A record a run made.
        source_id: The id of the source record it was made of, as the source names it; ``None`` when the run cannot
            say (the record's own id is taken).
    """
    own = record.get(RECORD_ID)
    place = record.get(SOURCE_PLACE)
    out = {key: value for key, value in record.items() if key not in (SOURCE_ID, SOURCE_PART, SOURCE_PLACE)}
    named = source_id or (own if isinstance(own, str) and own else None)
    if not named:
        return out
    out[SOURCE_ID] = named
    start = derived_id(named, "")
    if isinstance(own, str) and own.startswith(start) and len(own) > len(start):
        out[SOURCE_PART] = own[len(start) :]
        if place is not None and record.get(PARENT_ID) == named:
            out[SOURCE_PLACE] = place
    return out


#: How many wrappers the walk follows before giving up (a cyclic ``source`` must not hang it).
MAX_WRAPPER_DEPTH = 16

#: Environment variables naming the machine-specific roots a dataset's files hang off. A file under one that is
#: SET is named ``$NAME#<its path under the root>``: the same id on every machine that sets the variable.
ROOT_VARS: Tuple[str, ...] = ("PROJECT_ROOT", "DATA_ROOT", "MODEL_ROOT")


@runtime_checkable
class SupportsRecordKeys(Protocol):
    """A source that has its own name for each record.

    ``record_keys()`` answers one key per record, in record order, from ONE cheap listing: it reads no
    payload. Keys are unique within the source and do not change when records are added or removed around
    them (a file's path under the source's root does; its place in the listing does not).
    """

    def record_keys(self) -> Sequence[str]:
        """Every record's key, in record order."""
        ...


def _materialize(node: Any) -> Any:
    """Build ``node`` when it is a deferred config marker; hand a live object back untouched."""
    from confluid import Fluid, flow

    return flow(node) if isinstance(node, Fluid) else node


def named_by(records: Any, *, through_ops: bool = True) -> Any:  # a source, view or stream
    """What names ``records``: the source under a stream's ``ops`` — record ``i`` of a stream read by place is made
    from record ``i`` of its source — unless an op makes several records of one, or one of several; else ``records``
    itself.

    Args:
        records: A source, a view or a stream.
        through_ops: Look under a stream's ops at all; ``False`` answers ``records``.
    """
    from recordstream.core.families import _op_expands
    from recordstream.transform import JoinTransform

    ops = getattr(records, "ops", None) if through_ops else None
    under = getattr(records, "source", None)
    if isinstance(ops, (list, tuple)) and under is not None:
        if not any(_op_expands(op) or isinstance(op, JoinTransform) for op in ops):
            return under
    return records


def named_roots() -> List[Tuple[str, Path]]:
    """The set roots as ``(variable name, resolved folder)``, the LONGEST path first.

    Longest first is what makes a root inside another work: with ``MODEL_ROOT`` inside ``DATA_ROOT`` a model file
    is named by the nearer of the two. An unset or blank variable names no root.
    """
    found = []
    for name in ROOT_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            found.append((name, Path(os.path.expanduser(value)).resolve()))
    return sorted(found, key=lambda item: len(str(item[1])), reverse=True)


def _under(folder: Path, roots: Sequence[Tuple[str, Path]]) -> Optional[str]:
    """What the id of a file in the RESOLVED ``folder`` starts with when the folder lies in a named root —
    ``$NAME#<the folder's path under the root>/`` — else ``None``."""
    for name, root in roots:
        try:
            inside = folder.relative_to(root).as_posix()
        except ValueError:
            continue
        return f"${name}#" + ("" if inside == "." else inside + "/")
    return None


def rooted_ids(paths: Sequence[Any], roots: Optional[Sequence[Tuple[str, Path]]] = None) -> List[Optional[str]]:
    """Each file's id under a named root, ``$NAME#<its path under the root>``, or ``None`` for a file under none.

    Every folder is resolved once, so the files of one folder ask the disk once; no file is opened.

    Args:
        paths: File paths (``~`` and ``$VAR`` expanded).
        roots: The roots to name by; ``None`` reads them from the environment (:func:`named_roots`).
    """
    known = named_roots() if roots is None else roots
    if not known:
        return [None for _ in paths]
    starts: Dict[Path, Optional[str]] = {}
    ids: List[Optional[str]] = []
    for path in paths:
        place = Path(os.path.expanduser(os.path.expandvars(str(path))))
        if place.parent not in starts:
            starts[place.parent] = _under(place.parent.resolve(), known)
        start = starts[place.parent]
        ids.append(None if start is None else start + place.name)
    return ids


def rooted_id(path: Any, roots: Optional[Sequence[Tuple[str, Path]]] = None) -> Optional[str]:
    """The id of the file at ``path`` when it lies under a named root, else ``None`` (:func:`rooted_ids`).

    Example::

        rooted_id("/Volumes/store/data/captures/a/1.png")     # '$DATA_ROOT#captures/a/1.png', DATA_ROOT set there
    """
    return rooted_ids([path], roots)[0]


def rooted_path(record_id: str, roots: Optional[Sequence[Tuple[str, Path]]] = None) -> Optional[Path]:
    """The file a ``$NAME#<path under the root>`` id names (:func:`rooted_ids`) on this machine; ``None`` for any other
    id, or one whose root is not set here.

    The one id read back, and only because it is a path by construction (§41): its spelling is a manifest's path's.
    Every other id is never taken apart. The file need not exist.

    Example::

        rooted_path("$DATA_ROOT#captures/a/1.png")     # Path('/Volumes/store/data/captures/a/1.png') with
                                                       # DATA_ROOT=/Volumes/store/data

    Args:
        record_id: A record id.
        roots: The roots to read by; ``None`` reads them from the environment (:func:`named_roots`).
    """
    head, sep, key = str(record_id).partition("#")
    if not sep or not key or not head.startswith("$"):
        return None
    folder = dict(named_roots() if roots is None else roots).get(head[1:])
    return None if folder is None else folder / key


def dataset_part(node: Any) -> str:
    """What names ``node``'s dataset in an id: its ``dataset_uri``, else the folder it reads (``root``), else its
    ``name``, else nothing. The folder comes before the name: two sources left at one default name read two
    datasets, and their records must not share ids."""
    uri = getattr(node, "dataset_uri", None)
    if isinstance(uri, str) and uri:
        return uri
    root = getattr(node, "root", None)
    if isinstance(root, str) and root:
        return Path(os.path.expanduser(os.path.expandvars(root))).resolve().as_uri()
    name = getattr(node, "name", None)
    return name if isinstance(name, str) else ""


def dataset_id(source: Any) -> str:
    """The one name the dataset ``source`` reads is kept under (its tags): the same through every view of it and, for
    a folder under a named root, on every machine.

    Its :func:`~recordstream.uri.dataset_uri` when it has one (a Hub dataset); else the folder it reads (``root``,
    through its wrappers) named by its root as a file is — ``$DATA_ROOT#captures``, ``$DATA_ROOT#`` for the root
    itself —; else that folder's place, a ``file://`` URI that holds on this machine only. Record ids are not changed
    by it: a folder named here is no record.

    Args:
        source: Any source, view or stream.

    Raises:
        TypeError: The source names no dataset (several datasets end to end, or a source with no folder and no URI).
    """
    from recordstream.uri import dataset_uri

    uri = dataset_uri(source)
    if uri:
        return uri
    node = _materialize(source)
    for _ in range(MAX_WRAPPER_DEPTH):
        root = getattr(node, "root", None)
        if isinstance(root, str) and root:
            folder = Path(os.path.expanduser(os.path.expandvars(root))).resolve()
            for name, place in named_roots():
                if folder == place:
                    return f"${name}#"
            start = _under(folder.parent, named_roots())
            return start + folder.name if start is not None else folder.as_uri()
        wrapped = getattr(node, "source", None)
        if wrapped is None or wrapped is node:
            break
        node = _materialize(wrapped)
    raise TypeError(
        f"dataset_id: {type(source).__name__} names no dataset — it reads no folder and has no dataset_uri (several "
        "datasets end to end name none)."
    )


class WholeId(str):
    """An id :func:`whole_ids` answers that knows the record's own name in its dataset, its :attr:`key`: the id holds
    the folder the dataset lies in, the key does not, so it stays what it is when that folder is renamed or moved.

    Args:
        value: The id.
        key: The record's key in the source that lists it (``record_keys()``).
    """

    key: str

    def __new__(cls, value: str, key: str) -> "WholeId":
        made = super().__new__(cls, value)
        made.key = key
        return made


def _with_keys(ids: List[str], node: Any) -> List[str]:
    """``ids``, the records' own as the source ``node`` lists them, each knowing its key (:class:`WholeId`) — as it is
    where the source has no keys, or names a record by a path from the root of the disk."""
    if not isinstance(node, SupportsRecordKeys):
        return ids
    keys = [str(key) for key in node.record_keys()]
    if len(keys) != len(ids):
        return ids
    return [one if os.path.isabs(key) else WholeId(one, key) for one, key in zip(ids, keys)]


def _resolve(node: Any, depth: int = 0, whole: bool = False) -> Tuple[List[str], bool]:
    """``node``'s record ids — with ``whole`` the ids of the records they were cut from (:func:`whole_ids`) — and
    whether every one is the source's own name for its record."""
    node = _materialize(node)
    if node is None:
        raise TypeError("record_ids: there is no source to read ids from.")
    if depth > MAX_WRAPPER_DEPTH:
        raise TypeError(f"record_ids: more than {MAX_WRAPPER_DEPTH} wrapped sources — is one its own source?")

    cut = getattr(node, "whole_ids", None) if whole else None
    own = cut if callable(cut) else getattr(node, "record_ids", None)
    if callable(own):
        ids = [value if isinstance(value, str) else str(value) for value in own()]
        ids = _with_keys(ids, node) if whole and not callable(cut) else ids
        return ids, bool(getattr(node, "record_ids_are_keys", True))

    wrapped = getattr(node, "source", None)
    if wrapped is not None and wrapped is not node:
        picked = getattr(node, "indices", None)
        if picked is None:
            picked = getattr(node, "matches", None)
        if picked is not None:
            parent, keyed = _resolve(wrapped, depth + 1, whole)
            return [parent[index] for index in picked], keyed
        ops = getattr(node, "ops", None)
        if isinstance(ops, (list, tuple)) and not ops:
            return _resolve(wrapped, depth + 1, whole)

    members = getattr(node, "sources", None)
    if isinstance(members, (list, tuple)) and members:
        ids = []
        keyed = True
        for member in members:
            member_ids, member_keyed = _resolve(member, depth + 1, whole)
            ids.extend(member_ids)
            keyed = keyed and member_keyed
        return ids, keyed

    prefix = dataset_part(node) + "#"
    if isinstance(node, SupportsRecordKeys):
        ids = [prefix + str(key) for key in node.record_keys()]
        return _with_keys(ids, node) if whole else ids, True
    if not hasattr(node, "__len__"):
        raise TypeError(
            f"record_ids: {type(node).__name__} has no record keys and no length, so its records cannot be "
            "named. Give it `record_keys()`, or read it through an indexable source."
        )
    return [f"{prefix}{index}" for index in range(len(node))], False


def record_ids(source: Any) -> List[str]:
    """Every record's id, in ``source``'s record order.

    The same record has the same id through any view of its source. A deferred source (a ``!class:`` marker)
    is built first, as :func:`~recordstream.projection.project` does.

    Args:
        source: Any indexable source, view or stream.

    Example::

        files = FilesSource(root="/data/captures", pattern="**/*.png")
        record_ids(files)                        # ['file:///data/captures#a/1.png', 'file:///data/captures#a/2.png', …]
        record_ids(RangeSource(files, start=1))  # ['file:///data/captures#a/2.png', …] — the same ids
    """
    return _resolve(source)[0]


def whole_ids(source: Any) -> List[str]:
    """For every record, in ``source``'s record order, the id of the record it was CUT FROM: the recording of a window,
    the picture of a piece — its own id where nothing below ``source`` cuts records.

    A source that cuts its records of another's answers it itself, ``whole_ids()``: the whole ids of the source it
    reads, one per record it makes. No record is read and no id is taken apart, so a name that looks like a cut's
    (``cap@0:4.wav``) stays whole. An id of a source with names of its own for its records knows that name too
    (:class:`WholeId`). A record cut by an op of a stream is no source's to know: its parent's id rides
    under :data:`PARENT_ID`.

    Args:
        source: Any indexable source, view or stream.
    """
    return _resolve(source, whole=True)[0]


def has_record_keys(source: Any) -> bool:
    """Whether ``source``'s ids are its own names for its records, not their places.

    ``False`` means an id holds only while the source's records and their order stay as they are.
    """
    return _resolve(source)[1]


def derived_id(parent: str, region: Any) -> str:
    """The id of the record made from region ``region`` of the record ``parent``.

    Args:
        parent: The id of the record it is made from.
        region: What names the part within its parent — a box's place, a region's own id.
    """
    return f"{parent}@{region}"


def derive(
    record: Record,
    region: Any,
    entries: Optional[Record] = None,
    *,
    place: Optional[Mapping[str, Sequence[float]]] = None,
) -> Record:
    """A new record made from region ``region`` of ``record``: ``entries`` plus its id and its parent's.

    The parent must carry its id (read it through :class:`~recordstream.sources.IdentifiedSource`). Where the
    parent carries what its kept values were made from (:data:`MADE_FROM`), the new record carries it too: a step
    that keeps something computed from the new record is then named after what the parent's values came from.

    Args:
        record: The record the new one is made from.
        region: What names the part within its parent.
        entries: The new record's own entries.
        place: Where in ``record`` it lies, in ``record``'s own axes: ``{axis: (low, high)}`` for each axis it does
            not span whole — ``y`` / ``x`` or a word a domain registered — kept as :data:`SOURCE_PLACE`, so a reader
            can show it there. A place ``entries`` carry over from the parent is never the new record's.

    Raises:
        ValueError: ``place`` names an axis no one registered, or a span that is no finite stretch.
        KeyError: ``record`` carries no id.
    """
    parent = record.get(RECORD_ID)
    if not isinstance(parent, str) or not parent:
        raise KeyError(
            f"derive: the record carries no {RECORD_ID!r} entry, so what is made from it cannot be named. "
            "Read the dataset through IdentifiedSource."
        )
    child: Record = dict(entries or {})
    child.pop(SOURCE_PLACE, None)
    if place:
        child[SOURCE_PLACE] = checked_place(place)
    child[RECORD_ID] = derived_id(parent, region)
    child[PARENT_ID] = parent
    if MADE_FROM in record:
        child.setdefault(MADE_FROM, record[MADE_FROM])
    return child


def box_region(entry: str, place: int) -> str:
    """How a box names itself within its record — the region of :func:`derived_id` and :func:`derive`.

    The one place the spelling is written: whoever names a box calls this, so one box never gets two ids.

    Args:
        entry: The record entry its set of boxes is under (``target``, a model's name).
        place: Its place in that set, from 0.

    Example::

        derived_id("file:///data/pictures#a/1.png", box_region("target", 1))  # 'file:///data/pictures#a/1.png@target.1'
    """
    return f"{entry}.{place}"


def split_box_region(region: str) -> Optional[Tuple[str, int]]:
    """The entry and the place a box's region names — what :func:`box_region` wrote, read back.

    ``None`` for a region that names no box. An entry's own name may hold dots: the place follows the last one.

    Args:
        region: What follows the ``@`` of a derived record's id.
    """
    entry, _, place = region.rpartition(".")
    if not entry or not (place.isascii() and place.isdigit()):
        return None
    return entry, int(place)


def box_of(record: Record) -> Optional[Tuple[str, int]]:
    """Which box of its parent ``record`` is — the entry its set of boxes was under and its place — or ``None``.

    A record ``BoxesToRecords`` made (any record :func:`derive` made with a :func:`box_region`) answers; a record
    that is no box's — a picture, a record made of another part — answers ``None``. The region is read off the
    record's id by its parent's id (``parent_id``), never by looking for an ``@`` in the id alone: a dataset's own
    keys may hold one.

    Args:
        record: The record.

    Example::

        box_of({"record_id": "d#1.png@target.1", "parent_id": "d#1.png", ...})    # ('target', 1)
    """
    record_id, parent = record.get(RECORD_ID), record.get(PARENT_ID)
    if not isinstance(record_id, str) or not isinstance(parent, str):
        return None
    start = derived_id(parent, "")
    if not record_id.startswith(start):
        return None
    return split_box_region(record_id[len(start) :])


class NoSuchRecord(RecordstreamError, KeyError):
    """A record was asked for by an id the stream holds no record of (:func:`read_record`)."""


def listed_root(listed_ids: Sequence[str], record_id: str) -> Optional[str]:
    """The listed id ``record_id`` begins with: the id itself when listed, else the longest listed id it begins with
    followed by ``@`` — the record every record made from it (:func:`derive`) is read from. ``None`` for an id no
    listed record begins.

    The one place the rule is written: whoever finds where a derived record comes from asks it.

    Args:
        listed_ids: The ids a source lists (:func:`record_ids`), or any ids known to be records of their own.
        record_id: The id of the record wanted.

    Example::

        listed_root(["d#1", "d#10"], "d#1@target.0@parts.2")    # 'd#1' — never 'd#10', the id goes on with an @
    """
    begun = [listed for listed in listed_ids if record_id == listed or record_id.startswith(derived_id(listed, ""))]
    return max(begun, key=len) if begun else None


def _parts_down(record: Record, record_id: str) -> Record:
    """The record ``record_id`` names below ``record`` — one level of parts per ``@``, each level made by the part
    graph of its set's type (:func:`recordstream.parts.part_records`)."""
    from recordstream.parts import PartError, part_records

    reached = str(record.get(RECORD_ID))
    for region in record_id[len(derived_id(reached, "")) :].split("@"):
        part = split_box_region(region)
        if part is None:
            raise NoSuchRecord(f"read_record: {record_id!r}: {region!r} names no part of {reached!r} (<set>.<place>)")
        entry, place = part
        try:
            parts = part_records(record, entry)
        except PartError as exc:
            raise NoSuchRecord(f"read_record: {record_id!r}: {reached!r}: {exc}") from exc
        wanted = derived_id(reached, region)
        if place in parts.failed:
            raise NoSuchRecord(f"read_record: {wanted!r} could not be made: {parts.failed[place]}")
        if place not in parts.records:
            held = ", ".join(str(made.get(RECORD_ID)) for made in parts.records.values()) or "none"
            raise NoSuchRecord(f"read_record: {reached!r} has no part {wanted!r} — its parts of {entry!r}: {held}")
        record, reached = parts.records[place], wanted
    return record


def read_record(stream: Any, record_id: str) -> Record:
    """The record of ``stream`` named ``record_id``, read again on its own — at any depth.

    A record its source lists is the stream's record at its place (``stream[i]``). A record made from another (a box
    of a picture, a burst of a capture: :func:`derive`) is listed by no source: its ROOT is the listed record its id
    begins with (:func:`listed_root`), and that one record is run alone through the stream's ops — a copy of the
    stream over a one-record :class:`~recordstream.sources.range.RangeSource` of its source, the stream asked left as
    it was. A record those ops make under ``record_id`` is answered. Below the deepest record they make that the id
    begins with, each further ``@`` is one level of PARTS the stream's ops never made (``<capture>@regions.2`` of a
    dataset that never cut its regions): made by the part graph its set's type names
    (:func:`recordstream.parts.part_records`), one level at a time. The ops and the graphs must name what they make:
    the records carry their ids (read the dataset through :class:`~recordstream.sources.IdentifiedSource`).

    A stream with an op that joins several records into one (a :class:`~recordstream.transform.JoinTransform`) is
    walked for the record, every record of it made: which source records went into one is known to the op alone.

    Args:
        stream: A ``Stream`` over an indexable source.
        record_id: The id of the record wanted.

    Raises:
        NoSuchRecord: No record of the source is the record or begins its id; its root's records hold no record of
            that id and none it continues from; or a level of parts cannot be made (a set the record does not hold,
            a type naming no part graph, a place its set does not hold, a part its graph failed on — with the
            reason). A ``KeyError`` too; an op's own error is its own.

    Example::

        boxes = Stream(source=IdentifiedSource(source=pictures), ops=[GiveBoxes(), BoxesToRecords(boxes="target")])
        read_record(boxes, "file:///data/pictures#a/1.png@target.1")  # one picture read, its second box's record
        read_record(captures, "$DATA_ROOT#a.sigmf-meta@regions.2@bursts.0")   # parts made by their sets' graphs
    """
    import copy

    from recordstream.core.families import _op_expands
    from recordstream.sources.range import RangeSource
    from recordstream.transform import JoinTransform

    joins = next((type(op).__name__ for op in stream.ops or [] if isinstance(op, JoinTransform)), None)
    if joins is not None:
        begun: Dict[str, Record] = {}  # the records the one wanted may be a part of: no other one is kept
        for record in stream:
            name = str(record.get(RECORD_ID))
            if name == record_id:
                return dict(record)
            if listed_root([name], record_id) is not None:
                begun[name] = dict(record)
        nearest = listed_root(list(begun), record_id)
        if nearest is None:
            raise NoSuchRecord(f"read_record: no record {joins} joins is {record_id!r} or begins its id")
        return _parts_down(begun[nearest], record_id)

    source = stream.source
    roots = record_ids(source)
    expands = any(_op_expands(op) for op in stream.ops or [])
    if record_id in roots and not expands:
        return dict(stream[roots.index(record_id)])
    root = listed_root(roots, record_id)
    if root is None:
        raise NoSuchRecord(f"read_record: no record of {type(source).__name__} is {record_id!r} or begins its id")
    place = roots.index(root)
    alone = copy.copy(stream)
    alone.source = RangeSource(source, start=place, stop=place + 1)
    made: Dict[str, Record] = {}
    for record in alone:
        if record.get(RECORD_ID) == record_id:
            return dict(record)
        made[str(record.get(RECORD_ID))] = dict(record)
    deepest = listed_root(list(made), record_id)
    if deepest is None:
        raise NoSuchRecord(
            f"read_record: {root!r} holds no record {record_id!r} — the stream's ops make of it: "
            f"{', '.join(made) or 'none'}"
        )
    return _parts_down(made[deepest], record_id)


__all__ = [
    "MADE_FROM",
    "MAX_WRAPPER_DEPTH",
    "PARENT_ID",
    "RECORD_ID",
    "ROOT_VARS",
    "MadeFrom",
    "NoSuchRecord",
    "SOURCE_ID",
    "SOURCE_PART",
    "SOURCE_PLACE",
    "SupportsRecordKeys",
    "box_of",
    "box_region",
    "dataset_id",
    "dataset_part",
    "checked_place",
    "derive",
    "derived_id",
    "has_record_keys",
    "listed_root",
    "named_by",
    "named_roots",
    "read_record",
    "record_ids",
    "rooted_id",
    "rooted_ids",
    "rooted_path",
    "sourced",
    "split_box_region",
]
