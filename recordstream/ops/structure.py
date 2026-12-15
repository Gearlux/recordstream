"""Structure ops — reshape a record dict's entries.

Plumbing over the plain-dict carrier: RENAME, COPY, DROP, or SELECT named entries. Each op
is a thin copy-on-write dict expression — no payload is touched. ``BoxesToRecords`` reshapes one level up:
a record holding several boxes becomes a record per box.

All ops are lazy / zero-arg constructible (config validated in ``__call__``) and
``@configurable(category="op", group="structure")`` so they surface as canvas nodes.
"""

import random
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Union

from confluid import configurable, output

from recordstream.items import Boxes, Label, Record, item_value
from recordstream.matching import ANY_TYPE
from recordstream.record_id import box_region, derive
from recordstream.transform import ExpandTransform

__all__ = [
    "AS_READ",
    "AsReadChanges",
    "RenameField",
    "DropField",
    "CopyField",
    "KeepAsRead",
    "SelectFields",
    "BoxesToRecords",
    "as_read_changes",
    "box_rows",
    "SetRange",
]

#: The entry :class:`KeepAsRead` keeps the record as read under, unless told another.
AS_READ = "as_read"


@configurable(category="op", group="structure")
class RenameField:
    """Rename a record entry. Renaming onto an existing key replaces it.

    The sanctioned way to avoid a deliberate fan-in collision: rename on the producing branch
    BEFORE the merge, instead of a merge-policy knob. Also the way to route a value into an
    albumentations op's vocabulary (``image`` / ``mask`` / ``bboxes``).

    Args:
        src: The entry to rename.
        dst: The new key.
    """

    def __init__(self, src: str = "", dst: str = "") -> None:
        self.src = src
        self.dst = dst

    @property
    def produces(self) -> Dict[str, str]:
        """The entry written: the new key, whatever it holds."""
        return {self.dst: ANY_TYPE} if self.dst else {}

    def __call__(self, record: Record) -> Record:
        if not self.src or not self.dst:
            raise ValueError("RenameField: both 'src' and 'dst' are required")
        if self.src not in record:
            raise KeyError(f"RenameField: unknown key {self.src!r} (keys: {list(record)})")
        return {(self.dst if k == self.src else k): v for k, v in record.items()}


@configurable(category="op", group="structure")
class DropField:
    """Remove an entry from the record (e.g. free a heavy signal after its spectrogram is derived).

    Args:
        key: The entry to remove. Missing keys raise unless ``missing_ok``.
        missing_ok: Silently pass through when the entry is absent (default False).
    """

    def __init__(self, key: str = "", missing_ok: bool = False) -> None:
        self.key = key
        self.missing_ok = missing_ok

    def __call__(self, record: Record) -> Record:
        if not self.key:
            raise ValueError("DropField: 'key' (the entry to remove) is required")
        if self.key not in record:
            if self.missing_ok:
                return record
            raise KeyError(f"DropField: unknown key {self.key!r} (keys: {list(record)})")
        return {k: v for k, v in record.items() if k != self.key}


@configurable(category="op", group="structure")
class CopyField:
    """Duplicate an entry under a new key (same value object; values are treated as immutable).

    Args:
        src: The entry to copy.
        dst: The key of the copy. An existing ``dst`` is replaced.
    """

    def __init__(self, src: str = "", dst: str = "") -> None:
        self.src = src
        self.dst = dst

    @property
    def produces(self) -> Dict[str, str]:
        """The entry written: the copy, whatever it holds."""
        return {self.dst: ANY_TYPE} if self.dst else {}

    def __call__(self, record: Record) -> Record:
        if not self.src or not self.dst:
            raise ValueError("CopyField: both 'src' and 'dst' are required")
        if self.src not in record:
            raise KeyError(f"CopyField: unknown key {self.src!r} (keys: {list(record)})")
        return {**record, self.dst: record[self.src]}


@configurable(category="op", group="structure")
class KeepAsRead:
    """Keep the record as it was read, under ``entry``: what a sink compares the record it is handed with, to write
    only what the steps after this one changed.

    The copy is shallow: each value kept is the value read, never a copy of its data, so keeping costs nothing. An
    op never changes a value in place — it answers a new one — so an entry the steps changed is no longer the object
    kept (:func:`as_read_changes`). A record pickled whole (to a worker and back) keeps that: one object it holds
    twice is one object again.

    Args:
        entry: The entry the record as read is kept under; an entry of that name read is not kept in it.
    """

    def __init__(self, entry: str = AS_READ) -> None:
        self.entry = entry

    def __call__(self, record: Record) -> Record:
        if not self.entry:
            raise ValueError("KeepAsRead: 'entry' (where the record as read is kept) is required")
        read = {key: value for key, value in record.items() if key != self.entry}
        return {**read, self.entry: read}


@dataclass(frozen=True)
class AsReadChanges:
    """What the steps after :class:`KeepAsRead` changed of a record: ``changed`` the entries made or replaced since,
    ``gone`` those taken away, in the record's order and the kept one's; ``record`` the record without the copy.
    """

    record: Record
    changed: Tuple[str, ...]
    gone: Tuple[str, ...]


def as_read_changes(record: Record, entry: str = AS_READ) -> AsReadChanges:
    """What changed of ``record`` since :class:`KeepAsRead` kept it under ``entry``: an entry is CHANGED when it is
    no longer the object kept — made since, or replaced — and GONE when only the copy holds it. Refused for a record
    that holds no copy there, naming the step that keeps one."""
    read = record.get(entry)
    if not isinstance(read, dict):
        raise ValueError(
            f"the record holds no copy of itself as read under {entry!r} — KeepAsRead(entry={entry!r}) keeps one, as "
            f"the first step after the record is read (keys: {list(record)})"
        )
    now = {key: value for key, value in record.items() if key != entry}
    changed = tuple(key for key, value in now.items() if key not in read or read[key] is not value)
    gone = tuple(key for key in read if key not in now)
    return AsReadChanges(record=now, changed=changed, gone=gone)


@configurable(category="value", group="structure", random=True)
class RandomNumber:
    """A uniformly random number — a producer, with no record anywhere near it.

    The stand-in for any number a graph needs before the real source of it exists — the
    canonical use is a confidence score fed into :class:`PutField`. Wire the NODE itself into
    the consumer for a fresh draw per record; the ``value`` output is a single draw, and a
    visual editor folds it into the document as one FROZEN literal (documented there), which
    is almost never what a per-record score means.

    Args:
        low: Lower bound of the draw.
        high: Upper bound of the draw.
        seed: Set for a reproducible sequence — one generator per instance, so the same seed
            yields the same draws in order. ``None`` = fresh randomness.
    """

    #: The socket type of each output a graph's drawing gives it.
    sockets: ClassVar[Dict[str, str]] = {"value": "number"}

    def __init__(self, low: float = 0.0, high: float = 1.0, seed: Optional[int] = None) -> None:
        self.low = float(low)
        self.high = float(high)
        self.seed = seed
        self._rng: Optional[random.Random] = None  # per-instance, first-use (zero-arg rule)

    def __call__(self) -> float:
        """One fresh draw."""
        if self._rng is None:
            self._rng = random.Random(self.seed)
        return self._rng.uniform(self.low, self.high)

    @property
    @output
    def value(self) -> float:
        """A single draw, as a wireable output. Folds to a frozen literal at export."""
        return self()


@configurable(category="op", group="structure")
class PutField:
    """Put a value into the record under ``key`` — record + value + name, nothing else.

    The one generic way to stamp a value into a record, whatever produces it: a
    :class:`RandomNumber`, a model's confidence, a constant. A CALLABLE value is called PER
    RECORD (that is what makes a wired producer draw fresh values for every record instead of
    one frozen number for the whole dataset); anything else is stored as given.

    ``key`` uses dict semantics — an existing entry is replaced. Put means put: a model
    re-stamping its own entry on a second pass must not fail, and protecting the ground truth
    is the prediction convention's business, not this op's.

    Args:
        key: The record entry to write.
        value: What to store — a plain value, or a callable drawn per record.
    """

    def __init__(self, key: str = "", value: Optional[Any] = None) -> None:
        self.key = key
        # `Any` because the whole point is accepting whatever produces the value -- a number,
        # a producer node, a model output. Naming a type would exclude the next source.
        self.value = value

    @property
    def produces(self) -> Dict[str, str]:
        """The entry written: the value, as a ``Label``."""
        return {self.key: "Label"} if self.key else {}

    def __call__(self, record: Record) -> Record:
        if not self.key:
            raise ValueError("PutField: 'key' (the record entry to write) is required")
        if self.value is None:
            raise ValueError("PutField: 'value' is required — wire a producer or set a number")
        drawn = self.value() if callable(self.value) else self.value
        return {**record, self.key: Label(drawn)}


@configurable(category="op", group="structure")
class SetRange:
    """State the range an item's values are meant to be read over: its ``low`` and ``high``.

    Each end is a number, or the NAME of a record entry holding one (a measured noise floor an earlier op wrote);
    an end left out stays as the item has it. The item keeps its data (shared, not copied) and its other attributes.
    For any item declaring ``low`` / ``high`` (``Image``); another is refused by name.

    YAML — a picture read from its own measured floor up:

    .. code-block:: yaml

        - !class:recordstream.ops.structure.SetRange {field: image, low: picture_floor}

    Args:
        field: The record entry whose item states the range.
        low: The low end: a number, or the record entry holding it. ``None`` leaves it.
        high: The high end, as ``low``.
    """

    def __init__(
        self, field: str = "", low: Optional[Union[float, str]] = None, high: Optional[Union[float, str]] = None
    ) -> None:
        self.field = field
        self.low = low
        self.high = high

    def _end(self, record: Record, end: Union[float, str]) -> float:
        if not isinstance(end, str):
            return float(end)
        if end not in record:
            raise ValueError(
                f"SetRange: the record has no entry {end!r} to read an end from — it has: {', '.join(record)}"
            )
        return float(item_value(record[end]))

    def __call__(self, record: Record) -> Record:
        if not self.field:
            raise ValueError("SetRange: 'field' (the record entry whose item states the range) is required")
        item = record[self.field]
        if not {"low", "high"} <= set(getattr(type(item), "_item_attrs", ())):
            raise ValueError(
                f"SetRange: {self.field!r} is a {type(item).__name__}, which states no low / high — an Image does"
            )
        stated = item.view(type(item))  # the same data; the attributes copied by the view
        if self.low is not None:
            stated.low = self._end(record, self.low)
        if self.high is not None:
            stated.high = self._end(record, self.high)
        return {**record, self.field: stated}


@configurable(category="op", group="structure")
class SelectFields:
    """Keep ONLY the named entries (order = the given order); everything else is dropped.

    Args:
        keys: The entries to keep. Unknown keys raise (a silent miss hides a typo).
    """

    def __init__(self, keys: Optional[List[str]] = None) -> None:
        self.keys = list(keys) if keys else []

    def __call__(self, record: Record) -> Record:
        if not self.keys:
            raise ValueError("SelectFields: 'keys' (the entries to keep) is required")
        missing = [k for k in self.keys if k not in record]
        if missing:
            raise KeyError(f"SelectFields: unknown keys {missing} (keys: {list(record)})")
        return {k: record[k] for k in self.keys}


def _row_count(value: Any) -> Optional[int]:
    """How many rows ``value`` holds — a sequence's length, an array's first dimension — or ``None`` for a value
    with no rows (a text, a number, a mapping)."""
    if isinstance(value, (list, tuple)):
        return len(value)
    shape = getattr(value, "shape", None)
    return int(shape[0]) if shape is not None and len(shape) > 0 else None


def box_rows(found: Boxes) -> List[Boxes]:
    """Each box of a set as a set of its own, in the set's order.

    A row is a one-row ``Boxes``: the box with its label, its score and its row of every per-box ``extras``
    value; ``canvas``, ``classes`` and what ``extras`` says of the whole set are kept. It is what a box's record
    holds (:class:`BoxesToRecords`), for a caller that needs the rows and no records. A list stays a list and
    an array an array; the set handed in is left as it was.

    Args:
        found: The set of boxes.

    Example::

        first, second = box_rows(Boxes(boxes=[[0, 0, 2, 2], [1, 1, 3, 3]], labels=[3, 5]))
        second.boxes, second.labels        # ([[1, 1, 3, 3]], [5])
    """
    count = _row_count(found.boxes) or 0
    rows: List[Boxes] = []
    for place in range(count):
        one = slice(place, place + 1)
        rows.append(
            replace(
                found,
                boxes=found.boxes[one],
                labels=None if found.labels is None else found.labels[one],
                scores=None if found.scores is None else found.scores[one],
                extras={
                    name: (value[one] if _row_count(value) == count else value) for name, value in found.extras.items()
                },
            )
        )
    return rows


@configurable(category="op", group="structure")
class BoxesToRecords(ExpandTransform):
    """One record per box: a record holding N boxes becomes N records, each a box and what belongs to it.

    A record that carries a set of boxes — a picture's labelled objects, a detector's answer — is one record per
    PICTURE; an analysis of the objects themselves needs one per box. Each record made here is DERIVED from its
    picture's (:mod:`recordstream.record_id`): its id is ``<the picture's id>@<boxes>.<place>`` — the entry the
    boxes are under and the box's place in it — and it carries the picture's id as ``parent_id``. So a box is an
    ordinary record with a way back to where it came from, and two sets of boxes of one picture never share an id.
    The id holds while the picture's boxes and their order stay as they are.

    A box's record holds its box (a one-row ``Boxes`` with its label, its score and its row of every per-box
    ``extras`` value; ``canvas`` and ``classes`` kept), its row of each entry named in ``rows``, each entry named
    in ``keep`` as the picture has it, and the two ids — nothing else of the picture.

    An EXPANDING op: the steps after it run once per box, and a pipeline holding it can only be iterated. A record
    without boxes gives no record. The record must carry its id (read the dataset through ``IdentifiedSource``).

    Args:
        boxes: The record entry holding the boxes (a ``Boxes``).
        rows: Record entry -> the name its row is written under in a box's record, for an entry holding one row
            per box (``{box_latent: latent}``). Empty (default) = the box alone.
        keep: Entries of the record every box's record is handed unchanged (the picture's ``file``). Empty = none.
        output: The entry a box's record holds its box under.

    Example::

        - !class:matrainer.model_stages.PoolBoxes {features: feature_map, boxes: target, stride: 32}
        - !class:recordstream.ops.structure.BoxesToRecords {boxes: target, rows: {box_latent: latent}}
    """

    def __init__(
        self,
        boxes: str = "target",
        rows: Optional[Dict[str, str]] = None,
        keep: Optional[List[str]] = None,
        output: str = "box",
    ) -> None:
        self.boxes = boxes
        self.rows: Dict[str, str] = dict(rows) if rows else {}
        self.keep: List[str] = list(keep) if keep else []
        self.output = output

    def expand(self, record: Record) -> List[Record]:
        for entry in (self.boxes, *self.rows, *self.keep):
            if entry not in record:
                raise ValueError(f"BoxesToRecords: record has no field {entry!r} (fields: {sorted(record)})")
        found = record[self.boxes]
        if not isinstance(found, Boxes):
            raise ValueError(f"BoxesToRecords: {self.boxes!r} holds a {type(found).__name__}, not a Boxes")
        boxes = box_rows(found)
        count = len(boxes)
        for entry in self.rows:
            held = _row_count(record[entry])
            if held != count:
                raise ValueError(
                    f"BoxesToRecords: {entry!r} holds {held} row(s) for the {count} box(es) of {self.boxes!r} — an "
                    "entry named in `rows` holds one row per box"
                )
        made: List[Record] = []
        for place, box in enumerate(boxes):
            entries: Record = {self.output: box}
            entries.update({name: record[entry][place] for entry, name in self.rows.items()})
            entries.update({name: record[name] for name in self.keep})
            made.append(derive(record, box_region(self.boxes, place), entries))
        return made
