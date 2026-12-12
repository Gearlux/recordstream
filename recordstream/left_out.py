"""What a run leaves out: the records, or the parts of one, a step does not fit.

A step refuses a record by raising ``ValueError`` or ``KeyError`` (:data:`REFUSALS`), or it makes nothing of it.
Whoever runs the steps decides what that means. Handed no :class:`Account`, the kernel
(:mod:`recordstream.flow.execute`) raises: iterating a ``Stream``, ``stream[i]``, a training and a preview stop at the
record. Handed one, it notes a :class:`LeftOut` and ends that branch alone, so the other records — and the other parts
of that record — are made. Only a run that writes (:class:`~recordstream.processing.DatasetProcessor`) hands one in,
as an argument: an op that runs a graph of its own never sees it, and catches its own refusals.

A run stops after all where nothing fits (:class:`NothingFits`): a setting is then wrong, and no list helps.

A run that keeps a status file (:class:`~recordstream.workflow.RunStatus`) keeps its rows beside it
(:class:`LeftOutList`, :func:`left_out_folder`)::

    out/x.run.json
    out/x.left-out/left_out.jsonl      a line per row, on disk as it is left out (read_left_out)
    out/x.left-out/1/selected.yaml     the records of the run's first source, once each: the folder is a dataset,
    out/x.left-out/2/selected.yaml     read by SelectedRecordsSource — a file per source the run read

Rationale: ``docs/architecture.md`` §78; usage: ``docs/runnable.md`` → "What a run leaves out".
"""

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Type, Union

from loggair import get_logger

from recordstream.exceptions import RecordstreamError
from recordstream.transform import FilterTransform

logger = get_logger(__name__)

#: The words of a row whose step raised nothing and handed nothing on.
MAKES_NONE = "it makes no record of this one"
#: What a step raises to refuse a record. Every other error stops the run: the disk, the memory, a mistake in an op.
REFUSALS: Tuple[Type[Exception], ...] = (ValueError, KeyError)
#: How many records a run leaves out, none made, before it stops.
NOTHING_FITS_AFTER = 100
#: The file a :class:`LeftOutList` keeps its rows in, one JSON object a line.
LEFT_OUT_FILE = "left_out.jsonl"
#: How the folder of a run's list ends: ``out/x.left-out`` beside the status file ``out/x.run.json``.
LEFT_OUT_SUFFIX = ".left-out"


class NothingFits(RecordstreamError, ValueError):
    """A run whose steps fit none of its records: nothing is written, so a setting is wrong rather than a record."""


@dataclass(frozen=True)
class LeftOut:
    """One record, or one part of a record, a step did not fit.

    Args:
        step: The step's class name.
        why: The step's own words, without its name in front, or :data:`MAKES_NONE`.
        part: Which of the records a step made of it, counted from 1: one number per step that made several.
        record: The record's id in the source it was read from; empty where the source names none.
        place: The record's place in that source, from 0; ``None`` where it is not known.
    """

    step: str
    why: str
    part: Tuple[int, ...] = ()
    record: str = ""
    place: Optional[int] = None


def record_said(row: LeftOut) -> str:
    """The record — and the part of it — as a person reads it: ``captures/a.png, part 2``, what follows the ``#`` of
    its id. ``record 3`` where the source names none of its records: its id is then its place, or there is none."""
    key = row.record.partition("#")[2] or row.record
    if row.place is not None and key in ("", str(row.place)):
        key = f"record {row.place + 1}"
    part = f", part {'.'.join(map(str, row.part))}" if row.part else ""
    return f"{key or 'a record'}{part}"


class Account:
    """What became of ONE source record on its way through the steps: the rows of what was left out of it
    (:attr:`rows`), and whether a ``SkipDone`` dropped it as written already (:attr:`already_written`). It pickles, so
    a worker sends it back with the records it made."""

    def __init__(self) -> None:
        self.rows: List[LeftOut] = []
        self.already_written = False
        self._part: Tuple[int, ...] = ()

    def refused(self, op: Any, refusal: Exception) -> None:
        """Note that ``op`` raised ``refusal``, one of :data:`REFUSALS`, on the branch now running."""
        self.rows.append(LeftOut(step=_name(op), why=_words(op, refusal), part=self._part))

    def made_none(self, op: Any) -> None:
        """Note that ``op`` made nothing of the branch now running — no row for a filter, or for a step holding one:
        it dropped the record on purpose."""
        from recordstream.ops.sink import SkipDone  # the ops are built over the kernel, never the other way round

        filters = [one for one in _with_held(op) if isinstance(one, FilterTransform)]
        if filters:
            self.already_written = self.already_written or any(isinstance(one, SkipDone) for one in filters)
            return
        self.rows.append(LeftOut(step=_name(op), why=MAKES_NONE, part=self._part))

    @contextmanager
    def part(self, number: int) -> Iterator[None]:
        """What runs inside is the branch of the ``number``-th record (from 1) a step made."""
        around = self._part
        self._part = (*around, number)
        try:
            yield
        finally:
            self._part = around


def left_out_folder(status: Union[str, Path]) -> Path:
    """Where the list of a run lies, whose status file is ``status``: ``out/x.run.json`` → ``out/x.left-out``."""
    file = Path(status)
    return file.with_name(file.name.removesuffix(".json").removesuffix(".run") + LEFT_OUT_SUFFIX)


class LeftOutList:
    """The rows of one run, written into ``folder`` as they come. The folder is made with the first one.

    A list that cannot be written is said once, as a warning, and never stops the run."""

    def __init__(self, folder: Union[str, Path]) -> None:
        self.folder = Path(folder)
        self._records: List[Tuple[Any, Dict[str, LeftOut]]] = []  # per source, in order: a row per record of it
        self._unwritten = False

    def add(self, row: LeftOut, source: Any) -> None:
        """Keep ``row``, a record of ``source``: its line is on disk when this returns."""
        if row.record:
            named = next((rows for of, rows in self._records if of is source), None)
            if named is None:
                named = {}
                self._records.append((source, named))
            named.setdefault(row.record, row)
        if self._unwritten:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with (self.folder / LEFT_OUT_FILE).open("a", encoding="utf-8") as lines:
                lines.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
        except OSError as unwritten:
            self._unwritten = True
            logger.warning(f"The list of what the run left out cannot be written into {self.folder}: {unwritten}")

    def close(self) -> None:
        """Write the records the rows name, a ``<n>/selected.yaml`` per source, from 1 — each record once."""
        if self._unwritten:
            return
        for number, (source, rows) in enumerate(self._records, start=1):
            try:
                self._select(source, rows, str(number))
            except Exception as unwritten:  # noqa: BLE001 - the rows are kept; a run never fails on its list
                logger.warning(
                    f"The records left out of {type(source).__name__} cannot be written as a dataset into "
                    f"{self.folder / str(number)}: {unwritten}"
                )

    def _select(self, source: Any, rows: Dict[str, LeftOut], part: str) -> None:
        from recordstream.record_id import RECORD_ID, listed_root, record_ids
        from recordstream.storage.selected import SelectedRecordsSink

        ids: Dict[str, None] = {}
        listed: Optional[Set[str]] = None
        for name, row in rows.items():
            root: Optional[str] = name
            if row.place is None:  # the id the record carried: one made of a listed record is read as that record
                listed = set(record_ids(source)) if listed is None else listed
                begun = [name[:at] for at, sign in enumerate(name) if sign == "@"] + [name]
                root = listed_root([one for one in begun if one in listed], name)
            if root:
                ids[root] = None
        if ids:
            dataset, records = _under_its_views(source, list(ids))
            sink = SelectedRecordsSink(path=self.folder, source=dataset, split=part)
            for name in records:
                sink.write({RECORD_ID: name})
            sink.flush()


def _under_its_views(source: Any, names: List[str]) -> Tuple[Any, List[str]]:
    """The dataset under the views of it that only keep, order or repeat its records, and what it calls the records
    ``names``, each once. A selection or a balanced split goes by what a record holds, so labelling a record left out —
    what the list is for — would move it out of the view; and a copy is the record copied."""
    from recordstream.record_id import record_ids
    from recordstream.sources.base import KeptSource
    from recordstream.sources.picked import PickedSource
    from recordstream.sources.repeat import RepeatSource

    while isinstance(source, (KeptSource, PickedSource, RepeatSource)):
        if isinstance(source, RepeatSource):
            own = record_ids(source.source)
            copied = dict(zip(record_ids(source), (own[place] for place in source.indices)))
            names = [copied.get(name, name) for name in names]
        source = source.source
    return source, list(dict.fromkeys(names))


def read_left_out(folder: Union[str, Path]) -> List[LeftOut]:
    """The rows kept in ``folder``, in the order they were left out; ``[]`` where there is no list. A line that is not
    whole — the one being written, or cut short by a run that was killed — is passed over."""
    try:
        lines = (Path(folder) / LEFT_OUT_FILE).read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, NotADirectoryError):
        return []
    rows = []
    for line in lines:
        try:
            said = json.loads(line)
            rows.append(LeftOut(**{**said, "part": tuple(said["part"])}))
        except (ValueError, KeyError, TypeError):
            continue
    return rows


def forget_left_out(folder: Union[str, Path]) -> None:
    """Delete the list kept in ``folder`` — the files a :class:`LeftOutList` writes, and the folders they leave empty.
    Any other file in it stays. Nothing for a folder that is not there."""
    from recordstream.storage.selected import SELECTED_FILE

    folder = Path(folder)
    if not folder.is_dir():
        return
    parts = [one for one in folder.iterdir() if one.is_dir() and one.name.isdigit()]
    for file in [folder / LEFT_OUT_FILE, *(part / SELECTED_FILE for part in parts)]:
        file.unlink(missing_ok=True)
    for emptied in [*parts, folder]:
        if not any(emptied.iterdir()):
            emptied.rmdir()


def _held(op: Any) -> List[Any]:  # an op of any family: a library's too
    """The ops ``op`` is built around: ``RandomApply.op``, ``Enable.ops``, ``Pipeline.transforms``, ``ConfigureOp``'s
    ``ops`` and ``target``, the ``_ops`` a ``ConfigOps`` read from its file. Read off the instance alone: a deferred
    marker answers every attribute it is asked."""
    own = {} if isinstance(op, type) else getattr(op, "__dict__", {})
    held: List[Any] = []
    for name in ("op", "ops", "_ops", "transforms", "target"):
        value = own.get(name)
        held += value if isinstance(value, (list, tuple)) else [] if value is None else [value]
    return held


def _with_held(op: Any) -> Iterator[Any]:
    """``op`` and every op inside it, a pipeline's steps too."""
    yield op
    inner = [step.op for step in op.flow_steps] if getattr(type(op), "FLOW_SUBGRAPH", False) is True else _held(op)
    for one in inner:
        yield from _with_held(one)


def _name(op: Any) -> str:
    """The step as a person knows it: its class — of the op it holds, where it is a wrapper around exactly one."""
    held = _held(op)
    return _name(held[0]) if len(held) == 1 else type(op).__name__


def _words(op: Any, refusal: Exception) -> str:
    """The refusal in the step's own words, its name in front taken off: the row says it already."""
    if isinstance(refusal, KeyError) and refusal.args:
        said = str(refusal.args[0])  # str() of a KeyError is the repr of its key
        if said and " " not in said:
            return f"it holds no {said!r}"
    else:
        said = str(refusal)
    for name in (_name(op), type(op).__name__):
        said = said.removeprefix(f"{name}: ")
    return said or type(refusal).__name__


__all__ = [
    "LEFT_OUT_FILE",
    "LEFT_OUT_SUFFIX",
    "MAKES_NONE",
    "NOTHING_FITS_AFTER",
    "REFUSALS",
    "Account",
    "LeftOut",
    "LeftOutList",
    "NothingFits",
    "forget_left_out",
    "left_out_folder",
    "read_left_out",
    "record_said",
]
