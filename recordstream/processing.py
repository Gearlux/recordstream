"""Generic source→sink pipeline runner.

:class:`DatasetProcessor` orchestrates a :class:`~recordstream.core.stream.Stream` from source
to sink — a runnable that drives whole-dataset processing (windowing, format
conversion, data acquisition) with an optional console progress bar. It is the
generic, modality-neutral data-pipeline runner: it iterates the stream and writes
each item to the sink, carrier-agnostic (it never inspects item internals), so it
works for any ``Stream`` regardless of what flows through it.

Wired as the ``runnable:`` object of a config and run via ``recordstream run``, or
docked into a visual-editor canvas as a runnable node.

With ``workers`` above 1 the records are BUILT in spawn worker processes — record ``i`` is
``source[i]`` run through the ops in one of them — while the sink stays here and receives them in
index order (rationale: ``docs/architecture.md``, "A dataset run builds its records in workers").
``workers: auto`` builds one record to measure it, then as many at once as the machine's memory,
cores and GPU hold; with any count, no record starts while free memory is under the reserve the
run leaves the machine (:mod:`recordstream.resources`).

With ``start`` the run builds only ``source[start:]`` (a :class:`~recordstream.sources.range.RangeSource` over the
source): a run resumed where its sink stopped, the records before ``start`` never built again. ``start: resume``
asks the sink where it stopped — its ``resume_index()`` — so the config resumes on its own, whoever runs it.

A record a step does not fit — or one part of it — is left out and the run carries on (:mod:`recordstream.left_out`):
the listener hears of each one (:meth:`~recordstream.runnable.ProgressReporting.set_left_out_listener`), the log of the
first ones and of how many. An error of the source or of the sink, and any error that is no refusal, stops the run; so
does a run nothing fits.

:meth:`DatasetProcessor.plan` says what a run would do without building a record (``recordstream run --dry-run``);
a source that would have to fetch before it can be counted (:class:`~recordstream.workflow.FetchNeeded`) is not
fetched, and the plan says what a run would fetch.
"""

import copy
import multiprocessing
import os
import signal
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from dataclasses import replace
from multiprocessing.reduction import ForkingPickler
from typing import (
    Any,
    ClassVar,
    Deque,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Sized,
    Tuple,
    Union,
    cast,
)

from annotated_types import Interval
from confluid import configurable
from loggair import get_logger
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from typing_extensions import Annotated

from recordstream.core import Stream
from recordstream.core.families import OpInvoker, OpMatcher, _extra_op_families
from recordstream.core.stream import Noted, linear_steps
from recordstream.flow import _run_on_graph_worker, _start_graph_worker
from recordstream.items import Record
from recordstream.left_out import NOTHING_FITS_AFTER, Account, LeftOut, NothingFits, _with_held, record_said
from recordstream.ops.parallel import Parallel
from recordstream.origin import Origin
from recordstream.projection import project
from recordstream.record_id import MAX_WRAPPER_DEPTH, RECORD_ID, record_ids, sourced
from recordstream.resources import RecordCost, WorkerGovernor, gigabytes, measure, read_memory, reserve_for
from recordstream.runnable import ProgressReporting
from recordstream.sources.identified import IdentifiedSource
from recordstream.sources.range import RangeSource
from recordstream.storage.base import DatasetStorage, Storage
from recordstream.transform import FilterTransform
from recordstream.workflow import Check, FetchNeeded, Plan, planning

logger = get_logger(__name__)

#: How many processes build records at once; 1 builds them in the running process, one at a time; ``auto`` measures a
#: record and builds as many at once as the machine holds.
Workers = Union[Annotated[int, Interval(ge=1)], Literal["auto"]]
#: The first source index a run builds; 0 builds every record; ``resume`` asks the sink how many it already holds.
Start = Union[Annotated[int, Interval(ge=0)], Literal["resume"]]

#: How many records per worker may be in flight — being built, or built and waiting for the sink in index order.
_WINDOW_PER_WORKER = 2

#: How often, while records build, the run reads the machine's free memory again.
_MONITOR_SECONDS = 0.5

#: How often a paused run says again that it is paused.
_PAUSE_WARNING_SECONDS = 60.0

#: How many rows of what a run leaves out the log says as a warning; the others are debug, their number is always said.
_LEFT_OUT_SAID = 20

#: What a worker process holds besides its ops, set once when it starts (:func:`_start_worker`): the stream's source.
#: A module global because a process pool's initializer can only leave state behind this way.
_WORKER: Dict[str, Any] = {}


def _start_worker(
    source: Any, steps: Sequence[Any], outputs: str, families: List[Tuple[str, OpMatcher, OpInvoker]]
) -> None:
    """A worker's start: its ops as every parallel route starts a worker with them
    (:func:`~recordstream.flow.execute._start_graph_worker`), and the source kept for every record it builds."""
    _start_graph_worker(steps, outputs, families)
    _WORKER.update(source=source)


def _build(index: int) -> Tuple[Tuple[List[Record], Account], RecordCost]:
    """Record ``index`` of the worker's source through its ops — a list, since a 1 -> N op gives several records and a
    filter none, exactly what the sequential run gives for that record — with the account of what was left out of it,
    and what building it took. The record is READ outside the account: an error of the source is the run's."""

    def build() -> Tuple[List[Record], Account]:
        account = Account()
        return _run_on_graph_worker(_WORKER["source"][index], account), account

    return measure(build)


class _StopAsked(Exception):
    """The run was asked to stop while a record made none: ends the walk, and never leaves this module."""


def _hands_on_fewer(source: Any, depth: int = 0) -> bool:
    """Whether a walk of ``source`` may hand on fewer records than it names: a stream under it holds a filter, so the
    places the walk counts are not the places of its ids. A view reads its records by place."""
    if source is None or depth > MAX_WRAPPER_DEPTH or hasattr(type(source), "indices"):
        return False
    ops = getattr(source, "ops", None)
    held = [one for op in ops for one in _with_held(op)] if isinstance(ops, (list, tuple)) else []
    if any(isinstance(one, FilterTransform) for one in held):
        return True
    under = [getattr(source, "source", None), *(getattr(source, "sources", None) or [])]
    return any(_hands_on_fewer(one, depth + 1) for one in under)


class _Tally:
    """What a run leaves out, record by record as the steps ran them (:data:`~recordstream.core.stream.Noted`): each
    row named by its record and told to the run's listener, and the run stopped where nothing fits."""

    def __init__(self, host: ProgressReporting, source: Any, start: int) -> None:
        self._host = host
        self._source = source  # the run's WHOLE source: a run from a later record names the records of all of it
        self._start = start
        self._ids: Optional[List[str]] = None
        self._first: Optional[LeftOut] = None
        self._rows = 0
        self._records = 0  # the records with a row
        self._made = 0
        self._written_already = 0
        self._placed = not _hands_on_fewer(source)
        self._noted: Tuple[Optional[int], Any] = (None, None)  # the source record the records written now came from
        self.stopped = False

    def noted(self, place: Optional[int], record: Any, account: Account, made: int) -> None:
        """Take one record's account in, before the records made of it are written. A record that made none is where
        the run asks whether to stop: one that made some is asked about once it is written."""
        self._noted = (place, record)
        self._made += made
        self._written_already += account.already_written
        if account.rows:
            self._left_out(place, record, account)
        if not made and self._host._stop_requested():
            self.stopped = True
            raise _StopAsked
        none_fits = self._records >= NOTHING_FITS_AFTER and not (self._made or self._written_already)
        if account.rows and none_fits and not self._host._run_written():
            raise self._nothing_fits(f"none of the first {self._records} records fits")

    def until_stopped(self, records: Iterable[Any]) -> Iterator[Any]:
        """``records``, ended where a stop was asked between them."""
        try:
            yield from records
        except _StopAsked:
            return

    def source_id(self) -> Optional[str]:
        """The id of the source record the records being written were made of — as the source names it, else as the
        record carries it where the source names its records by place alone (``#3``) — ``None`` where the run cannot
        say (its places are not its ids' places, or the stream ran without telling them)."""
        place, record = self._noted
        if place is None or not self._placed:
            return None
        listed = self._name(self._start + place, record)
        if listed.startswith("#"):  # a source with no name: every such source's records are #0, #1, …
            return self._name(None, record) or listed
        return listed or None

    def _left_out(self, place: Optional[int], record: Any, account: Account) -> None:
        self._records += 1
        place = None if place is None or not self._placed else self._start + place
        name = self._name(place, record)
        for row in account.rows:
            row = replace(row, record=name, place=place)
            self._first = self._first or row
            self._rows += 1
            line = f"left out: {record_said(row)} — {row.step}: {row.why}"
            (logger.warning if self._rows <= _LEFT_OUT_SAID else logger.debug)(line)
            self._host._report_left_out(row, self._source)

    def ended(self, written: int, stopped: bool) -> None:
        """Say what the run left out; a run that wrote nothing for it fails — one a person ``stopped`` never does, nor
        a step of a workflow whose steps before it wrote some."""
        wrote = self._host._run_written(written + self._written_already)
        if not self._rows:
            return
        logger.warning(f"Left out {self._rows} (of {self._records} record(s)); {written} written.")
        if not (wrote or stopped):
            count = f"none of the {self._records} records fits" if self._records > 1 else "the one record does not fit"
            raise self._nothing_fits(count)

    def _nothing_fits(self, count: str) -> NothingFits:
        first = cast(LeftOut, self._first)
        return NothingFits(f"{count}, so nothing is written — {record_said(first)}: {first.step}: {first.why}")

    def _name(self, place: Optional[int], record: Any) -> str:
        """The record's id: the one the source gives the record at ``place``, else the one the record carries."""
        if place is None:
            carried = record.get(RECORD_ID) if isinstance(record, dict) else None
            return carried if isinstance(carried, str) else ""
        if self._ids is None:
            try:
                self._ids = record_ids(self._source)
            except Exception as unnamed:  # noqa: BLE001 - a source that names no record is named by places alone
                logger.debug(f"{type(self._source).__name__} names none of its records ({unnamed})")
                self._ids = []
        return self._ids[place] if place < len(self._ids) else ""


def _stream_total(stream: Stream) -> Optional[int]:
    """``len(stream.source)`` when the source is sized, else ``None`` (a glob-based / streaming source)."""
    try:
        return len(stream.source)  # type: ignore[arg-type]
    except (TypeError, AttributeError):
        return None


@configurable
class DatasetProcessor(ProgressReporting):
    """Orchestrate a RecordStream pipeline from source to sink.

    Args:
        stream: The :class:`~recordstream.core.stream.Stream` to execute. Required to run;
            defaulted to ``None`` for zero-arg construction (validated in
            :meth:`run`, the workspace lazy-construction rule).
        sink: Optional sink; when absent, records are materialized to a list.
        show_progress: If ``True``, wrap iteration with a ``rich.progress`` bar.
            The total is derived from ``len(stream.source)`` when available; an
            unsized source falls back to a count-only bar. Default ``False``.
        progress_desc: Optional label for the progress bar (defaults to
            ``"DatasetProcessor"``). Ignored when ``show_progress`` is ``False``.
        workers: How many spawn processes build the records at once — record i is source[i] through the ops,
            the sink gets them in order; ``auto`` (default) builds one record to measure it, then as many as the
            machine's memory, cores and GPU hold, and builds here a stream that cannot be built on workers (a
            source that cannot be indexed, an op that takes the whole stream, a stream that batches, a source or an
            op that does not pickle); 1 builds them here, one at a time. Above 1 no record starts while free
            memory is under the reserve the run leaves the machine.
        start: The first source index built — a run resumed where its sink stopped builds source[start:] and never
            the records before; 0 (default) builds every record; ``resume`` asks the sink how many records it
            already holds (its ``resume_index()``), when the run starts. The source must be indexable.
        stop: The first source index NOT built — the run builds source[start:stop]; None (default) builds to the
            source's end. A stop at or before the start builds nothing. The source must be indexable.
        checked_first: Whether a workflow checks its source before its first step (its plan's ``checked_first``);
            false for a run whose source an earlier step makes — a clone (:class:`~recordstream.workflow.CloneFolder`)
            — checked when its turn comes.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "runnable"

    def __init__(
        self,
        stream: Optional[Stream] = None,
        sink: Optional[Any] = None,
        show_progress: bool = False,
        progress_desc: Optional[str] = None,
        workers: Workers = "auto",
        start: Start = 0,
        stop: Optional[Annotated[int, Interval(ge=0)]] = None,
        checked_first: bool = True,
    ) -> None:
        self.stream = stream
        self.sink = sink
        self.show_progress = show_progress
        self.progress_desc = progress_desc
        self.workers = workers
        self.start = start
        self.stop = stop
        self.checked_first = checked_first

    def run(self) -> None:
        logger.info("Starting DatasetProcessor...")
        if self.stream is None:
            raise ValueError("DatasetProcessor.run() requires a 'stream' — none was configured.")
        workers: Union[int, Literal["auto"]] = "auto" if self.workers == "auto" else int(self.workers)
        # confluid refuses a value under 1 when the processor is BUILT; this catches one set later.
        if workers != "auto" and workers < 1:
            raise ValueError(f"DatasetProcessor: workers must be >= 1; got {self.workers}")
        stream, sink = self._materialized()

        # Drive an executor's progress bar (a GUI canvas) per item — independent of the console
        # ``show_progress`` rich bar; a no-op when no progress callback was injected.
        start = _start_index(self.start, sink)
        tally = _Tally(self, stream.source, start)
        whole = stream.source  # the run's whole source: what its written dataset was made from
        stream = _within(stream, start, self.stop)
        total = _stream_total(stream)
        desc = self.progress_desc or "DatasetProcessor"
        unfit = ""
        reads = _entries_read(sink)
        if reads:
            # A sink that reads some entries only is handed the records walked for them (the stream's cheap path,
            # §18/§19): in the running process, since a walk is no record built on a worker.
            unfit = f"{type(sink).__name__} reads only {', '.join(reads)}: the records are walked for it"
            logger.info(f"workers: {self.workers} → the running process ({unfit})")
            workers = 1
        elif workers == "auto":
            # ``auto`` picks: a stream that cannot be built on workers is built here, as ``workers: 1`` builds it. A
            # count that was asked for is refused instead (:func:`_records_from_workers`).
            unfit = _unfit_for_workers(stream, workers)
            if unfit:
                logger.info(f"workers: auto → the running process ({unfit})")
                workers = 1
        if workers == 1:  # the records are built here, one at a time: one process, told once
            self._report_workers(
                {
                    "asked": self.workers if self.workers == "auto" else int(self.workers),
                    "workers": 1,
                    "building": 1,
                    "processes": 0,
                    "limit": "in_process",
                    "reason": unfit or "workers: 1",
                    "cores": os.cpu_count() or 1,
                }
            )
        records: Iterable[Any] = (
            _walked(stream, reads)
            if reads
            else (
                stream.iter_noting(tally.noted)
                if workers == 1
                else _records_from_workers(stream, workers, self, tally.noted)
            )
        )
        iterator = self._wrap_progress(tally.until_stopped(records), total)
        stopped = False  # a caller's stop request, read after each record (ProgressReporting.set_stop_request)
        count = 0  # the records made

        if sink:
            logger.info(f"Streaming data to sink: {sink.__class__.__name__}")
            # Replicates recordstream.core.stream.Stream.to_sink so we can iterate through
            # our progress wrapper while preserving the Storage context + flush.
            sink_ctx: Any = sink if isinstance(sink, Storage) else nullcontext()
            # A dataset sink keeps the origin of what it writes (recordstream.origin), and each record names the
            # record of the source it was made of (record_id.sourced).
            kept = sink.origin_path() if isinstance(sink, DatasetStorage) else None
            origin = Origin(kept, runs=self, source=whole) if kept is not None else None
            with sink_ctx:
                if origin is not None:
                    origin.keep("running", 0)
                try:
                    for record in iterator:
                        sink.write(sourced(record, tally.source_id()) if origin is not None else record)
                        count += 1
                        self._report_progress(count, total, desc)
                        if self._stop_requested():
                            stopped = True
                            break
                    _close(iterator)
                    sink.flush()
                except BaseException:
                    if origin is not None:
                        origin.keep("failed", count)
                    raise
                if origin is not None:
                    origin.keep("stopped" if stopped else "done", count)
            logger.info(f"Streamed {count} record(s) to sink.")
        else:
            logger.info("No sink provided. Materializing data in-memory.")
            results = []
            for count, record in enumerate(iterator, start=1):
                results.append(record)
                self._report_progress(count, total, desc)
                if self._stop_requested():
                    stopped = True
                    break
            _close(iterator)
            logger.info(f"Processed {len(results)} records.")

        self._report_workers(None)  # its last record built: no process builds one any more
        # a stop asked while the run was paused, or while its records were only left out, ended the records
        stopped = stopped or tally.stopped or self._stop_requested()
        tally.ended(count, stopped)
        logger.info("Stopped as asked: what was written is kept." if stopped else "Processing complete.")

    def plan(self) -> Plan:
        """What :meth:`run` would do (:meth:`_plan`), checked before a workflow's first step or when its turn comes
        (``checked_first``)."""
        plan = self._plan()
        plan.checked_first = self.checked_first
        return plan

    @planning()
    def _plan(self) -> Plan:
        """What :meth:`run` would do, no record built: the source's records, the first one built, how many are
        built, the sink, and what the sink says a run changes on disk (its ``planned_changes()``: the plan's
        actions) — or, when the source cannot be read or the start cannot be found, why, as a failed check. A source
        that would fetch first (:class:`~recordstream.workflow.FetchNeeded`) is not fetched: the actions say what a
        run would fetch, and the records are not counted."""
        title = type(self).__name__
        if self.stream is None:
            return Plan(title=title, checks=[Check("a stream is set", False, "DatasetProcessor needs a 'stream'")])
        stream, sink = self._materialized()
        fetches: List[str] = []
        try:
            records = len(stream.source) if hasattr(stream.source, "__len__") else None  # type: ignore[arg-type]
        except FetchNeeded as needed:
            records, fetches = None, needed.fetches
        except Exception as unreadable:  # noqa: BLE001 - whatever stops the listing is what the plan reports
            said, name = str(unreadable), type(stream.source).__name__
            detail = said if said.startswith(name) else f"{name}: {said}"
            return Plan(title=title, checks=[Check("the source can be read", False, detail)])
        try:
            start = _start_index(self.start, sink)
        except ValueError as refused:
            return Plan(title=title, checks=[Check("the start can be found", False, str(refused))])
        end = records if self.stop is None or records is None else min(records, self.stop)
        details: Dict[str, Any] = {
            "records": records,
            "start": start,
            "to_build": None if end is None else max(end - start, 0),
            "sink": None if sink is None else type(sink).__name__,
        }
        if self.stop is not None:  # a run to the end plans as it always did
            details["stop"] = self.stop
        checks = [] if fetches else [Check("the source can be read", True)]  # one not fetched was not read
        try:
            actions = _planned_changes(sink)
        except Exception as unsure:  # noqa: BLE001 - whatever stops the sink saying it is what the plan reports
            checks.append(Check("the sink can say what a run changes", False, f"{type(sink).__name__}: {unsure}"))
            actions = []
        return Plan(title=title, checks=checks, actions=[*fetches, *actions], details=details)

    def _materialized(self) -> Tuple[Stream, Any]:
        """The stream (its source and ops) and the sink built from the deferred markers a YAML load leaves.

        Confluid keeps Class kwargs deferred (post-construction paradigm) so when the processor was loaded from
        YAML, ``self.stream``, its source, its ops, and ``self.sink`` may all be Fluid stubs; callers need not know.
        """
        from confluid import flow
        from confluid.fluid import Fluid

        stream = flow(self.stream) if isinstance(self.stream, Fluid) else self.stream
        if stream is None:
            raise ValueError("DatasetProcessor requires a 'stream' — none was configured.")
        if isinstance(stream.source, Fluid):
            stream.source = flow(stream.source)
        stream.ops = [flow(op) if isinstance(op, Fluid) else op for op in stream.ops]
        self.stream = stream
        if isinstance(self.sink, Fluid):
            self.sink = flow(self.sink)
        return stream, self.sink

    def _wrap_progress(self, records: Iterable[Any], total: Optional[int]) -> Iterable[Any]:
        """Wrap the records in rich.progress when ``show_progress`` is enabled.

        ``total`` is the source's length when it has one (:func:`_stream_total`) — not every
        DataSource implements ``__len__`` (e.g. glob-based streaming sources); a missing length
        degrades to a count-only bar instead of breaking the run.
        """
        if not self.show_progress:
            return records
        desc = self.progress_desc or "DatasetProcessor"
        return _ProgressIter(records, total=total, desc=desc)


def _walked(stream: Stream, reads: Sequence[str]) -> Iterator[Record]:
    """The records of ``stream`` carrying only ``reads`` — a walk, no record built where the stream answers cheaply.

    A record's id (:data:`~recordstream.record_id.RECORD_ID`) of a stream running no op is the one
    :func:`~recordstream.record_id.record_ids` gives it — the listing's, through every view — so a sink that reads
    ids is handed them with no :class:`~recordstream.sources.IdentifiedSource` in the stream. So it is under steps that
    only keep or drop records (a :class:`~recordstream.transform.FilterTransform`): a record kept is the source's. Any
    other op may add records or change them: they carry an id only where the stream puts one there."""
    others = [entry for entry in reads if entry != RECORD_ID]
    if RECORD_ID in reads and stream.ops and all(isinstance(op, FilterTransform) for op in stream.ops):
        stream = Stream(source=IdentifiedSource(source=stream.source), ops=stream.ops)
    if RECORD_ID not in reads or stream.ops:
        yield from project(stream, reads)
        return
    ids = record_ids(stream)
    if not others:
        yield from ({RECORD_ID: record_id} for record_id in ids)
        return
    for record_id, record in zip(ids, project(stream, others)):
        yield {**record, RECORD_ID: record_id}


def _entries_read(sink: Any) -> Tuple[str, ...]:  # sink: any sink, or None
    """The entries a sink says it reads of a record (``DatasetStorage.reads``), ``()`` for the whole record."""
    return tuple(str(entry) for entry in getattr(sink, "reads", ()) or ())


def _planned_changes(sink: Any) -> List[str]:  # sink: any sink, or None
    """What opening ``sink`` for a run would change on disk, a line each (``delete /x/train/images (807 files,
    1.2G)``) — the sink's own ``planned_changes()``, by shape; nothing for a sink that has none. Asking changes
    nothing."""
    planner = getattr(sink, "planned_changes", None)
    return [str(line) for line in planner()] if callable(planner) else []


def _close(records: Iterable[Any]) -> None:
    """End ``records`` when a run left them early (a stop request): a generator's cleanup — the workers of a run on
    workers — runs now, not when the garbage collector finds it. Nothing for records that cannot be closed."""
    close = getattr(records, "close", None)
    if callable(close):
        close()


def _start_index(start: Start, sink: Any) -> int:
    """The first source index a run builds: ``start`` itself, or — for ``resume`` — how many records the sink already
    holds, asked when the run starts (an earlier step of a workflow may have emptied its folder)."""
    if start != "resume":
        return int(start)
    if sink is None:
        raise ValueError("DatasetProcessor: start: resume asks the sink where it stopped, and there is no sink")
    resume_index = getattr(sink, "resume_index", None)
    if not callable(resume_index):
        raise ValueError(
            f"DatasetProcessor: start: resume asks the sink where it stopped, and {type(sink).__name__} has no "
            "resume_index() — give it one (how many records from index 0 it holds whole) or set start: N"
        )
    return int(resume_index())


def _within(stream: Stream, start: int, stop: Optional[int]) -> Stream:
    """``stream`` building only ``source[start:stop]`` — a copy over a :class:`RangeSource`, the processor's own stream
    left as it was — or ``stream`` itself when ``start`` is 0 and ``stop`` is None."""
    if start == 0 and stop is None:
        return stream
    if start < 0:
        raise ValueError(f"DatasetProcessor: start must be >= 0; got {start}")
    if stop is not None and stop < 0:
        raise ValueError(f"DatasetProcessor: stop must be >= 0; got {stop}")
    source = stream.source
    if not (hasattr(source, "__len__") and hasattr(source, "__getitem__")):
        setting = f"start={start}" if stop is None else f"stop={stop}" if start == 0 else f"start={start}, stop={stop}"
        raise ValueError(
            f"DatasetProcessor: {setting} builds the records source[{start}:{'' if stop is None else stop}], and the "
            f"source ({type(source).__name__}) cannot be indexed — give it len() and [i], or set start: 0 and no stop"
        )
    count = len(cast(Sized, source))
    end = count if stop is None else min(count, stop)
    sliced = copy.copy(stream)
    sliced.source = RangeSource(source, start=start, stop=max(end, start))
    logger.info(
        f"Starting at record {start} of {count}." if stop is None else f"Building records {start} to {end} of {count}."
    )
    return sliced


def _unfit_for_workers(stream: Stream, workers: Union[int, Literal["auto"]]) -> str:
    """Why ``stream`` cannot be built on workers, in words — ``""`` when it can: a source that cannot be indexed, an
    op that takes the whole stream, a stream that batches its records, a source or an op that does not pickle
    (each worker is sent them when it starts: a class defined in a function, a lambda, an open file). ``workers:
    auto`` then builds in the running process; a count that was asked for is refused with this reason."""
    source = stream.source
    if not (hasattr(source, "__len__") and hasattr(source, "__getitem__")):
        return (
            f"workers={workers} builds each record in a worker from its index, and the source "
            f"({type(source).__name__}) cannot be indexed — give it len() and [i], or set workers: 1"
        )
    for position, op in enumerate(stream.ops):
        if isinstance(op, Parallel):
            return (
                f"workers={workers}, and op {position} of the stream ({type(op).__name__}) starts "
                "workers of its own — a worker cannot start workers; set workers: 1 or take the Parallel out"
            )
        if callable(getattr(op, "stream", None)):
            return (
                f"workers={workers}, and op {position} of the stream ({type(op).__name__}) takes the whole stream — "
                "a worker builds one record at a time; set workers: 1"
            )
    chunk_size = int(getattr(stream, "_chunk_size", 0) or 0)
    if chunk_size > 0:
        return f"workers={workers} and a stream that batches its records (chunk_size {chunk_size}) — set workers: 1"
    sent = [(f"the source ({type(source).__name__})", source)]
    sent += [(f"op {position} of the stream ({type(op).__name__})", op) for position, op in enumerate(stream.ops)]
    for what, value in sent:
        try:
            ForkingPickler.dumps(value)  # the pickler a spawn worker is started with
        except Exception as unsent:  # noqa: BLE001 - whatever stops the pickle is the reason given
            return (
                f"workers={workers} sends {what} to each worker, and it does not pickle "
                f"({type(unsent).__name__}: {unsent}) — make it a class or a function of a module (no lambda, no "
                "class defined in a function, no open file), or set workers: 1"
            )
    return ""


def _records_from_workers(
    stream: Stream, workers: Union[int, Literal["auto"]], host: Optional[ProgressReporting], noted: Noted
) -> Iterator[Record]:
    """The stream's records, record ``i`` built as ``source[i]`` through the ops in a spawn worker, yielded in index
    order — what iterating the stream gives, record for record.

    A :class:`~recordstream.resources.WorkerGovernor` decides before each record whether it may start: ``workers``
    records at once at most (``auto``: one, measured, then as many as the machine holds), none while free memory is
    under the reserve. At most ``2 ×`` the planned count are being built or waiting at once: the next index is handed
    out only when there is room, so a run of any length holds a bounded number of records. A record that fails stops
    the run with its own error, in index order; the indices not started yet are cancelled. Low memory never stops
    the run: a record building under the reserve is left to finish, and with none building the run pauses — it reads
    the memory again every :data:`_MONITOR_SECONDS`, warns every :data:`_PAUSE_WARNING_SECONDS`, and goes on when the
    free memory is back over the reserve.

    ``host`` is the run the records are built for: it is told how many records may build and how many do, whenever
    that changes (:meth:`~recordstream.runnable.ProgressReporting.set_workers_listener`), of a pause and of its end
    (:meth:`~recordstream.runnable.ProgressReporting.set_pause_listener`), asked which reserve to keep
    (:meth:`~recordstream.runnable.ProgressReporting.set_reserve_request` — a lower one lets a paused run go on),
    and asked while paused whether to stop: a paused run that is told to stop ends its records there.

    ``noted`` is told of every record as it is handed on, in index order, with the account its worker kept
    (:meth:`~recordstream.core.stream.Stream.iter_noting` tells it of the same, the record itself left in the worker).
    A record left out whole is no measure of what one takes: the next one is measured.
    """
    source = stream.source
    unfit = _unfit_for_workers(stream, workers)
    if unfit:
        raise ValueError(f"DatasetProcessor: {unfit}")
    steps, outputs = linear_steps(stream.ops)
    count = len(cast(Sized, source))  # an indexable source, checked above
    auto = workers == "auto"
    governor = WorkerGovernor(ceiling=(os.cpu_count() or 1) if workers == "auto" else workers, auto=auto)
    if auto:
        logger.info(f"Building {count} record(s), workers: auto — 1 worker builds record 0 to measure it.")
    else:
        logger.info(f"Building {count} record(s) on {workers} workers.")
    pool = ProcessPoolExecutor(
        max_workers=governor.ceiling,
        mp_context=multiprocessing.get_context("spawn"),  # the workspace's start method: no forked state
        initializer=_start_worker,
        initargs=(source, steps, outputs, _extra_op_families()),
    )
    # handed out, not yet yielded
    waiting: Deque[Tuple[int, "Future[Tuple[Tuple[List[Record], Account], RecordCost]]"]] = deque()
    built: Dict[int, Tuple[List[Record], Account]] = {}  # finished records waiting for the ones before them
    told: Optional[int] = None if auto else governor.ceiling  # the count last logged
    logged = False  # whether a measured plan was logged: the first one is news, later moves follow the memory
    holding = False
    paused_at: Optional[float] = None  # when the run paused: under the reserve with no record building
    warned_at = 0.0  # when the pause was last said
    kept_reserve: Optional[int] = None  # the reserve last kept: a caller may lower it while the run goes
    told_workers: Optional[Dict[str, Any]] = None  # what the host was told last of the workers
    started: Dict[int, Any] = {}  # every worker process the pool started, kept to say how it ended (:func:`_ended`)
    next_index = 0
    try:
        while next_index < count or waiting:
            started.update(getattr(pool, "_processes", None) or {})
            for index, future in waiting:  # every finished record's cost, as soon as it is known
                if index not in built and future.done() and future.exception() is None:
                    built[index], cost = future.result()
                    _observed(governor, *built[index], cost)
            reading = read_memory(_worker_pids(pool))
            running = sum(not future.done() for _, future in waiting)
            own_reserve = reserve_for(reading.total)
            governor.asked_reserve = host._reserve_requested() if host is not None else None
            plan = governor.plan(reading)
            reserve = governor.reserve(reading)
            if reserve != kept_reserve:
                if reserve < own_reserve:
                    logger.warning(
                        f"Memory: the reserve is {gigabytes(reserve)}, as asked — the machine's own is "
                        f"{gigabytes(own_reserve)}."
                    )
                kept_reserve = reserve
            # Under the reserve nothing starts whatever the plan says: the hold warning below says so instead.
            if governor.measured and plan.workers != told and reading.available >= reserve:
                line = f"workers: {workers} → {plan.describe()}"
                if not plan.fits:
                    logger.warning(f"{line} — not even one record fits the free memory; building one at a time")
                elif not logged:
                    logger.info(line)
                else:
                    logger.debug(line)
                told, logged = plan.workers, True
            while (
                next_index < count
                and len(waiting) < _WINDOW_PER_WORKER * plan.workers
                and governor.admit(running, reading)
            ):
                waiting.append((next_index, pool.submit(_build, next_index)))
                next_index += 1
                running += 1
            started.update(getattr(pool, "_processes", None) or {})  # the pool starts one as a record is handed out
            now_workers: Dict[str, Any] = {
                "asked": workers,
                "workers": plan.workers,
                "building": running,
                # counted after the hand-out: the pool starts a process as a record is handed to it, so the reading
                # taken before would trail the records building
                "processes": len(_worker_pids(pool)),
                "limit": plan.limit,
                "cores": plan.cores,
            }
            if governor.measured:
                now_workers["record_cores"] = round(plan.record_cores, 2)
            if host is not None and now_workers != told_workers:
                host._report_workers(now_workers)
                told_workers = now_workers
            held = next_index < count and reading.available < reserve
            memory = f"Memory: {gigabytes(reading.available)} free, under the {gigabytes(reserve)} reserve"
            if held and running == 0:  # no record to wait for: only the machine's memory coming back moves the run
                now = time.monotonic()
                if paused_at is None:
                    paused_at = warned_at = now
                    logger.warning(
                        f"{memory} — paused before record {next_index}: no record is building, so the run waits "
                        "for free memory and goes on when it is back."
                    )
                elif now - warned_at >= _PAUSE_WARNING_SECONDS:
                    warned_at = now
                    logger.warning(
                        f"{memory} — still paused before record {next_index}, for {_duration(now - paused_at)}."
                    )
                if host is not None:
                    pause: Dict[str, Any] = {
                        "reason": "memory",
                        "available": reading.available,
                        "reserve": reserve,
                        "own_reserve": own_reserve,
                        "record": next_index,
                        "seconds": now - paused_at,
                    }
                    how = getattr(host, "_reserve_how", None)
                    if how:  # where the run is resumed, as who answers its reserve question said
                        pause["resume"] = dict(how)
                    host._report_pause(pause)
            else:
                if paused_at is not None:
                    logger.info(
                        f"Memory: {gigabytes(reading.available)} free — the run goes on after a pause of "
                        f"{_duration(time.monotonic() - paused_at)}."
                    )
                    paused_at = None
                    if host is not None:
                        host._report_pause(None)
                if held and not holding:
                    logger.warning(
                        f"{memory} — holding record {next_index} until a worker finishes ({running} building)."
                    )
            holding = held
            while waiting and waiting[0][1].done():
                index, future = waiting.popleft()
                if index in built:
                    records, account = built.pop(index)
                else:  # finished since the costs were read — or failed, and result() raises its error
                    (records, account), cost = future.result()
                    _observed(governor, records, account, cost)
                noted(index, None, account, len(records))
                yield from records
            if waiting and not waiting[0][1].done():
                # Only the records still building: a wait returns at once when any record it is handed is done, and
                # the ones built ahead of the first made this loop spin, holding the pool's own thread off the
                # workers' results (measured 2026-12-01: 1.2 records building at a time on 8 workers).
                building = [future for _, future in waiting if not future.done()]
                wait(building, timeout=_MONITOR_SECONDS, return_when=FIRST_COMPLETED)
            elif paused_at is not None:
                if host is not None and host._stop_requested():  # every built record is yielded: nothing is lost
                    logger.info(f"Stopped as asked while paused before record {next_index}.")
                    return
                time.sleep(_MONITOR_SECONDS)
    except BrokenProcessPool as exc:
        pool.shutdown(wait=True, cancel_futures=True)  # every worker ended: each says how
        raise BrokenProcessPool(f"{exc} — {_ended(started)}") from exc
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _ended(processes: Mapping[int, Any]) -> str:
    """How each worker process ended, as its exit code says: killed by a signal (a ``SIGKILL`` no one sent is the
    machine taking its memory back), stopped by the pool once another had died (``SIGTERM``), or exited — code 0
    where it returned, as one whose start failed does, its error then in the run's error output."""
    said = []
    for pid, process in sorted(processes.items()):
        code = process.exitcode
        if code is None:
            how = "still running"
        elif code < 0:
            try:
                name = signal.Signals(-code).name
            except ValueError:
                name = "an unknown signal"
            how = f"killed by signal {-code} ({name})"
        else:
            how = f"exited with code {code}"
        said.append(f"worker {pid} {how}")
    return "; ".join(said) if said else "no worker process had started"


def _observed(governor: WorkerGovernor, records: List[Record], account: Account, cost: RecordCost) -> None:
    """Let the governor plan by what a record took — not by one left out whole, which ended at the step refusing it."""
    if records or not account.rows:
        governor.observe(cost)


def _duration(seconds: float) -> str:
    """``seconds`` as a person reads them: ``40 s``, ``12 min``, ``3 h 05 min``."""
    if seconds < 60:
        return f"{int(seconds)} s"
    minutes = int(seconds // 60)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


def _worker_pids(pool: ProcessPoolExecutor) -> List[int]:
    """The pool's worker processes. Read from the pool's own map of them: the executor lists them nowhere public."""
    return list((getattr(pool, "_processes", None) or {}).keys())


class _ProgressIter:
    """Iterable wrapper that opens a ``rich.progress`` bar at ``__iter__`` time.

    Kept as a class (not a generator) so ``DatasetProcessor._wrap_progress``
    can return a value that is truthy to ``bool()`` even when empty, matching
    the contract of raw ``Stream`` which behaves like a ``Sized`` (``Stream``
    subclasses ``torch.utils.data.Dataset``).
    """

    def __init__(self, stream: Iterable[Any], total: Optional[int], desc: str) -> None:
        self._stream = stream
        self._total = total
        self._desc = desc

    def __iter__(self) -> Iterator[Any]:
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            transient=True,
        ) as progress:
            task = progress.add_task(self._desc, total=self._total)
            for record in self._stream:
                yield record
                progress.update(task, advance=1)


__all__ = ["DatasetProcessor"]
