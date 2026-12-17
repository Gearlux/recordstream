"""``DatasetProcessor(workers=N)``: record ``i`` is ``source[i]`` run through the stream's ops in one of N spawn
workers, and the sink receives the records in index order — the records a sequential run gives, in its order.

The source and the ops are module-level so a spawn worker can import them. A source here builds record ``i`` from
``i`` alone (a generator drawing record ``i`` from ``(seed, i)`` is the case this exists for), so a worker builds it
exactly as the main process would.
"""

import os
import re
import signal
import time
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import pytest
from pydantic import ValidationError

from recordstream import processing
from recordstream.core import Stream
from recordstream.core.wrappers import FilterOp
from recordstream.items import Record
from recordstream.ops.parallel import Parallel
from recordstream.processing import DatasetProcessor, Workers
from recordstream.resources import MemoryReading, RecordCost
from recordstream.runs import RUN_VARIABLE
from recordstream.transform import ExpandTransform, JoinTransform

GB = 2**30


def _roomy(pids: Iterable[int] = ()) -> MemoryReading:
    return MemoryReading(available=100 * GB, total=128 * GB, processes=len(list(pids)))


@pytest.fixture(autouse=True)
def _a_machine_with_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runs here read a machine with room to spare: what this machine has free is not what they test. The tests
    of the memory guard read a machine of their own."""
    monkeypatch.setattr(processing, "read_memory", _roomy)


class IndexedRecords:
    """Record ``i``: values drawn from a generator seeded by ``i``, the process that built it; ``fail_at`` refuses."""

    def __init__(self, count: int = 12, fail_at: Optional[int] = None) -> None:
        self.count = count
        self.fail_at = fail_at

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Record:
        if not 0 <= index < self.count:
            raise IndexError(index)
        if index == self.fail_at:
            raise ValueError(f"record {index} cannot be built")
        return {"index": index, "values": np.random.default_rng(index).standard_normal(256), "pid": os.getpid()}

    def __iter__(self) -> Iterator[Record]:
        for index in range(len(self)):
            yield self[index]


class EndsItsProcess(IndexedRecords):
    """Record ``at`` ends the process building it: killed by ``kill``, else exited with ``code``."""

    def __init__(self, at: int = 0, kill: Optional[int] = None, code: int = 3) -> None:
        super().__init__(count=4)
        self.at, self.kill, self.code = at, kill, code

    def __getitem__(self, index: int) -> Record:
        if index == self.at:
            if self.kill is not None:
                os.kill(os.getpid(), self.kill)
            os._exit(self.code)
        return super().__getitem__(index)


class OnlyIterable:
    """A source that can be iterated but not indexed."""

    def __iter__(self) -> Iterator[Record]:
        yield {"index": 0}


class Halves(ExpandTransform):
    """A 1 -> N op: a record becomes its two halves."""

    def expand(self, record: Record) -> List[Record]:
        values = record["values"]
        return [dict(record, values=values[:128], half=0), dict(record, values=values[128:], half=1)]


class Counted(JoinTransform):
    """An op over the whole stream: one record, how many there were."""

    def stream(self, records: Iterable[Optional[Record]]) -> Iterator[Optional[Record]]:
        yield {"count": sum(1 for _ in records)}


class SlowFirst:
    """Holds record 0 for ``seconds``, so the records after it are built before it."""

    def __init__(self, seconds: float = 1.0) -> None:
        self.seconds = seconds

    def __call__(self, record: Record) -> Record:
        if record["index"] == 0:
            time.sleep(self.seconds)
        return record


def keep_not_a_multiple_of_three(record: Record) -> bool:
    return bool(record["index"] % 3 != 0)


class ListSink:
    """Keeps what it is given, in order."""

    def __init__(self) -> None:
        self.records: List[Record] = []
        self.flushed = False

    def write(self, record: Record) -> None:
        self.records.append(record)

    def flush(self) -> None:
        self.flushed = True


def _run(
    workers: Workers,
    source: Any = None,
    ops: Optional[List[Any]] = None,
    pause_listener: Any = None,
    reserve_request: Any = None,
    stop_request: Any = None,
    workers_listener: Any = None,
    **kwargs: Any,
) -> ListSink:
    sink = ListSink()
    SINKS.append(sink)
    stream = Stream(source=IndexedRecords() if source is None else source, ops=ops)
    processor = DatasetProcessor(stream=stream, sink=sink, workers=workers, **kwargs)
    processor.set_pause_listener(pause_listener)
    processor.set_reserve_request(reserve_request)
    processor.set_stop_request(stop_request)
    processor.set_workers_listener(workers_listener)
    processor.run()
    return sink


def _seen(records: List[Record]) -> List[Tuple[Any, ...]]:
    """Each record as (index, half, values) — everything but the process that built it."""
    return [(r["index"], r.get("half"), r["values"].tobytes()) for r in records]


class TestTheSameRecordsInTheSameOrder:
    def test_workers_give_the_records_a_sequential_run_gives(self) -> None:
        ops = [FilterOp(keep_not_a_multiple_of_three), Halves()]
        sequential, parallel = _run(1, ops=ops), _run(3, ops=ops)
        assert len(sequential.records) == 2 * 8  # 12 records, 4 dropped, each of the rest in two halves
        assert _seen(parallel.records) == _seen(sequential.records)
        assert parallel.flushed

    def test_each_record_is_built_in_a_worker(self) -> None:
        sequential, parallel = _run(1), _run(2)
        assert {r["pid"] for r in sequential.records} == {os.getpid()}
        assert os.getpid() not in {r["pid"] for r in parallel.records}

    def test_more_workers_than_records(self) -> None:
        assert _seen(_run(8, source=IndexedRecords(count=3)).records) == _seen(
            _run(1, source=IndexedRecords(3)).records
        )

    def test_an_empty_source(self) -> None:
        assert _run(2, source=IndexedRecords(count=0)).records == []

    def test_without_a_sink_the_records_are_still_built(self) -> None:
        DatasetProcessor(stream=Stream(source=IndexedRecords(count=4)), workers=2).run()


class TestTheLoopWaitsForTheRecordsStillBuilding:
    def test_records_built_ahead_of_the_first_never_make_it_spin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Measured 2026-12-01: the loop waited on every record handed out, and a wait returns at once when ANY of
        them is done — so while record 0 built, the records after it, built already, made the loop ask for a plan
        729 407 times in 9.6 s. The spin held the pool's own thread off the workers' results: on 8 workers 1.2
        records built at a time on average (123 recordings: 48.3 s, 5.2 s waiting on the records still building)."""
        from recordstream.resources import WorkerGovernor

        asked = [0]
        real = WorkerGovernor.plan

        def counted(self: WorkerGovernor, reading: MemoryReading) -> Any:
            asked[0] += 1
            return real(self, reading)

        monkeypatch.setattr(WorkerGovernor, "plan", counted)
        sink = _run(2, source=IndexedRecords(count=6), ops=[SlowFirst(1.0)])
        assert [r["index"] for r in sink.records] == list(range(6))
        assert asked[0] < 200, f"the loop asked for a plan {asked[0]} times while one record built for 1 s"


class TestProgress:
    def test_every_record_is_reported_as_it_reaches_the_sink(self) -> None:
        reports: List[Tuple[float, Optional[float], str]] = []
        processor = DatasetProcessor(stream=Stream(source=IndexedRecords(count=5)), sink=ListSink(), workers=2)
        processor.set_progress_callback(lambda value, total, desc: reports.append((value, total, desc)))
        processor.run()
        assert reports == [(float(i), 5.0, "DatasetProcessor") for i in range(1, 6)]

    def test_the_console_bar_wraps_the_workers_records(self) -> None:
        sink = _run(2, source=IndexedRecords(count=4), show_progress=True)
        assert [r["index"] for r in sink.records] == [0, 1, 2, 3]


class _StepPool:
    """Stands in for the process pool, in this process: a task submitted stays BUILDING until the run waits, and each
    wait finishes the oldest building one — except the tasks of ``FINISH_AT_ONCE``, which finish when submitted.

    It counts, at each submit, the records handed out and not yet in the sink (``most_held``) and the records
    building (``most_building``)."""

    def __init__(
        self,
        max_workers: int,
        mp_context: Any = None,
        initializer: Optional[Callable[..., None]] = None,
        initargs: Tuple[Any, ...] = (),
    ) -> None:
        self.max_workers = max_workers
        self.building: List[Tuple[Future, Callable[[], Any]]] = []  # type: ignore[type-arg]
        self.submitted = 0
        self.most_held = 0
        self.most_building = 0
        self.building_at_first_wait: Optional[int] = None
        if initializer is not None:
            initializer(*initargs)
        POOLS.append(self)

    def submit(self, fn: Callable[..., Any], index: int) -> "Future[Any]":
        future: "Future[Any]" = Future()
        self.building.append((future, lambda: fn(index)))
        if index in FINISH_AT_ONCE:
            self._finish(len(self.building) - 1)
        self.submitted += 1
        self.most_held = max(self.most_held, self.submitted - len(SINKS[-1].records))
        self.most_building = max(self.most_building, len(self.building))
        return future

    def finish_oldest(self) -> None:
        if self.building_at_first_wait is None:
            self.building_at_first_wait = len(self.building)
        if self.building:
            self._finish(0)

    def _finish(self, position: int) -> None:
        future, build = self.building.pop(position)
        try:
            future.set_result(build())
        except Exception as error:  # the record's own error, as a worker hands it back
            future.set_exception(error)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        pass


POOLS: List[_StepPool] = []
SINKS: List[ListSink] = []
FINISH_AT_ONCE: set = set()


def _wait_finishes_the_oldest(futures: Any, timeout: Optional[float] = None, return_when: Any = None) -> None:
    POOLS[-1].finish_oldest()


@pytest.fixture
def step_pool(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(processing, "ProcessPoolExecutor", _StepPool)
    monkeypatch.setattr(processing, "wait", _wait_finishes_the_oldest)
    POOLS.clear()
    FINISH_AT_ONCE.clear()
    # the pool's initializer runs in THIS process here: the run it names a worker by (`enter_run`) must not outlive
    # the test, as it does not outlive a worker
    monkeypatch.delenv(RUN_VARIABLE, raising=False)
    yield
    os.environ.pop(RUN_VARIABLE, None)


def _costs(memory: float = 0.01, footprint: float = 0.01, cores: float = 1.0) -> Callable[[Callable[[], Any]], Any]:
    """Stands in for the worker's measurement: every record costs the same."""
    cost = RecordCost(memory=int(memory * GB), footprint=int(footprint * GB), cores=cores)
    return lambda build: (build(), cost)


def _machine(*available: float, total: float = 18) -> Callable[..., MemoryReading]:
    """A machine whose free memory is ``available[k]`` GB at the k-th reading, the last one from then on."""
    readings = list(available)

    def read(pids: Iterable[int] = ()) -> MemoryReading:
        free = readings.pop(0) if len(readings) > 1 else readings[0]
        return MemoryReading(available=int(free * GB), total=int(total * GB))

    return read


@pytest.mark.usefixtures("step_pool")
def test_the_run_holds_at_most_twice_as_many_records_as_workers() -> None:
    """A run of thousands of records must not hold them all: with record 0 slow and the rest done at once, records
    are handed out until twice the workers wait for the sink, and no further."""
    FINISH_AT_ONCE.update(range(1, 50))
    sink = _run(3, source=IndexedRecords(count=50))
    assert [r["index"] for r in sink.records] == list(range(50))
    assert POOLS[0].most_held == 2 * 3


@contextmanager
def _logged(level: str = "INFO") -> Iterator[List[str]]:
    """The loggair messages logged inside the block (loguru: ``caplog`` sees nothing; ``complete()`` flushes)."""
    from loguru import logger

    seen: List[str] = []
    sink_id = logger.add(lambda message: seen.append(message.record["message"]), level=level)
    try:
        yield seen
        logger.complete()
    finally:
        logger.remove(sink_id)


class TestAuto:
    def test_auto_gives_the_records_a_sequential_run_gives(self) -> None:
        ops = [FilterOp(keep_not_a_multiple_of_three), Halves()]
        assert _seen(_run("auto", ops=ops).records) == _seen(_run(1, ops=ops).records)

    def test_auto_is_a_value_and_anything_else_is_refused(self) -> None:
        assert DatasetProcessor(workers="auto").workers == "auto"
        with pytest.raises(ValidationError, match="auto"):
            DatasetProcessor(workers="many")  # type: ignore[arg-type]  # the refusal under test

    @pytest.mark.usefixtures("step_pool")
    def test_one_record_is_measured_then_as_many_as_the_memory_holds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """13 GB free − 2 GB reserve: records of 4 GB × 1.25 and their 0.5 GB workers — two at once."""
        monkeypatch.setattr(processing, "measure", _costs(memory=4, footprint=0.5))
        monkeypatch.setattr(processing, "read_memory", _machine(13))
        with _logged() as seen:
            sink = _run("auto", source=IndexedRecords(count=8))
        assert [r["index"] for r in sink.records] == list(range(8))
        assert (POOLS[0].building_at_first_wait, POOLS[0].most_building) == (1, 2)
        assert POOLS[0].max_workers == os.cpu_count()
        assert "Building 8 record(s), workers: auto — 1 worker builds record 0 to measure it." in seen
        assert any(
            line.startswith(
                "workers: auto → 2 (memory: 13.0 GB free − 2.0 GB reserve, 5.0 GB a record + 0.5 GB a worker; "
            )
            for line in seen
        )

    @pytest.mark.usefixtures("step_pool")
    def test_the_count_follows_the_free_memory_and_only_the_first_plan_is_news(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """13 GB free: two records at once; then 9 GB: one. The first plan is logged as news, the move as detail."""
        monkeypatch.setattr(processing, "measure", _costs(memory=4, footprint=0.5))
        monkeypatch.setattr(processing, "read_memory", _machine(13, 13, 9))
        with _logged("DEBUG") as seen:
            sink = _run("auto", source=IndexedRecords(count=8))
        assert [r["index"] for r in sink.records] == list(range(8))
        plans = [line.split(" (")[0] for line in seen if line.startswith("workers:")]
        assert plans == ["workers: auto → 2", "workers: auto → 1"]

    @pytest.mark.usefixtures("step_pool")
    def test_a_record_too_large_for_the_free_memory_builds_alone_and_says_so(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(processing, "measure", _costs(memory=4, footprint=0.5))
        monkeypatch.setattr(processing, "read_memory", _machine(3.8))
        with _logged("WARNING") as seen:
            sink = _run("auto", source=IndexedRecords(count=4))
        assert len(sink.records) == 4
        assert POOLS[0].most_building == 1
        assert [line for line in seen if line.startswith("workers: auto → 1 (memory: 3.8 GB free")] != []
        assert all(
            line.endswith("— not even one record fits the free memory; building one at a time")
            for line in seen
            if line.startswith("workers:")
        )


class TestWhoIsToldOfTheWorkers:
    """A run tells who listens how many records may build at once, how many do and what decided it — whenever that
    changes — and ``None`` once it built its last record."""

    @pytest.mark.usefixtures("step_pool")
    def test_auto_tells_the_measuring_worker_then_the_count_the_memory_holds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """13 GB free − 2 GB reserve, records of 4 GB × 1.25: one worker measures, then two build at once."""
        monkeypatch.setattr(processing, "measure", _costs(memory=4, footprint=0.5, cores=1.5))
        monkeypatch.setattr(processing, "read_memory", _machine(13))
        told: List[Optional[Dict[str, Any]]] = []
        sink = _run("auto", source=IndexedRecords(count=8), workers_listener=told.append)
        assert len(sink.records) == 8
        assert told[-1] is None and None not in told[:-1]
        first, *rest = told[:-1]
        assert first == {
            "asked": "auto",
            "workers": 1,
            "building": 1,
            "processes": 0,
            "limit": "measuring",
            "cores": os.cpu_count(),
        }
        assert {(said["workers"], said["limit"]) for said in rest if said} == {(2, "memory")}
        assert {said["record_cores"] for said in rest if said} == {1.5}
        assert max(said["building"] for said in rest if said) == 2
        assert all(said["building"] <= said["workers"] for said in told[:-1] if said)

    @pytest.mark.usefixtures("step_pool")
    def test_a_count_asked_for_is_told_as_asked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(processing, "measure", _costs())
        told: List[Optional[Dict[str, Any]]] = []
        _run(3, source=IndexedRecords(count=6), workers_listener=told.append)
        assert told[0] is not None and (told[0]["asked"], told[0]["workers"], told[0]["limit"]) == (3, 3, "ceiling")
        assert max(said["building"] for said in told if said) == 3

    def test_a_run_in_its_own_process_is_told_once_with_why(self) -> None:
        told: List[Optional[Dict[str, Any]]] = []
        _run(1, source=IndexedRecords(count=3), workers_listener=told.append)
        assert told == [
            {
                "asked": 1,
                "workers": 1,
                "building": 1,
                "processes": 0,
                "limit": "in_process",
                "reason": "workers: 1",
                "cores": os.cpu_count(),
            },
            None,
        ]

    def test_auto_on_a_stream_workers_cannot_build_says_why_it_builds_here(self) -> None:
        told: List[Optional[Dict[str, Any]]] = []
        _run("auto", source=OnlyIterable(), workers_listener=told.append)
        assert told[0] is not None and (told[0]["asked"], told[0]["limit"]) == ("auto", "in_process")
        assert "cannot be indexed" in told[0]["reason"]
        assert told[-1] is None

    def test_real_workers_are_told_with_a_process_for_every_record_building(self) -> None:
        """The processes are counted after the records are handed out: never fewer than the records building."""
        told: List[Optional[Dict[str, Any]]] = []
        sink = _run(2, source=IndexedRecords(count=6), workers_listener=told.append)
        assert len(sink.records) == 6
        building = [said for said in told if said and said["building"]]
        assert building and all(said["processes"] >= said["building"] for said in building)

    @pytest.mark.usefixtures("step_pool")
    def test_a_workflow_hands_its_step_who_listens_to_the_workers(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        from recordstream.workflow import RunStatus, Sequence

        monkeypatch.setattr(processing, "measure", _costs())
        told: List[Any] = []
        sink = ListSink()
        SINKS.append(sink)
        step = DatasetProcessor(stream=Stream(source=IndexedRecords(count=3)), sink=sink, workers=2)
        run = RunStatus(step=Sequence(steps=[step]), path=str(tmp_path / "status.json"))
        run.set_workers_listener(told.append)
        run.run()
        assert len(sink.records) == 3
        assert told[0]["asked"] == 2 and told[-1] is None


class TestTheMemoryGuard:
    @pytest.mark.usefixtures("step_pool")
    def test_a_fixed_count_is_lowered_to_what_the_memory_holds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(processing, "measure", _costs(memory=4, footprint=0.5))
        monkeypatch.setattr(processing, "read_memory", _machine(13))
        with _logged() as seen:
            sink = _run(8, source=IndexedRecords(count=12))
        assert [r["index"] for r in sink.records] == list(range(12))
        assert POOLS[0].max_workers == 8
        assert POOLS[0].most_building == 8  # the first eight start before any record is measured
        assert [line for line in seen if line.startswith("workers: 8 → 2 (memory: 13.0 GB free")] != []

    @pytest.mark.usefixtures("step_pool")
    def test_no_record_starts_under_the_reserve(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Three records building; record 0 done, then 1.5 GB free, under the 2 GB reserve: record 3 waits until
        memory is free again."""
        monkeypatch.setattr(processing, "measure", _costs())
        monkeypatch.setattr(processing, "read_memory", _machine(13, 1.5, 13))
        with _logged("WARNING") as seen:
            sink = _run(3, source=IndexedRecords(count=6))
        assert [r["index"] for r in sink.records] == list(range(6))
        assert seen == [
            "Memory: 1.5 GB free, under the 2.0 GB reserve — holding record 3 until a worker finishes (2 building)."
        ]

    @pytest.mark.usefixtures("step_pool")
    def test_under_the_reserve_the_record_building_alone_finishes_and_the_run_pauses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Low memory never stops a run. 1.5 GB free with record 1 building alone: it finishes; still 1.5 GB with
        none building: the run pauses; 13 GB: it goes on to the last record."""
        monkeypatch.setattr(processing, "measure", _costs(memory=4))
        monkeypatch.setattr(processing, "read_memory", _machine(13, 1.5, 1.5, 13))
        monkeypatch.setattr(processing, "_MONITOR_SECONDS", 0.0)
        with _logged() as seen:
            sink = _run(2, source=IndexedRecords(count=4))
        assert [r["index"] for r in sink.records] == [0, 1, 2, 3]
        under = "Memory: 1.5 GB free, under the 2.0 GB reserve"
        assert [line for line in seen if line.startswith("Memory:")] == [
            f"{under} — holding record 2 until a worker finishes (1 building).",
            f"{under} — paused before record 2: no record is building, so the run waits for free memory and goes on "
            + "when it is back.",
            "Memory: 13.0 GB free — the run goes on after a pause of 0 s.",
        ]

    @pytest.mark.usefixtures("step_pool")
    def test_under_the_reserve_before_the_first_record_the_run_pauses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(processing, "read_memory", _machine(1.5, 13))
        monkeypatch.setattr(processing, "_MONITOR_SECONDS", 0.0)
        with _logged("WARNING") as seen:
            sink = _run(2, source=IndexedRecords(count=4))
        assert [r["index"] for r in sink.records] == [0, 1, 2, 3]
        assert [line.split(" — ")[1].split(":")[0] for line in seen] == ["paused before record 0"]

    @pytest.mark.usefixtures("step_pool")
    def test_a_paused_run_says_again_that_it_is_paused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(processing, "read_memory", _machine(1.5, 1.5, 1.5, 13))
        monkeypatch.setattr(processing, "_MONITOR_SECONDS", 0.0)
        monkeypatch.setattr(processing, "_PAUSE_WARNING_SECONDS", 0.0)
        with _logged("WARNING") as seen:
            sink = _run(2, source=IndexedRecords(count=4))
        assert len(sink.records) == 4
        again = "Memory: 1.5 GB free, under the 2.0 GB reserve — still paused before record 0, for 0 s."
        assert seen[1:] == [again, again]

    @pytest.mark.usefixtures("step_pool")
    def test_a_record_that_fails_stops_the_run_in_index_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(processing, "measure", _costs())
        FINISH_AT_ONCE.update({2})
        with pytest.raises(ValueError, match="^record 2 cannot be built$"):
            _run(3, source=IndexedRecords(count=6, fail_at=2))
        assert [r["index"] for r in SINKS[-1].records] == [0, 1]

    @pytest.mark.usefixtures("step_pool")
    def test_a_paused_run_tells_who_listens_and_then_that_it_goes_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(processing, "read_memory", _machine(1.5, 1.5, 13))
        monkeypatch.setattr(processing, "_MONITOR_SECONDS", 0.0)
        told: List[Optional[Dict[str, Any]]] = []
        sink = _run(2, source=IndexedRecords(count=4), pause_listener=lambda pause: told.append(pause))
        assert len(sink.records) == 4
        assert [None if pause is None else {**pause, "seconds": 0} for pause in told] == [
            {
                "reason": "memory",
                "available": int(1.5 * GB),
                "reserve": 2 * GB,
                "own_reserve": 2 * GB,
                "record": 0,
                "seconds": 0,
            }
        ] * 2 + [None]

    @pytest.mark.usefixtures("step_pool")
    def test_a_lowered_reserve_lets_a_paused_run_go_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """1.5 GB free for good, under the 2 GB reserve: the run is paused until its caller asks for 1 GB."""
        monkeypatch.setattr(processing, "measure", _costs())  # this process's own peak would be read as a record's
        monkeypatch.setattr(processing, "read_memory", _machine(1.5))
        monkeypatch.setattr(processing, "_MONITOR_SECONDS", 0.0)
        told: List[Any] = []
        asked: List[Optional[int]] = [None]

        def listen(pause: Optional[Dict[str, Any]]) -> None:
            told.append(pause)
            if len(told) == 3:  # the person presses resume
                asked[0] = 1 * GB

        with _logged("WARNING") as seen:
            sink = _run(2, source=IndexedRecords(count=4), pause_listener=listen, reserve_request=lambda: asked[0])
        assert [r["index"] for r in sink.records] == [0, 1, 2, 3]
        assert told[-1] is None and [pause["reserve"] for pause in told[:-1]] == [2 * GB] * 3
        assert seen[-1] == "Memory: the reserve is 1.0 GB, as asked — the machine's own is 2.0 GB."

    @pytest.mark.usefixtures("step_pool")
    def test_a_reserve_asked_higher_than_the_machines_own_changes_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(processing, "measure", _costs())  # this process's own peak would be read as a record's
        monkeypatch.setattr(processing, "read_memory", _machine(3))
        with _logged("WARNING") as seen:
            sink = _run(2, source=IndexedRecords(count=4), reserve_request=lambda: 8 * GB)
        assert len(sink.records) == 4 and seen == []

    @pytest.mark.usefixtures("step_pool")
    def test_a_paused_run_told_to_stop_ends_and_keeps_what_it_built(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Records 0 and 1 are built, then 1.5 GB for good: the run pauses, and a stop asked then ends it."""
        monkeypatch.setattr(processing, "measure", _costs())
        monkeypatch.setattr(processing, "read_memory", _machine(13, 13, 1.5))
        monkeypatch.setattr(processing, "_MONITOR_SECONDS", 0.0)
        told: List[Any] = []
        with _logged() as seen:
            sink = _run(
                2,
                source=IndexedRecords(count=6),
                pause_listener=told.append,
                stop_request=lambda: bool(told),
            )
        assert [r["index"] for r in sink.records] == list(range(len(sink.records))) and 0 < len(sink.records) < 6
        assert "Stopped as asked: what was written is kept." in seen

    @pytest.mark.usefixtures("step_pool")
    def test_a_workflow_hands_its_step_who_listens_and_the_reserve_asked(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """A paused step of a ``Sequence`` inside a ``RunStatus`` tells the listener the outermost one was handed,
        and goes on at the reserve it was asked."""
        from recordstream.workflow import RunStatus, Sequence

        monkeypatch.setattr(processing, "read_memory", _machine(1.5))
        monkeypatch.setattr(processing, "_MONITOR_SECONDS", 0.0)
        told: List[Any] = []
        sink = ListSink()
        SINKS.append(sink)
        step = DatasetProcessor(stream=Stream(source=IndexedRecords(count=3)), sink=sink, workers=2)
        run = RunStatus(step=Sequence(steps=[step]), path=str(tmp_path / "status.json"))
        run.set_pause_listener(told.append)
        run.set_reserve_request(lambda: GB if told else None)
        run.run()
        assert len(sink.records) == 3
        assert told[0]["record"] == 0 and told[-1] is None

    def test_real_workers_pause_and_go_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Real workers: under the reserve for the first readings, then room — every record is built."""
        monkeypatch.setattr(processing, "read_memory", _machine(1.5, 1.5, 1.5, 100))
        monkeypatch.setattr(processing, "_MONITOR_SECONDS", 0.01)
        with _logged("WARNING") as seen:
            sink = _run(2, source=IndexedRecords(count=4))
        assert [r["index"] for r in sink.records] == [0, 1, 2, 3]
        assert len(seen) == 1 and "paused before record 0" in seen[0]


class TestRefusals:
    def test_a_worker_error_stops_the_run_with_that_error(self) -> None:
        with pytest.raises(ValueError, match="^record 5 cannot be built$"):
            _run(2, source=IndexedRecords(count=12, fail_at=5))

    def test_a_source_that_cannot_be_indexed_is_refused(self) -> None:
        message = (
            "DatasetProcessor: workers=3 builds each record in a worker from its index, and the source (OnlyIterable) "
            "cannot be indexed — give it len() and [i], or set workers: 1"
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            _run(3, source=OnlyIterable())

    def test_a_stream_with_a_parallel_op_is_refused(self) -> None:
        message = (
            "DatasetProcessor: workers=2, and op 0 of the stream (Parallel) starts workers of its own — a worker "
            "cannot start workers; set workers: 1 or take the Parallel out"
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            _run(2, ops=[Parallel(ops=[Halves()], workers=2)])

    def test_a_stream_with_an_op_that_takes_the_whole_stream_is_refused_for_what_it_is(self) -> None:
        """It starts no worker of its own, and no ``Parallel`` is there to take out."""
        message = (
            "DatasetProcessor: workers=2, and op 1 of the stream (Counted) takes the whole stream — a worker builds "
            "one record at a time; set workers: 1"
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            _run(2, ops=[Halves(), Counted()])

    def test_a_stream_that_batches_records_is_refused(self) -> None:
        sink = ListSink()
        stream = Stream(source=IndexedRecords(), chunk_size=4)
        message = "DatasetProcessor: workers=2 and a stream that batches its records (chunk_size 4) — set workers: 1"
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            DatasetProcessor(stream=stream, sink=sink, workers=2).run()

    def test_auto_is_the_default(self) -> None:
        assert DatasetProcessor().workers == "auto"

    def test_auto_builds_a_source_that_cannot_be_indexed_in_the_running_process_and_says_so(self) -> None:
        with _logged() as seen:
            sink = _run("auto", source=OnlyIterable())
        assert sink.records == [{"index": 0}]
        said = [line for line in seen if line.startswith("workers: auto → the running process (")]
        assert len(said) == 1 and "the source (OnlyIterable) cannot be indexed" in said[0]

    def test_auto_builds_a_stream_with_a_parallel_op_in_the_running_process(self) -> None:
        ops = [Parallel(ops=[SlowFirst(seconds=0.0)], workers=2)]
        with _logged() as seen:
            sink = _run("auto", ops=ops)
        assert [record["index"] for record in sink.records] == list(range(12))
        assert any("op 0 of the stream (Parallel) starts workers of its own" in line for line in seen)

    def test_auto_builds_a_stream_with_an_op_that_takes_the_whole_stream_here_and_says_why(self) -> None:
        with _logged() as seen:
            sink = _run("auto", ops=[Counted()])
        assert sink.records == [{"count": 12}]
        said = [line for line in seen if line.startswith("workers: auto → the running process (")]
        assert len(said) == 1 and "op 0 of the stream (Counted) takes the whole stream" in said[0]
        assert "starts workers" not in said[0] and "Parallel" not in said[0]

    def test_auto_builds_a_stream_that_batches_records_in_the_running_process(self) -> None:
        sink = ListSink()
        with _logged() as seen:
            DatasetProcessor(stream=Stream(source=IndexedRecords(), chunk_size=4), sink=sink, workers="auto").run()
        built = [one for batch in sink.records for one in (batch if isinstance(batch, list) else [batch])]
        assert len(built) == 12 and {one["pid"] for one in built} == {os.getpid()}
        assert any("a stream that batches its records (chunk_size 4)" in line for line in seen)

    def test_auto_builds_a_stream_whose_op_cannot_be_sent_to_a_worker_in_the_running_process(self) -> None:
        class Local:  # a class of this function: a spawn worker cannot import it
            def __call__(self, record: Record) -> Record:
                return dict(record, local=True)

        with _logged() as seen:
            sink = _run("auto", ops=[Local()])
        assert [record["index"] for record in sink.records] == list(range(12))
        assert {record["pid"] for record in sink.records} == {os.getpid()}
        assert all(record["local"] for record in sink.records)
        said = [line for line in seen if line.startswith("workers: auto → the running process (")]
        assert len(said) == 1 and "sends op 0 of the stream (Local) to each worker, and it does not pickle" in said[0]

    def test_auto_builds_a_source_that_cannot_be_sent_to_a_worker_in_the_running_process(self) -> None:
        class LocalRecords(IndexedRecords):
            pass

        with _logged() as seen:
            sink = _run("auto", source=LocalRecords(count=3))
        assert len(sink.records) == 3 and {record["pid"] for record in sink.records} == {os.getpid()}
        assert any("sends the source (LocalRecords) to each worker, and it does not pickle" in line for line in seen)

    def test_a_count_refuses_what_cannot_be_sent_to_a_worker_in_words(self) -> None:
        class Local:
            def __call__(self, record: Record) -> Record:
                return record

        message = (
            r"^DatasetProcessor: workers=2 sends op 0 of the stream \(Local\) to each worker, and it does not pickle "
            r"\(AttributeError: .*Local.*\) — make it a class or a function of a module \(no lambda, no class "
            r"defined in a function, no open file\), or set workers: 1$"
        )
        with pytest.raises(ValueError, match=message):
            _run(2, ops=[Local()])

    def test_fewer_than_one_worker_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="greater than or equal to 1"):  # the range mark, at construction
            DatasetProcessor(workers=0)
        processor = DatasetProcessor(stream=Stream(source=IndexedRecords()), sink=ListSink())
        processor.workers = 0  # set after construction: the run refuses it too
        with pytest.raises(ValueError, match="^DatasetProcessor: workers must be >= 1; got 0$"):
            processor.run()


class TestAWorkerThatEndsAbruptly:
    """A worker process that dies breaks the pool: the error says how each worker ended, a kill told from an exit."""

    def test_one_killed_is_named_with_its_signal(self) -> None:
        with pytest.raises(BrokenProcessPool, match=r"worker \d+ killed by signal 9 \(SIGKILL\)"):
            _run(2, source=EndsItsProcess(kill=signal.SIGKILL))

    def test_one_that_exited_is_named_with_its_code(self) -> None:
        with pytest.raises(BrokenProcessPool, match=r"terminated abruptly.* — .*worker \d+ exited with code 3"):
            _run("auto", source=EndsItsProcess(code=3))
