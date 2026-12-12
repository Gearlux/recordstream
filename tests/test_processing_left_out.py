"""A run carries on past a record a step does not fit, and tells its listener of each one it leaves out
(``DatasetProcessor``, ``ProgressReporting.set_left_out_listener``) — with the records built here and on workers alike.

The source and the ops are module-level so a spawn worker can import them."""

from typing import Any, ClassVar, Dict, Iterable, Iterator, List, Optional, Tuple

import pytest

from recordstream import processing
from recordstream.core import Stream
from recordstream.core.wrappers import FilterOp
from recordstream.items import Record
from recordstream.left_out import NOTHING_FITS_AFTER, LeftOut, NothingFits, record_said
from recordstream.ops.sink import SkipDone
from recordstream.processing import DatasetProcessor
from recordstream.record_id import record_ids
from recordstream.resources import MemoryReading, RecordCost, WorkerGovernor
from recordstream.sources import IdentifiedSource
from recordstream.transform import ExpandTransform
from recordstream.workflow import Sequence

GB = 2**30
NUMBERS = {"a": [1], "b": [1, 5, 2], "c": [], "d": [3]}


def _roomy(pids: Iterable[int] = ()) -> MemoryReading:
    return MemoryReading(available=100 * GB, total=128 * GB, processes=len(list(pids)))


@pytest.fixture(autouse=True)
def _a_machine_with_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runs here read a machine with room to spare: what this machine has free is not what they test."""
    monkeypatch.setattr(processing, "read_memory", _roomy)


class Records:
    """What a source here has besides its length and its records: a walk over them."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Record:
        raise NotImplementedError

    def __iter__(self) -> Iterator[Record]:
        for index in range(len(self)):
            yield self[index]


class Named(Records):
    """Records named by the keys of ``numbers``, each holding its own list of numbers."""

    reads: ClassVar[List[int]] = []

    def __init__(self, numbers: Dict[str, List[int]], fail_at: Optional[int] = None) -> None:
        self.numbers = numbers
        self.fail_at = fail_at

    def record_keys(self) -> List[str]:
        return list(self.numbers)

    def __len__(self) -> int:
        return len(self.numbers)

    def __getitem__(self, index: int) -> Record:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index == self.fail_at:
            raise ValueError(f"record {index} cannot be read")
        self.reads.append(index)
        return {"numbers": list(self.numbers.values())[index]}


class Unnamed(Records):
    """Records with no name of their own."""

    def __init__(self, numbers: List[List[int]]) -> None:
        self.numbers = numbers

    def __len__(self) -> int:
        return len(self.numbers)

    def __getitem__(self, index: int) -> Record:
        if not 0 <= index < len(self):
            raise IndexError(index)
        return {"numbers": self.numbers[index]}


class OnlyIterable:
    def __iter__(self) -> Iterator[Record]:
        yield {"numbers": [1]}
        yield {"numbers": [5]}


class Parts(ExpandTransform):
    """A record per number of ``numbers``, each under ``n``."""

    def expand(self, record: Record) -> List[Record]:
        kept = {key: value for key, value in record.items() if key != "numbers"}
        return [{**kept, "n": n} for n in record["numbers"]]


class Under:
    """Refuse a number over 4."""

    def __call__(self, record: Record) -> Record:
        if record["n"] > 4:
            raise ValueError(f"Under: {record['n']} is over 4")
        return record


class Over:
    """Refuse a number under 3."""

    def __call__(self, record: Record) -> Record:
        if record["n"] < 3:
            raise ValueError(f"Over: {record['n']} is under 3")
        return record


class AsRead:
    """A step over the whole stream, handing each record on; ``refuse`` is the number it raises at."""

    def __init__(self, refuse: Optional[int] = None) -> None:
        self.refuse = refuse

    def stream(self, records: Iterator[Optional[Record]]) -> Iterator[Optional[Record]]:
        for record in records:
            if record is not None and record["n"] == self.refuse:
                raise ValueError(f"AsRead: no {self.refuse}")
            yield record


class ListSink:
    def __init__(self, refuse: Optional[int] = None) -> None:
        self.numbers: List[int] = []
        self.refuse = refuse

    def write(self, record: Record) -> None:
        if record.get("n") == self.refuse:
            raise ValueError("the disk says no")
        self.numbers.append(record["n"])

    def flush(self) -> None:
        pass


class WrittenAlready:
    """A done check: the records of one number that is in ``numbers``."""

    def __init__(self, numbers: List[int]) -> None:
        self.numbers = numbers

    def done(self, record: Record) -> bool:
        return record["numbers"][0] in self.numbers


def run(source: Any, ops: Optional[List[Any]] = None, sink: Any = None, **kwargs: Any) -> Tuple[List[int], List[Any]]:
    """What a run of ``source`` wrote, and the rows its listener was told of."""
    sink = ListSink() if sink is None else sink
    rows: List[LeftOut] = []
    kwargs.setdefault("workers", 1)
    stop_request = kwargs.pop("stop_request", None)
    stream = Stream(source=source, ops=[Parts(), Under()] if ops is None else ops)
    processor = DatasetProcessor(stream=stream, sink=sink, **kwargs)
    processor.set_left_out_listener(lambda row, of: rows.append(row))
    processor.set_stop_request(stop_request)
    processor.run()
    return sink.numbers, rows


def said(rows: List[LeftOut]) -> List[Tuple[Any, ...]]:
    return [(row.record.rsplit("#")[-1], row.place, row.part, row.step) for row in rows]


@pytest.mark.parametrize("workers", [1, 2, "auto"])
def test_the_rest_is_written_and_each_row_names_its_record(workers: Any) -> None:
    written, rows = run(Named(NUMBERS), workers=workers)
    assert written == [1, 1, 2, 3]
    assert said(rows) == [("b", 1, (2,), "Under"), ("c", 2, (), "Parts")]


@pytest.mark.parametrize("workers", [1, 2])
def test_a_run_from_a_later_record_names_the_record_of_the_whole_source(workers: int) -> None:
    written, rows = run(Named(NUMBERS), start=1, workers=workers)
    assert written == [1, 2, 3]
    assert said(rows) == [("b", 1, (2,), "Under"), ("c", 2, (), "Parts")]


def test_the_listener_is_told_the_whole_source_the_records_are_of() -> None:
    source, told = Named(NUMBERS), []
    processor = DatasetProcessor(stream=Stream(source=source, ops=[Parts(), Under()]), workers=1, start=1)
    processor.set_left_out_listener(lambda row, of: told.append(of))
    processor.run()  # with no sink too
    assert len(told) == 2 and all(of is source for of in told)


def test_a_listener_that_raises_breaks_no_run() -> None:
    sink = ListSink()
    processor = DatasetProcessor(stream=Stream(source=Named(NUMBERS), ops=[Parts(), Under()]), sink=sink, workers=1)
    processor.set_left_out_listener(_broken)
    processor.run()
    assert sink.numbers == [1, 1, 2, 3]


def _broken(row: LeftOut, of: Any) -> None:
    raise RuntimeError("nobody listens")


@pytest.mark.parametrize("workers", [1, 2])
def test_a_hundred_records_left_out_and_none_made_stop_the_run(workers: int) -> None:
    Named.reads.clear()
    with pytest.raises(NothingFits, match="none of the first 100 records fits"):
        run(Named({f"r{i}": [5] for i in range(150)}), workers=workers)
    if workers == 1:
        assert Named.reads == list(range(NOTHING_FITS_AFTER))


def test_one_record_that_fits_lets_the_run_go_on() -> None:
    written, rows = run(Named({"good": [1], **{f"r{i}": [5] for i in range(150)}}))
    assert written == [1] and len(rows) == 150


@pytest.mark.parametrize("workers", [1, 2])
def test_a_run_that_wrote_nothing_fails_at_its_end(workers: int) -> None:
    with pytest.raises(NothingFits) as failed:
        run(Named({"x": [5], "y": [6], "z": [7]}), workers=workers)
    for words in ("none of the 3 records fits", "x, part 1", "Under", "5 is over 4"):
        assert words in str(failed.value)


def test_a_run_a_filter_left_nothing_of_is_no_failure() -> None:
    assert run(Named(NUMBERS), ops=[FilterOp(_never)]) == ([], [])


def _never(record: Record) -> bool:
    return False


@pytest.mark.parametrize("workers", [1, 2])
def test_records_already_written_make_an_empty_run_no_failure(workers: int) -> None:
    ops = [SkipDone(check=WrittenAlready([1, 3])), Parts(), Under()]
    written, rows = run(Named({"a": [1], "b": [5], "d": [3]}), ops=ops, workers=workers)
    assert written == [] and said(rows) == [("b", 1, (1,), "Under")]


@pytest.mark.parametrize("workers", [1, 2])
def test_a_run_is_stopped_while_its_records_are_only_left_out(workers: int) -> None:
    written, rows = run(Named({f"r{i}": [5] for i in range(50)}), stop_request=lambda: True, workers=workers)
    assert written == [] and len(rows) == 1  # it ends at the next record, and never says nothing fits


@pytest.mark.parametrize("workers", [1, 2])
def test_an_error_of_the_source_stops_the_run(workers: int) -> None:
    with pytest.raises(ValueError, match="record 1 cannot be read") as raised:
        run(Named(NUMBERS, fail_at=1), workers=workers)
    assert not isinstance(raised.value, NothingFits)


def test_a_part_nothing_fits_is_no_failure_of_a_run_that_wrote_others() -> None:
    def part(numbers: Dict[str, List[int]]) -> DatasetProcessor:
        return DatasetProcessor(stream=Stream(source=Named(numbers), ops=[Parts(), Under()]), workers=1)

    Sequence(steps=[part(NUMBERS), Sequence(steps=[part({"x": [5]}), part({f"r{i}": [5] for i in range(150)})])]).run()
    with pytest.raises(NothingFits):  # the next run of the same steps counts anew
        Sequence(steps=[part({"x": [5]}), part(NUMBERS)]).run()


def test_a_record_of_a_stream_that_filters_is_never_given_another_records_name() -> None:
    kept = Stream(source=Named({"a": [1], "b": [5], "c": [5]}), ops=[FilterOp(_not_a)])
    rows: List[LeftOut] = []
    processor = DatasetProcessor(stream=Stream(source=_Read(kept), ops=[Parts(), Under()]), workers=1)
    processor.set_left_out_listener(lambda row, of: rows.append(row))
    with pytest.raises(NothingFits):
        processor.run()
    assert [(row.record, row.place) for row in rows] == [("", None), ("", None)]


def _not_a(record: Record) -> bool:
    return bool(record["numbers"] != [1])


class _Read:
    """A source reading a stream, named by what the stream reads."""

    def __init__(self, records: Any) -> None:
        self.source = records

    def record_ids(self) -> List[str]:
        return record_ids(self.source.source)

    def __iter__(self) -> Iterator[Record]:
        yield from self.source


def test_an_error_of_the_sink_stops_the_run() -> None:
    with pytest.raises(ValueError, match="the disk says no"):
        run(Named(NUMBERS), sink=ListSink(refuse=2))


def test_a_record_left_out_is_not_the_one_auto_measures(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: List[RecordCost] = []
    built: List[int] = []
    observe = WorkerGovernor.observe

    def noted(self: WorkerGovernor, cost: RecordCost) -> None:
        observed.append(cost)
        observe(self, cost)

    monkeypatch.setattr(WorkerGovernor, "observe", noted)
    run(Named({"x": [5], "a": [1], "b": [2]}), workers="auto", sink=_Told(built))
    assert built == [1, 2] and len(observed) == 2  # the two records made, never the one left out


class _Told(ListSink):
    def __init__(self, told: List[int]) -> None:
        super().__init__()
        self.numbers = told


def test_a_step_before_one_that_sees_the_whole_stream_names_its_record_and_part() -> None:
    written, rows = run(Named(NUMBERS), ops=[Parts(), Under(), AsRead()])
    assert written == [1, 1, 2, 3]
    assert said(rows) == [("b", 1, (2,), "Under"), ("c", 2, (), "Parts")]


def test_a_step_after_one_that_sees_the_whole_stream_names_the_record_by_its_own_id() -> None:
    written, rows = run(IdentifiedSource(Named({"a": [1], "d": [3]})), ops=[Parts(), AsRead(), Over()])
    assert written == [3] and said(rows) == [("a", None, (), "Over")]
    written, rows = run(Named({"a": [1], "d": [3]}), ops=[Parts(), AsRead(), Over()])
    assert written == [3] and rows == [LeftOut(step="Over", why="1 is under 3")]


def test_a_step_that_sees_the_whole_stream_stops_the_run_when_it_raises() -> None:
    with pytest.raises(ValueError, match="no 2") as raised:  # its own loop over the records has ended with it
        run(Named(NUMBERS), ops=[Parts(), Under(), AsRead(refuse=2)])
    assert not isinstance(raised.value, NothingFits)


def test_a_record_of_a_source_without_names_is_said_by_its_place() -> None:
    _, rows = run(Unnamed([[1], [5]]))
    assert [(row.record, row.place) for row in rows] == [("#1", 1)]
    assert record_said(rows[0]) == "record 2, part 1"


def test_a_source_that_can_only_be_iterated_gives_the_place_alone() -> None:
    _, rows = run(OnlyIterable())
    assert [(row.record, row.place) for row in rows] == [("", 1)]
    assert record_said(rows[0]) == "record 2, part 1"


@pytest.mark.parametrize(
    "row, words",
    [
        (LeftOut("S", "w", record="$DATA_ROOT#captures/a.png", place=4), "captures/a.png"),
        (LeftOut("S", "w", part=(2,), record="file:///x#a.png", place=4), "a.png, part 2"),
        (LeftOut("S", "w", part=(2, 3), record="x#a.png@boxes.1"), "a.png@boxes.1, part 2.3"),
        (LeftOut("S", "w"), "a record"),
    ],
)
def test_a_record_is_said_by_what_names_it(row: LeftOut, words: str) -> None:
    assert record_said(row) == words


def test_a_stream_that_batches_notes_nothing_and_raises() -> None:
    with pytest.raises(ValueError, match="5 is over 4"):
        DatasetProcessor(stream=Stream(source=Named(NUMBERS), ops=[Parts(), Under()]).batch(2), workers=1).run()


def test_a_workflow_hands_the_listener_to_the_step_it_runs() -> None:
    rows: List[LeftOut] = []
    steps = [
        DatasetProcessor(stream=Stream(source=Named(numbers), ops=[Parts(), Under()]), sink=ListSink(), workers=1)
        for numbers in (NUMBERS, {"e": [4], "f": [9]})
    ]
    workflow = Sequence(steps=steps)
    workflow.set_left_out_listener(lambda row, of: rows.append(row))
    workflow.run()
    assert said(rows) == [("b", 1, (2,), "Under"), ("c", 2, (), "Parts"), ("f", 1, (1,), "Under")]
