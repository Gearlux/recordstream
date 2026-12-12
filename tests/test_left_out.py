"""One record's ACCOUNT (``recordstream.left_out``): with one, the kernel notes what a step does not fit and ends that
branch alone; without one it raises, as it always did. The run that hands the accounts in is
``tests/test_processing_left_out.py``, the list kept of them ``tests/test_run_status_left_out.py``."""

import pickle
from typing import Any, ClassVar, Dict, List, Optional

import pytest

from recordstream.core.stream import linear_steps
from recordstream.core.wrappers import FilterOp
from recordstream.flow import Subgraph
from recordstream.flow.execute import run_steps_multi
from recordstream.flow.parse import parse_flow
from recordstream.left_out import MAKES_NONE, Account, LeftOut
from recordstream.ops.enable import Enable
from recordstream.ops.random_apply import RandomApply
from recordstream.ops.sink import SkipDone
from recordstream.transform import ExpandTransform, Pipeline

Record = Dict[str, Any]


class Parts(ExpandTransform):
    """A record per number of ``numbers``, each under ``n``."""

    def expand(self, record: Record) -> List[Record]:
        return [{"n": n} for n in record["numbers"]]


class Under:
    """Refuse a number over 4."""

    def __call__(self, record: Record) -> Record:
        if record["n"] > 4:
            raise ValueError(f"Under: {record['n']} is over 4")
        return record


class Double:
    def __call__(self, record: Record) -> Record:
        return {**record, "n": 2 * record["n"]}


class ReadsBoxes:
    def __call__(self, record: Record) -> Record:
        return {**record, "count": len(record["boxes"])}


class Raises:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def __call__(self, record: Record) -> Record:
        raise self.error


class Written:
    """A done check that says every record is written."""

    def done(self, record: Record) -> bool:
        return True


class Looped(Subgraph):
    """A pipeline whose inside runs twice per record, its one record gathered: a call of its own."""

    ONE_RECORD: ClassVar[bool] = True

    def __call__(self, record: Record) -> Optional[Record]:
        once = self.run_one(record)
        return None if once is None else self.run_one(once)


def run(ops: List[Any], record: Record, account: Optional[Account]) -> List[Any]:
    steps, output = linear_steps(ops)
    return run_steps_multi(record, steps, output, account=account)


def is_small(record: Record) -> bool:
    return bool(record["n"] < 3)


def test_without_an_account_a_refusal_raises() -> None:
    with pytest.raises(ValueError, match="5 is over 4"):
        run([Parts(), Under()], {"numbers": [1, 5, 2]}, None)


def test_only_the_part_refused_is_left_out() -> None:
    account = Account()
    made = run([Parts(), Under()], {"numbers": [1, 5, 2]}, account)
    assert [one["n"] for one in made] == [1, 2]
    assert account.rows == [LeftOut(step="Under", why="5 is over 4", part=(2,))]


def test_a_part_of_a_part_is_named_by_both_numbers() -> None:
    class Thirds(ExpandTransform):
        def expand(self, record: Record) -> List[Record]:
            return [{"n": record["n"] + more} for more in (0, 1, 2)]

    account = Account()
    made = run([Parts(), Thirds(), Under()], {"numbers": [1, 3]}, account)
    assert [one["n"] for one in made] == [1, 2, 3, 3, 4]
    assert account.rows == [LeftOut(step="Under", why="5 is over 4", part=(2, 3))]


def test_a_record_refused_whole_has_no_part() -> None:
    account = Account()
    assert run([Under()], {"n": 5}, account) == []
    assert account.rows == [LeftOut(step="Under", why="5 is over 4")]


def test_a_step_making_nothing_is_a_row() -> None:
    class Nothing:
        def __call__(self, record: Record) -> None:
            return None

    account = Account()
    assert run([Parts()], {"numbers": []}, account) == []
    assert run([Nothing()], {"n": 1}, account) == []
    assert account.rows == [LeftOut(step="Parts", why=MAKES_NONE), LeftOut(step="Nothing", why=MAKES_NONE)]


@pytest.mark.parametrize(
    "wrap",
    [
        lambda op: op,
        lambda op: Enable(ops=[op]),
        lambda op: Pipeline([Double(), op]),
        lambda op: Looped(steps={"double": Double(), "small": op}),
        lambda op: Enable(ops=[Subgraph(steps={"double": Double(), "small": op})]),
    ],
)
def test_what_a_filter_drops_is_no_row(wrap: Any) -> None:
    account = Account()
    assert run([wrap(FilterOp(is_small))], {"n": 4}, account) == []
    assert account.rows == [] and not account.already_written


def test_a_skip_done_says_the_record_is_written() -> None:
    account = Account()
    assert run([SkipDone(check=Written())], {"n": 1}, account) == []
    assert account.rows == [] and account.already_written


def test_a_missing_entry_is_said_in_words() -> None:
    account = Account()
    assert run([ReadsBoxes()], {"n": 1}, account) == []
    assert account.rows == [LeftOut(step="ReadsBoxes", why="it holds no 'boxes'")]


@pytest.mark.parametrize(
    "error, why",
    [
        (KeyError("no entry of the record is a picture"), "no entry of the record is a picture"),
        (ValueError(), "ValueError"),
        (ValueError("Other: a box is empty"), "Other: a box is empty"),
    ],
)
def test_the_words_of_a_row_are_the_steps_own(error: Exception, why: str) -> None:
    account = Account()
    run([Raises(error)], {"n": 1}, account)
    assert account.rows == [LeftOut(step="Raises", why=why)]


@pytest.mark.parametrize("error", [TypeError("x"), OSError("x"), MemoryError("x"), AttributeError("x")])
def test_any_other_error_still_raises(error: Exception) -> None:
    with pytest.raises(type(error)):
        run([Raises(error)], {"n": 1}, Account())


@pytest.mark.parametrize("wrapper", [lambda: RandomApply(op=Under(), probability=1.0), lambda: Enable(ops=[Under()])])
def test_a_step_that_wraps_one_step_is_named_by_it(wrapper: Any) -> None:
    account = Account()
    assert run([wrapper()], {"n": 5}, account) == []
    assert account.rows == [LeftOut(step="Under", why="5 is over 4")]


def test_a_step_that_wraps_several_is_named_by_itself() -> None:
    account = Account()
    assert run([Pipeline([Double(), Under()])], {"n": 3}, account) == []
    assert account.rows == [LeftOut(step="Pipeline", why="Under: 6 is over 4")]


def test_a_pipeline_used_as_a_step_leaves_out_only_the_part_refused_inside_it() -> None:
    account = Account()
    inside = Subgraph(steps={"parts": Parts(), "under": Under()})
    made = run([inside, Double()], {"numbers": [1, 5, 2]}, account)
    assert [one["n"] for one in made] == [2, 4]
    assert account.rows == [LeftOut(step="Under", why="5 is over 4", part=(2,))]  # one row, the inner step's name


def test_a_pipeline_that_makes_no_record_is_one_row() -> None:
    account = Account()
    assert run([Subgraph(steps={"under": Under(), "double": Double()})], {"n": 5}, account) == []
    assert account.rows == [LeftOut(step="Under", why="5 is over 4")]


def test_what_a_filter_inside_a_pipeline_drops_is_no_row() -> None:
    account = Account()
    assert run([Subgraph(steps={"small": FilterOp(is_small), "double": Double()})], {"n": 4}, account) == []
    assert account.rows == []


def test_a_subgraph_with_a_call_of_its_own_is_one_step() -> None:
    account = Account()
    assert run([Looped(steps={"double": Double(), "under": Under()})], {"n": 2}, account) == []
    assert account.rows == [LeftOut(step="Looped", why="Under: 8 is over 4")]


def test_a_graph_with_a_merge_gives_the_rows_a_straight_chain_gives() -> None:
    steps, output = parse_flow(
        {"parts": Parts(), "under": Under(), "both": {"op": Double(), "from": "under", "merge_from": ["parts"]}}, "both"
    )
    account = Account()
    made = run_steps_multi({"numbers": [1, 5, 2]}, steps, output, account=account)
    assert [one["n"] for one in made] == [2, 4]
    assert account.rows == [LeftOut(step="Under", why="5 is over 4", part=(2,))]


def test_a_parameter_read_from_an_entry_the_record_lacks_is_a_row() -> None:
    class Times:
        times = 1

        def __call__(self, record: Record) -> Record:
            return {**record, "n": self.times * record["n"]}

    steps, output = parse_flow({"double": Double(), "by": {"op": Times(), "bind": {"times": "double[scale]"}}}, "by")
    account = Account()
    assert run_steps_multi({"n": 1}, steps, output, account=account) == []
    assert account.rows == [LeftOut(step="Times", why="it holds no 'scale'")]


def test_a_parameter_the_step_refuses_is_a_row() -> None:
    class Times:
        def __call__(self, record: Record) -> Record:
            return record

        times = property(lambda self: 1, lambda self, value: self.refuse(value))

        def refuse(self, value: int) -> None:
            raise ValueError(f"Times: {value} times is too often")

    steps, output = parse_flow({"double": Double(), "by": {"op": Times(), "bind": {"times": "double[n]"}}}, "by")
    account = Account()
    assert run_steps_multi({"n": 1}, steps, output, account=account) == []
    assert account.rows == [LeftOut(step="Times", why="2 times is too often")]
    with pytest.raises(ValueError, match="too often"):
        run_steps_multi({"n": 1}, steps, output)


def test_an_account_pickles() -> None:
    account = Account()
    run([Parts(), Under()], {"numbers": [5]}, account)
    run([SkipDone(check=Written())], {"n": 1}, account)
    again = pickle.loads(pickle.dumps(account))
    assert again.rows == [LeftOut(step="Under", why="5 is over 4", part=(1,))] and again.already_written
