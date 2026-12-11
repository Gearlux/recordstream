"""An op's KIND is its base class: a ``FilterTransform`` keeps a record or drops it (its ``keep``), an
``ExpandTransform`` makes several records of one (its ``expand``) — never a class attribute the engine looks for."""

from typing import Any, List

from recordstream import ExpandTransform, FilterOp, FilterTransform, Record
from recordstream.core import Stream, _op_expands
from recordstream.ops.sink import SkipDone


class Even(FilterTransform):
    """Keeps a record whose ``i`` is even."""

    def keep(self, record: Record) -> bool:
        return bool(record["i"] % 2 == 0)


class Twice(ExpandTransform):
    """Makes two records of one."""

    def expand(self, record: Record) -> List[Record]:
        return [{**record, "half": 0}, {**record, "half": 1}]


class Sometimes(ExpandTransform):
    """Makes several records of one only when it is set to: a kind that answers ``expands`` per instance."""

    def __init__(self, split: bool) -> None:
        self.split = split

    @property
    def expands(self) -> bool:
        return self.split

    def expand(self, record: Record) -> List[Record]:
        return [record, record]

    def __call__(self, record: Record) -> Any:
        return self.expand(record) if self.split else record


class Flagged:
    """Says ``EXPANDS = True`` as the engine's old mark did, and is no ExpandTransform."""

    EXPANDS = True

    def __call__(self, record: Record) -> List[Record]:
        return [record, record]


class TestAFilterTransform:
    def test_it_hands_on_a_record_it_keeps_unchanged_and_drops_the_others(self) -> None:
        record = {"i": 2}
        assert Even()(record) is record
        assert Even()({"i": 1}) is None
        assert [one["i"] for one in Stream(source=[{"i": i} for i in range(5)], ops=[Even()])] == [0, 2, 4]

    def test_filter_op_is_one(self) -> None:
        assert isinstance(FilterOp(lambda record: True), FilterTransform)
        assert FilterOp(lambda record: record["i"] > 0)({"i": 0}) is None

    def test_skip_done_is_one_dropping_what_its_check_says_is_done(self) -> None:
        class Even:
            def done(self, record: Record) -> bool:
                return bool(record["i"] % 2 == 0)

        assert issubclass(SkipDone, FilterTransform)
        assert [one["i"] for one in Stream(source=[{"i": i} for i in range(4)], ops=[SkipDone(Even())])] == [1, 3]
        assert SkipDone()({"i": 0}) == {"i": 0}


class TestAnExpandTransform:
    def test_the_steps_after_it_run_once_per_record_it_makes(self) -> None:
        made = list(Stream(source=[{"i": 0}, {"i": 1}], ops=[Twice()]))
        assert [(one["i"], one["half"]) for one in made] == [(0, 0), (0, 1), (1, 0), (1, 1)]
        assert _op_expands(Twice())

    def test_one_that_expands_only_when_set_to_answers_per_instance(self) -> None:
        assert _op_expands(Sometimes(split=True)) and not _op_expands(Sometimes(split=False))
        assert len(list(Stream(source=[{"i": 0}], ops=[Sometimes(split=False)]))) == 1
        assert len(list(Stream(source=[{"i": 0}], ops=[Sometimes(split=True)]))) == 2

    def test_a_class_attribute_marks_nothing(self) -> None:
        assert not _op_expands(Flagged())
