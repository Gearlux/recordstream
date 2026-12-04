"""A plan fetches nothing: a source that would have to fetch before it can be read says so (``FetchNeeded``) while a
plan is made, the plan says what a run would fetch, and the run itself fetches."""

from pathlib import Path
from typing import List

import pytest

from recordstream.core.stream import Stream
from recordstream.processing import DatasetProcessor
from recordstream.sources.range import RangeSource
from recordstream.sources.selection import FileSelection
from recordstream.workflow import FetchNeeded, Plan, Sequence, is_planning, plan_lines, plan_of


class Download:
    """A set whose folder is filled when first asked — the shape of a platform dataset."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.downloads = 0

    def __fspath__(self) -> str:
        if not self.folder.is_dir():
            if is_planning():
                raise FetchNeeded(f"download {self.folder.name}")
            self.downloads += 1
            self.folder.mkdir()
            (self.folder / "a.txt").write_text("a")
        return str(self.folder)


def _run_over(*sets: Download) -> DatasetProcessor:
    return DatasetProcessor(stream=Stream(source=FileSelection(sets=list(sets), formats=[])))


@pytest.fixture()
def sets(tmp_path: Path) -> List[Download]:
    return [Download(tmp_path / "one"), Download(tmp_path / "two")]


def test_a_plan_says_every_fetch_and_makes_none(sets: List[Download]) -> None:
    plan = plan_of(_run_over(*sets))
    assert plan.actions == ["download one", "download two"] and not plan.would_stop and plan.checks == []
    assert plan.details["records"] is None and plan.details["to_build"] is None
    assert [s.downloads for s in sets] == [0, 0] and not any(s.folder.exists() for s in sets)
    assert "      download one" in plan_lines(plan)


def test_a_processors_own_plan_fetches_nothing_either(sets: List[Download]) -> None:
    assert _run_over(sets[0]).plan().actions == ["download one"]
    assert sets[0].downloads == 0 and not is_planning()


def test_a_view_over_the_fetching_source_fetches_nothing(sets: List[Download]) -> None:
    view = RangeSource(source=FileSelection(sets=[sets[0]], formats=[]), stop=1)
    assert plan_of(DatasetProcessor(stream=Stream(source=view))).actions == ["download one"]
    assert sets[0].downloads == 0


def test_a_run_fetches_after_the_workflows_checks(sets: List[Download]) -> None:
    Sequence(steps=[_run_over(*sets)]).run()
    assert [s.downloads for s in sets] == [1, 1]
    assert plan_of(_run_over(*sets)).details["records"] == 2


def test_a_fetch_a_runnables_own_plan_leaves_unhandled_is_its_plan(sets: List[Download]) -> None:
    class Reads:
        def plan(self) -> Plan:
            return Plan(title="Reads", details={"folder": Path(sets[0]).name})

    assert plan_of(Reads()) == Plan(title="Reads", actions=["download one"])
    assert sets[0].downloads == 0 and not is_planning()
