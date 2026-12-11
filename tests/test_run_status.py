"""`RunStatus`: a run that says how it went, in one file beside what it writes.

It runs one runnable and keeps ``path``: ``running`` when the run starts (with its process and machine) and while it
goes (the records done), then ``success``, ``failed`` (with the reason, the error raised again) or ``stopped``. A run
that was killed leaves ``running`` behind: :func:`run_status`, what a reader asks, says ``interrupted`` once the
process that wrote it is gone. A second run on the same file is refused while the first one lives.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
from confluid import configurable

from recordstream.runnable import ProgressReporting
from recordstream.workflow import RunStatus, Sequence, WorkflowError, plan_of, run_status


@configurable
class _Counts(ProgressReporting):
    """A runnable that reports ``records`` records one by one, then fails when ``fails`` says so."""

    def __init__(self, records: int = 3, fails: str = "", seen: Any = None) -> None:
        self.records = records
        self.fails = fails
        self.seen = seen  # a list the status file's text is appended to, read while the run goes

    def run(self) -> None:
        for done in range(1, self.records + 1):
            self._report_progress(done, self.records, "counting")
            if self._stop_requested():
                return
        if self.fails:
            raise ValueError(self.fails)


def read(path: Path) -> Dict[str, Any]:
    return dict(json.loads(path.read_text()))


class TestARunSaysHowItWent:
    def test_a_run_that_ends_is_a_success_with_its_records(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        RunStatus(step=_Counts(records=3), path=str(file)).run()
        said = read(file)
        assert said["status"] == "success"
        assert said["records"] == 3
        assert said["counts"] == [3]
        assert said["pid"] == os.getpid()
        assert said["started"] <= said["ended"]
        assert "reason" not in said

    def test_it_says_running_while_the_step_runs(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        during: List[Dict[str, Any]] = []

        class Looks:
            def run(self) -> None:
                during.append(read(file))

        RunStatus(step=Looks(), path=str(file)).run()
        assert during[0]["status"] == "running"
        assert during[0]["pid"] == os.getpid()
        assert during[0]["host"]
        assert read(file)["status"] == "success"

    def test_a_step_that_raises_is_failed_with_its_reason_and_the_error_is_raised_again(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        with pytest.raises(ValueError, match="the disk is full"):
            RunStatus(step=_Counts(records=2, fails="the disk is full"), path=str(file)).run()
        said = read(file)
        assert said["status"] == "failed"
        assert said["reason"] == "the disk is full"
        assert said["records"] == 2

    def test_a_run_asked_to_stop_is_stopped_with_what_it_did(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        status = RunStatus(step=_Counts(records=5), path=str(file))
        status.set_stop_request(lambda: True)
        status.run()
        said = read(file)
        assert said["status"] == "stopped"
        assert said["records"] == 1

    def test_a_run_interrupted_from_the_keyboard_is_stopped(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"

        class Interrupted:
            def run(self) -> None:
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            RunStatus(step=Interrupted(), path=str(file)).run()
        assert read(file)["status"] == "stopped"

    def test_each_step_of_a_sequence_is_counted_on_its_own(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        steps = Sequence(steps=[_Counts(records=1), _Counts(records=1), _Counts(records=4)])
        RunStatus(step=steps, path=str(file)).run()
        said = read(file)
        assert said["counts"] == [1, 1, 4]
        assert said["records"] == 6

    def test_the_progress_and_the_stop_request_reach_the_step(self, tmp_path: Path) -> None:
        seen: List[float] = []
        status = RunStatus(step=_Counts(records=3), path=str(tmp_path / "out.run.json"))
        status.set_progress_callback(lambda value, total, desc: seen.append(value))
        status.run()
        assert seen == [1.0, 2.0, 3.0]

    def test_a_step_that_waits_for_the_machine_is_paused_in_the_file_until_it_goes_on(self, tmp_path: Path) -> None:
        """The file says what the step told of its pause while it waits, the run's own listener is told the same,
        and a run that went on — or ended — says no pause."""
        file = tmp_path / "out.run.json"
        during: List[Dict[str, Any]] = []
        told: List[Any] = []
        pause = {"reason": "memory", "available": 3, "reserve": 4, "own_reserve": 4, "record": 7, "seconds": 0.5}

        class Waits(ProgressReporting):
            def run(self) -> None:
                self._report_pause(pause)
                during.append(read(file))
                self._report_pause(None)
                during.append(read(file))
                self._report_pause(pause)  # still paused when the run ends

        run = RunStatus(step=Waits(), path=str(file))
        run.set_pause_listener(told.append)
        run.run()
        assert during[0]["status"] == "running" and during[0]["paused"] == pause
        assert "paused" not in during[1]
        assert told == [pause, None, pause]
        assert read(file)["status"] == "success" and "paused" not in read(file)

    def test_a_step_that_builds_records_says_its_workers_in_the_file_until_it_built_the_last(
        self, tmp_path: Path
    ) -> None:
        """The file says what the step told of its workers while it builds, at once when their count changes; the run's
        own listener is told the same; a run that ended says no workers."""
        file = tmp_path / "out.run.json"
        during: List[Dict[str, Any]] = []
        told: List[Any] = []
        one = {"asked": "auto", "workers": 1, "building": 1, "processes": 0, "limit": "measuring", "cores": 8}
        four = {**one, "workers": 4, "building": 4, "processes": 4, "limit": "cores", "record_cores": 2.0}

        class Builds(ProgressReporting):
            def run(self) -> None:
                self._report_workers(one)
                during.append(read(file))
                self._report_workers(four)
                during.append(read(file))
                self._report_workers(None)
                during.append(read(file))
                self._report_workers(four)  # still building when the run ends

        run = RunStatus(step=Builds(), path=str(file))
        run.set_workers_listener(told.append)
        run.run()
        assert [said.get("workers") for said in during] == [one, four, None]
        assert told == [one, four, None, four]
        assert read(file)["status"] == "success" and "workers" not in read(file)

    def test_the_files_folder_is_made(self, tmp_path: Path) -> None:
        file = tmp_path / "derived" / "deep" / "out.run.json"
        RunStatus(step=_Counts(), path=str(file)).run()
        assert read(file)["status"] == "success"

    def test_a_status_with_no_file_is_refused_before_the_step_runs(self) -> None:
        ran: List[int] = []

        class Runs:
            def run(self) -> None:
                ran.append(1)

        with pytest.raises(WorkflowError, match="path"):
            RunStatus(step=Runs()).run()
        assert not ran

    def test_its_plan_holds_the_steps_plan_and_names_the_file(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        plan = plan_of(RunStatus(step=_Counts(), path=str(file)))
        assert [step.title for step in plan.steps] == ["_Counts"]
        assert any(str(file) in action for action in plan.actions)
        assert not file.exists()


class TestWhatAReaderIsTold:
    def test_no_file_is_no_status(self, tmp_path: Path) -> None:
        assert run_status(tmp_path / "none.run.json") == {}

    def test_a_file_that_is_no_status_is_no_status(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        file.write_text("[not a status")
        assert run_status(file) == {}

    def test_a_finished_run_is_read_as_written(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        RunStatus(step=_Counts(records=2), path=str(file)).run()
        assert run_status(file) == read(file)

    def test_running_by_a_process_that_is_gone_is_interrupted(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        script = (
            "import sys\n"
            "from recordstream.workflow import RunStatus\n"
            "class Dies:\n"
            "    def run(self):\n"
            "        import os\n"
            "        os._exit(9)\n"
            "RunStatus(step=Dies(), path=sys.argv[1]).run()\n"
        )
        ended = subprocess.run([sys.executable, "-c", script, str(file)], check=False)
        assert ended.returncode == 9
        assert read(file)["status"] == "running"
        said = run_status(file)
        assert said["status"] == "interrupted"
        assert "no longer runs" in said["reason"]

    def test_running_on_another_machine_stays_running(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        file.write_text(json.dumps({"status": "running", "pid": 1, "host": "another-machine", "created": 0.0}))
        assert run_status(file)["status"] == "running"

    def test_a_second_run_is_refused_while_the_first_one_lives(self, tmp_path: Path) -> None:
        file = tmp_path / "out.run.json"
        refused: List[str] = []

        class RunsAgain:
            def run(self) -> None:
                try:
                    RunStatus(step=_Counts(), path=str(file)).run()
                except WorkflowError as exc:
                    refused.append(str(exc))

        RunStatus(step=RunsAgain(), path=str(file)).run()
        assert refused and "already running" in refused[0]
        assert read(file)["status"] == "success"


def test_the_status_words_are_one_type() -> None:
    """``RunState`` is the type of a status a run's file says: its five words, no other."""
    from typing import get_args

    from recordstream.workflow import FAILED, INTERRUPTED, RUNNING, STOPPED, SUCCESS, RunState

    assert get_args(RunState) == (RUNNING, SUCCESS, FAILED, STOPPED, INTERRUPTED)
