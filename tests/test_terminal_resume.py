"""A run paused for the machine's memory is resumed by Enter in the terminal it runs in (recordstream.terminal)."""

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from recordstream import processing
from recordstream.core import Stream
from recordstream.processing import DatasetProcessor
from recordstream.terminal import LOWERED_TO, TerminalResume, listen_on
from recordstream.workflow import RunStatus, Sequence
from tests.test_processing_workers import GB, SINKS, IndexedRecords, ListSink, _machine

PAUSE: Dict[str, Any] = {
    "reason": "memory",
    "available": int(1.5 * GB),
    "reserve": 2 * GB,
    "own_reserve": 2 * GB,
    "record": 3,
    "seconds": 1.0,
}


class Terminal(io.StringIO):
    """An input that says it is a terminal."""

    def isatty(self) -> bool:
        return True


class Never(io.StringIO):
    """A terminal nobody types in: reading it ends at once, as a closed input does."""


def test_a_pause_says_once_what_enter_does_and_enter_halves_the_reserve() -> None:
    out = io.StringIO()
    resume = TerminalResume(Never(), out)
    assert resume.asked() is None and not resume.enter()  # Enter while the run goes is nothing
    resume.told(PAUSE)
    resume.told({**PAUSE, "seconds": 2.0})
    assert out.getvalue() == (
        "Paused: 1.5 GB free, under the 2.0 GB reserve. Press Enter to go on with half the reserve (1.0 GB); "
        "Ctrl-C stops the run.\n"
    )
    assert resume.enter() and resume.asked() == int(2 * GB * LOWERED_TO)
    resume.told({**PAUSE, "available": int(0.8 * GB), "reserve": GB})  # still under the lowered one: said again
    assert out.getvalue().splitlines()[-1].startswith("Paused: 0.8 GB free, under the 1.0 GB reserve. Press Enter")
    assert resume.enter() and resume.asked() == GB // 2
    resume.told(None)
    assert not resume.enter() and resume.asked() == GB // 2  # the run goes on with what was asked


def test_only_a_terminal_is_listened_to() -> None:
    class Run:
        how: Optional[Dict[str, Any]] = None

        def set_pause_listener(self, listener: Any) -> None:
            self.listener = listener

        def set_reserve_request(self, request: Any, how: Any = None) -> None:
            self.how = how

    piped = Run()
    assert listen_on(piped, io.StringIO()) is None and piped.how is None
    typed = Run()
    assert listen_on(typed, Terminal()) is not None
    assert typed.how == {"by": "terminal", "key": "Enter", "share": 0.5}
    assert listen_on(object(), Terminal()) is None  # a runnable that tells of no pause


def test_enter_in_the_terminal_lets_a_paused_run_go_on_and_the_status_file_says_where(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """1.5 GB free for good, under the 2 GB reserve: the run is paused until Enter is read from its terminal; while
    it is paused its status file says the terminal resumes it."""
    monkeypatch.setattr(processing, "read_memory", _machine(1.5))
    monkeypatch.setattr(processing, "_MONITOR_SECONDS", 0.0)
    sink = ListSink()
    SINKS.append(sink)
    status = tmp_path / "status.json"
    step = DatasetProcessor(stream=Stream(source=IndexedRecords(count=3)), sink=sink, workers=2)
    run = RunStatus(step=Sequence(steps=[step]), path=str(status))
    out = io.StringIO()
    kept: List[Any] = []

    class Typed(TerminalResume):
        def told(self, pause: Any) -> None:
            if pause is not None and not kept:
                kept.append(json.loads(status.read_text())["paused"])  # the file, as the first pause left it
            super().told(pause)

    resume = Typed(Terminal("\n"), out)  # one Enter waits in the terminal: it is read once the run is paused
    assert resume.attach(run)
    run.run()
    assert len(sink.records) == 3
    assert kept[0]["resume"] == {"by": "terminal", "key": "Enter", "share": 0.5}
    assert out.getvalue().startswith("Paused: 1.5 GB free, under the 2.0 GB reserve. Press Enter")
    assert resume.asked() == GB and "paused" not in json.loads(status.read_text())
