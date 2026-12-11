"""A run PAUSED for the machine's memory is resumed from the terminal it runs in.

A :class:`~recordstream.processing.DatasetProcessor` on workers pauses while the machine's free memory is under its
reserve, and goes on by itself when the memory is back (``docs/runnable.md``). A run started by a program is let on
by that program, which answers a lower reserve (``ProgressReporting.set_reserve_request``). A run started by a person
in a terminal has nobody to answer — so ``recordstream run`` makes the terminal the one who answers:

* when the run pauses, one line says so and what Enter does;
* Enter, while the run is paused, HALVES the reserve it is paused under (:data:`LOWERED_TO`); the run reads it at its
  next look at the memory. A run still under the lowered reserve stays paused, says so, and Enter halves it again;
* Enter while the run goes is nothing; Ctrl-C stops the run as it always did.

The run is told how it is resumed (``set_reserve_request(..., how=...)``), which it puts in what it tells of a pause
— ``resume: {"by": "terminal", "key": "Enter", "share": 0.5}`` — so a ``RunStatus`` file says it and a page reading
that file can tell the person where to go.

Only a run whose input is a terminal is listened to (:func:`listen_on`): one started by a program, a pipe or a
scheduler keeps its input untouched.
"""

import sys
import threading
from typing import Any, Dict, Mapping, Optional, TextIO

from recordstream.resources import gigabytes

#: What Enter lowers the reserve to, as a share of the reserve the run is paused under.
LOWERED_TO = 0.5


class TerminalResume:
    """The pause listener and the reserve question of one run, answered by Enter on ``lines`` (the terminal's input);
    what it says goes to ``out`` (the terminal's error stream)."""

    def __init__(self, lines: Optional[TextIO] = None, out: Optional[TextIO] = None) -> None:
        self._lines = lines if lines is not None else sys.stdin
        self._out = out
        self._lock = threading.Lock()
        self._paused_under: Optional[int] = None  # the reserve the run is paused under now; None while it goes
        self._offered: Optional[int] = None  # the reserve the offer on screen was made for
        self._asked: Optional[int] = None  # the reserve Enter asked for
        self._reader: Optional[threading.Thread] = None

    #: How this resumes a run, as the run tells it with a pause.
    how: Dict[str, Any] = {"by": "terminal", "key": "Enter", "share": LOWERED_TO}

    def attach(self, runnable: Any) -> bool:
        """Make this the one ``runnable`` tells of a pause and asks its reserve; ``False`` (nothing done) for a
        runnable that takes neither."""
        tell = getattr(runnable, "set_pause_listener", None)
        ask = getattr(runnable, "set_reserve_request", None)
        if not callable(tell) or not callable(ask):
            return False
        tell(self.told)
        ask(self.asked, how=dict(self.how))
        return True

    def told(self, pause: Optional[Mapping[str, Any]]) -> None:
        """The run's pause listener: say once per reserve what Enter does, and start reading the terminal."""
        say = None
        with self._lock:
            if pause is None or pause.get("reason") != "memory":
                self._paused_under = self._offered = None
                return
            reserve = int(pause.get("reserve") or 0)
            self._paused_under = reserve
            if reserve != self._offered and reserve > 0:
                self._offered = reserve
                say = (
                    f"Paused: {gigabytes(int(pause.get('available') or 0))} free, under the {gigabytes(reserve)} "
                    f"reserve. Press Enter to go on with half the reserve ({gigabytes(int(reserve * LOWERED_TO))}); "
                    "Ctrl-C stops the run."
                )
            if self._reader is None:
                self._reader = threading.Thread(target=self._read, name="recordstream-terminal-resume", daemon=True)
                self._reader.start()
        if say:
            print(say, file=self._out if self._out is not None else sys.stderr, flush=True)

    def asked(self) -> Optional[int]:
        """The run's reserve question: what Enter asked for, ``None`` until then."""
        with self._lock:
            return self._asked

    def enter(self) -> bool:
        """One Enter: halve the reserve the run is paused under. ``False`` (nothing asked) while the run goes."""
        with self._lock:
            if self._paused_under is None:
                return False
            self._asked = int(self._paused_under * LOWERED_TO)
            return True

    def _read(self) -> None:
        try:
            for _ in iter(self._lines.readline, ""):  # "" is the end of the input: nothing more to read
                self.enter()
        except (OSError, ValueError):  # the input was closed under the reader
            return


def listen_on(runnable: Any, lines: Optional[TextIO] = None) -> Optional[TerminalResume]:
    """Let Enter resume ``runnable``'s paused run when its input (``lines``, else ``sys.stdin``) is a terminal;
    ``None`` — nothing done — when it is not, or the runnable tells of no pause."""
    source = lines if lines is not None else sys.stdin
    try:
        if source is None or not source.isatty():
            return None
    except (OSError, ValueError):
        return None
    resume = TerminalResume(source)
    return resume if resume.attach(runnable) else None


__all__ = ["LOWERED_TO", "TerminalResume", "listen_on"]
