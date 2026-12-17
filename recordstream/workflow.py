"""Higher-order runnables — compose other runnables into a workflow.

A *runnable* is any object exposing a no-arg ``run(self)`` (a trainer, an
evaluator, a :class:`~recordstream.processing.DatasetProcessor`). This module adds
Confluid-``@configurable`` *combinators* that HOLD other runnables and orchestrate
them — the runnable-level analogue of the composing ops (``Pipeline`` /
``Parallel`` / ``Enable``):

* :class:`Sequence` — run a list of runnables in order (the workflow itself).
* :class:`Conditional` — run one of two runnables depending on a condition.
* :class:`Switch` — run one of several runnables keyed by a select value.

The steps a shell script makes around its runs are runnables too:

* :class:`Require` — refuse before anything runs, unless a condition holds.
* :class:`ReplaceFolder` — empty a folder once; a marker in it makes a re-run resume.
* :class:`CloneFolder` — clone a folder once, before a run reads and writes the clone in place.
* :class:`RunConfig` — run one config in its own process (``recordstream run <config> --scope s key=value``).

Every step can say what it would do without doing it — its ``plan()``, a :class:`Plan` —
and :class:`Sequence` makes every step's checks before its first step runs;
``recordstream run <workflow> --dry-run`` prints the plans and changes nothing. A source that would have to fetch
something before it can be read — a dataset to download — asks :func:`is_planning` and raises :class:`FetchNeeded`
there instead of fetching: the plan says what a run would fetch.

Conditions are themselves Confluid-``@configurable`` *predicates* — a no-arg
``__call__(self) -> bool`` (:class:`PathExists` / :class:`Not` / :class:`AllOf`
/ :class:`AnyOf` / :class:`EnvSet` / :class:`FreeSpace` / :class:`HasFiles`), each
saying what it checks (``describe()``) — so a whole workflow (steps, branches, AND the conditions
that pick them) serialises to ONE Confluid YAML document, runs via the generic
``recordstream run workflow.yaml`` runner, and — being plain ``@configurable``
classes — is surfaced by discovery / a visual editor with no bespoke glue.

Branches are held as INSTANCES and only ``run()`` when selected. Example::

    !class:recordstream.workflow.Sequence
    steps:
      - !lazy:DownloadData
      - !class:recordstream.workflow.Conditional
        condition: !class:recordstream.workflow.PathExists { path: $MODEL_ROOT/model.ckpt }
        if_false: !lazy:TrainModel        # cache miss -> train
        if_true:  null                    # cache hit  -> skip, fall through
      - !lazy:Evaluate

The guarantee: **only the selected branch's ``run()`` is ever called** — an
unchosen branch is never run (and, wired ``!lazy:``, never even built, so no
model / dataset is materialised). This is the *memoise-and-continue* answer to
"don't recompute, move on": the next ``steps:`` entry runs regardless, because
``Sequence`` drives them in order — no execution-blocking, no dead branches.
Runnable proof (the resume-safe train→evaluate pipeline, run twice, both
guarantees asserted): ``examples/workflow_pipeline.py``; usage: ``docs/workflow.md``.

All combinators are zero-arg constructible and do NO functional work in
``__init__`` (the workspace lazy-construction convention); branches and
conditions are flowed lazily inside ``run()`` (a Confluid ``!class:`` / ``!lazy:``
member arrives as a deferred ``Fluid`` stub and is materialised on demand).

The combinators inherit :class:`~recordstream.runnable.TorchRunner` and
:class:`~recordstream.runnable.ProgressReporting` so a workflow runs correctly on a
GUI canvas: a combinator may wrap a *trainer*, so it declares ``__needs_autograd__``
(the executor re-enables autograd for the whole run — otherwise an inner
``loss.backward()`` dies under the executor's inference mode; restoring autograd is
harmless for an inner evaluator), and it FORWARDS the executor-injected progress
callback to whichever branch is running (:func:`_run`).
"""

import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, Iterator, List, Literal, Mapping, Optional, Tuple

import psutil
from annotated_types import Interval
from confluid import configurable, flow
from confluid.fluid import Fluid
from loggair import get_logger
from typing_extensions import Annotated

from recordstream.exceptions import RecordstreamError
from recordstream.left_out import LeftOut, LeftOutList, forget_left_out, left_out_folder
from recordstream.runnable import ProgressReporting, TorchRunner

logger = get_logger(__name__)

#: How ``recordstream run --dry-run`` prints a plan: lines for a person, one JSON line for the step that planned it.
PlanFormat = Literal["text", "json"]

#: What :class:`RunConfig` runs: this interpreter's ``recordstream run``, so a workflow's steps run in the
#: environment the workflow itself runs in. ``-P`` keeps the run folder off the import path, as the ``recordstream``
#: command does: a folder named like a package (a project's checkout, its ``*.egg-info``) never shadows the installed
#: one, so ``pkg://`` and every import resolve wherever the workflow is started.
_RUNNER = [sys.executable, "-P", "-m", "recordstream.cli", "run"]

#: A text a setting's list or mapping holds plain: a name or a path, which YAML reads back as that text.
_PLAIN_ITEM = re.compile(r"[A-Za-z_/][\w./-]*")
#: The plain words YAML reads as something else than text.
_YAML_WORDS = frozenset({"true", "false", "null", "yes", "no", "on", "off", "y", "n"})

#: The flags a :class:`RunConfig` adds to plan its config instead of running it.
_PLAN_FLAGS = ["--dry-run", "--plan-format", "json"]

#: Whether a plan is being made (:func:`planning`).
_PLANNING: ContextVar[bool] = ContextVar("recordstream_planning", default=False)


class WorkflowError(RecordstreamError, RuntimeError):
    """A workflow refused to go on: what it checks is not there, a step failed, a step is wrongly set up."""


class RequirementNotMet(WorkflowError):
    """A check a step makes before anything runs failed; the message says what to do."""


class StepFailed(WorkflowError):
    """A :class:`RunConfig` step's process ended with a non-zero status, which the workflow ends with too."""

    def __init__(self, message: str, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


class FetchNeeded(RecordstreamError, RuntimeError):
    """A source asked something while a plan is made (:func:`is_planning`) would have to fetch first — a download.
    It raises this instead of fetching, and the plan says ``fetches`` where it could not read.

    Args:
        fetches: What a run would fetch, one plan action each (``download <dataset> into <folder>``).
    """

    def __init__(self, *fetches: str) -> None:
        super().__init__("; ".join(fetches))
        self.fetches: List[str] = list(fetches)


@contextmanager
def planning() -> Iterator[None]:
    """The block, or the function it decorates, makes a plan: :func:`is_planning` is true in it."""
    before = _PLANNING.set(True)
    try:
        yield
    finally:
        _PLANNING.reset(before)


def is_planning() -> bool:
    """Whether a plan is being made. A source that would fetch — read or write anything remote, fill a cache — asks
    this first and raises :class:`FetchNeeded` in place of doing it."""
    return _PLANNING.get()


@dataclass
class Check:
    """One thing a step checks before it runs: what, whether it holds, and — when it does not — what to do."""

    description: str
    ok: bool
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"description": self.description, "ok": self.ok, "detail": self.detail}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Check":
        return cls(description=str(data["description"]), ok=bool(data["ok"]), detail=str(data.get("detail", "")))


@dataclass
class Plan:
    """What a runnable would do, said without doing it — the answer of its ``plan()`` and of ``--dry-run``.

    JSON-safe (:meth:`to_dict`), so a parent step reads its child process's plan, and a tool returns it as is.

    Attributes:
        title: The step's name as a person reads it.
        checks: What it checks before anything runs.
        actions: What it would change, one line each (``delete /x (88G)``).
        commands: The processes it would start, each an argv.
        details: Numbers a person wants to see (``records``, ``start``, ``to_build``), JSON values.
        steps: The plans of the steps it holds (a :class:`Sequence`'s, a :class:`RunConfig`'s process).
        checked_first: Whether its checks run before the workflow's first step; ``False`` for a step whose inputs an
            earlier step writes, checked when its turn comes.
    """

    title: str
    checks: List[Check] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    commands: List[List[str]] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    steps: List["Plan"] = field(default_factory=list)
    checked_first: bool = True

    @property
    def would_stop(self) -> bool:
        """Whether a real run would refuse: a failed check here, or in a step checked before the first runs."""
        return any(not check.ok for check in self.checks) or any(
            step.would_stop for step in self.steps if step.checked_first
        )

    @property
    def first_failure(self) -> Optional[str]:
        """What the first failed check says (its detail, else its description), searched as :attr:`would_stop`."""
        for check in self.checks:
            if not check.ok:
                return check.detail or check.description
        for step in self.steps:
            if step.checked_first and step.would_stop:
                return step.first_failure
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "checks": [check.to_dict() for check in self.checks],
            "actions": list(self.actions),
            "commands": [list(command) for command in self.commands],
            "details": dict(self.details),
            "steps": [step.to_dict() for step in self.steps],
            "checked_first": self.checked_first,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Plan":
        return cls(
            title=str(data["title"]),
            checks=[Check.from_dict(check) for check in data.get("checks", [])],
            actions=[str(action) for action in data.get("actions", [])],
            commands=[[str(word) for word in command] for command in data.get("commands", [])],
            details=dict(data.get("details", {})),
            steps=[cls.from_dict(step) for step in data.get("steps", [])],
            checked_first=bool(data.get("checked_first", True)),
        )


def plan_of(runnable: Any) -> Plan:
    """``runnable``'s plan: its own ``plan()`` when it has one, else that it would run (all a runner can say). The plan
    is made under :func:`planning`; a fetch the runnable's ``plan()`` leaves unhandled is the plan's actions."""
    runnable = _resolve(runnable)
    name = type(runnable).__name__
    planner = getattr(runnable, "plan", None)
    if callable(planner):
        try:
            with planning():
                plan = planner()
        except FetchNeeded as needed:
            return Plan(title=name, actions=needed.fetches)
        if isinstance(plan, Plan):
            return plan
    return Plan(title=name, actions=[f"run {name}"])


def display_command(argv: List[str]) -> str:
    """A command as a person types it: this interpreter's ``recordstream run`` written ``recordstream run``."""
    words = ["recordstream", "run", *argv[len(_RUNNER) :]] if argv[: len(_RUNNER)] == _RUNNER else list(argv)
    return shlex.join(words)


def plan_lines(plan: Plan) -> List[str]:
    """``plan`` as the lines ``--dry-run`` prints: each step numbered, then its checks, actions, commands, numbers
    and the plans it holds, indented beneath it."""
    if not plan.steps:
        return [plan.title, *_plan_body(plan, 6)]
    lines: List[str] = []
    for index, step in enumerate(plan.steps, start=1):
        lines.append(f"[{index}/{len(plan.steps)}] {step.title}")
        lines.extend(_plan_body(step, 6))
    return lines


def _plan_body(plan: Plan, indent: int, failures_said: bool = False) -> List[str]:
    """``plan``'s lines at ``indent``; ``failures_said``: a step above already printed this one's failure (a
    :class:`RunConfig` carries its process's refusal with its hint), so its failed checks are not printed again."""
    pad = " " * indent
    shown = [check for check in plan.checks if check.ok or not failures_said]
    lines = [f"{pad}{'ok' if check.ok else 'FAILED'}: {_check_text(check)}" for check in shown]
    failures_said = failures_said or any(not check.ok for check in plan.checks)
    if not plan.checked_first:
        lines.append(f"{pad}(checked when its turn comes: an earlier step writes what it reads)")
    lines.extend(f"{pad}{action}" for action in plan.actions)
    lines.extend(f"{pad}{display_command(command)}" for command in plan.commands)
    if plan.details:
        lines.append(pad + ", ".join(f"{key}: {value}" for key, value in plan.details.items()))
    for step in plan.steps:
        lines.append(f"{pad}{step.title}:")
        lines.extend(_plan_body(step, indent + 2, failures_said))
    return lines


def _check_text(check: Check) -> str:
    return f"{check.description} — {check.detail}" if check.detail and not check.ok else check.description


def _describe(condition: Any) -> str:
    """What a condition checks, in words: its ``describe()``, else its class name."""
    condition = _resolve(condition)
    describer = getattr(condition, "describe", None)
    if callable(describer):
        return str(describer())
    if condition is None or isinstance(condition, bool):
        return str(condition)
    return type(condition).__name__


def _resolve(value: Any) -> Any:
    """Flow a possibly-deferred Confluid value to a live object (idempotent on live ones)."""
    return flow(value) if isinstance(value, Fluid) else value


def _evaluate_condition(condition: Any) -> bool:
    """Evaluate a workflow condition to a ``bool``.

    Accepts a ``@configurable`` predicate (no-arg ``__call__ -> bool``), any
    zero-arg callable, a plain ``bool``, or a deferred ``Fluid`` resolving to one
    of those. ``None`` is falsy.
    """
    condition = _resolve(condition)
    if condition is None:
        return False
    if callable(condition):
        return bool(condition())
    return bool(condition)


def _forward(step: Any, flags: Dict[str, Any]) -> Any:
    """Flow ``step`` (if deferred), hand it ``flags`` when it takes them (``forward_flags``), and return it."""
    step = _resolve(step)
    forwarder = getattr(step, "forward_flags", None)
    if callable(forwarder):
        forwarder(flags)
    return step


def _run(
    runnable: Any,
    progress_callback: Any = None,
    stop_request: Any = None,
    host: Any = None,
    pause_listener: Any = None,
    workers_listener: Any = None,
    left_out_listener: Any = None,
    written_request: Any = None,
) -> None:
    """Flow ``runnable`` (if deferred) and call its ``run()``; ``None`` is a no-op.

    When ``progress_callback`` is supplied (the combinator's OWN callback, injected by a GUI
    executor via :meth:`ProgressReporting.set_progress_callback`) it is FORWARDED to the branch
    first, so a canvas progress bar tracks whichever runnable is executing inside the workflow
    (the combinator itself has no loop to report from). ``stop_request`` — the question the combinator was handed
    (:meth:`ProgressReporting.set_stop_request`) — is forwarded the same way, so the step that is running is the one
    asked to stop. ``host`` is the combinator itself: who it tells of a pause, the reserve it is asked, who it
    tells of its workers and of a record left out (:meth:`ProgressReporting.set_pause_listener`,
    :meth:`ProgressReporting.set_reserve_request`, :meth:`ProgressReporting.set_workers_listener`,
    :meth:`ProgressReporting.set_left_out_listener`), and how many records the run wrote
    (:meth:`ProgressReporting.set_written_request`), are forwarded too; ``pause_listener``, ``workers_listener``,
    ``left_out_listener`` and ``written_request`` take the place of the host's (a combinator that listens itself, then
    tells its own).
    """
    runnable = _resolve(runnable)
    if runnable is None:
        return
    run = getattr(runnable, "run", None)
    if not callable(run):
        raise TypeError(f"workflow branch {type(runnable).__name__!r} has no callable run() method")
    if progress_callback is not None:
        setter = getattr(runnable, "set_progress_callback", None)
        if callable(setter):
            setter(progress_callback)
    if stop_request is not None:
        asker = getattr(runnable, "set_stop_request", None)
        if callable(asker):
            asker(stop_request)
    own = {
        "set_pause_listener": pause_listener,
        "set_workers_listener": workers_listener,
        "set_left_out_listener": left_out_listener,
        "set_written_request": written_request,
    }
    for hook, held in (
        ("set_pause_listener", "_pause_listener"),
        ("set_reserve_request", "_reserve_request"),
        ("set_workers_listener", "_workers_listener"),
        ("set_left_out_listener", "_left_out_listener"),
        ("set_written_request", "_written_request"),
    ):
        value = getattr(host, held, None)
        if own.get(hook) is not None:
            value = own[hook]
        setter = getattr(runnable, hook, None)
        if value is not None and callable(setter):
            how = getattr(host, "_reserve_how", None) if hook == "set_reserve_request" else None
            setter(value, how) if how else setter(value)
    run()


@configurable
class Sequence(TorchRunner, ProgressReporting):
    """Run a list of runnables in order — the workflow itself.

    Before the first step runs, every step is planned (:func:`plan_of`) and its checks made: a failed one stops the
    workflow there, naming the step, so a long first step never runs ahead of a refusal a later one would make. A
    step whose inputs an earlier step writes is checked when its turn comes (its plan's ``checked_first`` is
    false — :class:`RunConfig`'s ``checked_first: false``). :meth:`plan` is the dry run: every step's plan, nothing
    run.

    Args:
        steps: Runnables (or deferred ``!lazy:`` / ``!class:`` markers) to run in
            order. A ``None`` entry is skipped. An empty list is a no-op.
        only: The names of the steps to run (a step's ``name``, as :class:`RunConfig` and a named inner
            :class:`Sequence` have); a step without a name always runs. Empty (default) runs every step. A name no step
            has is refused, listing the names there are.
        name: The name a :class:`Sequence` around this one picks it by (``only``) — several runs that make one
            option (its train and val runs, then a check) are one inner sequence; empty: always run.
        title: Its name in a plan; empty: ``name``, else ``Sequence``.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "runnable"

    def __init__(
        self, steps: Optional[List[Any]] = None, only: Optional[List[str]] = None, name: str = "", title: str = ""
    ) -> None:
        # Partial / zero-arg: store config only; branches are flowed in run().
        self.steps: List[Any] = list(steps) if steps else []
        self.only: List[str] = list(only) if only else []
        self.name = name
        self.title = title

    def run(self) -> None:
        selected = self._selected()
        total = len(selected)
        plans = [plan_of(step) for step in selected]
        for index, plan in enumerate(plans, start=1):
            if plan.checked_first and plan.would_stop:
                raise RequirementNotMet(f"[{index}/{total}] {plan.title}: {plan.first_failure}")
        steps_wrote = 0

        def written(count: int) -> int:
            nonlocal steps_wrote
            steps_wrote += count
            return steps_wrote if self._written_request is None else self._written_request(count)

        for index, step in enumerate(selected, start=1):
            logger.info(f"Sequence step {index}/{total}: {plans[index - 1].title}")
            if self._step_listener is not None:
                self._step_listener(index, total, plans[index - 1].title)
            _run(step, self._progress_callback, self._stop_request, self, written_request=written)
            if self._stop_requested():
                logger.info(f"Sequence stopped as asked after step {index}/{total}.")
                break

    #: Told ``(index, total, title)`` as each step starts (:meth:`set_step_listener`); ``None``: nobody asks.
    _step_listener: Optional[Callable[[int, int, str], None]] = None

    def set_step_listener(self, listener: Optional[Callable[[int, int, str], None]]) -> None:
        """Hand the workflow (or clear, with ``None``) what it tells as each step starts: its place, the number of
        steps and its title — so what counts a run's progress (:class:`RunStatus`) counts each step on its own."""
        self._step_listener = listener

    def forward_flags(self, flags: Dict[str, Any]) -> None:
        """Hand ``flags`` — command-line keys the workflow does not use itself — to every step that starts a run."""
        self.steps = [_forward(step, flags) for step in self.steps]

    def plan(self) -> Plan:
        """Every selected step's plan, nothing run — what ``recordstream run <workflow> --dry-run`` prints."""
        return Plan(
            title=self.title or self.name or type(self).__name__, steps=[plan_of(step) for step in self._selected()]
        )

    def _selected(self) -> List[Any]:
        """The steps that run, flowed once and cached: every step but ``None`` entries and those ``only`` leaves out."""
        for index, step in enumerate(self.steps):
            self.steps[index] = _resolve(step)  # cache the flowed step so we only flow once
        steps = [step for step in self.steps if step is not None]
        if not self.only:
            return steps
        names = [str(getattr(step, "name", "") or "") for step in steps]
        unknown = [name for name in self.only if name not in names]
        if unknown:
            raise WorkflowError(
                f"Sequence: only names {', '.join(unknown)} — the steps are named: "
                f"{', '.join(name for name in names if name) or '(none)'}"
            )
        return [step for step, name in zip(steps, names) if not name or name in self.only]


@configurable
class Conditional(TorchRunner, ProgressReporting):
    """Run one of two runnables depending on a condition.

    The runnable-level ``if``/``else``: a runnable that, on a condition, triggers
    another runnable held as an instance.

    Args:
        condition: A predicate (no-arg ``__call__ -> bool``), zero-arg callable,
            ``bool``, or deferred ``Fluid`` resolving to one of those. ``None`` is
            falsy.
        if_true: Runnable to run when the condition holds. ``None`` = do nothing.
        if_false: Runnable to run otherwise. ``None`` = do nothing (skip and let
            an enclosing :class:`Sequence` continue to the next step).
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "runnable"

    def __init__(self, condition: Any = None, if_true: Any = None, if_false: Any = None) -> None:
        self.condition = condition
        self.if_true = if_true
        self.if_false = if_false

    def forward_flags(self, flags: Dict[str, Any]) -> None:
        """Hand ``flags`` to both branches (see :meth:`Sequence.forward_flags`)."""
        self.if_true = _forward(self.if_true, flags)
        self.if_false = _forward(self.if_false, flags)

    def run(self) -> None:
        chosen = self.if_true if _evaluate_condition(self.condition) else self.if_false
        branch = _resolve(chosen)
        if branch is None:
            logger.debug("Conditional: selected branch is None — nothing to run.")
            return
        logger.info(f"Conditional -> {type(branch).__name__}")
        _run(branch, self._progress_callback, self._stop_request, self)


@configurable
class Switch(TorchRunner, ProgressReporting):
    """Run one of several runnables keyed by a select's value.

    Args:
        select: A no-arg callable / predicate / deferred value producing the
            case KEY (coerced to ``str``). ``None`` (or a ``None`` result) selects
            ``default``.
        cases: Mapping of key -> runnable. The runnable whose key matches the
            select runs; an unmatched key falls back to ``default``.
        default: Runnable to run when no case matches. ``None`` = no-op.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "runnable"

    def __init__(
        self,
        select: Any = None,
        cases: Optional[Dict[str, Any]] = None,
        default: Any = None,
    ) -> None:
        self.select = select
        self.cases: Dict[str, Any] = dict(cases) if cases else {}
        self.default = default

    def forward_flags(self, flags: Dict[str, Any]) -> None:
        """Hand ``flags`` to every case and the default (see :meth:`Sequence.forward_flags`)."""
        self.cases = {key: _forward(case, flags) for key, case in self.cases.items()}
        self.default = _forward(self.default, flags)

    def run(self) -> None:
        key = self._select()
        chosen = self.cases.get(key, self.default) if key is not None else self.default
        branch = _resolve(chosen)
        if branch is None:
            logger.debug(f"Switch: no branch for key {key!r} and no default — nothing to run.")
            return
        logger.info(f"Switch[{key!r}] -> {type(branch).__name__}")
        _run(branch, self._progress_callback, self._stop_request, self)

    def _select(self) -> Optional[str]:
        selector = _resolve(self.select)
        if selector is None:
            return None
        value = selector() if callable(selector) else selector
        return None if value is None else str(value)


@configurable
class PathExists:
    """Predicate: ``True`` iff ``path`` exists on disk.

    The canonical cache check — pair with :class:`Conditional` to skip a step
    whose output artifact (a checkpoint, a converted dataset) is already present.

    Args:
        path: Filesystem path to test. Empty / ``None`` -> ``False``.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, path: str = "") -> None:
        self.path = path

    def __call__(self) -> bool:
        return bool(self.path) and Path(self.path).exists()

    def describe(self) -> str:
        return f"{self.path} exists"


@configurable
class Not:
    """Predicate: the negation of another condition.

    Args:
        condition: The condition to negate (predicate / callable / ``bool`` /
            ``Fluid``). ``None`` is falsy, so ``Not(None)`` is ``True``.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, condition: Any = None) -> None:
        self.condition = condition

    def __call__(self) -> bool:
        return not _evaluate_condition(self.condition)

    def describe(self) -> str:
        return f"not: {_describe(self.condition)}"


@configurable
class AllOf:
    """Predicate: ``True`` iff EVERY sub-condition is truthy (logical AND).

    An empty list is ``True`` (vacuous truth).

    Args:
        conditions: Conditions to AND together (each a predicate / callable /
            ``bool`` / ``Fluid``).
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, conditions: Optional[List[Any]] = None) -> None:
        self.conditions: List[Any] = list(conditions) if conditions else []

    def __call__(self) -> bool:
        return all(_evaluate_condition(c) for c in self.conditions)

    def describe(self) -> str:
        return "all of: " + "; ".join(_describe(c) for c in self.conditions)


@configurable
class AnyOf:
    """Predicate: ``True`` iff at least ONE sub-condition is truthy (logical OR).

    An empty list is ``False``.

    Args:
        conditions: Conditions to OR together (each a predicate / callable /
            ``bool`` / ``Fluid``).
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, conditions: Optional[List[Any]] = None) -> None:
        self.conditions: List[Any] = list(conditions) if conditions else []

    def __call__(self) -> bool:
        return any(_evaluate_condition(c) for c in self.conditions)

    def describe(self) -> str:
        return "any of: " + "; ".join(_describe(c) for c in self.conditions)


@configurable
class EnvSet:
    """Predicate: ``True`` iff the environment variable ``name`` is set to some text (an empty value is unset).

    Args:
        name: The environment variable (``DATA_ROOT``).
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, name: str = "") -> None:
        self.name = name

    def __call__(self) -> bool:
        return bool(self.name) and bool(os.environ.get(self.name))

    def describe(self) -> str:
        return f"{self.name} is set"


@configurable
class FreeSpace:
    """Predicate: ``True`` iff the disk ``path`` is on has at least ``gigabytes`` free.

    ``path`` need not exist yet — the folder a run will create — so the free space is read on the nearest folder
    above it that does.

    Args:
        path: The folder whose disk is measured.
        gigabytes: The free space needed, in GB (2^30 bytes).
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, path: str = "", gigabytes: Annotated[float, Interval(ge=0)] = 0) -> None:
        self.path = path
        self.gigabytes = gigabytes

    @property
    def folder(self) -> Path:
        """The nearest folder at or above ``path`` that exists."""
        folder = Path(self.path)
        while not folder.exists() and folder.parent != folder:
            folder = folder.parent
        return folder

    @property
    def free_gigabytes(self) -> float:
        return shutil.disk_usage(self.folder).free / 2**30

    def __call__(self) -> bool:
        return self.free_gigabytes >= self.gigabytes

    def describe(self) -> str:
        return f"{self.gigabytes:g} GB free at {self.folder} ({self.free_gigabytes:.0f} GB free)"


@configurable
class HasFiles:
    """Predicate: ``True`` iff the folder ``path`` holds a file ``pattern`` matches — a run's inputs are there.

    Args:
        path: The folder.
        pattern: A glob, relative to ``path`` (``*.sigmf-meta``; ``**/*.json`` reaches into sub-folders).
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, path: str = "", pattern: str = "*") -> None:
        self.path = path
        self.pattern = pattern

    @property
    def count(self) -> int:
        folder = Path(self.path)
        return sum(1 for found in folder.glob(self.pattern) if found.is_file()) if folder.is_dir() else 0

    def __call__(self) -> bool:
        return self.count > 0

    def describe(self) -> str:
        return f"{self.count} file(s) matching {self.pattern} in {self.path}"


@configurable
class Require:
    """Refuse to go on unless a condition holds — checked by the enclosing :class:`Sequence` before its first step.

    Args:
        condition: The predicate (:class:`EnvSet`, :class:`FreeSpace`, :class:`HasFiles`, :class:`PathExists`, …).
        message: What to do when it does not hold (``source project.bashrc``); empty says what was checked.
        title: The step's name in a plan; empty names it by what it checks.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "runnable"

    def __init__(self, condition: Any = None, message: str = "", title: str = "") -> None:
        self.condition = condition
        self.message = message
        self.title = title

    def plan(self) -> Plan:
        description = _describe(self.condition)
        ok = _evaluate_condition(self.condition)
        return Plan(
            title=self.title or description,
            checks=[Check(description=description, ok=ok, detail="" if ok else self.message)],
        )

    def run(self) -> None:
        if not _evaluate_condition(self.condition):
            raise RequirementNotMet(self.message or _describe(self.condition))


@configurable
class ReplaceFolder:
    """Empty ``path`` once: a folder without ``marker`` is deleted and made again with the marker in it; a folder
    holding the marker is kept — so a run interrupted after this step resumes into what it wrote.

    The marker is what makes it safe to run twice; give each layout its own (``.store_v2``), so a folder of an older
    layout is replaced and never resumed into. A filesystem root, the home folder and an empty path are refused, and
    so is a folder whose parent does not exist (a mistyped path is not created) unless ``parents`` says to make it.

    Args:
        path: The folder.
        marker: The file inside it that says this step made it.
        parents: Make the folders above ``path`` that are missing — for a default folder the workflow owns; false
            (default) refuses a missing parent, so a mistyped path is not created.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "runnable"

    def __init__(self, path: str = "", marker: str = ".replaced", parents: bool = False) -> None:
        self.path = path
        self.marker = marker
        self.parents = parents

    def plan(self) -> Plan:
        title = f"replace {self.path}"
        refusal = self._refusal()
        if refusal:
            return Plan(
                title=title, checks=[Check(description=f"{self.path} may be replaced", ok=False, detail=refusal)]
            )
        folder = Path(self.path)
        if (folder / self.marker).is_file():
            return Plan(title=title, actions=[f"keep {folder}: it holds its marker {self.marker}"])
        actions = [f"delete {folder} ({_size(folder)})"] if folder.exists() else []
        if not folder.parent.is_dir():
            actions.append(f"create {folder.parent}")
        return Plan(title=title, actions=[*actions, f"create {folder} and its marker {self.marker}"])

    def run(self) -> None:
        refusal = self._refusal()
        if refusal:
            raise WorkflowError(refusal)
        folder = Path(self.path)
        if (folder / self.marker).is_file():
            logger.info(f"Keeping {folder}: it holds its marker {self.marker}.")
            return
        if folder.exists():
            logger.info(f"Deleting {folder} ({_size(folder)}): it does not hold the marker {self.marker}.")
            shutil.rmtree(folder)
        folder.mkdir(parents=self.parents)
        (folder / self.marker).touch()

    def _refusal(self) -> Optional[str]:
        """Why this folder may not be replaced, or ``None``."""
        if not self.path or not self.marker:
            return f"ReplaceFolder: refusing to replace path {self.path!r} with marker {self.marker!r} — set both"
        if "${" in self.path:
            return (
                f"ReplaceFolder: refusing to replace {self.path}: it holds a placeholder nothing filled — a config key "
                "read in a string is dotted (${store.root}); a plain ${root} reads the environment variable root"
            )
        folder = Path(self.path)
        resolved = folder.expanduser().resolve()
        if resolved.parent == resolved or resolved == Path.home().resolve():
            return f"ReplaceFolder: refusing to empty {folder}: it is a filesystem root or the home folder"
        if folder.exists() and not folder.is_dir():
            return f"ReplaceFolder: refusing to replace {folder}: it is a file, not a folder"
        if not self.parents and not folder.parent.is_dir():
            return (
                f"ReplaceFolder: {folder}: its folder {folder.parent} does not exist — make it, set another path, "
                "or set parents: true"
            )
        return None


#: How :class:`CloneFolder` copies a folder where the file system clones no file: links to the source's files,
#: whole copies, or not at all (the step fails).
CloneFallback = Literal["symlink", "copy", "none"]

#: ``cp``'s flag that clones instead of copying: APFS's clonefile on macOS, a reflink elsewhere.
_CLONE_FLAG = "-c" if sys.platform == "darwin" else "--reflink=always"


def clone_tree(source: Path, target: Path, fallback: CloneFallback = "symlink") -> str:
    """``source``, a folder, copied to ``target``, which must not be there — CLONED where the file system can (``cp
    -c``, APFS's clonefile, on macOS; ``cp --reflink=always`` elsewhere: no space taken until one side changes), else
    as ``fallback`` says: ``symlink`` makes the folders and links each file to the source's, ``copy`` copies it whole.
    Answers how — ``clone``, ``symlink`` or ``copy``. A copy that fails leaves no ``target``.

    A file of a clone is the clone's own; a linked file is the SOURCE's, so whoever writes into one writes the source:
    a sink writing into a cloned folder replaces a file (:func:`recordstream.storage.base.replaced`), never opens
    one to change it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("cp") is not None:
        done = subprocess.run(["cp", "-R", _CLONE_FLAG, str(source), str(target)], capture_output=True, text=True)
        if done.returncode == 0:
            return "clone"
        shutil.rmtree(target, ignore_errors=True)
        logger.info(f"{source} cannot be cloned to {target} ({done.stderr.strip()}): the fallback is {fallback}.")
    if fallback == "none":
        raise WorkflowError(f"{source} cannot be cloned to {target}, and the fallback is none")
    try:
        if fallback == "copy":
            shutil.copytree(source, target, symlinks=True)
        else:
            _link_tree(source.absolute(), target)
    except OSError as exc:
        shutil.rmtree(target, ignore_errors=True)
        raise WorkflowError(f"{source} could not be copied to {target} ({fallback}): {exc}") from exc
    return fallback


def _link_tree(source: Path, target: Path) -> None:
    """``target`` made a folder of folders like ``source``'s, each file — and each link — in it a link to the
    source's: a sink replaces a file in its own folder, never the source's folder."""
    for folder, folders, files in os.walk(source):
        here = target / Path(folder).relative_to(source)
        here.mkdir(parents=True, exist_ok=True)
        for name in files + [name for name in folders if (Path(folder) / name).is_symlink()]:
            (here / name).symlink_to(Path(folder) / name)


@configurable
class CloneFolder:
    """Clone ``source`` into ``path`` once, before the run reads it — a run that writes INTO ``path`` (its source
    reads ``path``, its sink writes there) changes only what it rewrites, and the source stays as it was.

    Cloned where the file system can (APFS on macOS, btrfs/XFS reflinks on Linux: no space taken until a file is
    rewritten), else as ``fallback`` says (:func:`clone_tree`). The clone is made beside ``path`` and moved there
    whole with its ``marker``, which names the source it is of, by its path and by where it lies from ``path`` (so the
    two may be moved together): a ``path`` holding the marker of this ``source`` is
    kept — a re-run goes on in it — and anything else at ``path`` is refused, never deleted.

    Args:
        source: The folder cloned.
        path: The clone — a new folder, or one this step made of ``source``.
        marker: The file inside the clone that says this step made it, and of what.
        fallback: Where the file system clones no file: ``symlink`` (default) links each file to the source's,
            ``copy`` copies it whole, ``none`` fails.
        parents: Make the folders above ``path`` that are missing; false (default) refuses a missing parent, so a
            mistyped path is not created.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "runnable"

    def __init__(
        self,
        source: str = "",
        path: str = "",
        marker: str = ".cloned",
        fallback: CloneFallback = "symlink",
        parents: bool = False,
    ) -> None:
        self.source = source
        self.path = path
        self.marker = marker
        self.fallback = fallback
        self.parents = parents

    def plan(self) -> Plan:
        title = f"clone {self.source} into {self.path}"
        refusal = self._refusal()
        if refusal:
            return Plan(
                title=title, checks=[Check(description=f"{self.path} may be a clone", ok=False, detail=refusal)]
            )
        if self._made():
            return Plan(title=title, actions=[f"keep {self.path}: it is a clone of {self.source}"])
        return Plan(title=title, actions=[f"clone {self.source} ({_size(Path(self.source))}) into {self.path}"])

    def run(self) -> None:
        refusal = self._refusal()
        if refusal:
            raise WorkflowError(refusal)
        folder = Path(self.path)
        if self._made():
            logger.info(f"Keeping {folder}: it is a clone of {self.source}.")
            return
        making = folder.parent / f".{folder.name}.cloning"
        if making.exists():  # a clone interrupted before it was moved in: this step's own, by its name
            shutil.rmtree(making)
        how = clone_tree(Path(self.source), making, self.fallback)
        (making / self.marker).unlink(missing_ok=True)  # a source's own marker is never this clone's
        source = Path(self.source).absolute()
        said = {"of": str(source), "from_here": _from(folder, source), "how": how}
        (making / self.marker).write_text(json.dumps(said))
        making.rename(folder)
        logger.info(f"Cloned {self.source} into {folder} ({how}).")

    def _said(self) -> Dict[str, Any]:
        """What the marker at ``path`` says — ``{}`` for none, or one that cannot be read."""
        try:
            said = json.loads((Path(self.path) / self.marker).read_text())
        except (OSError, ValueError):
            return {}
        return said if isinstance(said, dict) else {}

    def _made(self) -> bool:
        """Whether ``path`` is the clone of ``source`` this step made: the folder it names, or — both moved together —
        the one that lies where it lay, seen from ``path``."""
        said, source = self._said(), Path(self.source).absolute()
        return said.get("of") == str(source) or said.get("from_here", "") == _from(Path(self.path), source)

    def _refusal(self) -> Optional[str]:
        """Why ``source`` may not be cloned into ``path``, or ``None``."""
        if not self.source or not self.path or not self.marker:
            return (
                f"CloneFolder: refusing to clone {self.source!r} into {self.path!r} with marker {self.marker!r} — "
                "set all three"
            )
        if "${" in self.source or "${" in self.path:
            return (
                f"CloneFolder: refusing to clone {self.source} into {self.path}: a placeholder nothing filled — a "
                "config key read in a string is dotted (${store.root}); a plain ${root} reads the environment variable"
            )
        source, folder = Path(self.source), Path(self.path)
        if not source.is_dir():
            return f"CloneFolder: {source} is not a folder"
        inside, outside = source.resolve(), folder.expanduser().resolve()
        if outside == inside or inside in outside.parents or outside in inside.parents:
            return f"CloneFolder: {folder} and {source} lie in one another — a clone lies beside its source"
        if folder.exists() and not self._made():
            said = self._said().get("of")
            what = f"a clone of {said}" if said else "not a clone this step made"
            return f"CloneFolder: refusing {folder}: it is {what} — delete it or set another path"
        if not self.parents and not folder.parent.is_dir():
            return (
                f"CloneFolder: {folder}: its folder {folder.parent} does not exist — make it, set another path, or "
                "set parents: true"
            )
        return None


def _from(folder: Path, source: Path) -> str:
    """Where ``source`` lies, seen from ``folder``; its path where no way leads there (another drive)."""
    try:
        return Path(os.path.relpath(source, folder.absolute())).as_posix()
    except ValueError:
        return str(source)


def _size(folder: Path) -> str:
    """A folder's size as ``du -sh`` writes it (``88G``)."""
    total = float(sum(path.stat().st_size for path in folder.rglob("*") if path.is_file()))
    for unit in ("B", "K", "M", "G"):
        if total < 1024:
            return f"{total:.0f}{unit}" if unit == "B" else f"{total:.1f}{unit}"
        total /= 1024
    return f"{total:.1f}T"


def _execute(argv: List[str], capture: bool, env: Optional[Dict[str, str]] = None) -> Tuple[int, str]:
    """Run ``argv`` in the running folder and ``env`` (``None``: the running environment): its exit status, and — when
    ``capture`` — what it printed (stdout and stderr together, so a plan's refusal reaches the step that asked);
    otherwise it prints as it goes."""
    if capture:
        finished = subprocess.run(
            argv, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        )
        return finished.returncode, finished.stdout or ""
    return subprocess.run(argv, check=False, env=env).returncode, ""


def _setting_text(value: Any) -> str:
    """A setting's value as ``recordstream run`` reads it back: text as written, ``true``/``false``, ``[a, b]``."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_item_text(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_item_text(key)}: {_item_text(item)}" for key, item in value.items()) + "}"
    return str(value)


def _item_text(value: Any) -> str:
    """A value inside a list or a mapping setting: as :func:`_setting_text`, a text written plain only when YAML reads
    it back as that text inside ``[...]`` (a name, a path), else quoted — a glob's ``*`` is an alias there, a comma ends
    the item, an empty text is null, ``true`` a bool."""
    if not isinstance(value, str):
        return _setting_text(value)
    if _PLAIN_ITEM.fullmatch(value) and value.lower() not in _YAML_WORDS:
        return value
    return json.dumps(value)


def _what_went_wrong(output: str) -> str:
    """The line of a process's output that says why it stopped: its last ``Error:`` line, else the last exception
    line of a traceback (``ParserError: …``), else nothing."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("Error:"):
            return line[len("Error:") :].strip()
    for line in reversed(lines):
        head = line.split(":", 1)[0]
        if head.endswith(("Error", "Exception")) and " " not in head:
            return line
    return ""


def _plan_in(output: str) -> Optional[Plan]:
    """The plan a ``--plan-format json`` dry run printed: its last line that reads as one."""
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return Plan.from_dict(json.loads(line))
            except (ValueError, KeyError, TypeError):
                continue
    return None


@configurable
class RunConfig:
    """Run one config in its own process — ``recordstream run <config> --scope <s> key=value`` — a step of a workflow.

    A process of its own frees the step's memory when it ends, ends with the step's own status, and is the command a
    person could type: :meth:`plan` shows it, and asks the process's dry run what it would do. A failed run stops the
    workflow with its exit status (:class:`StepFailed`).

    Args:
        config: The config, handed to ``recordstream run`` as written: a relative path is the run folder's,
            ``pkg://<distribution>/<path>`` a package's.
        scopes: The scopes it runs with (``--scope`` each).
        settings: Values it runs with, ``key: value`` each (``store_root: /elsewhere``, ``runnable.workers: auto``).
        name: The name ``Sequence(only=...)`` picks it by; empty: always run.
        title: Its name in a plan; empty: ``name``, else ``config``.
        hint: The command that writes its inputs, added to a refusal (``recordstream run make_sets.yaml --scope
            val``).
        checked_first: Whether its inputs are checked before the workflow's first step; false for a step whose
            inputs an earlier step writes.
        environment: Variables its process runs with, ``NAME: value`` each — what one machine's run needs and
            another's does not (``PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True``); each is set only where the
            environment the workflow runs in leaves it unset, so a machine's own value wins. The dry run is asked in
            the same environment, and its plan names what is set.
        forward: Whether the command-line keys the workflow does not use itself (``--show_progress``) are handed to
            this run, after ``settings`` so a typed one wins; false: the run gets its ``settings`` only.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "runnable"

    def __init__(
        self,
        config: str = "",
        scopes: Optional[List[str]] = None,
        settings: Optional[Dict[str, Any]] = None,
        name: str = "",
        title: str = "",
        hint: str = "",
        checked_first: bool = True,
        environment: Optional[Dict[str, Any]] = None,
        forward: bool = True,
    ) -> None:
        self.config = config
        self.scopes = scopes
        self.settings = settings
        self.name = name
        self.title = title
        self.hint = hint
        self.checked_first = checked_first
        self.environment = environment
        self.forward = forward
        self.forwarded: Dict[str, Any] = {}

    def forward_flags(self, flags: Dict[str, Any]) -> None:
        """Take the command-line keys the workflow does not use itself, to run with them (unless ``forward`` is off)."""
        if self.forward:
            self.forwarded = dict(flags)

    @property
    def command(self) -> List[str]:
        """The command this step runs: its ``settings``, then the keys forwarded to it, in the order typed."""
        scopes = [word for scope in (self.scopes or []) for word in ("--scope", str(scope))]
        settings = [f"{key}={_setting_text(value)}" for key, value in (self.settings or {}).items()]
        forwarded = [f"{key}={_setting_text(value)}" for key, value in self.forwarded.items()]
        return [*_RUNNER, self.config, *scopes, *settings, *forwarded]

    @property
    def label(self) -> str:
        return self.title or self.name or self.config

    @property
    def environment_set(self) -> Dict[str, str]:
        """The variables of ``environment`` this step sets: those the running environment leaves unset (or empty),
        read when asked."""
        return {
            name: _setting_text(value) for name, value in (self.environment or {}).items() if not os.environ.get(name)
        }

    def _env(self) -> Optional[Dict[str, str]]:
        """The environment its process runs in: the running one with the current run named
        (:func:`~recordstream.runs.run_environment`, so the run it starts names the one it ran within) and
        :attr:`environment_set` added; ``None`` (the running one as it is) without either."""
        from recordstream.runs import run_environment

        run = run_environment()
        if not self.environment and not run:
            return None
        return {**os.environ, **run, **self.environment_set}

    def plan(self) -> Plan:
        if not self.config:
            return Plan(title=self.label or "RunConfig", checks=[Check("a config is set", False, "set config")])
        command = self.command
        returncode, output = _execute([*command, *_PLAN_FLAGS], capture=True, env=self._env())
        child = _plan_in(output)
        plan = Plan(title=self.label, commands=[command], checked_first=self.checked_first)
        if self.environment_set:
            plan.details["environment"] = ", ".join(f"{name}={value}" for name, value in self.environment_set.items())
        if child is None:
            said = _what_went_wrong(output)
            detail = f"its dry run ended with exit {returncode}{': ' + said if said else ''}"
            plan.checks.append(
                Check(f"{self.label} can be planned", False, f"{detail} (see: {display_command(command)} --dry-run)")
            )
            return plan
        plan.steps.append(child)
        if child.would_stop:
            hint = f" — run: {self.hint}" if self.hint else ""
            plan.checks.append(Check(f"{self.label}: its inputs", False, f"{child.first_failure}{hint}"))
        return plan

    def run(self) -> None:
        if not self.config:
            raise WorkflowError("RunConfig: no config to run — set config")
        command = self.command
        returncode, _ = _execute(command, capture=False, env=self._env())
        if returncode:
            raise StepFailed(f"{self.label}: {display_command(command)} ended with exit {returncode}", returncode)


#: What a run's status file says while and after it runs; a reader adds :data:`INTERRUPTED`.
RUNNING, SUCCESS, FAILED, STOPPED = "running", "success", "failed", "stopped"
#: What :func:`run_status` says of a run whose file still says ``running`` and whose process is gone.
INTERRUPTED = "interrupted"
#: The type of a status a run's file says: one of the five words above.
RunState = Literal["running", "success", "failed", "stopped", "interrupted"]
#: How often, in seconds, a running run writes its status again.
_STATUS_EVERY = 1.0


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _lives(said: Dict[str, Any]) -> Optional[bool]:
    """Whether the process a status names still runs: ``None`` where this machine cannot tell (another machine's)."""
    if said.get("host") != socket.gethostname():
        return None
    try:
        process = psutil.Process(int(said.get("pid") or 0))
        return abs(process.create_time() - float(said.get("created") or 0.0)) < 1.0
    except (psutil.Error, ValueError, TypeError):
        return False


def run_status(path: Any) -> Dict[str, Any]:  # path: a str or a Path
    """What the status file ``path`` of a :class:`RunStatus` says, as a reader should take it: ``{}`` for no file
    (or one that is no status), and a ``running`` whose process no longer runs on this machine answered as
    ``interrupted`` with a ``reason`` — the run was killed before it could say how it ended. Nothing is written."""
    try:
        said = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(said, dict) or "status" not in said:
        return {}
    if said["status"] == RUNNING and _lives(said) is False:
        return {**said, "status": INTERRUPTED, "reason": f"the process that ran it ({said.get('pid')}) no longer runs"}
    return said


@configurable
class RunStatus(TorchRunner, ProgressReporting):
    """Run one runnable and keep a file that says how the run goes — for a reader that did not start it.

    The file is JSON: ``status`` (``running``, then ``success``, ``failed`` or ``stopped``), ``started``, ``ended``,
    ``pid``, ``host``, ``records`` (what the step reported done), ``counts`` (the same per step of a
    :class:`Sequence`, in order), ``total`` and, for a run that failed, ``reason``; while its step waits for the
    machine, ``paused`` — what the step told (:data:`~recordstream.runnable.PauseListener`: for memory the free
    bytes, the reserve, the record not started and the seconds so far), gone once it goes on; while its step builds
    records, ``workers`` — what the step told of the processes it builds them in
    (:data:`~recordstream.runnable.WorkersListener`: how many may build at once, how many do, what decided it), gone
    once it built its last record; and, once a record is left out because a step does not fit it, ``left_out``, how
    many were. WHICH ones are kept beside the file, in ``<name>.left-out`` for ``<name>.run.json``
    (:class:`~recordstream.left_out.LeftOutList`): a run replaces the list of the run before. It is written when the run
    starts, about once a second while it goes, and when it ends; a step that raises is ``failed`` and its error is
    raised again. A run that is killed leaves ``running``: :func:`run_status` reads that as ``interrupted``. A second
    run on the same file is refused while the first one's process lives. Keep the file beside the folder the run
    writes, not in it: a sink may empty its folder when it opens.

    Args:
        step: The runnable to run (or a deferred ``!ref:`` / ``!class:`` marker) — a ``DatasetProcessor``, a Sequence.
        path: The status file, written with its folders; empty is refused when the run starts.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "runnable"

    def __init__(self, step: Any = None, path: str = "") -> None:
        self.step = step
        self.path = path

    def forward_flags(self, flags: Dict[str, Any]) -> None:
        """Hand ``flags`` — command-line keys the status does not use itself — to its step."""
        self.step = _forward(self.step, flags)

    def plan(self) -> Plan:
        """The step's plan and the file the run keeps, nothing run or written."""
        self.step = _resolve(self.step)
        return Plan(
            title=type(self).__name__,
            actions=[f"keep the run's status in {self.path}"] if self.path else [],
            checks=[] if self.path else [Check("a status file is named", False, "set path")],
            steps=[plan_of(self.step)] if self.step is not None else [],
        )

    def run(self) -> None:
        if not self.path:
            raise WorkflowError("RunStatus: no path for the status file — set path")
        file = Path(self.path)
        before = run_status(file)
        if before.get("status") == RUNNING and _lives(before):
            raise WorkflowError(
                f"RunStatus: {file} says a run is already running (process {before.get('pid')}) — "
                "wait for it or stop it"
            )
        said: Dict[str, Any] = {
            "status": RUNNING,
            "started": _now(),
            "pid": os.getpid(),
            "created": psutil.Process().create_time(),
            "host": socket.gethostname(),
            "records": 0,
            "counts": [],
            "total": None,
        }
        counts: List[int] = said["counts"]
        written = [0.0]

        def keep() -> None:
            said["records"] = sum(counts)
            said["updated"] = _now()
            file.parent.mkdir(parents=True, exist_ok=True)
            held = file.with_name(f".{file.name}.writing")
            held.write_text(json.dumps(said, indent=2))
            os.replace(held, file)
            written[0] = time.monotonic()

        def report(value: float, total: Optional[float], desc: str = "") -> None:
            if not counts:  # a lone runnable: its one count
                counts.append(0)
            counts[-1] = int(value)
            said["total"] = int(total) if total else None
            if time.monotonic() - written[0] >= _STATUS_EVERY:
                try:
                    keep()
                except OSError:  # the status is not the run: a write that fails now is tried again at the next one
                    logger.debug(f"RunStatus: {file} could not be written", exc_info=True)
            self._report_progress(value, total, desc)

        def paused(pause: Optional[Mapping[str, Any]]) -> None:
            # What the step waits for, kept while it waits: written at once when a pause starts or ends, then as
            # often as the counts are (its seconds go on).
            changed = (pause is None) != ("paused" not in said)
            if pause is None:
                said.pop("paused", None)
            else:
                said["paused"] = dict(pause)
            if changed or time.monotonic() - written[0] >= _STATUS_EVERY:
                try:
                    keep()
                except OSError:
                    logger.debug(f"RunStatus: {file} could not be written", exc_info=True)
            self._report_pause(pause)

        def workers_told(workers: Optional[Mapping[str, Any]]) -> None:
            # The processes the step builds its records in, kept while it builds them: written at once when they
            # start, end or their count changes, else as often as the counts are (how many build moves per record).
            before = said.get("workers")
            if workers is None:
                said.pop("workers", None)
            else:
                said["workers"] = dict(workers)
            moved = (before is None) != (workers is None) or (
                before is not None and workers is not None and before.get("workers") != workers.get("workers")
            )
            if moved or time.monotonic() - written[0] >= _STATUS_EVERY:
                try:
                    keep()
                except OSError:
                    logger.debug(f"RunStatus: {file} could not be written", exc_info=True)
            self._report_workers(workers)

        def left_out(row: LeftOut, source: Any) -> None:
            listed.add(row, source)
            said["left_out"] = said.get("left_out", 0) + 1
            if said["left_out"] == 1 or time.monotonic() - written[0] >= _STATUS_EVERY:
                try:
                    keep()
                except OSError:
                    logger.debug(f"RunStatus: {file} could not be written", exc_info=True)
            self._report_left_out(row, source)

        self.step = _resolve(self.step)
        listened = getattr(self.step, "set_step_listener", None)
        if callable(listened):  # a Sequence: each of its steps is counted on its own
            listened(lambda index, total, title: counts.append(0))
        listed = LeftOutList(left_out_folder(file))
        forget_left_out(listed.folder)
        keep()
        try:
            try:
                _run(self.step, report, self._stop_request, self, paused, workers_told, left_out)
            finally:
                listed.close()  # before the file says the run ended: a reader told so finds the list whole
        except KeyboardInterrupt:
            said.pop("paused", None)
            said.pop("workers", None)
            said.update(status=STOPPED, ended=_now(), reason="interrupted from the keyboard")
            keep()
            raise
        except BaseException as exc:
            said.pop("paused", None)
            said.pop("workers", None)
            said.update(status=FAILED, ended=_now(), reason=str(exc) or type(exc).__name__)
            keep()
            raise
        said.pop("paused", None)
        said.pop("workers", None)
        said.update(status=STOPPED if self._stop_requested() else SUCCESS, ended=_now())
        keep()


__all__ = [
    "Sequence",
    "RunState",
    "RunStatus",
    "run_status",
    "Conditional",
    "Switch",
    "PathExists",
    "Not",
    "AllOf",
    "AnyOf",
    "EnvSet",
    "FreeSpace",
    "HasFiles",
    "Require",
    "ReplaceFolder",
    "CloneFolder",
    "CloneFallback",
    "clone_tree",
    "RunConfig",
    "Check",
    "Plan",
    "PlanFormat",
    "FetchNeeded",
    "planning",
    "is_planning",
    "WorkflowError",
    "RequirementNotMet",
    "StepFailed",
    "plan_of",
    "plan_lines",
    "display_command",
]
