"""The runnable protocol: gradient + progress marker mixins for long-running objects.

A *runnable* is any object exposing a no-arg ``run(self)`` — a trainer, an
evaluator, a dataset processor, a workflow. This module carries the two stateless
mixins a runnable inherits so a GUI executor (one that runs the object as a graph
node) can cooperate with it WITHOUT this package importing the GUI framework:

* :class:`TorchRunner` — marks a runnable whose ``run()`` needs autograd (it
  performs gradient-based optimization). The class is named for the framework it
  concerns; the flag it sets says what it MEANS — a GUI executor that evaluates nodes
  under ``torch.inference_mode()`` reads the duck-typed ``__needs_autograd__`` flag
  and re-enables autograd for the duration of ``run()``.
* :class:`ProgressReporting` — gives a runnable a framework-free progress callback.
  The executor injects a ``(value, total, desc) -> None`` sink via
  :meth:`~ProgressReporting.set_progress_callback`; the runnable drains it from its
  loop via :meth:`~ProgressReporting._report_progress` (a silent no-op when no sink
  was injected, so a plain CLI run is unaffected). It also takes the question a caller
  asks to stop the run between items (:meth:`~ProgressReporting.set_stop_request`): a run answered yes finishes
  the item in hand and ends as one that reached its end.

Both are pure marker/utility mixins (no required state) so they compose cleanly
with any base class (a ``torch.nn.Module``, a ``LightningModule``, a plain object).
This package declares only *that* a runnable needs autograd / can report progress;
the framework-specific bridges (e.g. a Lightning ``Callback`` that maps per-batch
hooks onto :meth:`~ProgressReporting._report_progress`) live in the consuming
framework package, not here.

It also carries the :func:`entrypoint` method marker: a runnable that exposes SEVERAL
capabilities from one class — the merged train+eval classes drive ``fit`` /
``evaluate`` / ``test`` / ``predict`` off a single ``task`` knob — annotates each such
method with the ``task`` value it runs and a ``role`` label (``"trainer"`` /
``"evaluator"`` / ``"predictor"``). A discovery consumer (a config generator, a visual
editor) reads these via :func:`runnable_entrypoints` to learn that one class both
trains and evaluates, instead of assuming a separate class per role — and the runnable's
own ``run()`` dispatches through :func:`run_entrypoint`, so the markers ARE the dispatch
table rather than a description of one kept in sync by hand. Straightforward worked
example (the class + the exact introspector outputs): ``docs/runnable.md``.
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Mapping, Optional

from loggair import get_logger

if TYPE_CHECKING:
    from recordstream.left_out import LeftOut

logger = get_logger(__name__)

#: Attribute stamped on a method by :func:`entrypoint`.
_ENTRYPOINT_ATTR = "__runnable_entrypoint__"

#: The four standard tasks of a merged train+eval runnable — the ``task`` values its
#: ``@entrypoint`` markers declare and its ``run()`` dispatches on. Declared HERE because they are
#: this module's vocabulary (the markers/dispatch above speak them); a consumer's own task alias
#: is typically ``MyTask = RunnableTask`` so the closed set is written exactly once. A runnable
#: with a narrower or wider capability set declares its own Literal instead — the type names the
#: CONVENTION, it does not gate dispatch (``run_entrypoint`` reads the markers, not this).
RunnableTask = Literal["fit", "evaluate", "test", "predict"]

#: The question a caller hands a run it may want to stop: ``() -> bool``, yes once a stop was asked.
StopRequest = Callable[[], bool]

#: What a caller is told while a run waits for the machine: a JSON-safe mapping of plain numbers saying what it waits
#: for (``reason``, and for ``"memory"``: ``available``, ``reserve`` and ``own_reserve`` in bytes, ``record`` the index
#: not started, ``seconds`` waited so far, and ``resume`` — how the run is resumed — where who answers its reserve
#: question said so) — and ``None`` once the run goes on.
PauseListener = Callable[[Optional[Mapping[str, Any]]], None]

#: What a caller is told of the processes a run builds its records in: a JSON-safe mapping — ``asked`` (the run's
#: ``workers`` setting: ``"auto"`` or a count), ``workers`` (how many records may build at once now), ``building``
#: (how many build now), ``limit`` (what decided ``workers``: ``measuring``, ``ceiling``, ``memory``, ``cores``,
#: ``gpu``, or ``in_process`` for a run that builds its records in its own process, with the ``reason``),
#: ``processes`` (the worker processes started), ``cores`` (the machine's) and, once a record was measured,
#: ``record_cores`` (the most cores one record kept busy) — told again whenever one of them changes, and ``None``
#: once the run built its last record.
WorkersListener = Callable[[Optional[Mapping[str, Any]]], None]

#: What a caller is told of each record, or part of one, a run leaves out because a step does not fit it: the row
#: (:class:`~recordstream.left_out.LeftOut`) and the source its record is of.
LeftOutListener = Callable[["LeftOut", Any], None]

#: The question a workflow hands each of its steps: told how many more records the step wrote, it answers how many the
#: whole run has written — so a step whose records all were left out fails only where nothing was written before it.
WrittenRequest = Callable[[int], int]

#: The question a caller hands a run whose memory reserve it may lower: ``() -> Optional[int]``, the free bytes the
#: run must leave the machine, ``None`` for the run's own reserve.
ReserveRequest = Callable[[], Optional[int]]

#: A progress sink: ``(value, total, description) -> None``. ``value`` / ``total`` are
#: floats in the same unit (optimizer steps, records); ``description`` is a short stage label.
ProgressCallback = Callable[[float, float, str], None]


class TorchRunner:
    """Mixin marking a runnable whose ``run()`` performs gradient-based optimization.

    Pure marker — no state, no ``__init__`` — so it composes cleanly with any base
    (``torch.nn.Module``, ``pytorch_lightning.LightningModule``, …). It lets a GUI
    executor distinguish "this run needs autograd" from "this run is inference-only".

    Why it exists: a GUI executor may call ``run()`` from inside a graph evaluation
    wrapped in ``torch.inference_mode()`` for cheap, grad-free node evaluation. Under
    inference mode every tensor created — model parameters, forward activations, the
    loss — is an inference tensor with no autograd graph, so ``loss.backward()`` dies
    with *"element 0 of tensors does not require grad and does not have a grad_fn"*.
    The executor reads the duck-typed ``__needs_autograd__`` flag (no hard import on the
    GUI side) and re-enables normal autograd for the duration of ``run()``.

    Note the deliberate split between the two names: the CLASS is named for the framework
    whose execution mode is at stake (autograd is a torch concept, and a non-torch backend
    would not inherit this mixin at all), while the FLAG is named for what it decides —
    "this run needs autograd". A runnable that only sometimes trains overrides the flag as
    a property (``return self.task == "fit"``), which reads correctly only under that name.

    Inference-only runnables (a pure evaluator, a dataset processor) deliberately do
    NOT inherit this — they run as-is under the executor's inference mode.
    """

    __needs_autograd__: bool = True


class ProgressReporting:
    """Mixin giving a runnable a framework-free progress callback.

    Pure mixin — no ``__init__``, no required state. The executor injects a sink via
    :meth:`set_progress_callback`; the runnable drains it from its loop via
    :meth:`_report_progress`. When no sink is injected (a plain CLI run, or any
    non-GUI caller) every call is a silent no-op, so behaviour is unchanged.
    """

    #: Set by the executor via :meth:`set_progress_callback`; ``None`` ⇒ progress reporting is a no-op.
    _progress_callback: Optional[ProgressCallback] = None

    def set_progress_callback(self, callback: Optional[ProgressCallback]) -> None:
        """Inject (or clear, with ``None``) the progress sink the executor drains. Idempotent."""
        self._progress_callback = callback

    def _report_progress(self, value: float, total: Optional[float], desc: str = "") -> None:
        """Report ``value`` of ``total`` to the injected callback; no-op when unset or invalid.

        Never raises — a broken progress sink must never abort a run (it is cosmetic). A ``None`` or
        non-positive ``total`` (an unbounded / unknown length, e.g. a streaming source) is skipped so
        the executor's bar stays in its indeterminate state rather than dividing by zero.
        """
        callback = self._progress_callback
        if callback is None or not total or total <= 0:
            return
        try:
            callback(float(value), float(total), desc)
        except Exception:  # noqa: BLE001 - progress reporting must never break the run
            logger.debug("progress callback raised; ignoring", exc_info=True)

    #: Set by the executor via :meth:`set_stop_request`; ``None`` ⇒ the run is never asked to stop.
    _stop_request: Optional[StopRequest] = None

    def set_stop_request(self, request: Optional[StopRequest]) -> None:
        """Hand the run (or clear, with ``None``) the question it asks between items: "stop now?". A run that is
        answered yes finishes the item in hand, ends as a run that reached its end (its sink flushed) and returns —
        what it did is kept. The stop is cooperative: nothing interrupts an item. Idempotent."""
        self._stop_request = request

    def _stop_requested(self) -> bool:
        """Whether the injected question says to stop; ``False`` when none was injected (a plain CLI run).

        Never raises — a question that fails is read as no: a broken caller must never end a run early."""
        request = self._stop_request
        if request is None:
            return False
        try:
            return bool(request())
        except Exception:  # noqa: BLE001 - a broken stop question must never break or end the run
            logger.debug("stop request raised; reading it as no", exc_info=True)
            return False

    #: Set by the executor via :meth:`set_pause_listener`; ``None`` ⇒ nobody is told of a pause (the log says it).
    _pause_listener: Optional[PauseListener] = None

    def set_pause_listener(self, listener: Optional[PauseListener]) -> None:
        """Hand the run (or clear, with ``None``) who it tells while it waits for the machine: a mapping of what it
        waits for, again while it waits, and ``None`` once it goes on (:data:`PauseListener`). Idempotent."""
        self._pause_listener = listener

    def _report_pause(self, pause: Optional[Mapping[str, Any]]) -> None:
        """Tell the injected listener of a pause, or (``None``) of its end; no-op when unset.

        Never raises — a broken listener must never break the run."""
        listener = self._pause_listener
        if listener is None:
            return
        try:
            listener(pause)
        except Exception:  # noqa: BLE001 - telling of a pause must never break the run
            logger.debug("pause listener raised; ignoring", exc_info=True)

    #: Set by the executor via :meth:`set_workers_listener`; ``None`` ⇒ nobody is told of the workers (the log says
    #: what decided their count).
    _workers_listener: Optional[WorkersListener] = None

    def set_workers_listener(self, listener: Optional[WorkersListener]) -> None:
        """Hand the run (or clear, with ``None``) who it tells of the processes it builds its records in: a mapping
        of how many build and what decided it, again whenever that changes, and ``None`` once it built its last
        record (:data:`WorkersListener`). Idempotent."""
        self._workers_listener = listener

    def _report_workers(self, workers: Optional[Mapping[str, Any]]) -> None:
        """Tell the injected listener of the run's workers, or (``None``) that it built its last record; no-op when
        unset.

        Never raises — a broken listener must never break the run."""
        listener = self._workers_listener
        if listener is None:
            return
        try:
            listener(workers)
        except Exception:  # noqa: BLE001 - telling of the workers must never break the run
            logger.debug("workers listener raised; ignoring", exc_info=True)

    #: Set by the executor via :meth:`set_left_out_listener`; ``None`` ⇒ nobody is told of a record left out (the log
    #: says the first ones, and how many).
    _left_out_listener: Optional[LeftOutListener] = None

    def set_left_out_listener(self, listener: Optional[LeftOutListener]) -> None:
        """Hand the run (or clear, with ``None``) who it tells of each record a step does not fit, as it leaves it
        out, in the order of the source (:data:`LeftOutListener`). Idempotent."""
        self._left_out_listener = listener

    def _report_left_out(self, row: "LeftOut", source: Any) -> None:
        """Tell the injected listener of a record of ``source`` left out; no-op when unset.

        Never raises — a broken listener must never break the run."""
        listener = self._left_out_listener
        if listener is None:
            return
        try:
            listener(row, source)
        except Exception:  # noqa: BLE001 - telling of a record left out must never break the run
            logger.debug("left-out listener raised; ignoring", exc_info=True)

    #: Set by a workflow via :meth:`set_written_request`; ``None`` ⇒ the run is no step of one.
    _written_request: Optional[WrittenRequest] = None

    def set_written_request(self, request: Optional[WrittenRequest]) -> None:
        """Hand the run (or clear, with ``None``) the question a workflow's step asks at its end: "how many records
        has the whole run written?", told how many this step wrote (:data:`WrittenRequest`). Idempotent."""
        self._written_request = request

    def _run_written(self, written: int = 0) -> int:
        """How many records the whole run has written, these ``written`` among them; on its own, ``written``."""
        request = self._written_request
        return written if request is None else request(written)

    #: Set by the executor via :meth:`set_reserve_request`; ``None`` ⇒ the run keeps its own memory reserve.
    _reserve_request: Optional[ReserveRequest] = None
    #: How the one who answers the reserve question resumes a paused run, as handed in with it; ``None`` ⇒ unsaid.
    _reserve_how: Optional[Mapping[str, Any]] = None

    def set_reserve_request(self, request: Optional[ReserveRequest], how: Optional[Mapping[str, Any]] = None) -> None:
        """Hand the run (or clear, with ``None``) the question it asks while it reads the machine's memory: "which
        reserve?" — the free bytes it must leave the machine. An answer only LOWERS the run's own reserve: ``None``,
        or one that is not lower, keeps it. ``how`` is a JSON-safe mapping saying how the caller resumes a paused
        run (a terminal's: ``{"by": "terminal", "key": "Enter", "share": 0.5}``); the run tells it with a pause, as
        its ``resume``, so who reads the pause knows where the run is resumed. Idempotent."""
        self._reserve_request = request
        self._reserve_how = dict(how) if request is not None and how else None

    def _reserve_requested(self) -> Optional[int]:
        """The reserve the injected question asks for, in bytes; ``None`` when none was injected or it asks none.

        Never raises — a question that fails is read as none: a broken caller must never change a run."""
        request = self._reserve_request
        if request is None:
            return None
        try:
            asked = request()
            return None if asked is None else max(0, int(asked))
        except Exception:  # noqa: BLE001 - a broken reserve question must never break the run
            logger.debug("reserve request raised; reading it as none", exc_info=True)
            return None


def entrypoint(task: str, role: str = "runnable", primary: bool = False) -> Callable:
    """Mark a runnable method as a named capability entry point.

    A class that drives several capabilities off one ``task`` knob (the merged train+eval
    runnables: ``fit`` / ``evaluate`` / ``test`` / ``predict``) annotates each entry-point
    method so a discovery consumer (a config generator, a visual editor) can learn — from
    ONE class — which capabilities it exposes, instead of assuming a separate class per role.

    Example — one class, four capabilities (full walkthrough in ``docs/runnable.md``)::

        class Classifier(TorchRunner, ProgressReporting):
            def run(self) -> None:
                run_entrypoint(self, self.task)   # the markers below ARE the dispatch table

            @entrypoint("fit", role="trainer", primary=True)
            def fit(self) -> None: ...

            @entrypoint("evaluate", role="evaluator")          # validation-split metrics
            def evaluate(self) -> None: ...

            @entrypoint("test", role="evaluator", primary=True)  # held-out metrics = the default evaluator
            def test(self) -> None: ...

            @entrypoint("predict", role="predictor", primary=True)
            def predict(self) -> None: ...

        entrypoint_tasks(Classifier, "evaluator")   # -> ["test", "evaluate"]  (primary first)
        entrypoint_tasks(Classifier, "trainer")     # -> ["fit"]

    A consumer asked for "an evaluator config" takes ``entrypoint_tasks(cls, "evaluator")[0]``
    and pins ``task: test`` in the config it emits.

    Args:
        task: The ``task`` value the runnable's ``run()`` dispatches to for this method
            (e.g. ``"fit"`` / ``"test"``).
        role: A capability label — conventionally ``"trainer"`` (fits/trains),
            ``"evaluator"`` (computes metrics over a held-out set), or ``"predictor"``
            (streams predictions). Free-form so new capabilities need no change here.
        primary: When several methods share a ``role``, marks the default one (e.g. ``test``
            is the primary ``"evaluator"`` over ``evaluate``/validate).
    """

    def deco(fn: Callable) -> Callable:
        setattr(fn, _ENTRYPOINT_ATTR, {"task": task, "role": role, "primary": primary})
        return fn

    return deco


def runnable_entrypoints(cls: type) -> Dict[str, Dict[str, object]]:
    """Return ``{method_name: {"task", "role", "primary"}}`` for every :func:`entrypoint` method.

    Walks the MRO so an inherited entry point is found, and reads the marker off the raw
    function object (never triggering a property getter).
    """
    out: Dict[str, Dict[str, object]] = {}
    for klass in reversed(cls.__mro__):
        for name, attr in vars(klass).items():
            meta = getattr(attr, _ENTRYPOINT_ATTR, None)
            if meta is not None:
                out[name] = dict(meta)
    return out


def entrypoint_tasks(cls: type, role: str) -> List[str]:
    """Return the ``task`` values of ``cls``'s entry points with the given ``role``, primary first."""
    matches = [(name, meta) for name, meta in runnable_entrypoints(cls).items() if meta.get("role") == role]
    matches.sort(key=lambda nm: not nm[1].get("primary", False))  # primary (True) sorts first
    return [str(meta["task"]) for _, meta in matches]


def run_entrypoint(runnable: object, task: str) -> Any:
    """Call ``runnable``'s :func:`entrypoint` method whose declared task is ``task``.

    This is the RUNTIME half of the marker: a merged train+eval class's ``run()`` is
    ``run_entrypoint(self, self.task)``, so the ``@entrypoint`` decorators ARE the dispatch
    table instead of merely describing one. A hand-written ``{task: method}`` dict states the
    same mapping a second time, and the two drift silently in one direction that matters — a
    config generator pins ``task:`` from :func:`entrypoint_tasks` (the markers), so a
    capability added to the markers but forgotten in the dict yields a generated config that
    fails at dispatch with "unknown task" while discovery advertises it as supported.

    Unknown tasks raise :class:`ValueError` listing the declared ones in DECLARATION order
    (``runnable_entrypoints`` preserves it), which reads as the class's capability list.

    Args:
        runnable: The instance to dispatch on (its ``type()`` carries the markers).
        task: The ``task`` value to run, matched against each entry point's declared task.

    Returns:
        Whatever the entry-point method returns (``None`` for the merged runnables).
    """
    by_task = {str(meta["task"]): name for name, meta in runnable_entrypoints(type(runnable)).items()}
    name = by_task.get(task)
    if name is None:
        raise ValueError(f"Unknown task {task!r}; expected one of {list(by_task)}.")
    return getattr(runnable, name)()


__all__ = [
    "LeftOutListener",
    "PauseListener",
    "ProgressCallback",
    "ProgressReporting",
    "ReserveRequest",
    "RunnableTask",
    "TorchRunner",
    "WorkersListener",
    "WrittenRequest",
    "entrypoint",
    "entrypoint_tasks",
    "run_entrypoint",
    "runnable_entrypoints",
]
