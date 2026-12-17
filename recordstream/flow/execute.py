"""The per-record KERNEL — the one execution model, shared by both authoring forms.

``Stream``'s positional steps and a ``flow:`` document's author-named steps arrive here as
the same :class:`FlowStep` list (``docs/architecture.md`` §3). Two routes, and they MUST
agree record-for-record: :func:`_run_linear` for a straight chain (no step environment at
all — what keeps an ``ops:`` list cheap) and :func:`_run_from` for a graph that forks,
merges or binds. :func:`is_linear` is the gate between them.

Result lifetimes are automatic: :func:`_result_readers` counts each step's readers
slot-granularly and the kernel drops a result after its last one.

A step that refuses its record raises out of the kernel — unless the caller hands in an
:class:`~recordstream.left_out.Account`: the refusal is then noted there and that branch alone
ends (``docs/architecture.md`` §78). Both routes take it, and again agree.
"""

from copy import deepcopy
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, cast

from loggair import get_logger

from recordstream.compute import use_track
from recordstream.core.families import OpInvoker, OpMatcher, _apply_op, _expand, _op_expands, _sync_op_families
from recordstream.flow.steps import _MISSING, FlowStep, _is_subgraph, _read_output, _split_bind_ref
from recordstream.items import Record
from recordstream.left_out import REFUSALS, Account

logger = get_logger(__name__)


def _apply_step(step: FlowStep, record: Any, account: Optional[Account] = None) -> Any:
    """Apply a step's op, on the compute track the step or its graph names (none named: the one around)."""
    if step.compute:
        with use_track(step.compute, step.compute_from):
            return _apply_op(record, step.op) if account is None else _applied(step.op, record, account)
    return _apply_op(record, step.op) if account is None else _applied(step.op, record, account)


def _applied(op: Any, record: Any, account: Account) -> Any:
    """What ``op`` makes of ``record``, ``None`` where the branch ends — why is then noted in ``account``, unless a
    filter dropped it. A pipeline notes what its own steps leave out, so nothing is added for it here."""
    inside = op._run_noting(record, account) if _is_subgraph(op) else None
    if inside is not None:
        return inside[0] if inside else None
    try:
        result = _apply_op(record, op)
    except REFUSALS as refusal:
        account.refused(op, refusal)
        return None
    if result is None:
        account.made_none(op)
    return result


def _branches(op: Any, record: Any, account: Optional[Account]) -> Iterator[Any]:
    """The records a 1→N op makes of ``record``, one at a time — each a branch the steps after it run through before
    the next one is handed on, so what is noted meanwhile is of THAT part of the record."""
    if account is None:
        yield from _expand(op, record)
        return
    children = op._run_noting(record, account) if _is_subgraph(op) else None
    if children is None:
        try:
            children = _expand(op, record)
        except REFUSALS as refusal:
            account.refused(op, refusal)
            return
        if not children:
            account.made_none(op)
    for number, child in enumerate(children, start=1):
        with account.part(number):
            yield child


def _result_readers(steps: Sequence[FlowStep], outputs: str) -> Dict[str, List[Tuple[int, str]]]:
    """Step-result cell -> ordered ``(consumer_index, slot)`` reads.

    Slot granularity matters: one consumer step may read the SAME producer through several
    slots (its input AND a ``bind`` param), and only the ``"in"`` slot of the immediately
    following step can ride the linear stream. Slots: ``"in"`` (input), ``"merge"``,
    ``"bind"``, and the final ``"out"`` read at index ``len(steps)``. A ``bind`` step-result
    reference counts; an ``@output`` (``step.attr``) reference does NOT.

    NO steps is the identity graph (a bare ``ops: []``): nothing is produced, so nothing is
    read — and there is no output step to account for.
    """
    if not steps:
        return {}
    readers: Dict[str, List[Tuple[int, str]]] = {s.name: [] for s in steps}
    for i, step in enumerate(steps):
        implicit = steps[i - 1].name if i > 0 else None
        source = step.from_ or implicit
        if source is not None:
            readers[source].append((i, "in"))
        for ref in step.merge_from:
            readers[ref].append((i, "merge"))
        for ref in step.bind.values():
            parsed = _split_bind_ref(ref)
            if parsed.attr is None:
                readers[parsed.step].append((i, "bind"))
    readers[outputs].append((len(steps), "out"))
    return readers


def run_steps_multi(
    seed: Any,
    steps: Sequence[FlowStep],
    outputs: str,
    readers: Optional[Dict[str, List[Tuple[int, str]]]] = None,
    account: Optional[Account] = None,
) -> List[Record]:
    """Run ONE source record through the parsed steps, returning EVERY resulting record.

    The engine's per-record kernel, module-level so a spawn worker can pickle a reference to
    it. Usually one record back, zero when a step filtered (an op returned ``None``), several
    when a 1→N EXPANDING step fired.

    ``readers`` is the slot-granular reader accounting from :func:`_result_readers`; it
    depends only on ``(steps, outputs)``, so a caller running many records MUST compute it
    once and pass it in — recomputing per record is an O(steps²) tax on every record (it was
    measured at 3.4 µs/record on a 23-step pipeline, roughly half the graph engine's total
    overhead over a flat op list).

    EXPANSION semantics: a step whose op is an ``ExpandTransform`` that expands yields N children, and the
    REMAINING subgraph runs once per child over its own shallow copy of the step environment
    (independent name→result maps, shared values — the graph twin of ``Context.copy()``).
    Traversal is DEPTH-FIRST, so sibling order matches the nested-loop intuition and the flat
    engine's documented order. An empty expansion or a ``None`` child just drops that branch.

    ``account`` is the record's :class:`~recordstream.left_out.Account`: with one, a step that raises a
    refusal, or makes nothing, ends its own branch and is noted there; without one (the default) a
    refusal raises. Any other error raises either way.

    NO steps is the IDENTITY graph — the seed comes straight back. That is what makes a bare
    ``Stream(source=..., ops=[])`` yield its source unchanged once the flat engine routes
    through this kernel.
    """
    if not steps:
        return [] if seed is None else [cast(Record, seed)]
    out: List[Record] = []
    if is_linear(steps, outputs):
        _run_linear(seed, steps, 0, out, account)
        return out
    if readers is None:
        readers = _result_readers(steps, outputs)
    base_remaining = {name: len(idx) for name, idx in readers.items()}
    _run_from(0, seed, steps, outputs, {}, base_remaining, None, out, account)
    return out


def is_linear(steps: Sequence[FlowStep], outputs: str) -> bool:
    """True when the graph is a straight chain — no named reference reaches back.

    Every step reads the one before it, nothing binds, nothing merges, and the yielded step
    is the last one. Such a graph needs no step ENVIRONMENT at all: the record can ride a
    local variable exactly as it did in the flat op loop, which is what keeps an ``ops:``
    list as cheap to run as before it became a graph (the env bookkeeping measured ~33%
    of engine overhead on a 23-step chain).
    """
    if not steps or outputs != steps[-1].name:
        return False
    return all(s.from_ is None and not s.bind and not s.merge_from for s in steps)


def _run_linear(
    record: Any,
    steps: Sequence[FlowStep],
    index: int,
    out: List[Record],
    account: Optional[Account] = None,
) -> None:
    """Run a straight chain from ``steps[index:]`` — the env-free path (see :func:`is_linear`).

    Same expansion contract as :func:`_run_from`: a 1→N step forks the remaining chain,
    depth-first, so sibling order matches the nested-loop intuition.
    """
    for i in range(index, len(steps)):
        op = steps[i].op
        if op is None:
            continue
        if _op_expands(op):
            for child in _branches(op, record, account):
                _run_linear(child, steps, i + 1, out, account)
            return
        result = _apply_step(steps[i], record, account)
        if result is None:
            return
        record = result
    out.append(cast(Record, record))


def _run_from(
    index: int,
    seed: Any,
    steps: Sequence[FlowStep],
    outputs: str,
    env: Dict[str, Any],
    remaining: Dict[str, int],
    prev: Optional[str],
    out: List[Record],
    account: Optional[Account] = None,
) -> None:
    """Run ``steps[index:]`` over ``env``, appending every surviving result to ``out``.

    Recurses ONCE PER CHILD at an expanding step (recursion depth = the number of expanding
    steps on the path, not the record count), which is what gives depth-first sibling order
    for free.

    Each expansion branch gets its OWN shallow copy of the step environment (independent
    name→result maps, shared values), so siblings cannot see each other's results.
    """

    def read_result(name: str, *, copy: bool) -> Any:
        value = env[name]
        remaining[name] -= 1
        if remaining[name] <= 0:
            del env[name]
        elif copy:
            value = deepcopy(value)
        return value

    for i in range(index, len(steps)):
        step = steps[i]
        # 1. the input record (implicit stream reads move; explicit fan-out reads copy)
        if step.from_ is not None:
            record = read_result(step.from_, copy=True)
        elif prev is not None:
            record = read_result(prev, copy=False)
        else:
            record = seed

        # 2. fan-in: UNION the merge_from steps' entries (slot order, last wins)
        if step.merge_from:
            if not isinstance(record, dict):
                raise TypeError(
                    f"flow step {step.name!r}: merge_from is the record fan-in but the carrier is "
                    f"{type(record).__name__} — expected a record dict."
                )
            merged = dict(record)
            for ref in step.merge_from:
                value = read_result(ref, copy=True)
                if not isinstance(value, dict):
                    raise TypeError(
                        f"flow step {step.name!r}: merge_from step {ref!r} holds "
                        f"{type(value).__name__}, expected a record"
                    )
                merged.update(value)
            record = merged

        # 3. per-record parameter binds
        if step.op is not None:
            op = step.op
            for param, ref in step.bind.items():
                parsed = _split_bind_ref(ref)
                if parsed.attr is not None:
                    producer = next(s for s in steps if s.name == parsed.step)
                    value = _read_output(producer.op, parsed.attr)
                    if value is _MISSING:
                        raise AttributeError(
                            f"flow step {step.name!r}: bind {param}={ref!r} — "
                            f"step {parsed.step!r} op has no @output attribute {parsed.attr!r}"
                        )
                else:
                    value = read_result(parsed.step, copy=False)
                try:
                    if parsed.attr is None and isinstance(value, dict) and parsed.key:
                        # "step[key]" = the named entry; bare "step" = the whole record.
                        value = value[parsed.key]
                    setattr(op, param, value)
                except REFUSALS as refusal:
                    if account is None:
                        raise
                    account.refused(op, refusal)
                    return

            # 4. a 1→N step forks the REMAINING subgraph, one branch per child
            if _op_expands(op):
                for child in _branches(op, record, account):
                    child_env = dict(env)
                    child_env[step.name] = child
                    _run_from(i + 1, seed, steps, outputs, child_env, dict(remaining), step.name, out, account)
                return

            result = _apply_step(step, record, account)
            if result is None:
                return
            record = result

        env[step.name] = record
        prev = step.name

    if outputs in env:
        out.append(cast(Record, env[outputs]))


def run_steps(
    seed: Any,
    steps: Sequence[FlowStep],
    outputs: str,
    readers: Optional[Dict[str, List[Tuple[int, str]]]] = None,
) -> Optional[Record]:
    """Strictly 1→1 twin of :func:`run_steps_multi` — one result back, or ``None``.

    For callers that need exactly one carrier (indexing, a single-record probe). An expanding
    step RAISES here rather than silently dropping its siblings; route those through
    :func:`run_steps_multi`.
    """
    for step in steps:
        if step.op is not None and _op_expands(step.op):
            raise TypeError(
                f"flow step {step.name!r}: {type(step.op).__name__!r} is a 1→N expanding op, which "
                "this strictly 1→1 route cannot carry — iterate the graph instead."
            )
    results = run_steps_multi(seed, steps, outputs, readers)
    return results[0] if results else None


#: What a parallel route's worker holds, set ONCE when the worker starts (:func:`_start_graph_worker`): the ops
#: compiled to steps and their readers. A module global because a process pool's initializer can only leave state
#: behind this way. Every record the worker runs goes through these same op objects — an op that loads something on
#: its first record loads it once per worker, and none is sent again with each record (measured 2026-12-01: an op
#: holding 20 MB over 200 records on 8 workers, 1.3 s sent with every record, 1.1 s so).
_GRAPH_WORKER: Dict[str, Any] = {}


def _start_graph_worker(
    steps: Sequence[FlowStep],
    outputs: str,
    families: Optional[List[Tuple[str, OpMatcher, OpInvoker]]] = None,
    run: Optional[str] = None,
) -> None:
    """A parallel route's worker start, its process pool's ``initializer``: the third-party op families re-registered
    (a spawn worker imports afresh), the steps and their readers kept for every record the worker runs, and the run
    that started it named (``run``, :func:`recordstream.runs.current_run_id` where the pool was made)."""
    from recordstream.runs import enter_run

    enter_run(run)
    _sync_op_families(families)
    _GRAPH_WORKER.update(steps=steps, outputs=outputs, readers=_result_readers(steps, outputs))


def _run_on_graph_worker(seed: Any, account: Optional[Account] = None) -> List[Record]:
    """One seed record through the steps the worker started with — a LIST, because an expanding step makes one seed
    several records and a filter none. Module-level for pickling."""
    return run_steps_multi(seed, _GRAPH_WORKER["steps"], _GRAPH_WORKER["outputs"], _GRAPH_WORKER["readers"], account)


def _run_one_on_graph_worker(seed: Any) -> Optional[Record]:
    """One seed record through the worker's steps, strictly 1→1 (the ``Parallel`` op's contract): an expanding step
    raises (:func:`run_steps`)."""
    return run_steps(seed, _GRAPH_WORKER["steps"], _GRAPH_WORKER["outputs"], _GRAPH_WORKER["readers"])
