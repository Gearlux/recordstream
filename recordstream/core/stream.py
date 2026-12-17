"""The ``Stream`` engine, its fan-in sibling ``JointStream``, and the ops-list plumbing.

``Stream`` is the dataset-surface facade over the one step-graph kernel: an ``ops:`` list is
compiled to POSITIONAL steps by :func:`linear_steps` and run by
:mod:`recordstream.flow`, exactly as a ``flow:`` document's author-named steps are. The two
spellings are the same thing (``docs/architecture.md`` §3).

What else lives here and why:

* ``JointStream`` — 20 lines that exist to be ``Stream.joint``'s return value (§5).
* :func:`linear_steps` — it compiles an ops LIST, which is ``Stream``'s spelling of a pipeline.
* :func:`ensure_record_dataset` — its whole body is "already a Stream? else wrap in one".
* the deferred-source guidance helpers — they phrase ``Stream``'s own Fluid errors.

The imports of :mod:`recordstream.flow` are body-local ON PURPOSE: flow imports the op
dispatch from :mod:`recordstream.core.families` at module level, so a top-level import back
would close the cycle.
"""

import concurrent.futures
import multiprocessing
from collections import deque
from contextlib import nullcontext
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

from confluid import configurable
from confluid import load as _confluid_load
from confluid.fluid import Fluid as _ConfluidFluid
from loggair import get_logger

from recordstream.core.families import _extra_op_families, _op_expands
from recordstream.core.mapstyle import RecordSource
from recordstream.core.wrappers import FilterOp, WrappedOp
from recordstream.items import Record
from recordstream.transform import JoinTransform

if TYPE_CHECKING:
    from recordstream.left_out import Account

logger = get_logger(__name__)

#: Who :meth:`Stream.iter_noting` tells of each record it ran: the record's place in the source (``None`` after an op
#: that sees the whole stream: what it hands on has no place there), the record given to the steps, its account, and
#: how many records the steps made of it.
Noted = Callable[[Optional[int], Any, "Account", int], None]


def _run_noted(
    record: Any, steps: List[Any], outputs: str, readers: Any, noted: Optional[Noted], place: Optional[int]
) -> List[Record]:
    """The records ``steps`` make of ``record`` — under an account of its own, told to ``noted``, where one listens."""
    from recordstream.flow import run_steps_multi

    if noted is None:
        return run_steps_multi(record, steps, outputs, readers)
    from recordstream.left_out import Account

    account = Account()
    made = run_steps_multi(record, steps, outputs, readers, account)
    noted(place, record, account, len(made))
    return made


def _describe_deferred_source(source: Any) -> str:
    """Return a human-friendly description of a still-deferred Confluid source.

    Surfaces the tag/target so the error explains WHAT was deferred instead
    of just noting it isn't a live object.
    """
    target = getattr(source, "target", "<unknown>")
    target_name = target if isinstance(target, str) else getattr(target, "__qualname__", str(target))
    return f"{type(source).__name__}(target={target_name!r})"


def _fluid_source_guidance(source: Any, slot: str = "Stream.source") -> str:
    """Build an actionable message when a source slot is still a Confluid Fluid.

    ``slot`` names the owning slot (``"Stream.source"``, ``"RangeSource.source"``, …) so the
    view sources raise the SAME guidance Stream does — a still-deferred ``source:`` is a
    CONFIG error, never something the engine flows.

    The trigger CHANGED with confluid's marker merge (2026-08-11): a parens-less
    ``!class:X`` used to leave a deferred stub here, and this message used to say "add
    parens". Both spellings build now, so the only way to reach this is asking for
    deferral explicitly — ``_partial_: true`` (``!lazy:``) — or wiring a hand-built
    ``PartialClass(...)``. Telling the user to add parens would now be advice that
    changes nothing.
    """
    return (
        f"{slot} is still a deferred Confluid marker: {_describe_deferred_source(source)}. "
        "Confluid was told NOT to build it. Fixes: (a) in YAML, drop `_partial_: true` from "
        "the source so it is built at load time — a source slot needs a live object, and "
        "nothing here will flow it for you; (b) or call `flow(source)` yourself before "
        "wiring it in."
    )


def _fluid_op_guidance(op: Any, index: int) -> str:
    """Build an actionable message when a Stream op marker cannot be materialized."""
    return (
        f"Stream.ops[{index}] is a deferred Confluid marker that could not be materialized: "
        f"{_describe_deferred_source(op)}. Fixes: (a) in YAML, drop `_partial_: true` from "
        "the op so it is built at load time; (b) or call `flow(op)` on the op before handing "
        "it to Stream."
    )


def _check_ops_materialized(ops: List[Any]) -> None:
    """Flow any still-deferred Confluid op markers IN PLACE at engine-route entry.

    The same lazy-flow convention the composing ops (``Pipeline`` / ``Enable`` /
    ``RandomApply``) use — so a YAML ops doc may list bare ``!class:`` mapping-form
    entries (e.g. a bare albumentations transform) directly under ``ops:``. The in-place
    write is the cache: later routes (and the spawn pickler) see live ops. A marker that
    cannot build raises ONE actionable error naming the offending index.
    """
    from confluid import flow

    for i, op in enumerate(ops):
        if isinstance(op, _ConfluidFluid):
            try:
                ops[i] = flow(op)
            except Exception as exc:
                raise TypeError(_fluid_op_guidance(op, i)) from exc


def linear_steps(ops: Sequence[Any], *, offset: int = 0) -> Tuple[List[Any], str]:
    """Compile a flat op list into the linear step graph the engine executes.

    A sequence IS a graph — every step reads the previous one — so an ``ops:`` list needs no
    lifting to run on the graph kernel, just names. The names are positional (``s0``, ``s1``,
    …) and never surface: nothing in an ``ops:`` document can reference a step, so they exist
    only to key the step environment. Positional (not op-class) naming is deliberate — the
    same op twice in a row is two distinct steps, which a name-keyed mapping would collapse.

    A ``Subgraph`` member is opened here (its inside parsed), so a mistake inside it is refused
    when the stream compiles — before the first record — as ``Stream.ops[i] (a subgraph): …``.
    ``offset`` is the index of ``ops[0]`` in the Stream's own list, for a caller compiling a slice of
    it (the streamed route compiles one member at a time), so ``i`` is always the member's real index.

    Returns ``(steps, output_step)``; an empty list yields ``([], "")``, the identity graph.
    """
    from recordstream.flow import FlowStep
    from recordstream.flow.steps import _is_subgraph, _open_subgraph

    for i, op in enumerate(ops):
        if _is_subgraph(op):
            _open_subgraph(op, f"Stream.ops[{offset + i}]")
    steps = [FlowStep(name=f"s{i}", op=op, from_=None, bind={}, merge_from=()) for i, op in enumerate(ops)]
    return cast(List[Any], steps), (steps[-1].name if steps else "")


@configurable(category="engine")
class JointStream:
    """
    Aggregates multiple Stream streams into a single joint stream.
    Each sub-stream maintains its own unique transformation chain.

    The iteration-only fan-in engine behind :meth:`Stream.joint`: each sub-stream applies
    its OWN op chain, so differently-processed streams concatenate lazily without
    materialization. For an indexable (random-access) concatenation of raw sources,
    use ``ConcatSource`` instead.

    Args:
        streams: The Stream streams to concatenate; iteration walks them in order and length is their sum.
            Defaults to ``None`` ⇒ an empty joint stream (zero-arg construction).
    """

    def __init__(self, streams: Optional[List["Stream"]] = None) -> None:
        # Partial / zero-arg: store config only; no sub-streams ⇒ an empty stream.
        self.streams = streams if streams is not None else []

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """Yield every sub-stream's records carrying only ``keys``, in sub-stream order.

        Implements :class:`recordstream.projection.SupportsProjection` by chaining each
        sub-stream's OWN projection, so a fan-in over ops-free streams still reaches the
        underlying sources' efficient paths (see :meth:`Stream.project`) and a sub-stream
        with ops keeps the generic form for itself alone. Concatenating is all this engine
        does; without forwarding it turned every part's cheap walk into a full read.
        Partial: a generator.
        """
        from recordstream.projection import project

        for stream in self.streams:
            yield from project(stream, keys)

    def __iter__(self) -> Iterator[Record]:
        """Iterate through all sub-streams sequentially."""
        for stream in self.streams:
            yield from stream

    def __len__(self) -> int:
        """Total length is the sum of all sub-streams."""
        return sum(len(f) for f in self.streams)


@configurable(category="engine")
class Stream:
    """
    The primary stream engine for RecordStream.
    Wraps any iterable or indexed dataset and provides a functional API.

    Every carrier is a plain record ``dict`` of typed values, and every op is applied
    through the op-FAMILY dispatch (:func:`~recordstream.core.families._apply_op`) — so
    native recordstream ops, bare albumentations transforms, and bare torchvision
    ``transforms.v2`` transforms all sit in ONE ``ops`` list as-is. ``source`` is
    duck-typed (any iterable; the Indexable protocol if ``__getitem__``/``__len__`` are
    present).

    Args:
        source: Any iterable or indexable dataset (duck-typed) yielding record dicts; ``None`` = empty stream.
        ops: Ordered ops applied lazily on access — native ops and bare library transforms alike (``None`` = no ops).
        chunk_size: Parallel-processing chunk size; ``0`` (the default) processes sequentially.
        class_names: Optional ordered class vocabulary this stream's labels index into. Set by
            :meth:`~recordstream.LabelMap.encode` so the vocabulary travels WITH the encoded
            data — a consumer that needs to name a predicted class id, or persist the mapping
            beside a checkpoint, reads it via :func:`~recordstream.class_names` instead of
            being handed a separate LabelMap it has to keep in sync.
    """

    def __init__(
        self,
        source: Optional[Iterable[Any]] = None,
        ops: Optional[List[Any]] = None,
        chunk_size: Optional[int] = 0,
        class_names: Optional[List[str]] = None,
    ) -> None:
        self.source = source
        self.ops: List[Any] = ops or []
        self.class_names: Optional[List[str]] = class_names
        self._workers = 1
        self._window = 2
        self._chunk_size = chunk_size or 0
        # Populated on first random access when the source is iterable-only
        # (has ``__len__`` but not ``__getitem__``).
        self._indexable_cache: Optional[List[Any]] = None

    def _guard_live_source(self) -> Any:
        """Return the source, surfacing a clear error when it's still a Fluid marker."""
        if isinstance(self.source, _ConfluidFluid):
            raise TypeError(_fluid_source_guidance(self.source))
        return self.source

    @classmethod
    def from_source(cls, source: Any) -> "Stream":
        """Create a Stream from a DataSource."""
        return cls(source=source)

    @classmethod
    def joint(cls, streams: List["Stream"]) -> "Stream":
        """Create a new Stream that aggregates multiple other Stream streams."""
        return cls(source=JointStream(streams))

    @classmethod
    def from_ops_yaml(cls, path: str, source: Optional[Iterable[Any]] = None) -> "Stream":
        """Attach an ops-only Confluid YAML (e.g. one exported by a pipeline-authoring tool) to ``source``.

        ``path`` is the ``{ops: [!class:...()]}`` document produced by an external graph
        exporter's ops-export. Op markers are materialized to live callables before being
        attached (``confluid.load`` leaves ``!class:`` markers nested under a mapping key
        deferred, so ``confluid.load`` flows them into live ops).
        """
        loaded = _confluid_load(path)
        raw_ops = loaded.get("ops", []) if isinstance(loaded, dict) else []
        ops = list(_confluid_load(raw_ops))
        return cls(source=source, ops=ops)

    @property
    def _expands(self) -> bool:
        """True when any (materialized) op is a 1→N expanding op — the pipeline is then iterable-only."""
        return any(not isinstance(op, _ConfluidFluid) and _op_expands(op) for op in self.ops)

    def _guard_one_for_one(self, operation: str) -> None:
        """Refuse ``operation`` where record ``i`` of the pipeline is not made from record ``i`` of its source."""
        joins = next((type(op).__name__ for op in self.ops if isinstance(op, JoinTransform)), None)
        if joins is not None:
            raise TypeError(
                f"Stream.{operation}: the pipeline's op {joins!r} joins several records into one, so how many it makes "
                "is known once they are made — the pipeline is ITERABLE-ONLY. Iterate it, or materialize with "
                "list(stream) first."
            )
        if self._expands:
            culprit = next(
                type(op).__name__ for op in self.ops if not isinstance(op, _ConfluidFluid) and _op_expands(op)
            )
            raise TypeError(
                f"Stream.{operation}: the pipeline contains the 1→N expanding op {culprit!r}, so the "
                "expanded length/index mapping is unknowable up front — the pipeline is ITERABLE-ONLY. "
                "Iterate it (or wrap in a torch IterableDataset); for random access, window/expand at "
                "the source instead, or materialize with list(stream) first."
            )

    def __len__(self) -> int:
        """Return the length of the underlying source if available."""
        from collections.abc import Sized

        source = self._guard_live_source()
        self._guard_one_for_one("__len__")
        if isinstance(source, Sized):
            return len(source)
        return 0

    def __getitem__(self, index: int) -> Any:
        """Random access: get the i-th record with ops applied."""
        source = self._guard_live_source()
        if source is None:
            raise TypeError("Stream source is None — cannot index. Pass a DataSource / iterable to Stream(source=...).")
        self._guard_one_for_one("__getitem__")

        if hasattr(source, "__getitem__"):
            raw = source[index]
        elif hasattr(source, "__len__"):
            if self._indexable_cache is None:
                logger.debug(f"Stream: materializing iterable-only source {type(source).__name__} for random access.")
                self._indexable_cache = list(source)
            raw = self._indexable_cache[index]
        else:
            raise TypeError(
                f"Stream source {type(source).__name__} does not support indexing and has no __len__ "
                "(bare iterator). Map-style DataLoader random access is unsafe on a one-shot "
                "iterator; give the source a __len__ (then Stream caches on first access) or wrap "
                "it in ``list(...)`` before handing it to Stream."
            )
        from recordstream.flow import run_steps

        _check_ops_materialized(self.ops)
        steps, outputs = linear_steps(self.ops)
        record = run_steps(raw, steps, outputs)
        if record is None:
            raise IndexError(f"Record {index} filtered out by the pipeline")
        return cast(Record, record)

    def to_sink(self, sink: Any) -> None:
        """Write the entire stream to a DataSink."""
        from recordstream.storage.base import Storage

        target_sink: Any = sink if isinstance(sink, Storage) else nullcontext()

        with target_sink:
            for record in self:
                sink.write(record)
            sink.flush()

    def parallel(self, workers: int = 4, window: int = 2) -> "Stream":
        """Enable multiprocess execution for the pipeline.

        Args:
            workers: Spawn worker processes.
            window: Records each worker may have in flight: at most ``window × workers`` source records are
                read ahead of the consumer, so memory stays flat however long the source. Records come out in
                source order, so a wider window keeps the workers busy past a record far slower than the rest;
                a narrower one holds fewer records.
        """
        if window < 1:
            raise ValueError(
                f"Stream.parallel(window={window!r}): must be >= 1 — the records each worker may have in flight"
            )
        self._workers = workers
        self._window = window
        return self

    def batch(self, chunk_size: int) -> "Stream":
        """Group records into chunks (lists of N records)."""
        self._chunk_size = chunk_size
        return self

    def map(self, func: Callable, key: Optional[str] = None, **kwargs: Any) -> "Stream":
        """Append a transformation to the stream.

        ``key`` names the record entry whose payload ``func`` transforms; ``None`` hands
        ``func`` the whole record dict.
        """
        op = WrappedOp(func, key, kwargs)
        self.ops.append(op)
        return self

    def filter(self, predicate: Callable[[Record], bool]) -> "Stream":
        """Filter the stream based on a predicate."""
        self.ops.append(FilterOp(predicate))
        return self

    def __iter__(self) -> Iterator[Any]:
        """Execute the pipeline lazily."""
        if not self._guard_live_source():
            return

        if any(hasattr(op, "stream") and callable(op.stream) for op in self.ops):
            it = self._iter_streamed()
        elif self._workers > 1:
            it = self._iter_parallel()
        else:
            it = self._iter_sequential()

        if self._chunk_size > 0:
            batch = []
            for record in it:
                batch.append(record)
                if len(batch) == self._chunk_size:
                    yield batch
                    batch = []
            if batch:
                yield batch
        else:
            yield from it

    def iter_noting(self, noted: Noted) -> Iterator[Record]:
        """The records iterating gives, but a step that does not fit a record — it raises a refusal, or makes nothing
        of it — ends that record, or that part of one, alone: ``noted`` is told of EVERY record run, with its
        :class:`~recordstream.left_out.Account`, before the records made of it are handed on. An error ``noted``
        raises ends the iteration.

        An op that sees the whole stream is not under an account: one that raises has ended. Nor is a stream that
        batches its records or runs workers of its own: it iterates as it always does, and ``noted`` hears nothing."""
        if self._chunk_size > 0 or self._workers > 1:
            yield from self
        elif any(hasattr(op, "stream") and callable(op.stream) for op in self.ops):
            yield from self._iter_streamed(noted)
        else:
            yield from self._iter_sequential(noted)

    def _iter_streamed(self, noted: Optional[Noted] = None) -> Iterator[Record]:
        """Mixed per-record / stream-level op chain (a stream-level op exposes ``.stream``).

        A stream-level op (``Parallel``) sees the WHOLE stream rather than one record, so it
        cannot be a step in the per-record graph — the chain is split at each such op and the
        per-record runs between them go through the ordinary kernel. Records travel as plain
        records: the per-record Context they used to be paired with is gone, and with it the
        "cells cannot cross a stream-op boundary" restriction that pairing imposed.
        """
        source = self._guard_live_source()
        if source is None:
            return
        _check_ops_materialized(self.ops)
        # Compile every run of per-record members NOW, under the index its first one has in `ops` — a subgraph member
        # is opened here, so a mistake in it is refused before the first record and names the right member.
        chain: List[Any] = []  # in order: an op that sees the whole stream, or the (steps, outputs) of a run between
        start = 0
        for i, op in enumerate([*self.ops, None]):
            whole = op is not None and hasattr(op, "stream") and callable(op.stream)
            if op is not None and not whole:
                continue
            if i > start:
                chain.append(linear_steps(self.ops[start:i], offset=start))
            if whole:
                chain.append(op)
            start = i + 1

        def per_record(
            stream: Iterator[Optional[Record]], steps: List[Any], outputs: str, placed: bool
        ) -> Iterator[Optional[Record]]:
            for place, record in enumerate(stream):
                if record is None:
                    continue
                yield from _run_noted(record, steps, outputs, None, noted, place if placed else None)

        carried: Iterator[Optional[Record]] = iter(source)
        for i, link in enumerate(chain):
            if isinstance(link, tuple):
                steps, outputs = link
                carried = per_record(carried, steps, outputs, placed=i == 0)
            else:
                carried = link.stream(carried)

        for record in carried:
            if record is not None:
                yield record

    def _iter_sequential(self, noted: Optional[Noted] = None) -> Iterator[Record]:
        """Standard single-threaded execution — the flat op list run as a linear step graph."""
        from recordstream.flow import _result_readers

        source = self._guard_live_source()
        if source is None:
            return
        _check_ops_materialized(self.ops)
        # Compile + analyse ONCE per iteration, never per record (see run_steps_multi).
        steps, outputs = linear_steps(self.ops)
        readers = _result_readers(steps, outputs)
        for place, item in enumerate(source):
            yield from _run_noted(item, steps, outputs, readers, noted, place)

    def _iter_parallel(self) -> Iterator[Record]:
        """Multiprocess execution engine — at most ``window × workers`` records in flight, yielded in source order.

        A source record is submitted only when the window has room, and each result is dropped once yielded.
        Submitting the whole source first held every result until the last one was yielded (memory growing
        with the source) and made a stop wait until the rest of the source was processed. The steps go to each
        worker ONCE, when it starts (:func:`~recordstream.flow.execute._start_graph_worker`), and only the source
        record with each submit: a worker's ops live from record to record. Which worker runs which record
        follows the timing, so an op that keeps something from one record to the next (a seeded draw) gives
        other values than one process does.
        """
        source = self._guard_live_source()
        if source is None:
            return
        _check_ops_materialized(self.ops)

        # We use 'spawn' to be consistent with Loggair and prevent CI deadlocks
        ctx = multiprocessing.get_context("spawn")

        from recordstream.flow import _run_on_graph_worker, _start_graph_worker

        steps, outputs = linear_steps(self.ops)
        in_flight = self._window * self._workers
        from recordstream.runs import current_run_id

        start = (
            steps,
            outputs,
            _extra_op_families(),
            current_run_id(),
        )  # third-party op families shipped to the workers
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=self._workers, mp_context=ctx, initializer=_start_graph_worker, initargs=start
        ) as executor:
            pending: "deque[concurrent.futures.Future[List[Record]]]" = deque()
            for item in source:
                pending.append(executor.submit(_run_on_graph_worker, item))
                if len(pending) >= in_flight:
                    yield from pending.popleft().result()
            while pending:
                yield from pending.popleft().result()

    def collect(self) -> List[Record]:
        """Materialize the full stream into a list."""
        return list(self)

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """Yield pipeline-output records carrying only ``keys`` (the projection primitive).

        Implements :class:`recordstream.projection.SupportsProjection`. A stream WITH ops must
        run its chain to produce each record — an op may consume one entry to make another
        (the image becomes the label) — so that case is the generic "iterate, then keep only
        the requested keys" form. A stream with an EMPTY chain adds nothing to the records, so
        it FORWARDS to its source through :func:`recordstream.projection.project`, which flows
        a deferred source and takes the source's efficient path when it has one. Without the
        forward, wrapping a source in a bare ``Stream`` — which is what a saved config does —
        silently discarded that path: a label-only walk decoded every image anyway.
        Partial: a generator.
        """
        if not self.ops and self.source is not None:
            from recordstream.projection import project as project_source

            yield from project_source(self.source, keys)
            return
        want = set(keys)
        cheap = self._cheap_ops()
        cheap_source = self._cheap_source()
        if cheap is not None or cheap_source is not None:
            yield from self._project_through_cheap_ops(
                want, cheap if cheap is not None else list(self.ops), cheap_source
            )
            return
        for record in self:
            yield {k: v for k, v in record.items() if k in want}

    def _cheap_route_open(self) -> bool:
        """Whether this stream takes the plain sequential route a cheap walk can stand in for.

        Not when a stream-level op sees the whole stream, workers run the chain elsewhere, or a
        chunk size batches the output into lists. Each of those would have to be re-derived here
        to stay faithful, and the measured cases need none of them, so the gate is a refusal
        rather than a second engine.
        """
        if self._workers > 1 or self._chunk_size > 0:
            return False
        return not any(hasattr(op, "stream") and callable(op.stream) for op in self.ops)

    def _cheap_ops(self) -> Optional[List[Any]]:
        """The chain with every op that offers one replaced by its cheap variant, or ``None``.

        ``None`` — no op offers one, or the route is closed (:meth:`_cheap_route_open`).
        """
        from recordstream.projection import SupportsCheapProjection

        if not self._cheap_route_open():
            return None
        cheap = [op.for_projection() if isinstance(op, SupportsCheapProjection) else op for op in self.ops]
        return cheap if any(a is not b for a, b in zip(cheap, self.ops)) else None

    def _cheap_source(self) -> Optional[Any]:
        """The source's cheap twin — the same records in the same order, payloads marked — or ``None``.

        Offered by an INDEXABLE source through ``for_projection()`` (the source side of
        :class:`recordstream.projection.SupportsCheapProjection`): the record a twin cannot answer
        is read again as ``source[i]``, which only an indexable source can give without walking
        everything before it. A twin of another length is not used — a record would be paired
        with its neighbour's. ``None`` when the route is closed or the source offers none.
        """
        from recordstream.projection import cheap_twin

        if not self._cheap_route_open():
            return None
        source = self.source
        if isinstance(source, _ConfluidFluid):
            return None
        twin = cheap_twin(source)
        return None if twin is source else twin

    def _project_through_cheap_ops(
        self, want: Set[str], cheap: List[Any], cheap_source: Optional[Any] = None
    ) -> Iterator[Record]:
        """Run the CHEAP chain per record, and re-run the real one when it fell short.

        The verification is the whole safety story, and it is deliberately empirical rather
        than a promise: a cheap op says nothing about which keys it can produce for a given
        file (a sidecar carries annotations for one recording and not the next), so the only
        honest test is whether the record in hand actually carries what was asked for. It is
        :func:`~recordstream.formats.answers`, which counts a placeholder as an absence — a
        cheap answer may keep an entry it could not really supply (a scan's empty sample
        array, so that a survey can read the physics off that item), and a filter handed one
        tests an empty array and answers confidently wrong. The marker rides the VALUE rather
        than the key, so a chain renaming that entry cannot lose it.

        The cheap chain RAISING is the same verdict as falling short: a chain is written
        against the record a full read produces, so an op reaching for something the cheap
        step could not supply is expected, not exceptional — its answer is simply the real
        chain's.

        A record the cheap chain DROPS is not re-run: dropping is a decision about the file
        (a companion half), not about the keys, and the cheap variants make it exactly where
        the real ops do. Measured over a 1430-recording library, one filter term: 3.4 min for
        the ordinary walk against 0.5 s here, 41 records falling back because they carry no
        annotations at all.

        With a ``cheap_source`` (:meth:`_cheap_source`) the cheap chain runs over the twin's
        records and a record falling short is read again as ``source[i]`` — the source's own
        expensive read happens for that record alone. Partial: a generator.
        """
        from recordstream.flow import _result_readers, run_steps_multi
        from recordstream.formats import Absent, answers
        from recordstream.projection import spend_full_read

        source = self._guard_live_source()
        if source is None:
            return
        _check_ops_materialized(self.ops)
        cheap_steps, cheap_outputs = linear_steps(cheap)
        cheap_readers = _result_readers(cheap_steps, cheap_outputs)
        full_steps, full_outputs = linear_steps(self.ops)
        full_readers = _result_readers(full_steps, full_outputs)
        items = source if cheap_source is None else cheap_source
        for position, item in enumerate(items):
            try:
                # A COPY, so a cheap op that edits its record in place cannot disturb the one
                # the fallback re-runs — both chains see the same input or the fallback lies.
                produced = run_steps_multi(dict(item), cheap_steps, cheap_outputs, cheap_readers)
                enough = all(answers(record, want) for record in produced)
            except Exception:  # noqa: BLE001 - any failure of the cheap chain is "run the real one"
                enough = False
                produced = []
            if not enough:
                spend_full_read()  # a caller's budget of full reads (projection.full_read_budget) raises here
                real = item if cheap_source is None else source[position]
                produced = run_steps_multi(real, full_steps, full_outputs, full_readers)
            for record in produced:
                # an entry the cheap answer knows is ABSENT is left out, as the full read leaves it
                yield {k: v for k, v in record.items() if k in want and not isinstance(v, Absent)}


def ensure_materialized(source: RecordSource) -> RecordSource:
    """Read ONE whole record, so everything this source builds lazily is built in THIS process.

    The companion to :func:`ensure_record_dataset`: that one normalizes a source's TYPE, this one
    normalizes its STATE. Returns the source, so it composes.

    A source in this package is lazy on purpose — a constructor does no work, and the download /
    file open / client construction happens on first read. That is right until the first read
    happens somewhere it must not, and there is one such place: **a forked child process.**

    Measured, on macOS, 2026-08-02. A ``DataLoader`` worker was the first to touch a
    ``HuggingFaceSource``, so ``load_dataset`` ran in the child, called ``hf_hub_download`` ->
    ``httpx.Client()`` -> ``urllib.request.getproxies`` -> ``_scproxy`` -> CoreFoundation, which
    is not fork-safe: **SIGSEGV**, with no Python traceback, surfacing only as
    ``DataLoader worker exited unexpectedly``. Calling this in the parent first makes the child
    inherit a source that needs nothing, and the crash does not happen. The consumer cannot
    always choose spawn instead — a framework may set the start method globally (fastai sets
    ``fork`` at import), and spawning has its own cost (a model on Apple's MPS cannot be shared
    to a spawned worker at all).

    It reads a whole RECORD rather than asking a cheaper question, and that is the point:
    ``len(source)`` was measured NOT to be enough, because loading the dataset object is not the
    same as building everything a read needs. :func:`~recordstream.first_value` is no substitute
    either — it is projection-aware, so it deliberately avoids building the values it was not
    asked for.

    An empty source is not an error: there is nothing to build, and a caller should not need a
    guard for a split that happens to have no rows.
    """
    try:
        if hasattr(source, "__getitem__"):
            source[0]  # type: ignore[index]
        else:
            next(iter(source), None)  # type: ignore[call-overload]
    except (IndexError, StopIteration):
        pass  # empty source — nothing to warm, and not an error
    return source


def ensure_record_dataset(source: Optional[Union[_ConfluidFluid, RecordSource]]) -> "Stream":
    """Normalize any wired source into a map-style ``Dataset`` that yields record dicts.

    A wired ``train_set`` / ``val_set`` / ``test_set`` may be a :class:`Stream`, another torch
    ``Dataset``, a recordstream source (``HuggingFaceSource``), or a plain list — and its items
    may be record dicts or raw rows. A ``Stream`` already coerces every item to a record, so:

    * a ``Stream`` is returned as-is (already a ``Dataset`` of records; this preserves a
      subclass's own wrap, e.g. a label-encoding Stream with its ``class_names``), and
    * anything else is wrapped in a ``Stream``, which makes it both a map-style ``Dataset``
      AND a record-yielding one.

    Calling this once up front lets the rest of a training pipeline (target detection, label
    fitting/encoding, collate, metrics) assume record items — no per-call "is this a record?"
    checks. It lives beside :class:`Stream` because that is the only type it knows: the whole
    body is "already a Stream? else wrap in one".

    The parameter admits a ``Fluid`` and ``None`` because both genuinely occur at the call
    sites: a config hands over a deferred marker, and an optional split may be unwired (which
    yields an empty stream, so a caller needs no guard).

    A DEFERRED source (a ``!class:`` marker straight out of a config) is materialized first,
    matching :func:`~recordstream.project` and :meth:`~recordstream.LabelMap.encode`. Without
    it, wrapping a marker produced a ``Stream`` whose source was still a Fluid — which fails
    later, at first iteration, with an error about the Stream rather than about the config that
    caused it. Flowing a live object is a no-op.
    """
    from confluid import flow

    source = flow(source)
    if isinstance(source, Stream):
        return source
    # `cast`: a map-style `Dataset` iterates through Python's legacy `__getitem__` protocol,
    # which mypy does not model — so it is not `Iterable` statically even though `Stream`
    # consumes it correctly at runtime (`Stream.source` accepts "any iterable or indexable
    # dataset"). Widening that annotation with a Protocol breaks `to_pydantic` for every
    # Stream, so the exception is documented here instead. See TASKS.md.
    return Stream(source=cast(Iterable[Any], source))


def prepare_record_dataset(source: Optional[Union[_ConfluidFluid, RecordSource]]) -> Optional["Stream"]:
    """Normalize a wired dataset slot's TYPE and its STATE, in THIS process.

    The composition every forking consumer writes:
    :func:`ensure_record_dataset` normalizes the TYPE (any wired source into a record-yielding
    map-style ``Stream``) and :func:`ensure_materialized` normalizes the STATE (one whole record
    read here, so a lazy source is built in the CALLING process rather than in a forked
    ``DataLoader`` worker — where a first read SIGSEGVs through ``_scproxy`` / CoreFoundation on
    macOS with no Python traceback; the full account lives on :func:`ensure_materialized`).

    ``None`` passes through, so an unwired optional split (``val_set``) needs no guard at the
    call site. This function exists because the pair was re-composed identically in every
    training runnable across the workspace ("``_prepare``"); a consumer needing only one half
    still calls that half directly.
    """
    if source is None:
        return None
    return cast("Stream", ensure_materialized(ensure_record_dataset(source)))
