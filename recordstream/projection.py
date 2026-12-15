"""Key projection for RecordStream sources — read only the record keys you need.

Walking a source for a single key (the canonical case: counting classes from the label
key) should not pay for constructing the values you don't need — e.g. decoding image
inputs you are about to throw away. This module adds an **opt-in** projection protocol
plus walk helpers that any consumer can use against any source, with a correct (if
unoptimized) fallback for sources that don't implement the protocol.

The primitive is deliberately general (any subset of record KEYS); :func:`num_classes`
is one helper built on top of it.

Design notes
------------
* :class:`SupportsProjection` is a ``Protocol`` (never a base class), so a source
  opts in by *defining* ``project``, not by inheriting.
* Every public function is a lazy generator (**Partial Evaluation** mandate) —
  nothing materializes the whole source.
* :func:`num_classes` (integer class-id semantics) is a free function, *not* a
  method on the generic :class:`~recordstream.core.stream.Stream` engine — counting classes is
  a classification concern, and bolting it onto the task-agnostic engine would
  make every ``Stream`` look classification-capable to duck-typed consumers.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Collection, Dict, Iterator, List, Optional, Protocol, Sequence, Sized, cast, runtime_checkable

from recordstream.exceptions import RecordstreamError
from recordstream.items import Record, item_value


class FullReadsExceeded(RecordstreamError, RuntimeError):
    """A key-restricted walk would read more records in full than :func:`full_read_budget` allows."""


#: The full reads a walk in this context may still make — ``None`` outside :func:`full_read_budget` (no limit).
_FULL_READS: "ContextVar[Optional[List[int]]]" = ContextVar("recordstream_full_reads", default=None)


@contextmanager
def full_read_budget(reads: int) -> Iterator[None]:
    """Let a cheap walk in this block read at most ``reads`` records in FULL, then raise :class:`FullReadsExceeded`.

    A walk answered from cheap twins and scans reads a record in full only where the cheap answer falls short (a
    key nobody's index knows): over an archive of thousands of windows that is every window's chunk, for minutes.
    A caller that must answer at once (a list page) runs its walk under a budget and, when it is spent, hands the
    question to a stoppable background run instead. Counted where :meth:`recordstream.core.stream.Stream.project`
    falls back to the real read — never a cheap answer. Nested blocks keep their own budget.
    """
    token = _FULL_READS.set([int(reads)])
    try:
        yield
    finally:
        _FULL_READS.reset(token)


def spend_full_read() -> None:
    """Count one full read against the budget in force, raising :class:`FullReadsExceeded` when none is left."""
    budget = _FULL_READS.get()
    if budget is None:
        return
    if budget[0] <= 0:
        raise FullReadsExceeded("this walk would read more records in full than its budget allows")
    budget[0] -= 1


@runtime_checkable
class SupportsProjection(Protocol):
    """A source that can yield partial records restricted to the requested keys.

    Implementers SHOULD avoid building unrequested values — e.g. skip decoding the
    input image when only the label key is asked for; that efficiency is the whole
    point of the protocol. ``keys`` is a subset of the source's record keys.
    """

    def project(self, keys: Collection[str]) -> Iterator[Record]: ...


@runtime_checkable
class SupportsCheapProjection(Protocol):
    """An OP that can offer a cheaper variant of itself for a key-restricted walk.

    The op-side companion to :class:`SupportsProjection`. A source implements the walk; an op
    can only offer a different op — one producing the same record MINUS the entries it cannot
    make cheaply — because what a chain must produce depends on what is asked of it, and an op
    does not know that. The caller runs the cheap chain, checks whether it produced what was
    asked for, and re-runs the real one when it did not (see
    :meth:`recordstream.core.stream.Stream.project`).

    The reference implementation is ``ReadFile``: its cheap variant answers from each file's
    metadata where the format can, which measured 143.5 ms -> 0.37 ms per record over a
    capture library.

    An INDEXABLE SOURCE may offer one too, for a stream whose ops sit between it and the
    question (a ``Stream`` with ops never reaches the source's own ``project``): its twin yields
    the same records, in the same order and of the same count, with :data:`~recordstream.formats.STAND_IN`
    where a value would need the expensive read. The stream runs the chain over the twin and
    reads ``source[i]`` for a record the twin's answer falls short on. The reference is an
    archive source whose index names each window's capture: a filter on the capture's name
    reads no archive.
    """

    def for_projection(self) -> Any: ...


def project(source: Any, keys: Collection[str]) -> Iterator[Record]:
    """Yield partial records from ``source`` carrying only ``keys``.

    Uses the source's own ``project`` when it implements :class:`SupportsProjection` (the
    efficient path that skips building unrequested values); otherwise falls back to a full
    iteration that keeps only the requested keys. Partial: a generator.

    A DEFERRED source (a ``!class:`` marker straight out of a config) is materialized first,
    so a caller never has to remember which entry point flows and which does not —
    :meth:`~recordstream.LabelMap.encode` already did, and every consumer of this one was
    writing ``flow(source)`` at the call site to compensate. Flowing a live object is a no-op.
    """
    from confluid import flow

    source = flow(source)
    want = frozenset(keys)
    if isinstance(source, SupportsProjection):
        yield from source.project(want)
        return
    twin = cheap_twin(source)
    if twin is not source:
        yield from _project_twin(source, twin, want)
        return
    for record in source:
        yield {k: v for k, v in record.items() if k in want}


def cheap_twin(source: Any) -> Any:
    """The records a walk reads in ``source``'s place: its cheap twin, else ``source`` itself.

    An indexable source offering ``for_projection()`` (:class:`SupportsCheapProjection`) has one: the same records,
    in the same order and of the same count, with :data:`~recordstream.formats.STAND_IN` where a value needs the
    expensive read. A twin of another length is not one — a record would be paired with its neighbour's. A view
    over such a source answers its own twin through this function, so the twin of a view of a view is still the
    archive's index.
    """
    if not isinstance(source, SupportsCheapProjection) or isinstance(source, type):
        return source
    if not (hasattr(source, "__getitem__") and hasattr(source, "__len__")):
        return source
    twin = source.for_projection()
    try:
        same_length = len(twin) == len(cast(Sized, source))
    except TypeError:
        same_length = False
    return twin if same_length else source


def _project_twin(source: Any, twin: Any, want: Collection[str]) -> Iterator[Record]:
    """Each record of ``twin`` carrying ``want``; a record it falls short on is read as ``source[i]``.

    :meth:`recordstream.core.stream.Stream.project`'s walk with no op between the source and the question. An entry
    the twin knows is :data:`~recordstream.formats.ABSENT` is left out, as the full read leaves it.
    """
    from recordstream.formats import Absent, answers

    for position, record in enumerate(twin):
        if not answers(record, want):
            spend_full_read()  # a caller's budget of full reads (full_read_budget) raises here
            record = source[position]
        yield {k: v for k, v in record.items() if k in want and not isinstance(v, Absent)}


def project_indices(source: Any, keys: Collection[str], indices: Sequence[int]) -> Iterator[Record]:
    """Project ``source`` restricted to ``indices``, yielded in THAT order.

    The primitive behind every wrapper that only SLICES or REORDERS its source — a range, a
    concatenation's part, a shuffled split view. Such a wrapper must forward to
    :func:`project` or it silently discards its source's efficient path (measured on a signal
    corpus of 15 MB records: 0.006 s per record straight from the source, 0.423 s through a
    wrapper that read each one whole for the same keys) — and forwarding is not simply
    ``project(source, keys)`` because the wrapper owns which records, and in what order.

    Laziness follows the ORDER asked for, because that is the only thing that decides whether
    it can. Indices that increase — a contiguous slice, an unshuffled split — stream straight
    through, holding nothing. An index that arrives out of order is held until its turn comes,
    so a reordered view holds at most the records between its own extremes. What is held is a
    PROJECTED record (the entries asked for), never the payload the projection exists to skip,
    which is what keeps a reordered view affordable where materializing the source is not.

    The walk stops as soon as the last wanted index has been delivered, so a window at the
    front of a large source costs the front of it. Partial: a generator.
    """
    wanted = set(indices)
    if not wanted:
        return
    pending: Dict[int, Record] = {}
    order = iter(indices)
    due = next(order, None)
    for position, record in enumerate(project(source, keys)):
        if position in wanted:
            pending[position] = record
        while due is not None and due in pending:
            yield pending.pop(due)
            due = next(order, None)
        if due is None:
            return


def iter_key(source: Any, key: str) -> Iterator[Any]:
    """Lazily yield each record's ``key`` VALUE (skipping other-key construction when supported).

    Unwrapping is :func:`~recordstream.items.item_value`'s rule, not a second spelling of it: a
    :class:`~recordstream.items.Label` yields its ``.value`` (the class id / name), a
    :class:`~recordstream.items.MultiLabel` its ``.values`` list, any other registered item its
    payload, and a plain value passes through verbatim. What is THIS function's own is only the
    projection — a record without ``key`` yields ``None``.
    """
    for record in project(source, (key,)):
        yield item_value(record.get(key))


def first_value(source: Any, key: str) -> Any:
    """The first non-``None`` value under ``key`` in ``source`` — ``None`` when there is none.

    The cheapest possible question about a column: ONE peek, which is all a consumer needs to
    learn the KIND of the values without walking the set. The canonical use is a label column,
    where the peek decides whether the targets are class NAMES needing a
    :class:`~recordstream.labels.LabelMap` or ids that pass straight through (ask
    :func:`~recordstream.items.is_class_id` of the answer), and whether the column is
    multi-label (a :class:`~recordstream.items.MultiLabel` arrives here as its ``values``
    LIST, so a sequence IS multi-label — the item type, not a guess about what a list means).

    Built on :func:`iter_key`, so all three of its properties carry over: a
    projection-aware source never builds the values this does not ask for, a deferred source
    is materialized first, and the walk stops at the first hit — a missing or all-``None``
    column costs one full pass and answers ``None`` rather than raising.
    """
    for value in iter_key(source, key):
        if value is not None:
            return value
    return None


def _to_int(value: Any) -> int:
    """Coerce a single target into a Python ``int`` class id.

    Handles plain ``int``, numpy scalars, and 0-d / single-element torch tensors
    (via ``.item()``). Rejects ``bool`` (an ``int`` subclass — accepting it would
    silently turn a boolean target into class 0/1) and anything that isn't a
    scalar so callers fail loudly instead of miscounting.
    """
    if isinstance(value, bool):
        raise TypeError(f"target {value!r} is a bool, not a class id")
    if isinstance(value, int):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            result = item()
        except Exception as exc:  # pragma: no cover - exotic array/tensor types
            raise TypeError(f"could not read a scalar class id from target {value!r}: {exc}") from exc
        if isinstance(result, bool):
            raise TypeError(f"target {value!r} resolved to a bool, not a class id")
        if isinstance(result, int):
            return result
        if isinstance(result, float) and result.is_integer():
            return int(result)
        raise TypeError(f"target {value!r} did not yield an integer class id (got {result!r})")
    raise TypeError(f"target {value!r} of type {type(value).__name__} is not a scalar class id")


#: The item types whose values are classes: a step that writes one may have numbered the classes anew.
_HOLDING_CLASSES = frozenset({"Label", "MultiLabel", "Boxes"})


def class_names(*sources: Any) -> Optional[List[str]]:
    """The class vocabulary carried by the first of ``sources`` that has one.

    The naming counterpart of :func:`num_classes`: that one WALKS a source to count classes,
    this one READS the vocabulary a source already carries — set by
    :meth:`~recordstream.LabelMap.encode` when it wrapped the source, so the names travel with
    the encoded data rather than in a LabelMap the consumer has to keep alongside it.

    Takes several sources because a vocabulary is a property of the RUN, not of whichever
    split happens to carry it: a config may encode only the train set, or hand the eval path a
    pre-encoded test set. ``None`` entries are skipped, so the common
    ``class_names(train_set, val_set, test_set)`` needs no guards at the call site.

    A source that names none itself is asked through: a view or a stream reads its labels from its ``.source``, so the
    names down there are its own. Not through a stream with a step that WRITES a label or a set of boxes: that step
    may have numbered the classes anew, and the names underneath would then be given to the wrong ones.

    Args:
        *sources: Datasets / streams to consult, in priority order. ``None`` values are ignored.

    Returns:
        The names as a list of ``str``, or ``None`` when no source carries a usable vocabulary
        — a source with no labels, or an unencoded one, is not an error.

    Example::

        names = class_names(train_set, val_set, test_set)   # ['bird', 'cat', 'dog'] or None
    """
    for source in sources:
        seen: List[Any] = []
        while source is not None and not any(source is one for one in seen):
            names = getattr(source, "class_names", None)
            if names:
                try:
                    return [str(n) for n in names]
                except TypeError:  # not iterable — a source using the name for something else
                    pass
            if _writes_classes(source):
                break
            seen.append(source)
            source = getattr(source, "source", None)
    return None


def _writes_classes(source: Any) -> bool:
    """Whether a step of ``source`` (a stream's ``ops``) says it writes an entry that holds classes."""
    from recordstream.ops.contract import makes_type, match_entries

    steps = getattr(source, "ops", None)
    if not isinstance(steps, (list, tuple)):
        return False
    for op in steps:
        if _HOLDING_CLASSES.intersection(match_entries(op, {}).writes.values()):
            return True
        if any(makes_type(op, kind) for kind in _HOLDING_CLASSES):  # one that declares types, not entries
            return True
    return False


def num_classes(source: Any, key: str = "class") -> int:
    """Derive the number of classes by walking **every** ``key`` value in ``source``.

    Always walks the full label stream (key-restricted, so other values are never
    constructed when the source supports projection) and returns
    ``max(class_id) + 1`` — the classifier-head size needed to cover the largest
    label, robust to a class id that happens not to appear in this split. Raises
    ``ValueError`` if the source yields no values (or a ``None`` value) under ``key``.

    This is the engine behind a dataset's lazy ``num_classes()`` method.

    Args:
        source: The source to walk (any iterable of records; projection-aware when supported).
        key: The record key holding the class label. Defaults to ``"label"``.
    """
    highest = -1
    for target in iter_key(source, key):
        if target is None:
            raise ValueError(f"num_classes: encountered a record with no {key!r} value — cannot derive a class count.")
        cid = _to_int(target)
        if cid > highest:
            highest = cid
    if highest < 0:
        raise ValueError(f"num_classes: source yielded no {key!r} values — cannot derive a class count.")
    return highest + 1


def num_mask_classes(source: Any, key: str = "mask") -> int:
    """The per-pixel twin of :func:`num_classes` — walk a MASK column and return ``max + 1``.

    A per-pixel target is an ``[H, W]`` array of class ids rather than one id, so the count is
    the largest id anywhere in the column plus one. Same contract as :func:`num_classes`
    otherwise: the walk is key-restricted (a projection-aware source never decodes the image
    beside the mask), it covers EVERY record so a class appearing only in the last one still
    sizes the head, and an empty column raises rather than returning a plausible number.

    It is a separate function rather than a widening of :func:`num_classes`, and the reason is
    that function's strictness: ``_to_int`` REJECTS a non-scalar target on purpose, so a
    classification run that is accidentally handed arrays fails loudly instead of miscounting.
    Teaching it to take the max of whatever it gets would trade that guard away for both tasks.

    Args:
        source: The source to walk (any iterable of records; projection-aware when supported).
        key: The record key holding the per-pixel mask. Defaults to ``"mask"``.
    """
    import numpy as np

    highest = -1
    for mask in iter_key(source, key):
        if mask is None:
            raise ValueError(f"num_mask_classes: a record has no {key!r} value — cannot derive a class count.")
        arr = np.asarray(mask)
        if arr.size == 0:
            continue  # an empty mask constrains nothing; a column of them raises below
        highest = max(highest, int(arr.max()))
    if highest < 0:
        raise ValueError(f"num_mask_classes: source yielded no usable {key!r} masks — cannot derive a class count.")
    return highest + 1


__all__ = [
    "FullReadsExceeded",
    "full_read_budget",
    "spend_full_read",
    "SupportsProjection",
    "SupportsCheapProjection",
    "project",
    "project_indices",
    "cheap_twin",
    "iter_key",
    "num_classes",
    "num_mask_classes",
]
