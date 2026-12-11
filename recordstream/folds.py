"""What an app asks of the ops of a graph it ran over records it keeps.

An app that ran a graph keeps each record's numbers in a cache of its own (what its filter and its sort read). Two
questions are then asked of the graph's ops, and both are answered here, from what the ops declare:

* :func:`folded` — the value an op that folds (:class:`Folds`: it ``produces`` a few numbers per record and ``fold``\\ s
  any set of them into one) gives over the records the app keeps. No record is read and no op runs.
* :func:`kept_readers` — the ops that read the truth (their ``truth`` entry) from INSIDE an op that keeps what its
  ops computed (:class:`~recordstream.ops.derive.Derive`). Such an op is not run again when the truth is edited: with
  one record's annotation corrected, three kept rows of a metric still folded to 0.6 where the annotations gave 0.8.
  The model's answer depends on the record alone, so it belongs in the keeping op; what reads the truth comes after
  it.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Dict, Iterable, List, Mapping, Protocol, Sequence, runtime_checkable

from recordstream.algorithm import Algorithm, algorithm_spec
from recordstream.ops.derive import Derive


@runtime_checkable
class Folds(Protocol):
    """An op whose numbers fold: ``produces`` (``{record entry: item type}``, one entry per number of a record's row)
    and ``fold(rows)`` (any set of rows → ``{name: value}``). A row holds the op's own output names — an
    :class:`~recordstream.algorithm.Algorithm`'s ``Output`` names, else its ``produces`` entries."""

    @property
    def produces(self) -> Mapping[str, Any]: ...  # noqa: E704 - a protocol member

    def fold(self, rows: List[Dict[str, Any]]) -> Mapping[str, Any]: ...  # noqa: E704 - a protocol member


def _inner(op: Any) -> Sequence[Any]:
    """The ops an op holds itself (a ``Derive``'s, a list's), else none."""
    inner = op if isinstance(op, (list, tuple)) else getattr(op, "ops", None)
    return inner if isinstance(inner, (list, tuple)) else ()


def _folding(ops: Any) -> List[Any]:
    """The folding ops among ``ops``, in order — those inside an op's own ``ops`` list included."""
    if isinstance(ops, Folds) and not isinstance(ops, (list, tuple)):
        return [ops]
    return [found for op in _inner(ops) for found in _folding(op)]


def _names(op: Any) -> List[str]:
    """The names a row of ``op`` holds its numbers under, in the order of its ``produces`` entries."""
    if isinstance(op, Algorithm):
        return [slot.name for slot in algorithm_spec(op).outputs]
    return [str(entry) for entry in op.produces]


def folded(ops: Any, records: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The value every folding op among ``ops`` gives over ``records`` — what an app shows for the records its filter
    keeps.

    Args:
        ops: The ops of the graph the app ran, or one op. An op that does not fold is passed over; one inside another
            op's ``ops`` list is found.
        records: One mapping per kept record: entry name → the value kept. A record lacking one of an op's numbers
            (the model has not run on it) is left out for that op.

    Returns:
        One ``{"metric", "name", "value", "records"}`` dict per number a fold gives, in the graph's order: the op's
        class name, the number's name, the number (``None`` when it is not finite, so the answer stays JSON) and how
        many records it was folded over. An op none of whose numbers any record holds gives nothing; neither does a
        fold value that is no number.

    Example::

        folded(graph_ops, [kept[record_id] for record_id in ids_the_filter_keeps])
        # [{'metric': 'SmallObjectRecall', 'name': 'small_object_recall', 'value': 0.75, 'records': 4}]
    """
    folding = _folding(ops)
    if not folding:
        return []  # before a record is looked at: a graph without a folding op costs its caller nothing
    kept = list(records)
    answers: List[Dict[str, Any]] = []
    for op in folding:
        names, entries = _names(op), [str(entry) for entry in op.produces]
        rows = []
        for record in kept:
            values = [record.get(entry) for entry in entries]
            if all(value is not None for value in values):
                rows.append(dict(zip(names, values)))
        if not rows:
            continue
        for name, value in op.fold(rows).items():
            if isinstance(value, bool) or not isinstance(value, Real):
                continue
            number = float(value)
            answers.append(
                {
                    "metric": type(op).__name__,
                    "name": str(name),
                    "value": number if math.isfinite(number) else None,
                    "records": len(rows),
                }
            )
    return answers


def _truth_entry(op: Any) -> str:
    """The record entry ``op`` declares it reads the truth from (its ``truth``), or ``""``."""
    truth = getattr(op, "truth", "")
    return truth if isinstance(truth, str) else ""


def _read_inside(ops: Any, keeper: str) -> List[Dict[str, str]]:
    """:func:`kept_readers` below ``ops``; ``keeper`` is the class of the nearest keeping op around it."""
    found: List[Dict[str, str]] = []
    for op in _inner(ops):
        entry = _truth_entry(op) if keeper else ""
        if entry:
            name = type(op).__name__
            why = (
                f"{name} reads the annotations ({entry}) and sits inside a {keeper}, which would keep its numbers "
                f"past an annotation edit. Keep the model's answer in the {keeper} and put {name} after it."
            )
            found.append({"op": name, "target": entry, "keeper": keeper, "why": why})
        found.extend(_read_inside(op, type(op).__name__ if isinstance(op, Derive) else keeper))
    return found


def kept_readers(ops: Any) -> List[Dict[str, str]]:
    """The ops among ``ops`` that read the truth (they name it as ``truth``: the record entry they compare with) from
    INSIDE a keeping op (a ``Derive``).

    An app whose annotations a person can edit asks this of the graph it is about to run, and refuses the graph with
    ``why``. A run over a dataset whose truth does not change (an evaluation) has no reason to ask.

    Args:
        ops: The ops of a graph, as built; an op inside another op's ``ops`` list is found at any depth.

    Returns:
        One ``{"op", "target", "keeper", "why"}`` dict per such op, in the graph's order: its class name, the record
        entry it reads the truth from, the keeping op's class name and the refusal in words. An op whose ``truth`` is
        empty or missing, and one after the keeping op, are not listed.

    Example::

        kept_readers([Derive(store=store, outputs=["small_found"], ops=[model, SmallObjectRecall()])])
        # [{'op': 'SmallObjectRecall', 'target': 'target', 'keeper': 'Derive', 'why': 'SmallObjectRecall reads …'}]
    """
    return _read_inside(list(ops) if isinstance(ops, (list, tuple)) else [ops], "")


__all__ = ["Folds", "folded", "kept_readers"]
