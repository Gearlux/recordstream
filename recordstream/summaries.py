"""Summaries — a fold over a dataset's records that answers a payload.

A view draws ONE record's entry (:mod:`recordstream.views`). A summary reads one entry of EVERY record and says
something about the dataset: how many boxes of each class it holds, how a number is spread, how large its boxes
are. Each answers one of the payloads of :mod:`recordstream.payloads`, so whatever shows a summary reads what it is
and never its shape:

* :class:`ClassCounts` — a :class:`~recordstream.payloads.Table`: a row per class;
* :class:`Histogram` — a :class:`~recordstream.payloads.Series`: the records falling into each bin of a number;
* :class:`BoxSizes` — a :class:`~recordstream.payloads.Scatter`: a point per box, named by the box.

A summary reads only the entry it needs (:func:`recordstream.projection.project`), and runs on whatever it is
handed: a dataset, or a part of one. :func:`summaries_for` lists the summaries a dataset's entries allow.
"""

from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    runtime_checkable,
)

import numpy as np
from confluid import configurable

from recordstream.describe import Field, _chain, _contract_entries, offered
from recordstream.exceptions import RecordstreamError
from recordstream.items import Boxes, Label, MultiLabel, Record
from recordstream.payloads import Payload, Scatter, Series, Table
from recordstream.projection import class_names, project
from recordstream.record_id import RECORD_ID, box_region, derived_id, record_ids

# A box's label as its class name, and a set's boxes as rows: the views' own reading, so a summary and a drawing
# name one box alike.
from recordstream.views import _columns, _numpy

#: The discovery category a summary is registered under.
SUMMARY_CATEGORY = "summary"


class SummaryError(RecordstreamError, ValueError):
    """A summary was asked something it cannot answer: an entry the records lack, a value of another kind."""


class Summary:
    """A fold over a dataset: one entry of every record in, a payload out.

    A summary says which entries it reads (:meth:`reads`, asked of an entry's
    :class:`~recordstream.describe.Field`) and folds a dataset (:meth:`summarize`). Its settings are its constructor
    parameters. Register one with ``@configurable(category="summary")`` and :func:`summaries_for` offers it for
    every entry it reads — in this package and in any package that ships its own.

    Args:
        entry: The record entry to summarize.
    """

    def __init__(self, entry: str = "") -> None:
        self.entry = entry
        #: The places of the records the last fold left out for lacking the entry — the ones not labelled yet.
        self.left_out: List[int] = []

    @classmethod
    def reads(cls, field: Field) -> bool:
        """Whether this summary reads an entry described by ``field``."""
        return False

    def summarize(self, source: Any) -> Payload:  # any source, view, stream or list of records
        """The entry over every record of ``source``, as a payload.

        Args:
            source: The dataset, or the part of one, to summarize; it is left as it is.
        """
        raise NotImplementedError(
            f"{type(self).__name__} folds nothing itself — a summary implements summarize(source)"
        )

    def _walk(
        self, source: Any, keys: Collection[str], told: Optional[Callable[[int], Any]] = None
    ) -> Iterator[Tuple[int, Record]]:  # any source
        """Every record of ``source`` that holds the entry, with its place in ``source``, holding ``keys`` only. A
        record without the entry is left out — one not labelled yet, its place kept in :attr:`left_out`; an entry NO
        record holds is refused with what the first record does hold, so a misspelled entry is never an empty answer.
        An entry the graph's contract declares is no misspelling: where no record holds it yet, nothing is walked and
        nothing refused. ``told`` is handed how many records were read, after each."""
        records = holding = 0
        self.left_out = []
        for place, record in enumerate(project(source, keys)):
            records += 1
            if told is not None:
                told(records)
            if self.entry not in record:
                self.left_out.append(place)
                continue
            holding += 1
            yield place, record
        if records and not holding and self.entry not in _contract_entries(source):
            try:
                held = ", ".join(sorted(str(key) for key in source[0]))
            except Exception:  # noqa: BLE001 - a source read by walking only: the refusal names the entry alone
                held = ""
            raise SummaryError(f"no record has an entry {self.entry!r}" + (f" — record 0 has: {held}" if held else ""))

    def _other(self, place: int, value: Any, wanted: str) -> SummaryError:  # any record value
        return SummaryError(f"record {place} holds a {type(value).__name__} under {self.entry!r} — {wanted}")


@runtime_checkable
class HoldsClasses(Protocol):
    """An item of a domain package that holds classes as a set of boxes does — annotated stretches of a recording —
    says which: one per thing it annotates, ``None`` where they carry no labels. It is then selected by them, shared
    out over a split's parts and taken in turns as a set of boxes is."""

    def classes_held(self) -> Optional[List[Any]]:  # class names of any plain kind
        """The class of each thing this item annotates; ``None`` where they carry no labels."""


def classes_held(value: Any) -> Optional[List[Any]]:  # any record value; class names of any plain kind
    """The classes ``value`` holds, each named through the value's own class names where it carries them: a set of
    boxes, its boxes' labels (one per box); a multi-label, its labels; a label, its one class (none for ``None``).
    An item of a domain's own answers its classes itself (:class:`HoldsClasses`). ``None`` for a set of boxes whose
    boxes carry no labels, and for any other value.

    It is what :class:`ClassCounts` counts and what :class:`~recordstream.sources.filter.FilterSource` keeps a set
    by: one reading of a value's classes.

    Example::

        classes_held(Boxes(boxes=[[0, 0, 4, 4], [2, 2, 6, 6]], labels=[0, 1], classes=["drone", "controller"]))
        # ['drone', 'controller']
        classes_held(Label(2))                   # [2]
    """
    if isinstance(value, Boxes):
        count = len(np.asarray(_numpy(value.boxes)).reshape(-1, 4))
        labels = _columns(value, count).get("label") if count else []
        return None if labels is None else list(labels)
    if isinstance(value, MultiLabel):
        return [
            value.classes[label] if value.classes and _is_place(label, value.classes) else label
            for label in value.values
        ]
    if isinstance(value, Label):
        named = value.classes[value.value] if value.classes and _is_place(value.value, value.classes) else value.value
        return [] if named is None else [named]
    return value.classes_held() if isinstance(value, HoldsClasses) else None


def _in_order(counted: Mapping[Any, int], classes: Optional[List[Any]]) -> List[Any]:  # class names of any plain kind
    """The classes of a table: the vocabulary's own order where one is known, then what lies outside it, sorted."""
    known = list(classes or [])
    return known + sorted((name for name in counted if name not in known), key=lambda name: (type(name).__name__, name))


@configurable(category=SUMMARY_CATEGORY)
class ClassCounts(Summary):
    """How many boxes of each class a dataset holds, and how many records hold one — or, of a label, how many
    records are of each class.

    A class is named where the entry carries its class names; every name it carries has a row, also one nothing
    is counted for. An entry the graph's contract declares and no record holds yet is counted as none: a row per
    class the dataset names, each 0.

    Args:
        entry: The record entry to count: a set of boxes, or a label.
        first: Also name, per class, the place of the first record holding it (``first``; ``None`` for none).

    What it walked over is kept too: :attr:`~Summary.left_out`, the places of the records without the entry, so a
    caller needs no second walk to find them.
    """

    def __init__(self, entry: str = "", first: bool = False) -> None:
        super().__init__(entry=entry)
        self.first = first

    @classmethod
    def reads(cls, field: Field) -> bool:
        return field.type in ("Boxes", "Label", "MultiLabel")

    def summarize(self, source: Any, told: Optional[Callable[[int], Any]] = None) -> Table:  # any source
        """The classes of the entry over every record of ``source``; ``told`` is handed how many records were read,
        after each, for a caller that shows how far it is."""
        counted: Dict[Any, int] = {}
        holding: Dict[Any, int] = {}
        firsts: Dict[Any, int] = {}
        classes: Optional[List[Any]] = None
        declared = _contract_entries(source).get(self.entry)  # what the graph says of an entry no record holds yet
        boxed = declared is not None and declared.type == "Boxes"
        for place, record in self._walk(source, {self.entry}, told):
            value = record[self.entry]
            if not isinstance(value, (Boxes, Label, MultiLabel)):
                raise self._other(place, value, "ClassCounts reads a set of boxes or a label")
            boxed = boxed or isinstance(value, Boxes)
            labels = classes_held(value)
            if labels is None:
                raise SummaryError(f"the boxes of record {place} under {self.entry!r} carry no labels")
            classes = classes or (list(value.classes) if value.classes else None)
            for label in labels:
                counted[label] = counted.get(label, 0) + 1
            for label in dict.fromkeys(labels):
                holding[label] = holding.get(label, 0) + 1
                firsts.setdefault(label, place)
        if not counted and classes is None:  # nothing counted: the classes are the dataset's own, where it names them
            classes = class_names(*_chain(source))
        names = _in_order(counted, classes)
        columns: Dict[str, List[Any]] = {"class": names}
        if boxed:
            columns["boxes"] = [counted.get(name, 0) for name in names]
        columns["records"] = [holding.get(name, 0) for name in names]
        if self.first:
            columns["first"] = [firsts.get(name) for name in names]
        return Table(columns=columns)


def _is_place(label: Any, classes: List[Any]) -> bool:  # a class id, a class name, or whatever a label holds
    return isinstance(label, (int, np.integer)) and not isinstance(label, bool) and 0 <= int(label) < len(classes)


def _number_type(name: Optional[str]) -> bool:
    """Whether ``name`` is a type of one number: ``int``, ``float``, ``float32`` — never ``bool``, never text."""
    try:
        return bool(name) and np.dtype(name).kind in "iuf"
    except TypeError:
        return False


@configurable(category=SUMMARY_CATEGORY)
class Histogram(Summary):
    """How a number each record holds is spread: the records falling into each of ``bins`` equal bins of its range.

    The number is the entry itself, or what a ``Label`` naming no classes holds (a score written onto the record).
    A number that is not finite is left out. The answer's ``x`` is each bin's leading edge and its ``step`` the
    bins' width.

    Args:
        entry: The record entry to count: one number a record.
        bins: How many bins the value's range is cut into.
    """

    def __init__(self, entry: str = "", bins: int = 20) -> None:
        super().__init__(entry=entry)
        self.bins = bins

    @classmethod
    def reads(cls, field: Field) -> bool:
        if field.type == "Label":  # one naming no classes may hold a number; one that names them is a class
            return not field.classes
        return _number_type(field.dtype) if field.shape == () else field.shape is None and _number_type(field.type)

    def summarize(self, source: Any) -> Series:  # any source, view, stream or list of records
        if self.bins < 1:
            raise SummaryError(f"bins must be 1 or more, got {self.bins}")
        numbers: List[float] = []
        for place, record in self._walk(source, {self.entry}):
            value = record[self.entry]
            held = value.value if isinstance(value, Label) and not value.classes else value
            held = held.item() if getattr(held, "ndim", None) == 0 else held
            if isinstance(held, bool) or not isinstance(held, (int, float)):
                raise self._other(place, value, "a histogram counts one number a record")
            numbers.append(float(held))
        finite = np.asarray(numbers, dtype=np.float64)
        counts, edges = np.histogram(finite[np.isfinite(finite)], bins=self.bins)
        return Series(
            x=edges[:-1],
            lines={"records": counts},
            x_label=self.entry,
            y_label="records",
            step=float(edges[1] - edges[0]),
        )


@configurable(category=SUMMARY_CATEGORY)
class BoxSizes(Summary):
    """A point per box of a dataset: its width and its height, in the pixels its set states them in.

    A point is named by its box — ``<record id>@<entry>.<place>``, the id a record made of that box carries — and
    its value is the box's class where the set labels its boxes.

    Args:
        entry: The record entry holding the set of boxes.
    """

    def __init__(self, entry: str = "") -> None:
        super().__init__(entry=entry)

    @classmethod
    def reads(cls, field: Field) -> bool:
        return field.type == "Boxes"

    def summarize(self, source: Any) -> Scatter:  # any source, view, stream or list of records
        ids: List[str] = []
        sizes: List[Tuple[float, float]] = []
        classes: List[Any] = []  # a class name, or None for a box of a set without labels
        named: Optional[List[str]] = None
        for place, record in self._walk(source, {self.entry, RECORD_ID}):
            value = record[self.entry]
            if not isinstance(value, Boxes):
                raise self._other(place, value, "BoxSizes reads a set of boxes")
            rows = np.asarray(_numpy(value.boxes), dtype=np.float64).reshape(-1, 4)
            parent = record.get(RECORD_ID)
            if not isinstance(parent, str) or not parent:
                named = record_ids(source) if named is None else named
                parent = named[place]
            labels = _columns(value, len(rows)).get("label")
            for index, (x0, y0, x1, y1) in enumerate(rows.tolist()):
                ids.append(derived_id(parent, box_region(self.entry, index)))
                sizes.append((x1 - x0, y1 - y0))
                classes.append(None if labels is None else labels[index])
        labelled = any(name is not None for name in classes)
        return Scatter(
            ids=ids,
            x=[width for width, _height in sizes],
            y=[height for _width, height in sizes],
            value=classes if labelled else None,
            x_label="width",
            x_unit="px",
            y_label="height",
            y_unit="px",
            value_label="class" if labelled else "",
        )


def summaries_for(fields: Mapping[str, Field]) -> Dict[str, List[type]]:
    """The summaries each entry allows: ``{entry: [summary class, …]}``, entries no summary reads left out.

    The summaries are the classes registered under the ``summary`` category so far — this package's and those of
    every package already imported — each asked :meth:`Summary.reads` of the entry's field, in the order of their
    names.

    Args:
        fields: A dataset's fields (``describe(source).fields``).

    Example::

        summaries_for(describe(stream).fields)      # {'boxes': [BoxSizes, ClassCounts], 'score': [Histogram]}
    """
    return offered(
        SUMMARY_CATEGORY,
        "reads",
        fields,
        lambda name: SummaryError(
            f"{name} is registered as a summary and has no reads(field) — a summary says which entries it reads"
        ),
    )


__all__ = [
    "SUMMARY_CATEGORY",
    "BoxSizes",
    "ClassCounts",
    "Histogram",
    "Summary",
    "SummaryError",
    "HoldsClasses",
    "classes_held",
    "summaries_for",
]
