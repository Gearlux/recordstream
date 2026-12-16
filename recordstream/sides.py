"""What a graph TAKES from the app that runs it and what it GIVES back, read from the two blocks of its contract.

.. code-block:: yaml

    contract: !class:recordstream.ops.contract.GraphContract
      name: outliers of a dataset
      takes:
        dataset:
          record: {embedding: Embedding}
        methods:
          outliers: {pick: FlagOutliers.method, parameters: [FlagOutliers.contamination]}
      gives:
        dataset:
          from: stream
          record:
            outlier: bool
            projection: Optional[Any]

``takes`` is what a person picks or does in the app: a dataset, a model, a method, a parameter, the box drawn on the
open record. ``gives`` is what the app shows or keeps. A type is written as in an algorithm's ``compute``: ``Image``,
``Any``, ``Optional[Boxes]``. Whatever a block points at is a NAME (``from: stream``, ``pick: FlagOutliers.method``),
never a ``!ref:``: an object held inside a block would be handed the block's own keys by confluid's broadcast
(``model``, ``plot``), measured 2026-12-15 (``docs/architecture.md`` §81).

:func:`read_taken` and :func:`read_given` turn the blocks into :class:`Taken` and :class:`Given`, refusing what they
cannot read in words; :class:`~recordstream.ops.contract.GraphContract` calls them, and so does whoever reads a
document that is not built. A leaf beside :mod:`recordstream.matching`: the ops, the engine and the views import it.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from recordstream.exceptions import RecordstreamError
from recordstream.matching import ANY_TYPE


class ContractError(RecordstreamError, ValueError):
    """A record violated a ``RecordContract``, or a graph does not hold to its ``GraphContract`` — the message names
    the boundary, the offending entry or slot, and what is there instead."""


#: The slot a taken dataset is handed in under when a graph takes one, and a given one is handed back under.
TAKEN_DATASET, GIVEN_DATASET = "records", "stream"

#: The words a selection may call the two axes of a box. ``y`` and ``x`` are the box's own; a domain package adds its
#: words (:func:`register_axis`), as it registers its item types.
_AXIS_WORDS: Dict[str, str] = {"y": "y", "x": "x"}


def register_axis(word: str, axis: str) -> None:
    """Let a contract's ``selection`` call ``axis`` of a box (``y`` or ``x``) by ``word``.

    Raises:
        ValueError: ``axis`` is neither, or the word already names the other one.
    """
    if axis not in ("y", "x"):
        raise ValueError(f"a box has the axes y and x, not {axis!r}")
    if _AXIS_WORDS.setdefault(word, axis) != axis:
        raise ValueError(f"{word!r} already names the axis {_AXIS_WORDS[word]} of a box")


def axis_words() -> Dict[str, str]:
    """``{word: axis}`` a selection may be written in."""
    return dict(_AXIS_WORDS)


class Entries(NamedTuple):
    """The entries of a record, as a block declares them: ``{entry: type name}`` of those every record carries and of
    those one may lack, and ``{entry: key}`` of those kept under another name in the graph's records."""

    required: Dict[str, str] = {}
    optional: Dict[str, str] = {}
    read_from: Dict[str, str] = {}

    @property
    def types(self) -> Dict[str, str]:
        """Every entry with its type, the required ones first."""
        return {**self.required, **self.optional}


class TakenDataset(NamedTuple):
    """A dataset a graph takes: what its records carry, the parts it must have, and the key its folder is put in — with
    the classes such a folder is ``read_by`` and what a person calls the way it is ``written_as``, where the graph's
    own sources do not say so."""

    record: Entries = Entries()
    parts: Tuple[str, ...] = ()
    to: str = ""
    read_by: Tuple[str, ...] = ()
    written_as: str = ""


class Method(NamedTuple):
    """A choice of method: the parameter that picks it, and the parameters that go with it."""

    pick: str
    parameters: Tuple[str, ...] = ()


class SelectionGrowth(NamedTuple):
    """How far a selection that names nothing is widened: by ``step`` of its width a time, up to ``max``; something
    true under the path ``stop`` of the answer ends it."""

    step: float
    max: float
    stop: str = ""


class Selection(NamedTuple):
    """The box drawn on the open record: ``{word: (low, high)}``, the pair of parameters each axis fills, how it
    grows, and what is read when nothing is drawn (``range``, the app's word)."""

    axes: Dict[str, Tuple[str, str]]
    grow: Optional[SelectionGrowth] = None
    range: str = ""


class Slot(NamedTuple):
    """One thing a graph gives beside its records: its kind, whether the app can do without it, and the name of the
    object it is read from — or, for class names typed in place, the names."""

    kind: str
    optional: bool = False
    read_from: str = ""
    typed: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class Taken:
    """A contract's ``takes`` block."""

    #: ``{slot: dataset}``: one dataset under :data:`TAKEN_DATASET`, several under the names they are given.
    datasets: Dict[str, TakenDataset] = field(default_factory=dict)
    record: Entries = Entries()
    model: str = ""
    methods: Dict[str, Method] = field(default_factory=dict)
    parameters: Tuple[str, ...] = ()
    selection: Optional[Selection] = None
    #: ``{slot: kind}`` of whatever else the app hands in (``files: List[str]``).
    values: Dict[str, str] = field(default_factory=dict)

    @property
    def inputs(self) -> Dict[str, str]:
        """``{slot: kind}`` of everything the app hands in when it runs the graph."""
        return {**{slot: "Stream" for slot in self.datasets}, **self.record.types, **self.values}

    @property
    def settings(self) -> Tuple[str, ...]:
        """The parameters a person sets, in the order a form shows them: each method and its own, then the rest. The
        model is apart (:attr:`model`): it may be an object of the graph rather than a value typed into one."""
        named = [name for method in self.methods.values() for name in (method.pick, *method.parameters)]
        return tuple(dict.fromkeys([*named, *self.parameters]))


@dataclass(frozen=True)
class Given:
    """A contract's ``gives`` block."""

    #: The name of the stream the records are read from, blank while none is wired; ``None`` for a graph that gives no
    #: dataset.
    dataset: Optional[str] = None
    #: What each record carries: a dataset's, or the one record the graph was run on.
    record: Entries = Entries()
    plots: Tuple[str, ...] = ()
    #: The dotted path, in the answered record, of the label the graph names.
    label: str = ""
    boxes: Entries = Entries()
    #: The sink, the class names and the view, under ``sink``, ``classes`` and ``view``.
    slots: Dict[str, Slot] = field(default_factory=dict)
    #: The file a trained model is kept in, below the run's folder.
    model: str = ""
    metrics: Tuple[str, ...] = ()

    @property
    def records(self) -> Dict[str, str]:
        """``{entry: type name}`` every record carries: the declared entries, the boxes, then the plots."""
        found = {**self.record.required, **self.boxes.required}
        return {**found, **{plot: ANY_TYPE for plot in self.plots if plot not in self.record.types}}


# ---------------------------------------------------------------------------------------- reading the blocks

_OPTIONAL = re.compile(r"^Optional\[(.+)\]$")


def _typed(value: Any, where: str) -> Tuple[str, bool]:
    """``(type name, optional)`` of a written type; ``Any`` is :data:`~recordstream.matching.ANY_TYPE`."""
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{where} is {value!r} — write its type: Image, Any, Optional[Boxes]")
    spelled = value.strip()
    found = _OPTIONAL.match(spelled)
    name = found.group(1).strip() if found else spelled
    if name == ANY_TYPE:
        raise ContractError(f"{where} is {value!r} — any type is written Any")
    return (ANY_TYPE if name == "Any" else name), found is not None


def _map(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ContractError(f"{where} is {value!r} — it is a block of names")
    return value


def _known(block: Mapping[str, Any], keys: Sequence[str], where: str) -> None:
    for key in block:
        if key not in keys:
            raise ContractError(f"{where} has no {key!r} — it may say: {', '.join(keys)}")


def _name(value: Any, where: str, example: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{where} is {value!r} — write a name, like {example}")
    return value.strip()


def _names(value: Any, where: str, example: str) -> Tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ContractError(f"{where} is {value!r} — write a list, like [{example}]")
    return tuple(_name(one, f"one of {where}", example) for one in value)


def _entries(value: Any, where: str, *, wired: bool = False) -> Entries:
    """A ``record:`` block; an entry of a given one may say the key it is read from, ``{type: Label, from: class}``."""
    required: Dict[str, str] = {}
    optional: Dict[str, str] = {}
    read_from: Dict[str, str] = {}
    for entry, written in _map(value, where).items():
        at = f"{where}: {entry}"
        if isinstance(written, Mapping) and wired:
            _known(written, ("type", "from"), at)
            if "from" in written:
                read_from[entry] = _name(written["from"], f"{at}: from", "image")
            written = written.get("type")
        kind, may_lack = _typed(written, at)
        (optional if may_lack else required)[entry] = kind
    return Entries(required, optional, read_from)


def _dataset(value: Any, where: str) -> TakenDataset:
    block = _map(value, where)
    _known(block, ("record", "parts", "to", "read_by", "written_as"), where)
    readers = block.get("read_by", [])
    return TakenDataset(
        _entries(block["record"], f"{where}: record") if "record" in block else Entries(),
        _names(block["parts"], f"{where}: parts", "train, val") if "parts" in block else (),
        _name(block["to"], f"{where}: to", "dataset_dir") if "to" in block else "",
        _names([readers] if isinstance(readers, str) else readers, f"{where}: read_by", "my_package.BoxFolder"),
        _name(block["written_as"], f"{where}: written_as", "a folder of boxes") if "written_as" in block else "",
    )


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ContractError(f"{where} is {value!r} — a number of 0 or more (0.05 is 5 %)")
    return float(value)


def _selection(value: Any, where: str) -> Selection:
    block = _map(value, where)
    axes: Dict[str, Tuple[str, str]] = {}
    for word, pair in block.items():
        if word in ("grow", "range"):
            continue
        names = _names(pair, f"{where}: {word}", "low, high")
        if len(names) != 2:
            raise ContractError(f"{where}: {word} is {pair!r} — the two parameters its low and its high edge fill")
        axes[word] = (names[0], names[1])
    if not axes:
        raise ContractError(f"{where} names no axis — say which parameters the drawn box fills, like y: [top, bottom]")
    grow = None
    if "grow" in block:
        at = f"{where}: grow"
        said = _map(block["grow"], at)
        _known(said, ("step", "max", "stop"), at)
        grow = SelectionGrowth(
            _number(said.get("step"), f"{at}: step"),
            _number(said.get("max"), f"{at}: max"),
            _name(said["stop"], f"{at}: stop", "cell.refused") if "stop" in said else "",
        )
    return Selection(axes, grow, _name(block["range"], f"{where}: range", "band") if "range" in block else "")


_TAKES = ("dataset", "datasets", "record", "model", "methods", "parameters", "selection", "values")


def read_taken(value: Any, label: str = "graph contract") -> Taken:
    """The ``takes`` block ``value`` of the contract ``label``; ``None`` takes nothing.

    Raises:
        ContractError: a block that cannot be read, naming the place and what may stand there.
    """
    if value is None:
        return Taken()
    where = f"{label}: takes"
    block = _map(value, where)
    _known(block, _TAKES, where)
    if "dataset" in block and "datasets" in block:
        raise ContractError(f"{where} has both dataset and datasets — one dataset, or several by name")
    datasets = {TAKEN_DATASET: _dataset(block["dataset"], f"{where}: dataset")} if "dataset" in block else {}
    if "datasets" in block:
        at = f"{where}: datasets"
        datasets = {name: _dataset(one, f"{at}: {name}") for name, one in _map(block["datasets"], at).items()}
    methods: Dict[str, Method] = {}
    for name, said in _map(block.get("methods", {}), f"{where}: methods").items():
        at = f"{where}: methods: {name}"
        said = _map(said, at)
        _known(said, ("pick", "parameters"), at)
        methods[name] = Method(
            _name(said.get("pick"), f"{at}: pick", "FlagOutliers.method"),
            _names(said.get("parameters", []), f"{at}: parameters", "FlagOutliers.contamination"),
        )
    values: Dict[str, str] = {}
    for name, written in _map(block.get("values", {}), f"{where}: values").items():
        values[name] = _typed(written, f"{where}: values: {name}")[0]
    taken = Taken(
        datasets,
        _entries(block["record"], f"{where}: record") if "record" in block else Entries(),
        _name(block["model"], f"{where}: model", "runnable.model") if "model" in block else "",
        methods,
        _names(block.get("parameters", []), f"{where}: parameters", "batch_size"),
        _selection(block["selection"], f"{where}: selection") if "selection" in block else None,
        values,
    )
    for twice in {*taken.datasets} & {*taken.record.types, *taken.values} | {*taken.record.types} & {*taken.values}:
        raise ContractError(f"{where} names {twice!r} twice — one name for each thing the app hands in")
    return taken


#: ``{slot: (kind, whether the app can do without it when nothing is said)}``.
_SLOTS: Dict[str, Tuple[str, bool]] = {
    "sink": ("Sink", False),
    "classes": ("List[str]", False),
    "view": ("View", True),
}
#: The kinds of input that are no entry of a record.
_HANDED_IN = frozenset({"Stream", "Source", "Sink", "Op", "Record", "View", "List[str]", "str", "int", "float", "bool"})
_OF_ONE_RECORD = ("record", "plot", "label", "boxes")
_GIVES = ("dataset", *_OF_ONE_RECORD, *_SLOTS, "model", "metrics")


def _slot(name: str, written: Any, where: str) -> Slot:
    kind, optional = _SLOTS[name]
    if isinstance(written, Mapping):
        _known(written, ("type", "from"), where)
        if "type" in written:
            said, optional = _typed(written["type"], f"{where}: type")
            if said != kind:
                raise ContractError(f"{where} is a {said} — a graph's {name} is a {kind}")
        written = written.get("from")
    if name == "classes" and isinstance(written, (list, tuple)):
        return Slot(kind, optional, typed=tuple(str(one) for one in written))
    return Slot(kind, optional, "" if written is None else _name(written, where, "the object's name in the graph"))


def read_given(value: Any, label: str = "graph contract") -> Given:
    """The ``gives`` block ``value`` of the contract ``label``; ``None`` gives nothing.

    Raises:
        ContractError: a block that cannot be read, naming the place and what may stand there.
    """
    if value is None:
        return Given()
    where = f"{label}: gives"
    block = _map(value, where)
    _known(block, _GIVES, where)
    dataset, record = None, Entries()
    if "dataset" in block:
        beside = next((key for key in _OF_ONE_RECORD if key in block), "")
        if beside:
            raise ContractError(f"{where} has both dataset and {beside} — a graph gives one or the other")
        at = f"{where}: dataset"
        said = _map(block["dataset"], at)
        _known(said, ("from", "record"), at)
        dataset = _name(said["from"], f"{at}: from", "stream") if said.get("from") is not None else ""
        record = _entries(said["record"], f"{at}: record", wired=True) if "record" in said else record
    elif "record" in block:
        record = _entries(block["record"], f"{where}: record")
    plot = block.get("plot", [])
    plots = (plot,) if isinstance(plot, str) else plot
    boxes = _entries(block["boxes"], f"{where}: boxes") if "boxes" in block else Entries()
    for twice in {*record.types} & {*boxes.types}:
        raise ContractError(f"{where} names {twice!r} as an entry and as boxes — give it one place")
    return Given(
        dataset,
        record,
        _names(plots, f"{where}: plot", "psd"),
        _name(block["label"], f"{where}: label", "cell.annotation.label") if "label" in block else "",
        boxes,
        {name: _slot(name, block[name], f"{where}: {name}") for name in _SLOTS if name in block},
        _name(block["model"], f"{where}: model", "checkpoints/model.safetensors") if "model" in block else "",
        _names(block.get("metrics", []), f"{where}: metrics", "val/map_50"),
    )


def _written(kind: str, optional: bool = False) -> str:
    """A type as a block writes it: the inverse of :func:`_typed`."""
    name = "Any" if kind == ANY_TYPE else kind
    return f"Optional[{name}]" if optional else name


def sides_of(
    inputs: Optional[Mapping[str, str]] = None,
    outputs: Optional[Mapping[str, str]] = None,
    records: Optional[Mapping[str, str]] = None,
    optional: Optional[Mapping[str, str]] = None,
    optional_records: Optional[Mapping[str, str]] = None,
    delivered: Optional[Mapping[str, Any]] = None,
    parameters: Sequence[str] = (),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The two blocks, ``(takes, gives)``, of a contract known as maps: for a program that writes a graph
    and knows its contract by slot and type. Plain values, ready to be written as YAML; an empty block says nothing.

    Args:
        inputs, outputs, records, optional, optional_records: ``{slot or entry: type}``, as a ``GraphContract`` reads
            them back.
        delivered: ``{slot: what it is read from}`` — the NAME of the object at the top of the graph, or the class
            names typed as a list; for a record entry the key it is read from.
        parameters: What a person sets, each ``<node or class>.<parameter>``.

    What the records of a graph that gives a sink must carry is said of the dataset it takes: they are the records
    handed to it.
    """
    given_by = dict(delivered or {})
    takes: Dict[str, Any] = {}
    streams = [slot for slot, kind in (inputs or {}).items() if kind == "Stream"]
    entries = {slot: _written(kind) for slot, kind in (inputs or {}).items() if kind not in _HANDED_IN}
    values = {slot: kind for slot, kind in (inputs or {}).items() if kind in _HANDED_IN and kind != "Stream"}
    if streams == [TAKEN_DATASET]:
        takes["dataset"] = {}
    elif streams:
        takes["datasets"] = {slot: {} for slot in streams}
    if entries:
        takes["record"] = entries
    if values:
        takes["values"] = values
    if parameters:
        takes["parameters"] = list(parameters)

    gives: Dict[str, Any] = {}
    carried: Dict[str, Any] = {entry: _written(kind) for entry, kind in (records or {}).items()}
    carried.update({entry: _written(kind, optional=True) for entry, kind in (optional_records or {}).items()})
    for entry, kind in carried.items():
        if entry in given_by:
            carried[entry] = {"type": kind, "from": given_by[entry]}
    if GIVEN_DATASET in (outputs or {}):
        read = given_by.get(GIVEN_DATASET)
        gives["dataset"] = {**({"from": read} if read else {}), **({"record": carried} if carried else {})}
    elif "sink" in (outputs or {}) and "dataset" in takes:
        takes["dataset"] = {"record": carried} if carried else {}
    elif carried:
        gives["record"] = carried
    for slots, may_lack in ((outputs or {}, False), (optional or {}, True)):
        for slot, kind in slots.items():
            if slot in _SLOTS:
                as_usual = _SLOTS[slot] == (kind, may_lack)
                said = {} if as_usual and slot in given_by else {"type": _written(kind, may_lack)}
                read = {"from": given_by[slot]} if slot in given_by else {}
                gives[slot] = given_by[slot] if not said else {**said, **read}
            elif slot != GIVEN_DATASET:
                gives.setdefault("boxes", {})[slot] = _written(kind, may_lack)
    return takes, gives


#: A word YAML reads as the text it is, written without quotes.
_PLAIN_WORD = re.compile(r"[A-Za-z_][\w./-]*")
_NO_WORDS = frozenset({"true", "false", "null", "yes", "no", "on", "off", "y", "n"})
_LINE = 118


def _inline(value: Any) -> str:  # a plain value of a block
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{_inline(str(key))}: {_inline(one)}" for key, one in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_inline(one) for one in value) + "]"
    if isinstance(value, str) and _PLAIN_WORD.fullmatch(value) and value.lower() not in _NO_WORDS:
        return value
    return json.dumps(value, ensure_ascii=False)


def _block(key: str, value: Any, indent: int) -> List[str]:  # a plain value of a block
    nested = isinstance(value, Mapping) and any(isinstance(one, Mapping) for one in value.values())
    line = f"{' ' * indent}{_inline(key)}: {_inline(value)}"
    if not value or not isinstance(value, (Mapping, list, tuple)) or not nested and len(line) <= _LINE:
        return [line]
    inside = indent + 2
    if isinstance(value, Mapping):
        rows = [row for name, one in value.items() for row in _block(str(name), one, inside)]
    else:
        rows = [f"{' ' * inside}- {_inline(one)}" for one in value]
    return [f"{' ' * indent}{_inline(key)}:", *rows]


def sides_lines(takes: Mapping[str, Any], gives: Mapping[str, Any], indent: int = 2) -> List[str]:
    """The lines ``takes:`` and ``gives:`` of a contract written as YAML — each block that says something, what is
    short on one line. For a program that writes a graph (:func:`sides_of` makes the blocks)."""
    said = [(key, block) for key, block in (("takes", takes), ("gives", gives)) if block]
    return [line for key, block in said for line in _open(key, block, indent)]


def _open(key: str, block: Mapping[str, Any], indent: int) -> List[str]:
    rows = [line for name, one in block.items() for line in _block(name, one, indent + 2)]
    return [f"{' ' * indent}{key}:", *rows]


def split_parameter(name: str) -> Tuple[str, str]:
    """``(node or class, parameter)`` of a named parameter; a bare name is a value at the top of the graph:
    ``("", "batch_size")``."""
    owner, _dot, parameter = name.rpartition(".")
    return owner, parameter


__all__: List[str] = [
    "ContractError",
    "Entries",
    "GIVEN_DATASET",
    "Given",
    "Method",
    "Selection",
    "SelectionGrowth",
    "Slot",
    "TAKEN_DATASET",
    "Taken",
    "TakenDataset",
    "axis_words",
    "read_given",
    "read_taken",
    "register_axis",
    "sides_lines",
    "sides_of",
    "split_parameter",
]
