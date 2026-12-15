"""A pane graph over ONE box of a record, as the graph states it — what a press on a pane answers, without the app.

A pane graph reads one box of a record: its time span and its band. Which of the graph's parameters take the box,
and whether the pane grows a box that names nothing, are the GRAPH's, written in its ``app:`` block:

.. code-block:: yaml

    app:
      box: {y: [start_s, stop_s], x: [f0_hz, f1_hz]}
      grow: {step: 0.05, max: 0.25, named: cell.annotation.label, refused: cell.refused}

``box`` names, per axis of the box (``y``: its ``y0``/``y1``, ``x``: its ``x0``/``x1``), the PAIR of parameter names
that take it: every node of the chain holding both names of a pair is set, a step inside a ``Subgraph`` included.
``grow`` (an identifying pane only) runs the graph over the box as drawn, then wider by ``step`` of its width about
its centre each time, up to ``max``; the first run whose record holds something under ``named`` (a dotted path into
the record) is the answer, a run whose record holds something true under ``refused`` is the answer at once, and a box
nothing named in answers its as-drawn run. A box without a band is never grown.

A graph whose contract is written as ``takes`` / ``gives`` (:mod:`recordstream.sides`) states the same there, and has
no ``app: box``: ``takes: selection: {y: [start_s, stop_s], x: [f0_hz, f1_hz], grow: {step: 0.05, max: 0.25, stop:
cell.refused}}``, the path of what names being its ``gives: label``. An axis may go by a word a domain registered
(:func:`recordstream.sides.register_axis`).

The names are the graph's: recordstream names no domain's parameter. Every caller asks the one :func:`over_box` — an
app with its chain built and cached passes its own runner, a program that holds only the file opens a :class:`Pane`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from confluid import flow
from confluid.fluid import Fluid

from recordstream.exceptions import RecordstreamError
from recordstream.items import Record
from recordstream.ops.contract import ContractError, GraphContract, contract_in
from recordstream.sides import axis_words


def flow_value(value: Any) -> Any:  # a built value, or a confluid Fluid a document nests
    """A value a document nests, built on first use (a ``Fluid``), else as it is."""
    return flow(value) if isinstance(value, Fluid) else value


#: The axes of a box and the two coordinates each takes.
AXES: Dict[str, Tuple[str, str]] = {"y": ("y0", "y1"), "x": ("x0", "x1")}


class BoxError(RecordstreamError, ValueError):
    """A pane's ``app: box`` / ``app: grow`` that cannot be read, or a box that reaches no node of its chain."""


class Growth(NamedTuple):
    """How an identifying pane grows a box that named nothing: by ``step`` of its width per try, up to ``max``.

    ``named`` and ``refused`` are dotted paths into the run's record: something under ``named`` stops the growth
    with that run's answer, something true under ``refused`` stops it at once."""

    step: float
    max: float
    named: str
    refused: str = ""


class BoxFill(NamedTuple):
    """A pane graph's statement of its box: per axis the pair of parameter names that take it, and its growth."""

    pairs: Dict[str, Tuple[str, str]]
    grow: Optional[Growth] = None


@dataclass
class BoxAnswer:
    """What one box answered: the record of the run that is the answer, the growths tried in percent of the box's
    width, the one that named (``None``: none did), and the band that run read (``x0``, ``x1``)."""

    record: Record
    tried: List[int]
    named_at: Optional[int]
    band: Tuple[float, float]


def _number(value: Any, what: str, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise BoxError(f"{where}: app: grow: {what} is {value!r} — a number of 0 or more (0.05 is 5 %)")
    return float(value)


def _of_selection(contract: GraphContract, where: str) -> Optional[BoxFill]:
    """The selection a contract takes, as a box's fill; ``None`` for one that takes none."""
    selection = contract.taken.selection
    if selection is None:
        return None
    try:
        contract.check_declaration()
    except ContractError as refused:
        raise BoxError(f"{where}: {refused}") from refused
    words = axis_words()
    pairs = {words[word]: pair for word, pair in selection.axes.items()}
    if selection.grow is None:
        return BoxFill(pairs)
    if not contract.given.label:
        raise BoxError(f"{where}: the selection grows until the graph names something — say where under gives: label")
    return BoxFill(pairs, Growth(selection.grow.step, selection.grow.max, contract.given.label, selection.grow.stop))


def box_fill(document: Any, where: str) -> BoxFill:
    """The box a built graph document states — its contract's ``selection``, else its ``app: box`` / ``app: grow``;
    ``where`` names the graph in a refusal.

    Raises:
        BoxError: the graph states no box, states it twice, or in a block that is not as the module says.
    """
    app = document.get("app") if isinstance(document, Mapping) else None
    box = app.get("box") if isinstance(app, Mapping) else None
    contract = _contract(document, where)
    selected = _of_selection(contract, where) if contract is not None else None
    if selected is not None and box is not None:
        raise BoxError(f"{where}: the graph states its box twice, as app: box and as the selection its contract takes")
    if selected is not None:
        return selected
    if box is None:
        raise BoxError(f"{where}: the graph states no app: box — which of its parameters take the box's span")
    if not isinstance(box, Mapping) or not box:
        raise BoxError(f"{where}: app: box is {box!r} — a map of axis (y, x) to the two parameter names it fills")
    pairs: Dict[str, Tuple[str, str]] = {}
    for axis, names in box.items():
        if axis not in AXES:
            raise BoxError(f"{where}: app: box names the axis {axis!r} — a box has {', '.join(AXES)}")
        if not isinstance(names, (list, tuple)) or len(names) != 2 or not all(isinstance(n, str) for n in names):
            raise BoxError(
                f"{where}: app: box: {axis} is {names!r} — the two parameter names its low and high edge set"
            )
        pairs[str(axis)] = (str(names[0]), str(names[1]))
    grow = app.get("grow") if isinstance(app, Mapping) else None
    if grow is None:
        return BoxFill(pairs)
    if not isinstance(grow, Mapping) or not isinstance(grow.get("named"), str) or not grow.get("named"):
        raise BoxError(f"{where}: app: grow is {grow!r} — {{step, max, named: <path of what names>, refused: <path>}}")
    refused = grow.get("refused") or ""
    if not isinstance(refused, str):
        raise BoxError(f"{where}: app: grow: refused is {refused!r} — the dotted path of a refusal in the record")
    return BoxFill(
        pairs,
        Growth(
            _number(grow.get("step"), "step", where), _number(grow.get("max"), "max", where), grow["named"], refused
        ),
    )


def _contract(document: Any, where: str) -> Optional[GraphContract]:
    try:
        return contract_in(document, where)
    except ContractError as refused:
        raise BoxError(str(refused)) from refused


def flow_nodes(ops: Iterable[Any]) -> List[Any]:
    """Every node of a chain, each ``Subgraph`` step's own nodes in its place, at any depth — the live objects that
    run, so a value set on one here is the value it runs with."""
    from recordstream.flow.steps import _is_subgraph

    nodes: List[Any] = []
    for op in ops:
        op = flow_value(op)
        if _is_subgraph(op):
            nodes.extend(flow_nodes(step.op for step in op.flow_steps if step.op is not None))
        else:
            nodes.append(op)
    return nodes


def fill(nodes: Sequence[Any], declared: BoxFill, box: Mapping[str, Any]) -> None:
    """``box`` (``{x0, x1, y0, y1}``) into every node holding both names of a pair the graph states for an axis the
    box has.

    Raises:
        BoxError: no node takes the box's time span (``y``) — the graph would read some other window.
    """
    for axis, (low, high) in declared.pairs.items():
        first, last = AXES[axis]
        if first not in box or last not in box:
            continue
        taken = [node for node in nodes if hasattr(node, low) and hasattr(node, high)]
        if axis == "y" and not taken:
            raise BoxError(f"no node of the pane takes {low} and {high} — the box's span reaches nothing")
        for node in taken:
            setattr(node, low, float(box[first]))
            setattr(node, high, float(box[last]))


def growths(grow: Growth) -> List[float]:
    """The growths tried, as fractions of the box's width: 0, then ``step`` more each time, never above ``max``. A
    zero step or cap is the box as drawn, once."""
    if grow.step <= 0.0 or grow.max <= 0.0:
        return [0.0]
    steps: List[float] = []
    grown = 0.0
    while grown <= grow.max + 1e-9:
        steps.append(round(grown, 6))
        grown += grow.step
    return steps


_MISSING = object()


def _at(record: Mapping[str, Any], path: str) -> Any:
    """The value under a dotted ``path`` of the record; :data:`_MISSING` where a step is no map or holds nothing."""
    value: Any = record
    for key in path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            return _MISSING
        value = value[key]
    return value


def over_box(
    run: Callable[[Record], Record],
    nodes: Sequence[Any],
    record: Mapping[str, Any],
    box: Mapping[str, float],
    declared: BoxFill,
    *,
    grow: bool = True,
) -> BoxAnswer:
    """The pane over ONE box of ``record``: filled into ``nodes`` (:func:`fill`), run by ``run``, grown as the graph
    states (module docstring). ``grow`` False runs the box as drawn once, whatever the graph states. ``record`` is
    copied for every run and never changed."""
    x0, x1 = float(box.get("x0", 0.0)), float(box.get("x1", 0.0))
    growth = declared.grow if grow and x1 > x0 else None
    steps = growths(growth) if growth is not None else [0.0]
    width = x1 - x0
    first: Optional[BoxAnswer] = None
    tried: List[int] = []
    for grown in steps:
        half = width * grown / 2.0
        band = (x0 - half, x1 + half)
        fill(nodes, declared, {**box, "x0": band[0], "x1": band[1]} if growth is not None else box)
        out = run(dict(record))
        tried.append(int(round(grown * 100)))
        answer = BoxAnswer(out, tried, None, band)
        if growth is None:
            return answer
        if first is None:
            first = answer
        head = growth.named.split(".", 1)[0]
        if not isinstance(out.get(head), Mapping):
            return answer  # no map to read a name off: nothing to grow for
        if growth.refused and _at(out, growth.refused) not in (_MISSING, None, False, ""):
            return answer  # the pane refused the window itself: wider is wider still, nothing was looked for
        if _at(out, growth.named) not in (_MISSING, None, "", [], {}):
            answer.named_at = tried[-1]
            return answer
    assert first is not None
    first.tried = tried
    return first


class Pane:
    """A pane graph opened from its file, with its settings — what a program that holds no app runs over boxes.

    Args:
        graph: The graph's file, or a ``pkg://<distribution>/<path>`` reference to one a package ships.
        settings: The settings file kept elsewhere; ``None`` is the one the graph's ``include:`` line names.
    """

    def __init__(self, graph: Union[str, Path], settings: Optional[Union[str, Path]] = None) -> None:
        from confluid.packages import is_package_reference, resolve_package_reference

        from recordstream.core.stream import linear_steps
        from recordstream.flow.graph import FlowGraph
        from recordstream.flow.session import runs_through
        from recordstream.flow.settings import load_graph

        self.graph = Path(resolve_package_reference(str(graph))) if is_package_reference(graph) else Path(graph)
        built = load_graph(self.graph, None if settings is None else Path(settings))
        self.fill = box_fill(built, str(self.graph))
        through, _prefix = runs_through(built, self.graph)
        if isinstance(through, FlowGraph):
            self._steps, self._output = through.steps, through.output_step
        else:
            self._steps, self._output = linear_steps(list(getattr(through, "ops", None) or []))
        self.ops = [step.op for step in self._steps if step.op is not None]
        self.nodes = flow_nodes(self.ops)
        contract = _contract(built, str(self.graph))
        #: What the pane MAY deliver beside its answer, ``{entry: item type}`` — its contract's ``optional`` slots.
        self.optional: Dict[str, str] = dict(contract.optional) if contract is not None else {}

    def run(self, record: Record) -> Record:
        """One run of the chain over ``record``, with whatever box its nodes hold."""
        from recordstream.flow.execute import run_steps

        out = run_steps(dict(record), self._steps, self._output)
        if out is None:
            raise BoxError(f"{self.graph}: the pane dropped the record")
        return out

    def over(self, record: Mapping[str, Any], box: Mapping[str, float], *, grow: bool = True) -> BoxAnswer:
        """:func:`over_box` with this pane's own runner and nodes."""
        return over_box(self.run, self.nodes, record, box, self.fill, grow=grow)


__all__ = [
    "AXES",
    "BoxAnswer",
    "BoxError",
    "BoxFill",
    "Growth",
    "Pane",
    "box_fill",
    "fill",
    "flow_nodes",
    "growths",
    "over_box",
]
