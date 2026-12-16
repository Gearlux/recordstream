"""A pane graph over ONE box of a record, as its graph states it (``recordstream.flow.box``).

The graph says which of its parameters take the box (``app: {box: …}``) and how far an identifying pane grows it
(``app: {grow: …}``); this runs it without any app. Every graph here is synthetic: a window op, a band op and a
finder that names something only once its band is wide enough, so each test reads what ran off the result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest
from confluid import configurable

from recordstream.flow.box import BoxError, BoxFill, Growth, Pane, fill, flow_nodes, growths, over_box
from recordstream.flow.settings import settings_path
from recordstream.items import Record

MOD = __name__


@configurable(category="op", group="box-test")
class Window:
    """Keep the record's time span.

    Args:
        start_s: Where the window starts.
        stop_s: Where it stops.
    """

    def __init__(self, start_s: float = 0.0, stop_s: float = 0.0) -> None:
        self.start_s = float(start_s)
        self.stop_s = float(stop_s)

    def __call__(self, record: Record) -> Record:
        return {**record, "span": [self.start_s, self.stop_s]}


@configurable(category="op", group="box-test")
class Band:
    """Keep the record's band.

    Args:
        f0_hz: The band's low edge.
        f1_hz: Its high edge.
    """

    def __init__(self, f0_hz: float = 0.0, f1_hz: float = 0.0) -> None:
        self.f0_hz = float(f0_hz)
        self.f1_hz = float(f1_hz)

    def __call__(self, record: Record) -> Record:
        return {**record, "band": [self.f0_hz, self.f1_hz]}


@configurable(category="op", group="box-test")
class LowOnly:
    """Holds one name of the band pair only: never filled.

    Args:
        f0_hz: A low edge of its own.
    """

    def __init__(self, f0_hz: float = -1.0) -> None:
        self.f0_hz = float(f0_hz)

    def __call__(self, record: Record) -> Record:
        return record


@configurable(category="op", group="box-test")
class Finder:
    """Name ``label`` once the band is at least ``wide`` wide; refuse a band wider than ``refuse_over``.

    Args:
        wide: The narrowest band that names.
        refuse_over: The widest band read at all; 0: any.
        label: What a named band is called.
    """

    def __init__(self, wide: float = 10.0, refuse_over: float = 0.0, label: str = "found") -> None:
        self.wide = float(wide)
        self.refuse_over = float(refuse_over)
        self.label = str(label)

    def __call__(self, record: Record) -> Record:
        low, high = record["band"]
        width = high - low
        if self.refuse_over and width > self.refuse_over:
            return {**record, "answer": {"refused": True, "note": "too wide", "band": [low, high]}}
        label = self.label if width >= self.wide else ""
        return {**record, "answer": {"annotation": {"label": label}, "note": f"width {width:g}", "band": [low, high]}}


BOX = {"x0": 100.0, "x1": 108.0, "y0": 1.0, "y1": 2.0}
#: Named at width 8·1.1 = 8.8 or more: the as-drawn box (8) names nothing, +5 % (8.4) neither, +10 % (8.8) does.
NAMES_AT_TEN = {"wide": 8.8}

FILL = "box: {y: [start_s, stop_s], x: [f0_hz, f1_hz]}"
GROW = "grow: {step: 0.05, max: 0.25, named: answer.annotation.label, refused: answer.refused}"


def _pane(tmp_path: Path, finder: Dict[str, Any], app: str = f"{FILL}\n  {GROW}", extra: str = "") -> Path:
    """A pane graph file: window, band (inside a subgraph), a one-name op and the finder; ``app`` its app block."""
    params = ", ".join(f"{key}: {value}" for key, value in finder.items())
    text = f"""\
flow:
  window:
    op: !class:{MOD}.Window {{}}
  tune:
    op: !class:recordstream.flow.subgraph.Subgraph
      steps:
        band: !class:{MOD}.Band {{}}
    from: window
  low:
    op: !class:{MOD}.LowOnly {{}}
    from: tune
  verdict:
    op: !class:{MOD}.Finder {{{params}}}
    from: low
outputs: verdict
app:
  {app}
{extra}"""
    path = tmp_path / "view_probe.yaml"
    path.write_text(text)
    return path


class TestTheGraphStatesItsBox:
    def test_every_node_holding_both_names_of_a_pair_takes_the_box_a_subgraphs_steps_too(self, tmp_path: Path) -> None:
        pane = Pane(_pane(tmp_path, {}))
        fill(pane.nodes, pane.fill, BOX)
        window = next(node for node in pane.nodes if isinstance(node, Window))
        band = next(node for node in pane.nodes if isinstance(node, Band))
        low = next(node for node in pane.nodes if isinstance(node, LowOnly))
        assert (window.start_s, window.stop_s) == (1.0, 2.0)
        assert (band.f0_hz, band.f1_hz) == (100.0, 108.0), "the band op sits inside a subgraph and is filled there"
        assert low.f0_hz == -1.0, "a node with one name of the pair is no box node"

    def test_the_fill_is_read_off_the_graph_never_off_an_attribute_name_of_its_own(self, tmp_path: Path) -> None:
        pane = Pane(_pane(tmp_path, {}, app="box: {y: [start_s, stop_s]}"))
        fill(pane.nodes, pane.fill, BOX)
        band = next(node for node in pane.nodes if isinstance(node, Band))
        assert (band.f0_hz, band.f1_hz) == (0.0, 0.0), "the graph names no x pair, so no band is filled"

    def test_a_graph_whose_box_reaches_no_node_is_refused(self, tmp_path: Path) -> None:
        pane = Pane(_pane(tmp_path, {}, app="box: {y: [t0, t1]}"))
        with pytest.raises(BoxError, match="no node .* takes t0 and t1"):
            fill(pane.nodes, pane.fill, BOX)

    def test_a_graph_stating_no_box_is_refused_naming_the_file(self, tmp_path: Path) -> None:
        path = _pane(tmp_path, {}, app="note: shown")
        with pytest.raises(BoxError, match=r"view_probe\.yaml.*app: box"):
            Pane(path)

    @pytest.mark.parametrize(
        "app",
        [
            "box: {y: [start_s]}",
            "box: {z: [a, b]}",
            "box: [start_s, stop_s]",
            f"{FILL}\n  grow: {{step: 0.05}}",
            f"{FILL}\n  grow: {{step: -0.1, max: 0.25, named: answer.annotation.label}}",
        ],
    )
    def test_a_malformed_block_is_refused_where_the_pane_is_opened(self, tmp_path: Path, app: str) -> None:
        with pytest.raises(BoxError, match="view_probe.yaml"):
            Pane(_pane(tmp_path, {}, app=app))

    def test_a_graph_a_package_ships_is_opened_by_its_reference(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import confluid.packages

        path = _pane(tmp_path, {})
        asked: List[str] = []

        def resolved(reference: str) -> Path:
            asked.append(reference)
            return path

        monkeypatch.setattr(confluid.packages, "resolve_package_reference", resolved)
        assert Pane("pkg://probe/view_probe.yaml").graph == path
        assert asked == ["pkg://probe/view_probe.yaml"]

    def test_the_declaration_is_read_as_written(self, tmp_path: Path) -> None:
        pane = Pane(_pane(tmp_path, {}))
        assert pane.fill == BoxFill(
            pairs={"y": ("start_s", "stop_s"), "x": ("f0_hz", "f1_hz")},
            grow=Growth(step=0.05, max=0.25, named="answer.annotation.label", refused="answer.refused"),
        )


class TestTheGrowthSteps:
    def test_from_the_box_as_drawn_by_a_step_up_to_the_cap(self) -> None:
        assert growths(Growth(0.05, 0.25, "a")) == [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]

    @pytest.mark.parametrize("step, cap", [(0.0, 0.25), (0.05, 0.0)])
    def test_a_zero_step_or_cap_is_the_box_as_drawn_once(self, step: float, cap: float) -> None:
        assert growths(Growth(step, cap, "a")) == [0.0]


class TestThePaneOverABox:
    def test_an_identifying_pane_grows_until_it_names_and_answers_the_run_that_named(self, tmp_path: Path) -> None:
        answer = Pane(_pane(tmp_path, NAMES_AT_TEN)).over({"value": 1}, BOX)
        assert answer.tried == [0, 5, 10]
        assert answer.named_at == 10
        assert answer.record["answer"]["annotation"]["label"] == "found"
        assert answer.record["answer"]["band"] == pytest.approx([99.6, 108.4]), "grown about the box's centre"
        assert answer.band == pytest.approx((99.6, 108.4))

    def test_nothing_named_at_any_step_answers_the_box_as_drawn(self, tmp_path: Path) -> None:
        answer = Pane(_pane(tmp_path, {"wide": 1000})).over({"value": 1}, BOX)
        assert answer.tried == [0, 5, 10, 15, 20, 25]
        assert answer.named_at is None
        assert answer.record["answer"]["band"] == [100.0, 108.0]
        assert answer.band == (100.0, 108.0)

    def test_a_refusal_is_the_answer_and_is_never_grown(self, tmp_path: Path) -> None:
        answer = Pane(_pane(tmp_path, {"wide": 1000, "refuse_over": 1})).over({"value": 1}, BOX)
        assert answer.tried == [0]
        assert answer.record["answer"]["refused"] is True

    def test_growth_off_is_one_run_of_the_box_as_drawn(self, tmp_path: Path) -> None:
        answer = Pane(_pane(tmp_path, NAMES_AT_TEN)).over({"value": 1}, BOX, grow=False)
        assert answer.tried == [0]
        assert answer.record["answer"]["annotation"]["label"] == ""

    def test_a_pane_stating_no_growth_runs_once(self, tmp_path: Path) -> None:
        answer = Pane(_pane(tmp_path, NAMES_AT_TEN, app=FILL)).over({"value": 1}, BOX)
        assert answer.tried == [0]

    def test_a_box_without_a_band_is_never_grown(self, tmp_path: Path) -> None:
        answer = Pane(_pane(tmp_path, NAMES_AT_TEN)).over({"value": 1}, {"y0": 1.0, "y1": 2.0})
        assert answer.tried == [0]

    def test_the_record_handed_in_is_not_changed(self, tmp_path: Path) -> None:
        record = {"value": 1}
        Pane(_pane(tmp_path, NAMES_AT_TEN)).over(record, BOX)
        assert record == {"value": 1}

    def test_an_answer_that_is_no_map_stops_the_growth(self, tmp_path: Path) -> None:
        app = f"{FILL}\n  grow: {{step: 0.05, max: 0.25, named: span.label}}"
        answer = Pane(_pane(tmp_path, NAMES_AT_TEN, app=app)).over({"value": 1}, BOX)
        assert answer.tried == [0], "span is a list: there is no name to read off it"

    def test_the_settings_file_the_graph_is_run_with_reaches_its_nodes(self, tmp_path: Path) -> None:
        path = _pane(tmp_path, {"wide": 1000}, app=f"{FILL}\n  {GROW}\n  inputs:\n    - [Finder, wide]")
        settings = settings_path(path)
        settings.write_text("flow.verdict.op.wide: 8.0\n")
        answer = Pane(path, settings).over({"value": 1}, BOX)
        assert answer.named_at == 0

    def test_over_box_takes_the_callers_own_runner(self, tmp_path: Path) -> None:
        pane = Pane(_pane(tmp_path, NAMES_AT_TEN))
        seen: List[float] = []

        def run(record: Record) -> Record:
            out = pane.run(record)
            seen.append(out["band"][1] - out["band"][0])
            return out

        over_box(run, pane.nodes, {"value": 1}, BOX, pane.fill)
        assert seen == pytest.approx([8.0, 8.4, 8.8])


class TestWhatThePaneFinds:
    def test_its_contracts_optional_slots_are_read_without_a_run(self, tmp_path: Path) -> None:
        contract = (
            "contract: !class:recordstream.ops.contract.GraphContract\n"
            "  name: probe view\n"
            "  takes:\n"
            "    values: {value: int}\n"
            "  gives:\n"
            '    boxes: {answer_found: "Optional[Record]"}\n'
        )
        assert Pane(_pane(tmp_path, {}, extra=contract)).optional == {"answer_found": "Record"}

    def test_a_pane_without_a_contract_declares_nothing(self, tmp_path: Path) -> None:
        assert Pane(_pane(tmp_path, {})).optional == {}


def test_flow_nodes_walks_a_subgraph_in_its_place(tmp_path: Path) -> None:
    pane = Pane(_pane(tmp_path, {}))
    assert [type(node).__name__ for node in flow_nodes(pane.ops)] == ["Window", "Band", "LowOnly", "Finder"]
