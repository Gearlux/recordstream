"""A graph run on ONE record, with its settings, from recordstream alone: describe it, run it, rerun one node, set a
setting (``recordstream.flow.session``).

The four functions are what a script, a command line or an agent's tool calls. No app is running: the graph is a
file, its settings file sits beside it, the record is a file a format reads (or a record handed in), and a run is
:class:`~recordstream.flow.trace.Tracer`'s.

Every graph here is synthetic: two ops that change a number, so each test reads what ran off the result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest
from confluid import configurable

from recordstream import formats
from recordstream.flow.session import GraphRun, SessionError, describe_graph, rerun_node, run_graph, set_setting
from recordstream.flow.settings import SettingsError, settings_path
from recordstream.items import Record

MOD = __name__


@configurable(category="op", group="session-test")
class Times:
    """Multiply the record's ``value``.

    Args:
        factor: What to multiply by — a setting.
        note: A parameter that is not a setting.
    """

    def __init__(self, factor: float = 2.0, note: str = "") -> None:
        self.factor = float(factor)
        self.note = str(note)

    def __call__(self, record: Record) -> Record:
        return {**record, "value": record["value"] * self.factor}


@configurable(category="op", group="session-test")
class Plus:
    """Add to the record's ``value``.

    Args:
        amount: What to add — a setting.
    """

    def __init__(self, amount: float = 1.0) -> None:
        self.amount = float(amount)

    def __call__(self, record: Record) -> Record:
        return {**record, "value": record["value"] + self.amount}


#: A flow of three named steps: (value × 2 + 1) × 2 as written.
FLOW_TEXT = f"""\
flow:
  first:
    op: !class:{MOD}.Times {{}}
  then:
    op: !class:{MOD}.Plus {{}}
    from: first
  last:
    op: !class:{MOD}.Times {{}}
    from: then
outputs: last
app:
  inputs:
    - [Times, factor]
    - [Plus, amount]
"""

#: A Stream's ops list: value × 2 + 1 as written; no node has a name.
CHAIN_TEXT = f"""\
stream: !class:recordstream.core.stream.Stream
  ops:
    - !class:{MOD}.Times {{}}
    - !class:{MOD}.Plus {{}}
app:
  inputs:
    - [Times, factor]
    - [Plus, amount]
"""

#: A flow whose first step is a subgraph: (value × 2 + 1) inside, × 2 after it.
SUBGRAPH_TEXT = f"""\
flow:
  prep:
    op: !class:recordstream.flow.subgraph.Subgraph
      steps:
        double:
          op: !class:{MOD}.Times {{}}
        more:
          op: !class:{MOD}.Plus {{}}
      result: more
  last:
    op: !class:{MOD}.Times {{}}
    from: prep
outputs: last
app:
  inputs:
    - [Plus, amount]
"""

#: A document with nothing to run a record through.
NOTHING_TEXT = f"""\
knob: !class:{MOD}.Plus {{}}
"""


class NumberFile:
    """A file format of this test: ``<name>.number`` holds one number, read as the record's ``value``."""

    name = "number"

    def matches(self, path: Path) -> bool:
        return path.suffix == ".number"

    def consumes(self, path: Path) -> bool:
        return False

    def read(self, path: Path, *, mmap: bool = True) -> Record:
        return {"value": float(path.read_text())}


@pytest.fixture
def number_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one installed file format is :class:`NumberFile`."""
    monkeypatch.setattr(formats, "_FORMATS", (NumberFile(),))


def _write(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_text(text)
    return path


def _value(run: GraphRun) -> Any:  # the number the run's one result record holds
    result = run.tracer.result
    assert result is not None and len(result) == 1
    return result[0]["value"]


# ================================================================================================
# describe_graph
# ================================================================================================


class TestDescribingAGraph:
    def test_it_names_the_graph_its_nodes_and_its_settings(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        described = describe_graph(graph)
        assert described["graph"] == "sum"
        assert described["file"] == str(graph)
        assert described["settings_file"] == str(settings_path(graph))
        assert described["mode"] == "editable"
        assert described["nodes"] == [
            {"node": "first", "class": f"{MOD}.Times", "params": ["factor", "note"]},
            {"node": "then", "class": f"{MOD}.Plus", "params": ["amount"]},
            {"node": "last", "class": f"{MOD}.Times", "params": ["factor", "note"]},
        ]
        assert described["settings"] == [
            {"key": "flow.first.op.factor", "node": "first", "param": "factor"},
            {"key": "flow.last.op.factor", "node": "last", "param": "factor"},
            {"key": "flow.then.op.amount", "node": "then", "param": "amount"},
        ]

    def test_it_says_what_the_settings_file_sets(self, tmp_path: Path) -> None:
        """PRO: a line of the file is listed under its full key, a bare line too.
        CON: a setting the file does not name is not in ``set``."""
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        assert describe_graph(graph)["set"] == {}
        _write(tmp_path, "sum.settings.yaml", "flow.first.op.factor: 3.0\namount: 5.0\n")
        assert describe_graph(graph)["set"] == {}, "a file the graph does not name is not read"
        _write(tmp_path, "sum.yaml", FLOW_TEXT + "include: sum.settings.yaml\n")
        assert describe_graph(graph)["set"] == {"flow.first.op.factor": 3.0, "flow.then.op.amount": 5.0}

    def test_the_answer_is_plain_json(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        described = describe_graph(graph)
        assert json.loads(json.dumps(described)) == described

    def test_a_settings_file_that_cannot_be_applied_is_refused_at_its_line(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT + "include: sum.settings.yaml\n")
        settings = _write(tmp_path, "sum.settings.yaml", "flow.first.op.factr: 3.0\n")
        with pytest.raises(SettingsError) as refused:
            describe_graph(graph)
        assert str(refused.value).startswith(f"{settings}:1:1: ")


# ================================================================================================
# run_graph
# ================================================================================================


class TestRunningAGraphOnARecord:
    def test_a_record_handed_in_runs_through_the_flow(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        run = run_graph(graph, {"value": 3.0})
        assert _value(run) == (3.0 * 2 + 1) * 2
        assert run.tracer.statuses == {"first": "ok", "then": "ok", "last": "ok"}

    def test_a_file_is_read_by_the_format_that_matches_it(self, tmp_path: Path, number_files: None) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        recording = _write(tmp_path, "three.number", "3.0")
        for record in (recording, str(recording)):
            assert _value(run_graph(graph, record)) == 14.0

    def test_a_file_no_format_reads_is_refused_naming_the_formats(self, tmp_path: Path, number_files: None) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        with pytest.raises(ValueError, match="no file format matches 'three.txt'.*number"):
            run_graph(graph, _write(tmp_path, "three.txt", "3.0"))

    def test_the_settings_file_the_graph_names_applies(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT + "include: sum.settings.yaml\n")
        _write(tmp_path, "sum.settings.yaml", "flow.then.op.amount: 10.0\n")
        assert _value(run_graph(graph, {"value": 3.0})) == (3.0 * 2 + 10) * 2

    def test_a_settings_file_beside_the_graph_that_it_does_not_name_is_not_read(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        _write(tmp_path, "sum.settings.yaml", "flow.then.op.amount: 10.0\n")
        assert _value(run_graph(graph, {"value": 3.0})) != (3.0 * 2 + 10) * 2

    def test_a_settings_file_elsewhere_is_named(self, tmp_path: Path) -> None:
        """PRO: the named file applies. CON: the file beside the graph then does not."""
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        _write(tmp_path, "sum.settings.yaml", "flow.then.op.amount: 10.0\n")
        state = tmp_path / "state"
        state.mkdir()
        elsewhere = _write(state, "sum.settings.yaml", "flow.then.op.amount: 100.0\n")
        assert _value(run_graph(graph, {"value": 3.0}, settings=elsewhere)) == (3.0 * 2 + 100) * 2

    def test_a_value_for_this_run_wins_over_the_settings_file_and_is_not_written(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        settings = _write(tmp_path, "sum.settings.yaml", "flow.then.op.amount: 10.0\n")
        run = run_graph(graph, {"value": 3.0}, {"flow.then.op.amount": 0.0, "flow.last.op.factor": 5.0})
        assert _value(run) == (3.0 * 2 + 0) * 5
        assert settings.read_text() == "flow.then.op.amount: 10.0\n"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["sum.settings.yaml", "sum.yaml"]

    def test_a_value_is_named_as_a_line_of_the_settings_file_is(self, tmp_path: Path) -> None:
        """A bare name where one node alone has the parameter; refused bare where two nodes have it."""
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        assert _value(run_graph(graph, {"value": 3.0}, {"amount": 0.0})) == 12.0
        with pytest.raises(SettingsError, match="flow.first.op.factor"):
            run_graph(graph, {"value": 3.0}, {"factor": 5.0})

    def test_a_value_that_names_no_setting_is_refused_naming_the_settings(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        with pytest.raises(SettingsError) as refused:
            run_graph(graph, {"value": 3.0}, {"flow.first.op.note": "x"})
        message = str(refused.value)
        assert "flow.first.op.note is not a setting of sum" in message, message
        assert "flow.first.op.factor" in message, message

    def test_a_run_pauses_before_the_node_named(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        run = run_graph(graph, {"value": 3.0}, until="last")
        assert run.tracer.paused_at == "last"
        assert run.tracer.statuses == {"first": "ok", "then": "ok", "last": "paused"}

    def test_a_streams_ops_run_and_are_named_as_the_graph_names_them(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "chain.yaml", CHAIN_TEXT)
        run = run_graph(graph, {"value": 3.0}, {"Plus.amount": 10.0})
        assert _value(run) == 3.0 * 2 + 10
        assert [node["node"] for node in run.to_dict()["nodes"]] == ["stream.ops[0]", "stream.ops[1]"]

    def test_a_run_asked_twice_answers_the_same(self, tmp_path: Path) -> None:
        """The graph's names are put on a copy: the tracer's own rows keep the engine's names."""
        graph = _write(tmp_path, "chain.yaml", CHAIN_TEXT)
        run = run_graph(graph, {"value": 3.0})
        run.to_dict()
        assert [row["node"] for row in run.to_dict()["check"]] == ["stream.ops[0]", "stream.ops[1]"]
        assert [row["node"] for row in run.tracer.to_dict()["check"]] == ["ops[0]", "ops[1]"]

    def test_a_document_with_nothing_to_run_through_is_refused(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "nothing.yaml", NOTHING_TEXT)
        with pytest.raises(SessionError, match="nothing.yaml.*neither a flow: nor a Stream"):
            run_graph(graph, {"value": 3.0})


class TestWhatARunAnswers:
    def test_a_flows_run_answers_the_tracers_own_json(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        run = run_graph(graph, {"value": 3.0})
        answer = run.to_dict()
        assert answer == run.tracer.to_dict()
        assert json.loads(json.dumps(answer)) == answer
        assert answer["where"] == str(graph)

    def test_the_run_knows_its_graph(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        assert run_graph(graph, {"value": 3.0}).graph == graph


# ================================================================================================
# rerun_node
# ================================================================================================


class TestRerunningOneNode:
    def test_a_node_runs_again_with_a_new_value_and_the_nodes_before_it_do_not(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        run = run_graph(graph, {"value": 3.0})
        again = rerun_node(run, "then", {"amount": 4.0})
        assert again is run
        assert _value(run) == (3.0 * 2 + 4) * 2
        assert run.tracer.generations == {"first": 0, "then": 1, "last": 1}

    def test_a_node_inside_a_subgraph_is_named_through_it(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sub.yaml", SUBGRAPH_TEXT)
        run = run_graph(graph, {"value": 3.0})
        assert _value(run) == (3.0 * 2 + 1) * 2
        rerun_node(run, "prep/more", {"amount": 4.0})
        assert _value(run) == (3.0 * 2 + 4) * 2

    def test_a_member_of_a_streams_ops_is_named_as_the_graph_names_it(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "chain.yaml", CHAIN_TEXT)
        run = run_graph(graph, {"value": 3.0})
        rerun_node(run, "stream.ops[0]", {"factor": 10.0})
        assert _value(run) == 3.0 * 10 + 1

    def test_a_rerun_writes_nothing(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        rerun_node(run_graph(graph, {"value": 3.0}), "then", {"amount": 4.0})
        assert sorted(p.name for p in tmp_path.iterdir()) == ["sum.yaml"]

    def test_a_node_that_is_not_there_is_refused_naming_the_nodes(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "chain.yaml", CHAIN_TEXT)
        run = run_graph(graph, {"value": 3.0})
        with pytest.raises(KeyError) as refused:
            rerun_node(run, "stream.ops[7]", {"factor": 10.0})
        assert "stream.ops[0]" in str(refused.value) and "stream.ops[1]" in str(refused.value)

    def test_a_parameter_the_node_does_not_have_is_refused_and_the_run_stays(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        run = run_graph(graph, {"value": 3.0})
        with pytest.raises(Exception, match="amout"):  # the constructor's own refusal (confluid's validation)
            rerun_node(run, "then", {"amout": 4.0})
        assert _value(run) == 14.0


# ================================================================================================
# set_setting
# ================================================================================================


class TestSettingASetting:
    def test_the_line_is_written_beside_the_graph_and_the_next_run_reads_it(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        written = set_setting(graph, "flow.then.op.amount", 10.0)
        assert written == settings_path(graph)
        assert written.read_text() == "flow.then.op.amount: 10.0\n"
        assert _value(run_graph(graph, {"value": 3.0})) == (3.0 * 2 + 10) * 2

    def test_the_graph_gains_only_the_line_naming_its_settings_file(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        set_setting(graph, "flow.then.op.amount", 10.0)
        set_setting(graph, "flow.then.op.amount", 11.0)
        assert graph.read_text() == FLOW_TEXT + "include: sum.settings.yaml\n"

    def test_a_settings_file_kept_elsewhere_leaves_the_graph_alone(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        (tmp_path / "host").mkdir()
        set_setting(graph, "flow.then.op.amount", 10.0, settings=tmp_path / "host" / "sum.settings.yaml")
        assert graph.read_text() == FLOW_TEXT

    def test_a_line_already_there_is_replaced_and_every_other_line_stays(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        settings = _write(tmp_path, "sum.settings.yaml", "# mine\namount: 5.0\nflow.first.op.factor: 3.0\n")
        set_setting(graph, "flow.then.op.amount", 10.0)
        assert settings.read_text() == "# mine\namount: 10.0\nflow.first.op.factor: 3.0\n"

    def test_a_settings_file_elsewhere_is_named(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        elsewhere = tmp_path / "state" / "sum.settings.yaml"
        elsewhere.parent.mkdir()
        assert set_setting(graph, "amount", 10.0, settings=elsewhere) == elsewhere
        assert elsewhere.read_text() == "flow.then.op.amount: 10.0\n"
        assert not settings_path(graph).exists()

    def test_a_key_that_is_no_setting_is_refused_and_nothing_is_written(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        with pytest.raises(SettingsError, match="flow.first.op.note is not a setting of sum"):
            set_setting(graph, "flow.first.op.note", "x")
        assert not settings_path(graph).exists()

    def test_a_value_the_class_refuses_is_refused_and_the_file_stays(self, tmp_path: Path) -> None:
        """The graph is loaded with the new line before it is written: a value the constructor refuses never lands."""
        graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
        settings = _write(tmp_path, "sum.settings.yaml", "flow.then.op.amount: 5.0\n")
        with pytest.raises(Exception):
            set_setting(graph, "flow.then.op.amount", "not a number")
        assert settings.read_text() == "flow.then.op.amount: 5.0\n"


def test_the_four_functions_take_a_path_as_text(tmp_path: Path) -> None:
    """A tool hands paths over as text."""
    graph = _write(tmp_path, "sum.yaml", FLOW_TEXT)
    names: Dict[str, Any] = describe_graph(str(graph))
    assert names["graph"] == "sum"
    set_setting(str(graph), "amount", 10.0)
    assert _value(run_graph(str(graph), {"value": 3.0})) == 32.0


class TestThePlotAGraphNames:
    """``plot_of``: the ONE plot a graph's contract names in its ``records``, in its JSON form — or a refusal."""

    def _contract(self, *names: str) -> Any:
        from recordstream.ops.contract import GraphContract

        return GraphContract(records={name: "*" for name in names})

    def test_the_named_plot_is_answered_in_its_json_form(self) -> None:
        from recordstream.flow.session import plot_of
        from recordstream.payloads import Series, payload_json

        plot = Series(x=[0.0, 1.0], lines={"power": [1.0, 2.0]})
        assert plot_of(self._contract("psd"), {"psd": plot, "other": 1}, "view 'psd'") == payload_json(plot)

    def test_a_contract_naming_no_plot_or_several_is_refused(self) -> None:
        from recordstream.flow.session import plot_of

        with pytest.raises(SessionError, match=r"view 'x' names 0 plots in its records — it draws one"):
            plot_of(self._contract(), {}, "view 'x'")
        with pytest.raises(SessionError, match=r"names 2 plots in its records \(a, b\)"):
            plot_of(self._contract("a", "b"), {}, "view 'x'")

    def test_a_record_without_the_plot_is_refused(self) -> None:
        from recordstream.flow.session import plot_of

        with pytest.raises(SessionError, match=r"view 'x' wrote no 'psd', the plot its contract names"):
            plot_of(self._contract("psd"), {}, "view 'x'")

    def test_an_entry_that_is_no_plot_is_refused(self) -> None:
        from recordstream.flow.session import plot_of

        with pytest.raises(SessionError, match=r"'psd' is a list, no Series, Scatter or Table"):
            plot_of(self._contract("psd"), {"psd": [1, 2]}, "view 'x'")
