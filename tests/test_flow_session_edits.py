"""Changing a graph file by one call: the edit functions of ``recordstream.flow.session``.

Each opens the graph (``flow.document.Graph``), makes ONE edit, writes the files the edit changed and answers
plain JSON: the ``files`` written and, where the edit names one, the ``node``. An edit the graph refuses raises and
writes nothing. The rules of each edit are ``Graph``'s and are pinned in ``test_flow_document_*.py``; this file
pins the calls.
"""

import json
from pathlib import Path
from typing import Any, List

import pytest
from confluid import configurable

from recordstream import Record
from recordstream.flow.session import (
    add_node,
    add_step,
    add_wire,
    describe_graph,
    move_member,
    remove_step,
    remove_wire,
    rename_node,
    run_graph,
    set_param,
)

MOD = __name__


@configurable(category="op", group="session-edit-test")
class Times:
    """Multiply the number.

    Args:
        factor: The multiplier.
        note: Free text, never a setting of the graphs below.
    """

    consumes = {"number": "Any"}
    produces = {"number": "Any"}

    def __init__(self, factor: float = 2.0, note: str = "") -> None:
        self.factor = factor
        self.note = note

    def __call__(self, record: Record) -> Record:
        return {**record, "number": record["number"] * self.factor}


@configurable(category="op", group="session-edit-test")
class Plus:
    """Add to the number.

    Args:
        amount: What is added.
    """

    consumes = {"number": "Any"}
    produces = {"number": "Any"}

    def __init__(self, amount: float = 1.0) -> None:
        self.amount = amount

    def __call__(self, record: Record) -> Record:
        return {**record, "number": record["number"] + self.amount}


FLOW_TEXT = f"""\
# a comment every edit keeps
flow:
  first:
    op: !class:{MOD}.Times {{}}
  then:
    op: !class:{MOD}.Plus {{}}
    from: first
outputs: then
app:
  inputs:
    - [Times, factor]
"""
CHAIN_TEXT = f"""\
stream: !class:recordstream.core.stream.Stream
  ops:
    - !class:{MOD}.Times {{}}
    - !class:{MOD}.Plus {{}}
"""


def _write(folder: Path, text: str) -> Path:
    path = folder / "numbers.yaml"
    path.write_text(text)
    return path


def _nodes(graph: Path) -> List[str]:
    return [node["node"] for node in describe_graph(graph)["nodes"]]


def _number(graph: Path, number: float) -> Any:  # the number the graph makes of `number`
    result = run_graph(graph, {"number": number}).tracer.result
    assert result is not None and len(result) == 1
    return result[0]["number"]


# ------------------------------------------------------------------------------------------------
# a parameter
# ------------------------------------------------------------------------------------------------


class TestSettingAParameter:
    def test_a_parameter_that_is_no_setting_is_written_into_the_graph(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        answer = set_param(graph, "then", "amount", 5.0)
        assert answer == {"node": "then", "files": [str(graph)]}
        assert f"    op: !class:{MOD}.Plus {{amount: 5.0}}\n" in graph.read_text()
        assert "# a comment every edit keeps" in graph.read_text()
        assert _number(graph, 1.0) == 7.0  # 1 × 2 + 5

    def test_a_setting_is_written_to_the_settings_file_the_graph_names(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        answer = set_param(graph, "first", "factor", 10.0)
        settings = tmp_path / "numbers.settings.yaml"
        assert answer == {"node": "first", "files": [str(settings), str(graph)]}
        assert settings.read_text() == "flow.first.op.factor: 10.0\n"
        assert graph.read_text() == FLOW_TEXT + "include: numbers.settings.yaml\n"
        assert _number(graph, 1.0) == 11.0

    def test_a_parameter_the_node_does_not_have_is_refused_naming_its_parameters(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        with pytest.raises(ValueError, match="then has no parameter 'amout'.*amount"):
            set_param(graph, "then", "amout", 5.0)
        assert graph.read_text() == FLOW_TEXT

    def test_a_node_that_is_not_there_is_refused_naming_the_nodes(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        with pytest.raises(KeyError, match="no node 'thn'.*first.*then"):
            set_param(graph, "thn", "amount", 5.0)


# ------------------------------------------------------------------------------------------------
# steps
# ------------------------------------------------------------------------------------------------


class TestAddingAndRemovingASteps:
    def test_a_step_is_added_after_another_and_the_next_one_reads_it(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        answer = add_step(graph, "again", "first", f"{MOD}.Plus", {"amount": 3.0})
        assert answer == {"node": "again", "files": [str(graph)]}
        assert _nodes(graph) == ["first", "again", "then"]
        assert "    from: again\n" in graph.read_text()
        assert _number(graph, 1.0) == 6.0  # (1 × 2 + 3) + 1

    def test_a_step_without_parameters_takes_the_class_defaults(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        add_step(graph, "again", "then", f"{MOD}.Plus")
        assert _number(graph, 1.0) == 4.0  # 1 × 2 + 1 + 1 — and `outputs:` follows the new last step

    def test_a_member_is_added_to_a_streams_ops_and_answers_the_name_it_got(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        answer = add_step(graph, "unused", "stream.ops[0]", f"{MOD}.Plus", {"amount": 5.0})
        assert answer == {"node": "stream.ops[1]", "files": [str(graph)]}
        assert _nodes(graph) == ["stream", "stream.ops[0]", "stream.ops[1]", "stream.ops[2]"]
        assert _number(graph, 1.0) == 8.0  # 1 × 2 + 5 + 1

    def test_a_step_is_removed_and_the_next_one_reads_the_one_before(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        add_step(graph, "again", "first", f"{MOD}.Plus", {"amount": 3.0})
        answer = remove_step(graph, "again")
        assert answer == {"node": "again", "files": [str(graph)]}
        assert graph.read_text() == FLOW_TEXT

    def test_a_name_that_is_taken_is_refused_and_nothing_is_written(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        with pytest.raises(ValueError, match="'then' is already a node"):
            add_step(graph, "then", "first", f"{MOD}.Plus")
        assert graph.read_text() == FLOW_TEXT

    def test_a_class_that_cannot_be_found_is_refused_at_its_line(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        with pytest.raises(ValueError, match=r"numbers\.yaml:\d+:\d+.*cannot resolve the class 'no.such.Class'"):
            add_step(graph, "again", "first", "no.such.Class")
        assert graph.read_text() == FLOW_TEXT

    def test_removing_a_step_that_is_not_there_is_refused_naming_the_nodes(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        with pytest.raises(KeyError, match="no node 'again'.*first.*then"):
            remove_step(graph, "again")


# ------------------------------------------------------------------------------------------------
# a card of its own, and its wire
# ------------------------------------------------------------------------------------------------


class TestACardAndItsWire:
    def test_a_source_is_added_as_a_top_level_object_named_after_its_class(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        answer = add_node(graph, "recordstream.sources.RangeSource", {"stop": 3})
        assert answer == {"node": "range_source", "files": [str(graph)]}
        assert graph.read_text() == CHAIN_TEXT + "range_source: !class:recordstream.sources.RangeSource {stop: 3}\n"

    def test_an_op_is_refused_as_a_card_of_its_own(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        with pytest.raises(ValueError, match="Times is an op"):
            add_node(graph, f"{MOD}.Times")
        assert graph.read_text() == CHAIN_TEXT

    def test_a_wire_is_written_as_a_reference_in_the_slot_it_enters(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        add_node(graph, "recordstream.sources.RangeSource", {"stop": 3})
        answer = add_wire(graph, "range_source", "stream", "stream", "source")
        assert answer == {"node": "range_source", "files": [str(graph)]}
        assert "  source: !ref:range_source\n" in graph.read_text()

    def test_a_wire_is_removed_and_the_card_stays(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        add_node(graph, "recordstream.sources.RangeSource", {"stop": 3})
        wired_before = graph.read_text()
        add_wire(graph, "range_source", "stream", "stream", "source")
        answer = remove_wire(graph, "range_source", "stream", "stream", "source")
        assert answer == {"files": [str(graph)]}
        assert graph.read_text() == wired_before

    def test_a_socket_the_node_does_not_have_is_refused_naming_its_inputs(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        add_node(graph, "recordstream.sources.RangeSource", {"stop": 3})
        before = graph.read_text()
        with pytest.raises(ValueError, match="stream has no input 'sorce'.*source"):
            add_wire(graph, "range_source", "stream", "stream", "sorce")
        assert graph.read_text() == before

    def test_a_wire_that_is_not_there_is_refused(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        add_node(graph, "recordstream.sources.RangeSource", {"stop": 3})
        with pytest.raises(ValueError, match="is not a wire of this graph"):
            remove_wire(graph, "range_source", "stream", "stream", "source")


# ------------------------------------------------------------------------------------------------
# a rename
# ------------------------------------------------------------------------------------------------


class TestRenamingANode:
    def test_every_reader_of_the_step_follows_the_new_name(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        answer = rename_node(graph, "first", "double")
        assert answer == {"node": "double", "files": [str(graph)]}
        assert graph.read_text() == FLOW_TEXT.replace("  first:", "  double:").replace("from: first", "from: double")

    def test_a_node_a_settings_line_names_is_refused_and_both_files_stay(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        set_param(graph, "first", "factor", 10.0)
        settings = tmp_path / "numbers.settings.yaml"
        with pytest.raises(ValueError, match="flow.first.op.factor is not a setting of numbers"):
            rename_node(graph, "first", "double")  # the line would name nothing: the rename does not rewrite it
        assert graph.read_text() == FLOW_TEXT + "include: numbers.settings.yaml\n"
        assert settings.read_text() == "flow.first.op.factor: 10.0\n"

    def test_a_name_that_is_taken_is_refused_and_nothing_is_written(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, FLOW_TEXT)
        with pytest.raises(ValueError, match="'then' is already a node"):
            rename_node(graph, "first", "then")
        assert graph.read_text() == FLOW_TEXT


# ------------------------------------------------------------------------------------------------
# a member of an op list moved
# ------------------------------------------------------------------------------------------------


class TestMovingAMember:
    def test_the_member_and_the_comment_above_it_move_and_every_other_line_stays(self, tmp_path: Path) -> None:
        text = CHAIN_TEXT.replace(f"    - !class:{MOD}.Plus", f"    # add one\n    - !class:{MOD}.Plus")
        graph = _write(tmp_path, text)
        assert move_member(graph, "stream.ops[1]", 0) == {"node": "stream.ops[0]", "files": [str(graph)]}
        assert graph.read_text() == (
            f"stream: !class:recordstream.core.stream.Stream\n  ops:\n    # add one\n    - !class:{MOD}.Plus {{}}\n"
            f"    - !class:{MOD}.Times {{}}\n"
        )

    def test_a_member_moved_to_its_own_place_writes_nothing(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        assert move_member(graph, "stream.ops[1]", 1) == {"node": "stream.ops[1]", "files": []}
        assert graph.read_text() == CHAIN_TEXT

    def test_a_node_that_is_no_member_is_refused(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        with pytest.raises(ValueError, match="'stream' is not a member of a list"):
            move_member(graph, "stream", 0)
        assert graph.read_text() == CHAIN_TEXT

    def test_a_member_the_list_has_not_is_refused(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        with pytest.raises(KeyError, match=r"no member 'stream.ops\[5\]'"):
            move_member(graph, "stream.ops[5]", 0)
        assert graph.read_text() == CHAIN_TEXT

    def test_a_place_the_list_has_not_is_refused(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, CHAIN_TEXT)
        with pytest.raises(ValueError, match=r"stream.ops has 2 members — \[2\] is no place in it"):
            move_member(graph, "stream.ops[0]", 2)
        assert graph.read_text() == CHAIN_TEXT

    def test_a_list_written_on_one_line_is_refused(self, tmp_path: Path) -> None:
        text = CHAIN_TEXT.split("  ops:")[0] + f"  ops: [!class:{MOD}.Times {{}}, !class:{MOD}.Plus {{}}]\n"
        graph = _write(tmp_path, text)
        with pytest.raises(ValueError, match="stream.ops is written on one line"):
            move_member(graph, "stream.ops[1]", 0)
        assert graph.read_text() == text


# ------------------------------------------------------------------------------------------------
# every edit
# ------------------------------------------------------------------------------------------------


def test_every_answer_is_plain_json_and_a_path_may_be_text(tmp_path: Path) -> None:
    graph = str(_write(tmp_path, FLOW_TEXT))
    answers = [
        set_param(graph, "then", "amount", 5.0),
        add_step(graph, "again", "first", f"{MOD}.Plus"),
        rename_node(graph, "again", "more"),
        remove_step(graph, "more"),
    ]
    assert json.loads(json.dumps(answers)) == answers


def test_an_edit_of_a_graph_that_offers_its_settings_only_is_refused(tmp_path: Path) -> None:
    locked = FLOW_TEXT.replace("app:\n", "app:\n  graph: settings-only\n")
    graph = _write(tmp_path, locked)
    with pytest.raises(ValueError, match="numbers offers its settings only"):
        add_step(graph, "again", "first", f"{MOD}.Plus")
    written = set_param(graph, "first", "factor", 3.0)["files"]
    assert written == [str(tmp_path / "numbers.settings.yaml"), str(graph)]  # the settings, and the line naming them
    assert graph.read_text() == locked + "include: numbers.settings.yaml\n"
