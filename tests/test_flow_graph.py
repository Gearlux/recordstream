"""``recordstream.flow.document.Graph``: a graph's texts, the model derived from them, and the edits.

A ``Graph`` holds no history, no saved baseline and no layout: an edit that passes the check replaces the
texts, ``write()`` puts them on disk. An editor adds what it needs by overriding three hooks.

The tests of each edit's YAML patching live beside this file (``test_flow_document_*.py``); this file pins
what the class is and is not.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any, List, Tuple

import pytest
from confluid import configurable

from recordstream import Record
from recordstream.flow.document import Graph, Model, derive
from recordstream.flow.settings import settings_path

MOD = __name__


@configurable(category="op", group="graph-test")
class Scale:
    """Multiply the number.

    Args:
        factor: The multiplier.
        note: Free text.
    """

    consumes = {"number": "Any"}
    produces = {"number": "Any"}

    def __init__(self, factor: float = 1.0, note: str = "") -> None:
        self.factor = factor
        self.note = note

    def __call__(self, record: Record) -> Record:
        return {**record, "number": record["number"] * self.factor}


@configurable(category="op", group="graph-test")
class Shift:
    """Add to the number.

    Args:
        amount: What is added.
    """

    consumes = {"number": "Any"}
    produces = {"number": "Any"}

    def __init__(self, amount: float = 0.0) -> None:
        self.amount = amount

    def __call__(self, record: Record) -> Record:
        return {**record, "number": record["number"] + self.amount}


FLOW_TEXT = f"""\
# a comment that every edit keeps
flow:
  double:
    op: !class:{MOD}.Scale {{factor: 2.0}}   # trailing comment
  shift:
    op: !class:{MOD}.Shift
      amount: 1.0
"""

CHAIN_TEXT = f"""\
stream: !class:recordstream.Stream
  ops:
    - !class:{MOD}.Scale {{factor: 2.0}}
    - !class:{MOD}.Shift {{amount: 1.0}}
    - !class:{MOD}.Scale {{factor: 3.0}}
"""

SETTING_TEXT = f"""\
flow:
  double:
    op: !class:{MOD}.Scale {{factor: 2.0}}
outputs: double
app:
  inputs:
    - [Scale, factor]
"""

LOCKED_TEXT = f"""\
flow:
  double:
    op: !class:{MOD}.Scale {{factor: 2.0}}
outputs: double
app:
  graph: settings-only
  inputs:
    - [Scale, factor]
"""


def _graph(folder: Path, text: str, name: str = "numbers.yaml") -> Graph:
    path = folder / name
    path.write_text(text)
    return Graph.open(path)


# ------------------------------------------------------------------------------------------------
# what a Graph is
# ------------------------------------------------------------------------------------------------


class TestOpen:
    def test_it_reads_the_file_and_derives_the_model(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, FLOW_TEXT)
        assert graph.path == tmp_path / "numbers.yaml"
        assert graph.text == FLOW_TEXT
        assert isinstance(graph.model, Model)
        assert [node.name for node in graph.model.nodes] == ["double", "shift", "<host>"]  # the host hands in `number`
        assert graph.check() == []

    def test_the_model_is_the_one_derive_gives_for_the_file(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, FLOW_TEXT)
        assert graph.model == derive(tmp_path / "numbers.yaml", {}).model

    def test_the_settings_file_the_graph_includes_is_read_with_it(self, tmp_path: Path) -> None:
        (tmp_path / "numbers.settings.yaml").write_text("flow.double.op.factor: 5.0\n")
        graph = _graph(tmp_path, SETTING_TEXT + "include: numbers.settings.yaml\n")
        assert graph.settings_path == settings_path(tmp_path / "numbers.yaml")
        assert graph.model.node("double").params["factor"].value == 5.0

    def test_a_settings_file_beside_a_graph_that_does_not_include_it_is_not_read(self, tmp_path: Path) -> None:
        (tmp_path / "numbers.settings.yaml").write_text("flow.double.op.factor: 5.0\n")
        graph = _graph(tmp_path, SETTING_TEXT)
        assert graph.model.node("double").params["factor"].value != 5.0

    def test_a_file_that_is_not_there_is_refused_by_name(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="absent.yaml"):
            Graph.open(tmp_path / "absent.yaml")


# ------------------------------------------------------------------------------------------------
# an edit: checked, held, written on write()
# ------------------------------------------------------------------------------------------------


class TestAnEdit:
    def test_an_edit_changes_the_held_text_and_not_the_file(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, FLOW_TEXT)
        graph.set_param("double", "factor", 4.0)
        assert "{factor: 4.0}   # trailing comment" in graph.text
        assert graph.model.node("double").params["factor"].value == 4.0
        assert (tmp_path / "numbers.yaml").read_text() == FLOW_TEXT

    def test_write_puts_the_held_text_on_disk_and_names_the_files_written(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, FLOW_TEXT)
        graph.set_param("double", "factor", 4.0)
        assert graph.write() == [tmp_path / "numbers.yaml"]
        assert (tmp_path / "numbers.yaml").read_text() == graph.text
        assert graph.write() == []  # nothing changed since

    def test_a_setting_is_written_to_the_settings_file_the_graph_names_in_its_last_line(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, SETTING_TEXT)
        graph.set_param("double", "factor", 7.0)
        including = SETTING_TEXT + "include: numbers.settings.yaml\n"
        assert graph.text == including
        assert graph.write() == [tmp_path / "numbers.settings.yaml", tmp_path / "numbers.yaml"]
        assert (tmp_path / "numbers.settings.yaml").read_text() == "flow.double.op.factor: 7.0\n"
        assert (tmp_path / "numbers.yaml").read_text() == including
        graph.set_param("double", "factor", 8.0)  # named once: a second setting changes the settings file alone
        assert graph.write() == [tmp_path / "numbers.settings.yaml"]

    def test_a_node_added_goes_above_the_line_naming_the_settings_file(self, tmp_path: Path) -> None:
        graph = _graph(
            tmp_path,
            "numbers: !class:recordstream.sources.range.RangeSource {stop: 3}\n"
            "stream: !class:recordstream.core.stream.Stream\n  source: !ref:numbers\n"
            "app:\n  inputs:\n    - [numbers, stop]\n",
        )
        graph.set_param("numbers", "stop", 5)
        graph.add_node("recordstream.sources.range.RangeSource", {})
        assert graph.text.endswith("include: numbers.settings.yaml\n")

    def test_a_node_added_to_a_graph_including_a_base_first_goes_above_its_last_include(self, tmp_path: Path) -> None:
        (tmp_path / "base.yaml").write_text("numbers.stop: 2\n")
        graph = _graph(
            tmp_path,
            "include: base.yaml\n"
            "numbers: !class:recordstream.sources.range.RangeSource {stop: 3}\n"
            "stream: !class:recordstream.core.stream.Stream\n  source: !ref:numbers\n"
            "app:\n  inputs:\n    - [numbers, stop]\n",
        )
        graph.set_param("numbers", "stop", 5)
        graph.add_node("recordstream.sources.range.RangeSource", {})
        assert graph.text.startswith("include: base.yaml\n")
        assert graph.text.endswith("include-settings: numbers.settings.yaml\n")
        assert "RangeSource {}\ninclude-settings:" in graph.text, "the new node stands above the settings line"

    def test_a_reset_keeps_the_settings_file_the_graph_names_empty(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, SETTING_TEXT)
        graph.set_param("double", "factor", 7.0)
        graph.write()
        assert graph.reset_settings()
        graph.write()
        assert (tmp_path / "numbers.settings.yaml").read_text() == ""

    def test_a_refused_edit_changes_nothing(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, FLOW_TEXT)
        with pytest.raises(ValueError, match="amout"):
            graph.set_param("double", "amout", 1.0)
        assert graph.text == FLOW_TEXT
        assert graph.write() == []

    def test_a_node_that_is_not_there_is_refused_naming_the_nodes(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, FLOW_TEXT)
        with pytest.raises(KeyError, match="double"):
            graph.set_param("triple", "factor", 1.0)

    def test_a_locked_graph_refuses_a_change_of_its_structure(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, LOCKED_TEXT)
        with pytest.raises(ValueError, match="numbers"):
            graph.add_step("extra", "double", f"{MOD}.Shift", {})
        graph.set_param("double", "factor", 3.0)  # its declared setting stays settable
        assert graph.text == LOCKED_TEXT + "include: numbers.settings.yaml\n"  # the line naming it, and nothing else

    def test_the_steps_of_a_flow_are_added_removed_and_renamed(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, FLOW_TEXT)
        graph.add_step("again", "shift", f"{MOD}.Scale", {"factor": 3.0})
        graph.rename_node("shift", "plus")
        graph.remove_step("double")
        assert [node.name for node in graph.model.nodes] == ["plus", "again", "<host>"]
        assert "# a comment that every edit keeps" in graph.text
        assert graph.check() == []


# ------------------------------------------------------------------------------------------------
# what a Graph is not
# ------------------------------------------------------------------------------------------------


class TestNoEditorState:
    @pytest.mark.parametrize("name", ["undo", "redo", "save", "save_as", "dirty", "positions", "groups", "held"])
    def test_a_graph_holds_no_history_no_baseline_and_no_layout(self, tmp_path: Path, name: str) -> None:
        assert not hasattr(_graph(tmp_path, FLOW_TEXT), name)

    def test_importing_it_loads_no_web_server(self) -> None:
        code = (
            "import sys, recordstream.flow.document\n"
            "assert not [m for m in sys.modules if m.split('.')[0] in ('flask', 'werkzeug')]\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


# ------------------------------------------------------------------------------------------------
# the hooks an editor overrides
# ------------------------------------------------------------------------------------------------


class Watching(Graph):
    """A graph that writes down what its hooks were told."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.accepted: List[str] = []
        self.renamed: List[Tuple[str, str]] = []
        self.shifted: List[Tuple[str, int, int]] = []

    def _accepted(self, before: Any, after: Any, what: str, **moved: Any) -> None:
        assert self.text in before.values() and self.text not in after.values()  # called BEFORE the replace
        self.accepted.append(what)

    def _renamed(self, old: str, new: str, places: Any = None) -> None:
        self.renamed.append((old, new))

    def _members_shifted(self, owner: str, first: int, shift: int) -> None:
        self.shifted.append((owner, first, shift))


def _watching(folder: Path, text: str) -> Watching:
    path = folder / "numbers.yaml"
    path.write_text(text)
    graph = Watching.open(path)
    assert isinstance(graph, Watching)
    return graph


class TestHooks:
    def test_every_accepted_edit_is_told_once(self, tmp_path: Path) -> None:
        graph = _watching(tmp_path, FLOW_TEXT)
        graph.set_param("double", "factor", 4.0)
        graph.rename_node("shift", "plus")
        assert len(graph.accepted) == 2

    def test_a_refused_edit_is_told_to_no_hook(self, tmp_path: Path) -> None:
        graph = _watching(tmp_path, FLOW_TEXT)
        with pytest.raises(ValueError):
            graph.set_param("double", "amout", 1.0)
        with pytest.raises(ValueError):
            graph.rename_node("shift", "double")  # the name is taken
        assert (graph.accepted, graph.renamed, graph.shifted) == ([], [], [])

    def test_a_rename_tells_the_old_and_the_new_name(self, tmp_path: Path) -> None:
        graph = _watching(tmp_path, FLOW_TEXT)
        graph.rename_node("shift", "plus")
        assert graph.renamed == [("shift", "plus")]

    def test_a_removed_list_member_tells_which_members_moved_up(self, tmp_path: Path) -> None:
        graph = _watching(tmp_path, CHAIN_TEXT)
        graph.remove_step("stream.ops[0]")
        assert graph.shifted == [("stream.ops", 1, -1)]  # members from [1] on are one lower
        assert [node.name for node in graph.model.nodes if node.name.startswith("stream.ops")] == [
            "stream.ops[0]",
            "stream.ops[1]",
        ]
