"""``recordstream.flow.document.Graph``: a graph's texts, the model derived from them, and the edits.

A ``Graph`` holds no history, no saved baseline and no layout: an edit that passes the check replaces the
texts, ``write()`` puts them on disk. An editor adds what it needs by overriding three hooks.

The tests of each edit's YAML patching live beside this file (``test_flow_document_*.py``); this file pins
what the class is and is not.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
import yaml
from confluid import configurable

from recordstream import Record
from recordstream.flow import document
from recordstream.flow.document import Graph, Model, derive
from recordstream.flow.settings import settings_path
from recordstream.flow.yamltext import YamlText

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


@configurable(category="op", group="graph-test")
class WriteTo:
    """Write the image under another key.

    Args:
        field: The key written.
    """

    consumes = {"image": "Image"}

    def __init__(self, field: str = "a") -> None:
        self.field = field

    @property
    def produces(self) -> Dict[str, str]:
        return {self.field: "Image"}

    def __call__(self, record: Record) -> Record:
        return {**record, self.field: record["image"]}


@configurable(category="op", group="graph-test")
class ReadFrom:
    """Read an image under a key.

    Args:
        field: The key read.
    """

    produces: Dict[str, str] = {}

    def __init__(self, field: str = "a") -> None:
        self.field = field

    @property
    def consumes(self) -> Dict[str, str]:
        return {self.field: "Image"}

    def __call__(self, record: Record) -> Record:
        return record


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

#: Two settings that hold only together: the key one step writes and the next one reads.
PAIRED_TEXT = f"""\
flow:
  write:
    op: !class:{MOD}.WriteTo {{field: a}}
  read:
    op: !class:{MOD}.ReadFrom {{field: a}}
outputs: read
contract: !class:recordstream.ops.contract.GraphContract
  name: paired
  inputs: {{image: Image}}
  outputs: {{}}
app:
  inputs:
    - [write, field]
    - [read, field]
"""

#: Three settings over two nodes.
SEVERAL_TEXT = f"""\
flow:
  double:
    op: !class:{MOD}.Scale {{factor: 2.0}}
  shift:
    op: !class:{MOD}.Shift {{amount: 1.0}}
outputs: shift
app:
  inputs:
    - [Scale, factor]
    - [Scale, note]
    - [Shift, amount]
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


class TestSeveralSettingsAtOnce:
    """``set_settings``: a set of settings is ONE edit. Setting 36 of them one by one derived and checked the whole
    graph 36 times, 4 s for one click on a saved set of a pane's settings."""

    #: One setting at a time, the same three edits.
    VALUES = {"flow.double.op.factor": 5.0, "flow.double.op.note": "a: b", "flow.shift.op.amount": -2.5}

    def test_the_graph_is_derived_once_however_many_settings_change(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graph = _watching(tmp_path, SEVERAL_TEXT)
        graph.check()  # the graph as it is, derived already: what an open graph holds
        derived: List[Path] = []

        def counted(path: Path, *rest: Any) -> Any:  # answers what derive answers
            derived.append(path)
            return derive(path, *rest)

        monkeypatch.setattr(document, "derive", counted)
        assert graph.set_settings(self.VALUES) is True
        assert graph.check() == []
        assert len(derived) == 1
        assert graph.accepted == ["3 settings"], "one edit, so an editor's one undo"

    @pytest.mark.parametrize(
        "held",
        [
            "",
            "# mine\nflow.shift.op.amount: 9.0  # a comment\nflow.double.op.factor: 1.5\n",
            "factor: 1.5\n",  # a setting spelled by its parameter alone
        ],
    )
    def test_the_text_is_the_one_setting_them_one_by_one_gives(self, tmp_path: Path, held: str) -> None:
        texts = []
        for name in ("one_by_one", "at_once"):
            folder = tmp_path / name
            folder.mkdir()
            (folder / "numbers.settings.yaml").write_text(held)
            graph = _graph(folder, SEVERAL_TEXT + "include: numbers.settings.yaml\n")
            if name == "at_once":
                graph.set_settings(self.VALUES)
            else:
                for key, value in self.VALUES.items():
                    _flow, node, _op, param = key.split(".")
                    graph.set_param(node, param, value)
            graph.write()
            texts.append((folder / "numbers.settings.yaml").read_text())
        assert texts[0] == texts[1] != held

    def test_the_first_settings_name_their_file_in_the_graph(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, SEVERAL_TEXT)
        graph.set_settings(self.VALUES)
        assert graph.text == SEVERAL_TEXT + "include: numbers.settings.yaml\n"
        assert graph.write() == [tmp_path / "numbers.settings.yaml", tmp_path / "numbers.yaml"]

    def test_a_key_that_is_no_setting_is_refused_naming_the_settings_and_changes_nothing(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, SEVERAL_TEXT)
        with pytest.raises(ValueError, match="flow.nope.op.x is not a setting of numbers — its settings are: flow.dou"):
            graph.set_settings({"flow.double.op.factor": 5.0, "flow.nope.op.x": 1})
        assert graph.text == SEVERAL_TEXT and graph.write() == []

    def test_one_value_refused_refuses_them_all(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, SEVERAL_TEXT)
        with pytest.raises(ValueError, match="(?s)2 settings refused: double: .*factor"):
            graph.set_settings({"flow.shift.op.amount": 4.0, "flow.double.op.factor": "many"})
        assert graph.model.node("shift").params["amount"].value == 1.0
        assert graph.text == SEVERAL_TEXT and graph.write() == []

    def test_settings_that_hold_only_together_are_taken_together(self, tmp_path: Path) -> None:
        """Set one by one, each of the two was refused in either order: the step read a key nothing wrote yet."""
        graph = _graph(tmp_path, PAIRED_TEXT)
        for node in ("write", "read"):
            with pytest.raises(ValueError, match="which nothing before it produces"):
                graph.set_param(node, "field", "b")
        assert graph.set_settings({"flow.write.op.field": "b", "flow.read.op.field": "b"}) is True
        assert graph.check() == []

    def test_a_setting_read_from_a_top_level_key_is_refused_as_set_param_refuses_it(self, tmp_path: Path) -> None:
        text = "by: 2.0\n" + SEVERAL_TEXT.replace("Shift {amount: 1.0}", "Shift\n      amount: !ref:by")
        graph = _graph(tmp_path, text)
        with pytest.raises(ValueError, match="shift.amount is the value of the top-level key by"):
            graph.set_settings(self.VALUES)
        assert graph.text == text and graph.write() == []

    def test_no_values_change_nothing(self, tmp_path: Path) -> None:
        graph = _watching(tmp_path, SEVERAL_TEXT)
        assert graph.set_settings({}) is False
        assert graph.accepted == [] and graph.write() == []

    def test_a_locked_graph_takes_its_settings(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, LOCKED_TEXT)
        assert graph.set_settings({"flow.double.op.factor": 3.0}) is True
        assert graph.model.node("double").params["factor"].value == 3.0


# ------------------------------------------------------------------------------------------------
# what a Graph is not
# ------------------------------------------------------------------------------------------------


# ------------------------------------------------------------------------------------------------
# what one rebuild of the drawing costs
# ------------------------------------------------------------------------------------------------

#: A top-level key under the name of a parameter no line of the card spells: confluid hands it over.
HANDED_VALUE_TEXT = f"""\
factor: 3.0
flow:
  double:
    op: !class:{MOD}.Scale {{}}
outputs: double
"""

#: The same for a slot: the cards of a top-level list reach a source's ``sources``.
HANDED_CARDS_TEXT = """\
sources:
  - !class:recordstream.sources.range.RangeSource
    stop: 2
  - !class:recordstream.sources.range.RangeSource
    stop: 3
joined: !class:recordstream.sources.concat.ConcatSource {}
"""

#: A top-level key no card has a parameter or a slot named after.
ELSEWHERE_TEXT = f"""\
by: 2.0
flow:
  shift:
    op: !class:{MOD}.Shift
      amount: !ref:by
outputs: shift
"""

#: Keys under the names of a parameter and a slot the cards spell themselves: nothing is left to hand over.
SPELLED_TEXT = f"""\
factor: 3.0
source: !class:recordstream.sources.concat.ConcatSource
  sources: []
outer: !class:recordstream.sources.range.RangeSource
  source: !ref:source
flow:
  double:
    op: !class:{MOD}.Scale
      factor: 2.0
outputs: double
"""


class TestWhatARebuildReads:
    """Counted, not timed. Three features of the drawing made one rebuild of a pane's graph twice as slow in two weeks
    (61 ms to 110 ms), each by reading once more what was read already: the same 135 lines were parsed 13 times for
    one setting, and the whole graph was loaded again to look for something it could not hold."""

    @staticmethod
    def _settled_loads(monkeypatch: pytest.MonkeyPatch) -> List[Path]:
        loads: List[Path] = []
        load = document._load_document

        def counted(entry: Path, *args: Any, **kwargs: Any) -> Any:  # answers what _load_document answers
            if kwargs.get("settled"):
                loads.append(entry)
            return load(entry, *args, **kwargs)

        monkeypatch.setattr(document, "_load_document", counted)
        return loads

    def test_an_edit_parses_each_text_once(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        graph = _graph(tmp_path, SEVERAL_TEXT)
        parsed: List[str] = []
        compose = yaml.compose

        def counted(text: str, *args: Any, **kwargs: Any) -> Any:  # answers what yaml.compose answers
            parsed.append(text)
            return compose(text, *args, **kwargs)

        monkeypatch.setattr(yaml, "compose", counted)
        graph.set_param("double", "factor", 7.0)
        assert parsed  # the edit made texts nothing had parsed yet
        assert [text for text in set(parsed) if parsed.count(text) > 1] == []

    def test_no_edit_changes_the_tree_of_the_text_it_read(self, tmp_path: Path) -> None:
        """Every reader of one text shares its tree, so an edit that changed a node would change the next one's."""
        tree = YamlText(SEVERAL_TEXT).root
        assert tree is not None and YamlText(SEVERAL_TEXT).root is tree
        before = yaml.serialize(tree)
        for edit in (
            lambda graph: graph.set_param("double", "factor", 7.0),
            lambda graph: graph.rename_node("double", "twice"),
            lambda graph: graph.add_step(name="more", after="double", class_path=f"{MOD}.Shift", params={"amount": 1}),
            lambda graph: graph.remove_step("shift"),
        ):
            edit(_graph(tmp_path, SEVERAL_TEXT))
            (tmp_path / "numbers.settings.yaml").unlink(missing_ok=True)
        assert YamlText(SEVERAL_TEXT).root is tree
        assert yaml.serialize(tree) == before

    def test_a_text_that_does_not_parse_is_refused_each_time(self) -> None:
        for _ in range(2):
            with pytest.raises(yaml.YAMLError):
                YamlText("flow: {").root

    @pytest.mark.parametrize("text", [ELSEWHERE_TEXT, SPELLED_TEXT], ids=["no card has the name", "the card spells it"])
    def test_the_graph_is_not_loaded_again_when_no_key_can_reach_a_card(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
    ) -> None:
        loads = self._settled_loads(monkeypatch)
        graph = _graph(tmp_path, text)
        assert graph.check() == []
        assert loads == []

    def test_a_key_that_reaches_a_parameter_is_drawn_on_its_card(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loads = self._settled_loads(monkeypatch)
        factor = _graph(tmp_path, HANDED_VALUE_TEXT).model.node("double").params["factor"]
        assert (factor.value, factor.by_name, factor.spelled) == (3.0, "factor", False)
        assert len(loads) == 1

    def test_the_cards_of_a_key_that_reaches_a_slot_are_wired_into_it(self, tmp_path: Path) -> None:
        wires = _graph(tmp_path, HANDED_CARDS_TEXT).model.wires
        assert [(wire.source, wire.target, wire.target_socket) for wire in wires if wire.kind == "named"] == [
            ("sources[0]", "joined", "sources[0]"),
            ("sources[1]", "joined", "sources[1]"),
        ]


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
