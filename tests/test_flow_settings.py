"""A graph and its SETTINGS: two files, ``<graph>.yaml`` and ``<graph>.settings.yaml`` beside it.

The graph holds the nodes and their wiring; the settings file holds the values a person changed of the fields the
graph's ``app:`` block names. The two are loaded as ONE document by confluid's own ``include:`` rule — the graph
first, the settings below it, so a setting wins over what the graph spells — and nothing else. A setting names its
node:

* a flow step by its NAME — ``flow.<step>.op.<param>: value`` (two nodes of one class are set apart);
* a top-level object by its KEY — ``<key>.<param>: value``;
* a node with no name (a member of an ``ops:`` list, a step inside a subgraph) by its CLASS —
  ``<Class>.<param>: value`` — only while that class is used once in the graph.

A setting that is none of the graph's settings is REFUSED where it is written (``file:line:col``), never confluid's
warn-and-ignore.

These rules are part of the graph format, so they live here (``recordstream.flow.settings``) and need no editor: a
host, a command line and a tool all load a graph through :func:`load_graph`. Which nodes a graph has, and which
constructor parameters of each are its settable parameters, is :func:`setting_nodes` — the names are the tracer's
(a step by its key, ``stream.ops[1]``, ``prep/grey``).

Every test runs in-process over temporary folders.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import confluid
import pytest
from confluid import configurable

from recordstream import Record
from recordstream.flow.settings import (
    GATE_PARAM,
    SETTINGS_SUFFIX,
    Declared,
    SettingField,
    SettingNode,
    SettingsError,
    declared,
    declared_settings,
    graph_name,
    include_settings,
    included_renamed,
    included_settings,
    is_settings_file,
    load_graph,
    set_setting,
    setting_nodes,
    settings_path,
    write_settings,
)

MOD = __name__


# ------------------------------------------------------------------------------------------------
# synthetic ops — spelled !class:<MOD>.<Class> by the documents below
# ------------------------------------------------------------------------------------------------


@configurable(category="op", group="settings-test")
class SetKnobs:
    """A level, a range and a parameter no ``app:`` block names.

    Args:
        level: A threshold — a setting.
        spread: A (min, max) range — a setting.
        other: A parameter that is not a setting.
    """

    consumes = {"image": "Image"}
    produces = {"image": "Image"}

    def __init__(self, level: float = 0.5, spread: Tuple[float, float] = (0.1, 0.9), other: int = 1) -> None:
        self.level = float(level)
        self.spread = spread
        self.other = int(other)

    def __call__(self, record: Record) -> Record:
        return record


@configurable(category="op", group="settings-test")
class SetFloor:
    """A second class.

    Args:
        floor_db: A floor — a setting.
    """

    consumes = {"image": "Image"}
    produces = {"image": "Image"}

    def __init__(self, floor_db: float = -90.0) -> None:
        self.floor_db = float(floor_db)

    def __call__(self, record: Record) -> Record:
        return record


@configurable(category="op", group="settings-test")
class SetGain:
    """A third class — the one step a graph adds after the file it includes.

    Args:
        gain_db: A gain — a setting.
    """

    consumes = {"image": "Image"}
    produces = {"image": "Image"}

    def __init__(self, gain_db: float = 0.0) -> None:
        self.gain_db = float(gain_db)

    def __call__(self, record: Record) -> Record:
        return record


@configurable(name="SetRenamed", category="op", group="settings-test")
class SetNamedOtherwise:
    """A class registered under another name than its own.

    Args:
        level: A threshold — a setting.
    """

    def __init__(self, level: float = 0.5) -> None:
        self.level = float(level)

    def __call__(self, record: Record) -> Record:
        return record


@configurable(name="settings_test.SetDotted", category="op", group="settings-test")
class SetDotted:
    """A class registered under a dotted name.

    Args:
        level: A threshold — a setting.
    """

    def __init__(self, level: float = 0.5) -> None:
        self.level = float(level)

    def __call__(self, record: Record) -> Record:
        return record


# ------------------------------------------------------------------------------------------------
# documents
# ------------------------------------------------------------------------------------------------

#: A flow: every node has a NAME, and SetKnobs is the class of two of them.
PANE_TEXT = f"""\
# a pane: two knob nodes and a floor between them
flow:
  first:
    op: !class:{MOD}.SetKnobs {{level: 0.25}}
  second:
    op: !class:{MOD}.SetFloor {{}}
    from: first
  third:
    op: !class:{MOD}.SetKnobs {{}}
    from: second
outputs: third
app:
  inputs:
    - [SetKnobs, level]
    - [SetKnobs, spread__lo]
    - [SetKnobs, spread__hi]
    - [SetFloor, floor_db]
"""

#: The settings ``PANE_TEXT`` has, by the key that names each.
PANE_SETTINGS = [
    "flow.first.op.level",
    "flow.first.op.spread",
    "flow.second.op.floor_db",
    "flow.third.op.level",
    "flow.third.op.spread",
]

#: A Stream's ``ops:`` list: no node has a name. SetFloor is used once, SetKnobs twice.
CHAIN_TEXT = f"""\
stream: !class:recordstream.core.stream.Stream
  ops:
    - !class:{MOD}.SetFloor {{}}
    - !class:{MOD}.SetKnobs {{level: 0.25}}
    - !class:{MOD}.SetKnobs {{}}
app:
  inputs:
    - [SetFloor, floor_db]
    - [SetKnobs, level]
"""

#: A top-level object, named by its key, that the stream reaches by reference.
TOP_TEXT = f"""\
knobs: !class:{MOD}.SetKnobs {{level: 0.25}}
stream: !class:recordstream.core.stream.Stream
  ops:
    - !ref:knobs
app:
  inputs:
    - [SetKnobs, level]
"""

#: A flow whose first step is a subgraph: its inner steps are nodes of the graph, named ``prep/<step>``.
SUBGRAPH_TEXT = f"""\
flow:
  prep:
    op: !class:recordstream.flow.subgraph.Subgraph
      steps:
        knobs:
          op: !class:{MOD}.SetKnobs {{level: 0.25}}
        floor:
          op: !class:{MOD}.SetFloor {{}}
      result: floor
  gain:
    op: !class:{MOD}.SetGain {{}}
    from: prep
outputs: gain
app:
  inputs:
    - [SetFloor, floor_db]
    - [SetGain, gain_db]
"""

#: A graph that is another graph's file plus one step of its own.
EXTENDING_TEXT = f"""\
include: [pane.yaml]
flow:
  fourth:
    op: !class:{MOD}.SetGain {{}}
    from: third
outputs: fourth
app:
  inputs:
    - [SetFloor, floor_db]
    - [SetGain, gain_db]
"""


def _write(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_text(text)
    return path


def _by_name(nodes: "list[SettingNode]") -> Dict[str, SettingNode]:
    return {node.name: node for node in nodes}


# ================================================================================================
# the settings file's name
# ================================================================================================


class TestTheSettingsFile:
    def test_a_graphs_settings_sit_beside_it_under_its_name(self) -> None:
        assert SETTINGS_SUFFIX == ".settings.yaml"
        assert settings_path(Path("/w/view_bte.yaml")) == Path("/w/view_bte.settings.yaml")

    def test_a_settings_file_names_its_graph_and_is_never_a_graph_itself(self) -> None:
        assert graph_name(Path("/w/view_bte.settings.yaml")) == "view_bte"
        assert is_settings_file(Path("/w/view_bte.settings.yaml"))
        assert not is_settings_file(Path("/w/view_bte.yaml"))


# ================================================================================================
# the nodes of a graph — what a setting can name
# ================================================================================================


class TestTheNodesOfAGraph:
    def test_a_flow_step_is_named_by_its_key(self, tmp_path: Path) -> None:
        nodes = setting_nodes(_write(tmp_path, "pane.yaml", PANE_TEXT))
        assert [node.name for node in nodes] == ["first", "second", "third"]
        assert [node.class_path for node in nodes] == [f"{MOD}.SetKnobs", f"{MOD}.SetFloor", f"{MOD}.SetKnobs"]

    def test_a_nodes_parameters_are_its_constructors_in_their_order(self, tmp_path: Path) -> None:
        """Every constructor parameter, whether or not the document spells it or an ``app:`` block names it."""
        nodes = _by_name(setting_nodes(_write(tmp_path, "pane.yaml", PANE_TEXT)))
        assert nodes["first"].params == ("level", "spread", "other")
        assert nodes["second"].params == ("floor_db",)

    def test_a_member_of_an_op_list_is_named_by_its_place(self, tmp_path: Path) -> None:
        nodes = _by_name(setting_nodes(_write(tmp_path, "chain.yaml", CHAIN_TEXT)))
        assert list(nodes) == ["stream", "stream.ops[0]", "stream.ops[1]", "stream.ops[2]"]
        assert nodes["stream.ops[0]"].class_path == f"{MOD}.SetFloor"
        assert nodes["stream.ops[2]"].params == ("level", "spread", "other")

    def test_a_parameter_another_node_is_wired_into_is_not_a_setting(self, tmp_path: Path) -> None:
        """PRO: the stream's ``ops`` hold nodes, so ``ops`` is wiring. CON: the members' own parameters are theirs."""
        nodes = _by_name(setting_nodes(_write(tmp_path, "chain.yaml", CHAIN_TEXT)))
        assert nodes["stream"].class_path == "recordstream.core.stream.Stream"
        assert "ops" not in nodes["stream"].params
        assert "level" in nodes["stream.ops[1]"].params

    def test_a_top_level_object_is_one_node_however_often_it_is_referenced(self, tmp_path: Path) -> None:
        nodes = _by_name(setting_nodes(_write(tmp_path, "top.yaml", TOP_TEXT)))
        assert list(nodes) == ["knobs", "stream"], "the reference in the stream's ops is `knobs`, not a second node"
        assert nodes["knobs"].class_path == f"{MOD}.SetKnobs"

    def test_a_step_inside_a_subgraph_is_named_through_it(self, tmp_path: Path) -> None:
        nodes = _by_name(setting_nodes(_write(tmp_path, "sub.yaml", SUBGRAPH_TEXT)))
        assert list(nodes) == ["prep", "gain", "prep/knobs", "prep/floor"]
        assert nodes["prep/floor"].class_path == f"{MOD}.SetFloor"
        assert nodes["prep"].params == ("result",), "a subgraph's steps are its inside, never a parameter"

    def test_the_nodes_of_an_included_file_are_the_graphs_own(self, tmp_path: Path) -> None:
        _write(tmp_path, "pane.yaml", PANE_TEXT)
        nodes = setting_nodes(_write(tmp_path, "extending.yaml", EXTENDING_TEXT))
        assert [node.name for node in nodes] == ["first", "second", "third", "fourth"]

    def test_a_text_held_in_memory_is_read_in_place_of_the_file(self, tmp_path: Path) -> None:
        """An editor lists the nodes of what it holds, saved or not; nothing is written to do so."""
        graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
        held = PANE_TEXT.replace("outputs: third", "outputs: second").replace(
            f"  third:\n    op: !class:{MOD}.SetKnobs {{}}\n    from: second\n", ""
        )
        assert [node.name for node in setting_nodes(graph, texts={graph.resolve(): held})] == ["first", "second"]
        assert graph.read_text() == PANE_TEXT


# ================================================================================================
# the drawn model's nodes are the nodes the settings are read by
# ================================================================================================


@configurable(category="op", group="settings-test")
class SetWithSockets:
    """A class that DECLARES its sockets: a parameter typed as a configurable class but not among them is a value.

    Args:
        picture: A wired slot, by its declaration.
        helper: Typed as a configurable class, not declared a socket — a setting.
        level: A threshold — a setting.
    """

    sockets = {"picture": "Image"}

    def __init__(self, picture: Any = None, helper: Optional[SetFloor] = None, level: float = 0.5) -> None:
        self.picture = picture
        self.helper = helper
        self.level = float(level)

    def __call__(self, record: Record) -> Record:
        return record


#: A graph with a subgraph, a card the flow's step is wired from, and one object under two names.
NESTED_TEXT = f"""\
limit: 3
knobs: !class:{MOD}.SetKnobs {{other: !ref:limit }}
stream: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.range.RangeSource {{stop: !ref:limit }}
  ops:
    - !class:{MOD}.SetFloor {{}}
    - !ref:knobs
flow:
  prep: !class:recordstream.flow.subgraph.Subgraph
    steps:
      knobs: !class:{MOD}.SetKnobs {{}}
      floor: !class:{MOD}.SetFloor {{}}
    result: floor
  gain: !class:{MOD}.SetGain {{}}
  joined: {{from: gain, merge_from: [prep]}}
outputs: joined
"""

#: A step whose class declares its sockets.
SOCKETS_TEXT = f"""\
flow:
  first:
    op: !class:{MOD}.SetWithSockets {{}}
outputs: first
"""


@pytest.mark.parametrize(
    "text", ["PANE_TEXT", "CHAIN_TEXT", "TOP_TEXT", "SUBGRAPH_TEXT", "NESTED_TEXT", "SOCKETS_TEXT"]
)
def test_the_drawn_models_nodes_are_the_nodes_the_settings_are_read_by(text: str, tmp_path: Path) -> None:
    """``setting_nodes`` walks the document without building it, where ``Graph`` reads the same nodes off the model it
    derives: the same names, classes and parameters, in the same order — or a setting an editor writes would be one
    a run refuses."""
    from recordstream.flow.document import _setting_nodes, derive

    graph = _write(tmp_path, "graph.yaml", globals()[text])
    drawn = _setting_nodes(derive(graph, {}).model)
    assert drawn, "the graph has nodes"
    assert setting_nodes(graph) == drawn


def test_a_parameter_typed_as_a_class_is_a_setting_of_a_class_that_declares_its_sockets(tmp_path: Path) -> None:
    """A class's ``sockets`` say which parameters are wired; its annotations are then not read for it."""
    (node,) = setting_nodes(_write(tmp_path, "graph.yaml", SOCKETS_TEXT))
    assert node.params == ("helper", "level")


def test_the_named_slots_of_the_drawing_are_the_wired_slots_of_the_settings() -> None:
    """The engine grammar's slots, by name, are one list: the drawing's socket table holds exactly them."""
    from recordstream.flow.document import _NAMED_SLOTS
    from recordstream.flow.settings import WIRED_SLOTS

    assert set(_NAMED_SLOTS) == WIRED_SLOTS


# ================================================================================================
# one setting written into a settings text
# ================================================================================================


def test_a_setting_is_set_in_place_and_every_other_line_stays() -> None:
    """A settings file a person wrote with a bare name keeps that line when the same field is set again."""
    field = SettingField("second", "floor_db", "flow.second.op.floor_db", "pane.yaml:12:5")
    assert set_setting("# mine\nfloor_db: -60.0\n", field, -70.0) == "# mine\nfloor_db: -70.0\n"
    assert set_setting("", field, -70.0) == "flow.second.op.floor_db: -70.0\n"
    assert set_setting("flow.second.op.floor_db: -60.0\n", field, -70.0) == "flow.second.op.floor_db: -70.0\n"


# ================================================================================================
# loading a graph with its settings — what a host, a command line and a tool run
# ================================================================================================


class TestAGraphNamesItsSettingsFile:
    """The graph names its settings file in its own last line (``include:``): plain confluid then reads the file alone
    with its settings, and nothing is found by a naming rule."""

    def test_the_line_is_appended_once_and_read_back(self, tmp_path: Path) -> None:
        graph = tmp_path / "top.yaml"
        including = include_settings(TOP_TEXT, graph, tmp_path / "top.settings.yaml")
        assert including == TOP_TEXT + "include: top.settings.yaml\n"
        assert include_settings(including, graph, tmp_path / "top.settings.yaml") == including
        assert included_settings(graph, including) == (tmp_path / "top.settings.yaml").resolve()
        assert included_settings(graph, TOP_TEXT) is None

    def test_a_text_plain_yaml_does_not_read_names_no_settings_file(self, tmp_path: Path) -> None:
        assert included_settings(tmp_path / "top.yaml", "sources: [!ref:own]\n") is None

    def test_a_graph_that_includes_other_files_lists_the_settings_after_them(self, tmp_path: Path) -> None:
        graph = tmp_path / "top.yaml"
        text = TOP_TEXT + "include: common.yaml\n"
        assert include_settings(text, graph, tmp_path / "top.settings.yaml").endswith(
            "include: [common.yaml, top.settings.yaml]\n"
        )

    def test_a_graph_that_includes_a_base_first_names_its_settings_in_a_last_line_of_its_own(
        self, tmp_path: Path
    ) -> None:
        """PRO: the base stays first, overridden by the graph's own lines; the settings come last and win over both.
        CON: the base's include is not touched. The line is a named include, ``include-settings:`` — no key twice."""
        text = "include: common.yaml\n" + TOP_TEXT
        named = include_settings(text, tmp_path / "top.yaml", tmp_path / "top.settings.yaml")
        assert named == text + "include-settings: top.settings.yaml\n"
        assert included_settings(tmp_path / "top.yaml", named) == (tmp_path / "top.settings.yaml").resolve()
        assert include_settings(named, tmp_path / "top.yaml", tmp_path / "top.settings.yaml") == named

    def test_a_graph_whose_settings_name_is_taken_gets_the_next_free_one(self, tmp_path: Path) -> None:
        text = "include: common.yaml\ninclude-settings: other.yaml\n" + TOP_TEXT
        named = include_settings(text, tmp_path / "top.yaml", tmp_path / "top.settings.yaml")
        assert named == text + "include-settings-2: top.settings.yaml\n"

    def test_a_named_include_written_last_takes_the_settings_after_its_files(self, tmp_path: Path) -> None:
        text = "include: common.yaml\n" + TOP_TEXT + "include-settings: old.settings.yaml\n"
        named = include_settings(text, tmp_path / "top.yaml", tmp_path / "top.settings.yaml")
        assert named.endswith("include-settings: [old.settings.yaml, top.settings.yaml]\n")

    @pytest.mark.parametrize(
        "line, renamed",
        [
            ("include: old.settings.yaml\n", "include: new.settings.yaml\n"),
            ("include: [common.yaml, old.settings.yaml]\n", "include: [common.yaml, new.settings.yaml]\n"),
            ("include: [old.settings.yaml]\n", "include: [new.settings.yaml]\n"),
            ("include-settings: old.settings.yaml\n", "include-settings: new.settings.yaml\n"),
        ],
    )
    def test_a_settings_file_that_moved_is_named_under_its_new_name(
        self, tmp_path: Path, line: str, renamed: str
    ) -> None:
        """What a graph copied or renamed together with its settings file needs: the line that named the old file —
        ``include:`` or a named include, one name or a list — names the new one, written as it was."""
        graph, old, new = tmp_path / "top.yaml", tmp_path / "old.settings.yaml", tmp_path / "new.settings.yaml"
        text = "include: base.yaml\n" + TOP_TEXT if line.startswith("include-") else TOP_TEXT
        assert included_renamed(text + line, graph, old, new) == text + renamed

    def test_a_graph_naming_no_such_file_is_answered_as_it_is(self, tmp_path: Path) -> None:
        graph, old, new = tmp_path / "top.yaml", tmp_path / "old.settings.yaml", tmp_path / "new.settings.yaml"
        for text in (TOP_TEXT, TOP_TEXT + "include: other.settings.yaml\n", "", "sources: [!ref:own]\n"):
            assert included_renamed(text, graph, old, new) == text

    def test_the_base_the_graph_and_its_settings_each_win_where_they_stand(self, tmp_path: Path) -> None:
        _write(tmp_path, "common.yaml", "knobs.level: 0.1\n")
        graph = _write(tmp_path, "top.yaml", "include: common.yaml\n" + TOP_TEXT)
        assert confluid.load(graph)["knobs"].level != 0.1, "the graph's own line overrides the base"
        write_settings(graph, "knobs.level: 0.9\n")
        assert confluid.load(graph)["knobs"].level == 0.9, "the settings, included last, override both"

    def test_the_graph_file_alone_loads_with_its_settings(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "top.yaml", TOP_TEXT)
        assert write_settings(graph, "knobs.level: 0.9\n") == [tmp_path / "top.settings.yaml", graph]
        assert confluid.load(graph)["knobs"].level == 0.9, "plain confluid, no host"
        assert load_graph(graph)["knobs"].level == 0.9, "the settings file the graph names"

    def test_a_settings_file_the_graph_does_not_name_is_not_read(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "top.yaml", TOP_TEXT)
        _write(tmp_path, "top.settings.yaml", "knobs.level: 0.9\n")
        assert load_graph(graph)["knobs"].level != 0.9

    def test_a_line_the_graph_does_not_declare_is_refused_in_the_file_it_names(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "top.yaml", TOP_TEXT)
        write_settings(graph, "knobs.levle: 0.9\n")
        with pytest.raises(SettingsError, match="top.settings.yaml:1:1"):
            load_graph(graph)


class TestLoadingAGraphWithItsSettings:
    def test_a_setting_names_a_flow_step_so_two_nodes_of_one_class_are_set_apart(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
        settings = _write(tmp_path, "pane.settings.yaml", "flow.third.op.level: 0.9\n")
        built = load_graph(graph, settings)
        assert built["flow"]["first"]["op"].level == 0.25, "what the graph spells, where no setting names the node"
        assert built["flow"]["third"]["op"].level == 0.9, "the setting wins over the graph"

    def test_a_setting_names_a_top_level_object_by_its_key(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "top.yaml", TOP_TEXT)
        settings = _write(tmp_path, "top.settings.yaml", "knobs.level: 0.9\n")
        built = load_graph(graph, settings)
        assert built["knobs"].level == 0.9
        assert built["stream"].ops[0] is built["knobs"], "the reference still names the one object"

    def test_a_node_with_no_name_is_set_through_its_class_while_the_class_is_used_once(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "chain.yaml", CHAIN_TEXT)
        for spelled in ("SetFloor.floor_db: -60.0\n", "SetFloor:\n  floor_db: -60.0\n"):
            settings = _write(tmp_path, "chain.settings.yaml", spelled)
            assert load_graph(graph, settings)["stream"].ops[0].floor_db == -60.0, spelled

    def test_a_class_two_nodes_with_no_name_share_is_refused_naming_both(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "chain.yaml", CHAIN_TEXT)
        settings = _write(tmp_path, "chain.settings.yaml", "SetKnobs.level: 0.9\n")
        with pytest.raises(SettingsError) as refused:
            load_graph(graph, settings)
        message = str(refused.value)
        assert message.startswith(f"{settings}:1:1: "), message
        assert "SetKnobs" in message and "stream.ops[1]" in message and "stream.ops[2]" in message, message

    def test_a_parameter_one_node_alone_has_may_be_written_bare(self, tmp_path: Path) -> None:
        """PRO: ``floor_db`` is SetFloor's alone in the pane and in the chain — ``floor_db: -60.0`` is the setting
        ``flow.second.op.floor_db`` (confluid's own bare-key broadcast reaches that one node). CON: ``level`` is a
        parameter of two nodes — a bare line would set both — refused naming the full keys to write."""
        graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
        settings = _write(tmp_path, "pane.settings.yaml", "floor_db: -60.0\n")
        assert load_graph(graph, settings)["flow"]["second"]["op"].floor_db == -60.0
        settings = _write(tmp_path, "pane.settings.yaml", "level: 0.9\n")
        with pytest.raises(SettingsError) as refused:
            load_graph(graph, settings)
        assert str(refused.value) == (
            f"{settings}:1:1: level is a parameter of 2 nodes (first, third) — a bare line would set them all; "
            "write flow.first.op.level or flow.third.op.level"
        )
        chain = _write(tmp_path, "chain.yaml", CHAIN_TEXT)
        settings = _write(tmp_path, "chain.settings.yaml", "floor_db: -60.0\n")
        assert load_graph(chain, settings)["stream"].ops[0].floor_db == -60.0
        settings = _write(tmp_path, "chain.settings.yaml", "level: 0.9\n")
        with pytest.raises(SettingsError, match="level is a parameter of 2 nodes"):
            load_graph(chain, settings)

    def test_an_unknown_bare_name_is_refused_and_the_message_names_the_bare_spellings(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
        settings = _write(tmp_path, "pane.settings.yaml", "other: 3\n")  # SetKnobs has it; no app: entry names it
        with pytest.raises(SettingsError) as refused:
            load_graph(graph, settings)
        message = str(refused.value)
        assert message.startswith(f"{settings}:1:1: other is not a setting of pane — its settings are: "), message
        assert message.endswith(" (a parameter one node alone has may be written bare: floor_db)"), message

    def test_a_setting_that_is_none_of_the_graphs_settings_is_refused_where_it_is_written(self, tmp_path: Path) -> None:
        """PRO: ``other`` is a parameter of SetKnobs, but no ``app:`` entry names it; ``fourth`` names no node.
        CON: the line above them is a setting and alone would load."""
        graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
        for line in ("flow.first.op.other: 3", "flow.fourth.op.level: 0.9", "flow.first.op.line_dbb: 0.9"):
            settings = _write(tmp_path, "pane.settings.yaml", f"flow.first.op.level: 0.9\n{line}\n")
            with pytest.raises(SettingsError) as refused:
                load_graph(graph, settings)
            message = str(refused.value)
            key = line.split(":")[0]
            assert message.startswith(f"{settings}:2:1: {key} is not a setting of pane — its settings are: "), message
            assert all(setting in message for setting in PANE_SETTINGS), message
        settings = _write(tmp_path, "pane.settings.yaml", "flow.first.op.level: 0.9\n")
        assert load_graph(graph, settings)["flow"]["first"]["op"].level == 0.9

    def test_a_flow_block_is_refused_naming_the_one_line_spelling(self, tmp_path: Path) -> None:
        """Confluid merges a ``flow:`` block by moving the step to the end, which breaks the schedule."""
        graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
        settings = _write(tmp_path, "pane.settings.yaml", "flow:\n  first:\n    op:\n      level: 0.9\n")
        with pytest.raises(SettingsError) as refused:
            load_graph(graph, settings)
        message = str(refused.value)
        assert message.startswith(f"{settings}:1:1: "), message
        assert "flow.first.op.level: 0.9" in message, message

    def test_a_yaml_mistake_in_the_settings_file_names_the_settings_file(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
        settings = _write(tmp_path, "pane.settings.yaml", "flow.first.op.level: [0.9\n")
        with pytest.raises(Exception) as refused:
            load_graph(graph, settings)
        assert str(settings) in str(refused.value)

    def test_no_settings_file_loads_the_graph_as_it_is(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
        for settings in (None, tmp_path / "pane.settings.yaml"):
            assert load_graph(graph, settings)["flow"]["first"]["op"].level == 0.25

    def test_nothing_is_written_to_load_them_together(self, tmp_path: Path) -> None:
        shipped = tmp_path / "package"
        shipped.mkdir()
        graph = _write(shipped, "pane_view.yaml", PANE_TEXT)
        folder = tmp_path / "state"
        folder.mkdir()
        settings = _write(folder, "view_pane.settings.yaml", "flow.first.op.level: 0.9\n")
        before = (sorted(p.name for p in shipped.iterdir()), sorted(p.name for p in folder.iterdir()))
        assert load_graph(graph, settings)["flow"]["first"]["op"].level == 0.9
        assert (sorted(p.name for p in shipped.iterdir()), sorted(p.name for p in folder.iterdir())) == before

    def test_a_step_inside_a_subgraph_is_set_through_its_class(self, tmp_path: Path) -> None:
        """PRO: ``SetFloor`` is the class of one node of the whole graph, the subgraph's inside included.
        CON: the outer step ``gain`` keeps the graph's value."""
        graph = _write(tmp_path, "sub.yaml", SUBGRAPH_TEXT)
        settings = _write(tmp_path, "sub.settings.yaml", "SetFloor.floor_db: -60.0\n")
        built = load_graph(graph, settings)
        inside = {step.name: step.op for step in built["flow"]["prep"]["op"].flow_steps}
        assert inside["floor"].floor_db == -60.0
        assert built["flow"]["gain"]["op"].gain_db == 0.0

    def test_a_class_registered_under_another_name_is_set_through_that_name(self, tmp_path: Path) -> None:
        """confluid hands a class block to a class by the name it is registered under, so that name heads the line.
        CON: the class's own name is no setting — a line under it would be listed as set and never reach the node."""
        text = f"stream: !class:recordstream.core.stream.Stream\n  ops:\n    - !class:{MOD}.SetNamedOtherwise {{}}\n"
        graph = _write(tmp_path, "renamed.yaml", text + "app:\n  inputs:\n    - [SetNamedOtherwise, level]\n")
        settings = _write(tmp_path, "renamed.settings.yaml", "SetRenamed.level: 0.9\n")
        assert load_graph(graph, settings)["stream"].ops[0].level == 0.9
        _write(tmp_path, "renamed.settings.yaml", "SetNamedOtherwise.level: 0.9\n")
        with pytest.raises(SettingsError, match="SetNamedOtherwise.level is not a setting of renamed"):
            load_graph(graph, settings)

    def test_a_class_registered_under_a_dotted_name_is_refused_saying_why(self, tmp_path: Path) -> None:
        """A dotted line head is read as nested keys, so no settings line reaches such a class: refused, in words."""
        text = f"stream: !class:recordstream.core.stream.Stream\n  ops:\n    - !class:{MOD}.SetDotted {{}}\n"
        graph = _write(tmp_path, "dotted.yaml", text + "app:\n  inputs:\n    - [SetDotted, level]\n")
        settings = _write(tmp_path, "dotted.settings.yaml", "SetDotted.level: 0.9\n")
        with pytest.raises(SettingsError) as refused:
            load_graph(graph, settings)
        assert str(refused.value) == (
            f"{settings}:1:1: SetDotted is registered as 'settings_test.SetDotted' — a settings line cannot name "
            "a class by a dotted name; give its node a name (a flow step) to set it"
        )

    def test_a_setting_reaches_a_node_of_an_included_file(self, tmp_path: Path) -> None:
        _write(tmp_path, "pane.yaml", PANE_TEXT)
        graph = _write(tmp_path, "extending.yaml", EXTENDING_TEXT)
        text = "SetFloor.floor_db: -60.0\nflow.fourth.op.gain_db: 3.0\n"
        settings = _write(tmp_path, "extending.settings.yaml", text)
        built = load_graph(graph, settings)
        assert built["flow"]["second"]["op"].floor_db == -60.0
        assert built["flow"]["fourth"]["op"].gain_db == 3.0


# ================================================================================================
# an app: input names a node by its name, or a class
# ================================================================================================

#: ``PANE_TEXT``'s nodes, with ``app:`` entries naming two of them by their names: SetKnobs is the class of
#: ``first`` AND ``third``, yet each gets its own fields.
NAMED_TEXT = PANE_TEXT.replace(
    """    - [SetKnobs, level]
    - [SetKnobs, spread__lo]
    - [SetKnobs, spread__hi]
""",
    """    - [first, level]
    - [third, spread__lo]
    - [third, spread__hi]
""",
)


def _declared(path: Path) -> Declared:
    return declared(path)


class TestAnInputNamesANodeOrAClass:
    def test_an_input_naming_a_node_gives_that_node_alone_the_field(self, tmp_path: Path) -> None:
        """PRO: ``[first, level]`` is a field of ``first`` alone, ``[third, spread__lo]`` of ``third`` alone, though
        both are SetKnobs. CON: ``[SetKnobs, level]`` gives it to both (``PANE_TEXT``)."""
        graph = _write(tmp_path, "pane.yaml", NAMED_TEXT)
        declared = _declared(graph)
        assert [field.key for field in declared.fields] == [
            "flow.first.op.level",
            "flow.third.op.spread",
            "flow.second.op.floor_db",
        ]
        assert declared.problems == ()
        assert (
            sorted(field.key for field in _declared(_write(tmp_path, "both.yaml", PANE_TEXT)).fields) == PANE_SETTINGS
        )

    def test_the_settings_file_sets_the_named_nodes_field_and_refuses_the_other_nodes(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "pane.yaml", NAMED_TEXT)
        settings = _write(tmp_path, "pane.settings.yaml", "flow.first.op.level: 0.9\n")
        assert load_graph(graph, settings)["flow"]["first"]["op"].level == 0.9
        settings = _write(tmp_path, "pane.settings.yaml", "flow.third.op.level: 0.9\n")
        with pytest.raises(
            SettingsError, match=r"pane.settings.yaml:1:1: flow.third.op.level is not a setting of pane"
        ):
            load_graph(graph, settings)
        settings = _write(tmp_path, "pane.settings.yaml", "level: 0.9\n")
        with pytest.raises(SettingsError) as refused:
            load_graph(graph, settings)
        assert str(refused.value) == (
            f"{settings}:1:1: level is a parameter of 2 nodes (first, third) — a bare line would set them all; "
            "write flow.first.op.level"
        )

    def test_a_top_level_object_is_named_by_its_key(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "top.yaml", TOP_TEXT.replace("[SetKnobs, level]", "[knobs, level]"))
        assert [field.key for field in _declared(graph).fields] == ["knobs.level"]

    def test_a_node_named_and_its_class_named_too_is_one_field(self, tmp_path: Path) -> None:
        text = NAMED_TEXT.replace("    - [first, level]\n", "    - [first, level]\n    - [SetKnobs, level]\n")
        graph = _write(tmp_path, "pane.yaml", text)
        assert [field.key for field in _declared(graph).fields] == [
            "flow.first.op.level",
            "flow.third.op.level",
            "flow.third.op.spread",
            "flow.second.op.floor_db",
        ]

    def test_a_named_node_without_the_parameter_is_refused_naming_its_parameters(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "pane.yaml", NAMED_TEXT.replace("[first, level]", "[second, level]"))
        declared = _declared(graph)
        assert declared.problems == (
            (
                f"{graph}:14:7: the app input [second, level] names no parameter of second "
                "(its parameters are: floor_db)",
                f"{graph}:14:7",
            ),
        )
        assert "flow.second.op.level" not in [field.key for field in declared.fields]

    def test_a_word_naming_neither_lists_the_named_nodes_and_the_classes(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "pane.yaml", NAMED_TEXT.replace("[first, level]", "[frist, level]"))
        assert _declared(graph).problems == (
            (
                f"{graph}:14:7: the app input [frist, level] names no node of this graph "
                "(its named nodes are: first, second, third; its classes are: SetFloor, SetKnobs)",
                f"{graph}:14:7",
            ),
        )

    def test_a_word_naming_a_node_and_a_class_is_refused_where_it_is_written(self, tmp_path: Path) -> None:
        """A step named ``SetFloor`` holding a SetKnobs, beside a SetFloor: ``[SetFloor, …]`` could mean either."""
        text = f"""\
flow:
  SetFloor:
    op: !class:{MOD}.SetKnobs {{}}
  floor:
    op: !class:{MOD}.SetFloor {{}}
    from: SetFloor
outputs: floor
app:
  inputs:
    - [SetFloor, level]
"""
        graph = _write(tmp_path, "pane.yaml", text)
        declared = _declared(graph)
        assert declared.fields == ()
        assert declared.problems == (
            (
                f"{graph}:10:7: the app input [SetFloor, level] names both the node SetFloor and the class SetFloor "
                "— give the node another name",
                f"{graph}:10:7",
            ),
        )

    def test_an_entry_that_is_not_a_pair_says_both_spellings(self, tmp_path: Path) -> None:
        graph = _write(tmp_path, "pane.yaml", NAMED_TEXT.replace("    - [first, level]\n", "    - just-a-word\n"))
        assert _declared(graph).problems == (
            (f"{graph}:14:7: an app input is a [node, param] or [Class, param] pair", f"{graph}:14:7"),
        )


# ================================================================================================
# no editor is needed
# ================================================================================================


def test_a_graph_loads_with_its_settings_where_no_editor_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The settings rules are the graph format's: a machine that runs graphs and edits none loads them all the same."""
    monkeypatch.setitem(sys.modules, "streamstudio", None)  # `import streamstudio` now raises ImportError
    graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
    settings = _write(tmp_path, "pane.settings.yaml", "flow.third.op.level: 0.9\n")
    assert load_graph(graph, settings)["flow"]["third"]["op"].level == 0.9
    assert [node.name for node in setting_nodes(graph)] == ["first", "second", "third"]


def test_what_a_graph_declares_is_its_app_block_over_its_own_nodes(tmp_path: Path) -> None:
    """``declared(graph)``: the settings the graph's ``app:`` block names, resolved against its nodes."""
    graph = _write(tmp_path, "pane.yaml", PANE_TEXT)
    assert declared(graph) == declared_settings(graph.read_text(), graph, setting_nodes(graph), gate=GATE_PARAM)
