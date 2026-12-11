"""``PipelineFile``: a flow document on disk used as one op, its settings adjusted where it is used."""

from pathlib import Path
from typing import Any, Dict

import confluid
import pytest
from confluid import configurable

from recordstream.flow.pipeline import PipelineFile, pipeline_said, pipeline_settings
from recordstream.flow.steps import _is_subgraph


@configurable(category="op", group="test")
class AddField:
    """Add ``amount`` to the record's ``x``."""

    def __init__(self, amount: int = 1) -> None:
        self.amount = amount

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return {**record, "x": record["x"] + self.amount}


PIPELINE = """# pipeline: add twice — a number added to `x`, two times
amount: 1          # what is added each time
flow:
  first: !class:tests.test_pipeline_file.AddField
    amount: !ref:amount
  second: !class:tests.test_pipeline_file.AddField
    amount: !ref:amount
"""


@pytest.fixture
def file(tmp_path: Path) -> str:
    path = tmp_path / "add_twice.yaml"
    path.write_text(PIPELINE)
    return str(path)


SPLITTING = """# pipeline: split and add — each record split in parts, a number added to each part's `x`
parts: 2           # how many parts
amount: 1          # what is added to each
flow:
  split: !class:tests._subgraph_ops.SgSplit
    parts: !ref:parts
  add: !class:tests.test_pipeline_file.AddField
    amount: !ref:amount
"""


class TestAPipelineHoldingASplit:
    """A pipeline holding a step that splits a record is a splitting step itself: it hands on every part."""

    def test_used_in_a_stream_it_hands_on_every_part_through_the_steps_after_it(self, tmp_path: Path) -> None:
        from recordstream import Stream

        path = tmp_path / "split.yaml"
        path.write_text(SPLITTING)
        step = PipelineFile(file=str(path), settings={"parts": 3, "amount": 5})
        assert step.expands is True
        records = list(Stream(source=[{"x": 0}], ops=[step, AddField(amount=1)]))
        assert [(one["part"], one["x"]) for one in records] == [(0, 6), (1, 6), (2, 6)]

    def test_a_pipeline_without_one_does_not_split(self, file: str) -> None:
        assert PipelineFile(file=file).expands is False


def test_the_file_says_what_it_is_and_which_settings_it_has(file: str) -> None:
    assert pipeline_said(file) == ("add twice", "a number added to `x`, two times")
    assert pipeline_settings(file) == {"amount": 1}


def test_its_flow_runs_as_one_op_with_the_settings_laid_over_the_files(
    file: str,
) -> None:
    assert PipelineFile(file=file)({"x": 0})["x"] == 2
    assert PipelineFile(file=file, settings={"amount": 5})({"x": 0})["x"] == 10
    assert _is_subgraph(PipelineFile(file=file))


def test_it_is_written_in_a_stream_as_a_class_and_plain_values(file: str, tmp_path: Path) -> None:
    graph = tmp_path / "graph.yaml"
    graph.write_text(
        "ops:\n"
        f'  - !class:recordstream.flow.pipeline.PipelineFile {{"file": "{file}", "settings": {{"amount": 3}}}}\n'
    )
    (op,) = confluid.load(str(graph))["ops"]
    assert op({"x": 1})["x"] == 7


def test_a_setting_the_file_does_not_have_and_a_file_with_no_flow_are_refused(file: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has no setting loud — its settings are: amount"):
        PipelineFile(file=file, settings={"loud": 1})({"x": 0})
    plain = tmp_path / "plain.yaml"
    plain.write_text("just: a file\n")
    with pytest.raises(ValueError, match="is no pipeline"):
        pipeline_settings(str(plain))
    with pytest.raises(ValueError, match="name the pipeline file"):
        PipelineFile()({"x": 0})


def test_the_file_means_the_same_as_a_step_and_as_a_document_of_its_own(tmp_path: Path) -> None:
    """``amount`` is a parameter of BOTH steps and only the first reads the setting by ``!ref:``. A document's
    top-level value is handed to every object with a parameter of that name, so the second adds it too — as a step,
    and as the file loaded on its own (``recordstream run``): one file, one meaning."""
    path = tmp_path / "add_once.yaml"
    path.write_text(
        "# pipeline: add — a number added to `x`, then again\n"
        "amount: 5\n"
        "flow:\n"
        "  first: !class:tests.test_pipeline_file.AddField\n"
        "    amount: !ref:amount\n"
        "  second: !class:tests.test_pipeline_file.AddField {}\n"
    )
    alone = confluid.load(str(path))["flow"]
    assert [step.amount for step in alone.values()] == [5, 5]
    assert PipelineFile(file=str(path))({"x": 0})["x"] == 10
    assert PipelineFile(file=str(path), settings={"amount": 2})({"x": 0})["x"] == 4


def test_a_pipeline_inside_a_pipeline_is_named_beside_the_file_that_holds_it(
    file: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``file: add_twice.yaml`` inside a pipeline file is the file in the SAME folder, whatever folder the run is in;
    the outer setting reaches the inner pipeline's by ``!ref:``."""
    outer = tmp_path / "outer.yaml"
    outer.write_text(
        "# pipeline: four times\n"
        "amount: 1\n"
        "flow:\n"
        "  inner: !class:recordstream.flow.pipeline.PipelineFile\n"
        "    file: add_twice.yaml\n"
        "    settings:\n"
        "      amount: !ref:amount\n"
        "  again: !class:recordstream.flow.pipeline.PipelineFile {file: add_twice.yaml}\n"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert PipelineFile(file=str(outer), settings={"amount": 4})({"x": 0})["x"] == 10


class TestItsInsideInAGraph:
    """A graph that uses a pipeline file as one step draws the file's steps INSIDE that step, with this use's settings,
    and changes none of them: they are the pipeline's, changed where it is kept (2026-12-07: the inside held only
    ``<in>`` and ``<out>``, and an edit there was held as the pipeline file's text — a Save would have written it)."""

    @pytest.fixture
    def graph(self, file: str, tmp_path: Path) -> Any:
        from recordstream.flow.document import Graph

        path = tmp_path / "graph.yaml"
        path.write_text(
            "flow:\n"
            "  add: !class:recordstream.flow.pipeline.PipelineFile\n"
            f"    file: {file}\n"
            "    settings: {amount: 3}\n"
        )
        return Graph.open(path)

    def test_the_steps_of_the_file_are_drawn_inside_with_the_uses_settings(self, graph: Any, file: str) -> None:
        inside = graph.model.inside["add"]
        assert inside.names() == ["add/<in>", "add/first", "add/second", "add/<out>"]
        assert inside.read_only == file
        assert graph.model.read_only == ""
        amount = inside.node("add/first").params["amount"]
        assert (amount.value, amount.ref) == (3, "amount")
        assert graph.model.problems == []

    def test_every_edit_of_a_step_inside_is_refused_and_the_file_stays_as_it_was(self, graph: Any, file: str) -> None:
        for edit in (
            lambda: graph.set_param("add/second", "amount", 9),
            lambda: graph.remove_step("add/second"),
            lambda: graph.rename_node("add/first", "add/one"),
            lambda: graph.add_step("x", "add/first", "tests.test_pipeline_file.AddField", {}),
        ):
            with pytest.raises(ValueError, match="is a step of the pipeline .* read-only here"):
                edit()
        assert [Path(path).name for path in graph._texts] == ["graph.yaml"]
        assert Path(file).read_text() == PIPELINE

    def test_the_steps_own_settings_are_still_this_graphs_to_change(self, graph: Any) -> None:
        graph.set_param("add", "settings", {"amount": 4})
        assert graph.model.inside["add"].node("add/first").params["amount"].value == 4

    def test_a_pipeline_inside_the_pipeline_is_drawn_inside_it(self, file: str, tmp_path: Path) -> None:
        from recordstream.flow.document import Graph

        outer = tmp_path / "outer.yaml"
        outer.write_text(
            "# pipeline: four times\n"
            "amount: 2\n"
            "flow:\n"
            "  inner: !class:recordstream.flow.pipeline.PipelineFile\n"
            "    file: add_twice.yaml\n"
            "    settings:\n"
            "      amount: !ref:amount\n"
        )
        path = tmp_path / "graph.yaml"
        path.write_text(f"flow:\n  all: !class:recordstream.flow.pipeline.PipelineFile {{file: {outer}}}\n")
        model = Graph.open(path).model
        inner = model.inside["all"].inside["all/inner"]
        assert inner.names() == ["all/inner/<in>", "all/inner/first", "all/inner/second", "all/inner/<out>"]
        assert inner.node("all/inner/first").params["amount"].value == 2
        assert inner.read_only == file

    def test_a_file_that_cannot_be_read_is_the_steps_problem(self, tmp_path: Path) -> None:
        from recordstream.flow.document import Graph

        path = tmp_path / "graph.yaml"
        path.write_text("flow:\n  add: !class:recordstream.flow.pipeline.PipelineFile {file: gone.yaml}\n")
        problems = [problem.message for problem in Graph.open(path).model.problems]
        assert len(problems) == 1 and problems[0].startswith("add: cannot read the pipeline file"), problems


def test_a_read_only_graph_refuses_every_edit(file: str) -> None:
    from recordstream.flow.document import Graph

    graph = Graph.open(file)
    graph.read_only = "it ships with a type"
    for edit in (
        lambda: graph.set_param("first", "amount", 9),
        lambda: graph.remove_step("second"),
        lambda: graph.replace_text("flow: {}\n"),
    ):
        with pytest.raises(ValueError, match="add_twice.yaml is read-only: it ships with a type"):
            edit()
    assert graph.text == PIPELINE
