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


def test_a_setting_reaches_a_step_only_where_the_step_reads_it(tmp_path: Path) -> None:
    """``amount`` is a parameter of BOTH steps and only the first reads the setting: the second keeps its own default
    (a document's top-level values are otherwise handed to every object with a parameter of that name), so a setting
    needs no prefix to stay away from another step."""
    path = tmp_path / "add_once.yaml"
    path.write_text(
        "# pipeline: add — a number added to `x`, then one\n"
        "amount: 5\n"
        "flow:\n"
        "  first: !class:tests.test_pipeline_file.AddField\n"
        "    amount: !ref:amount\n"
        "  second: !class:tests.test_pipeline_file.AddField {}\n"
    )
    assert PipelineFile(file=str(path))({"x": 0})["x"] == 6
    assert PipelineFile(file=str(path), settings={"amount": 2})({"x": 0})["x"] == 3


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
