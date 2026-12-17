"""What a file's record holds is on ``ReadFile``'s card, and reaches the steps after it.

``ReadFile`` answers what its formats name (``recordstream.formats.NamesEntries``), so a later step that reads one of
those entries is wired to it: in the same list, and inside a subgraph. A format written in the document is a card of
its own: the editor builds the step out of what those cards built to, else it could not be asked.
"""

from pathlib import Path
from typing import Any, List

import pytest
from confluid import configurable

from recordstream import Record
from recordstream.flow.document import Graph, Model

MOD = __name__
READ = "recordstream.ops.formats.ReadFile"


@configurable(category="format", group="file-entries-test")
class FeFormat:
    """A format that says what its records hold."""

    name = "fe"
    entries = {"image": "Image", "target": "Boxes"}

    def matches(self, path: Path) -> bool:
        return True

    def consumes(self, path: Path) -> bool:
        return False

    def read(self, path: Path, *, mmap: bool = True) -> Record:
        return {}


@configurable(category="format", group="file-entries-test")
class FeRefusing(FeFormat):
    """A format that refuses to be built."""

    def __init__(self) -> None:
        raise ValueError("no such codec")


@configurable(category="op", group="file-entries-test")
class FeNeedsBoxes:
    """Reads the boxes."""

    consumes = {"target": "Boxes"}
    produces = {"count": "*"}

    def __call__(self, record: Record) -> Record:
        return record


def _model(tmp_path: Path, text: str) -> Model:
    path = tmp_path / "graph.yaml"
    path.write_text(text)
    return Graph.open(path).model


def _wires(model: Model, target: str) -> List[Any]:
    return [(wire.source, wire.source_socket) for wire in model.wires if wire.target == target and wire.kind == "entry"]


IN_PLACE = f"""
stream: !class:recordstream.core.stream.Stream
  ops:
    - !class:{READ}
      formats:
        - !class:{MOD}.FeFormat
    - !class:{MOD}.FeNeedsBoxes
"""
BY_REFERENCE = f"""
files: !class:{MOD}.FeFormat
stream: !class:recordstream.core.stream.Stream
  ops:
    - !class:{READ}
      formats:
        - !ref:files
    - !class:{MOD}.FeNeedsBoxes
"""


@pytest.mark.parametrize("text", [IN_PLACE, BY_REFERENCE], ids=["in place", "by reference"])
def test_the_card_shows_what_the_files_hold_and_the_next_step_is_wired_to_it(tmp_path: Path, text: str) -> None:
    model = _model(tmp_path, text)
    entries = {out.name: out.type for out in model.node("stream.ops[0]").outputs if out.entry}
    assert entries == {"image": "Image", "target": "Boxes"}
    assert _wires(model, "stream.ops[1]") == [("stream.ops[0]", "target")]
    assert model.problems == []


def test_a_step_inside_a_subgraph_finds_them_too(tmp_path: Path) -> None:
    model = _model(
        tmp_path,
        f"""
stream: !class:recordstream.core.stream.Stream
  ops:
    - !class:{READ}
      formats:
        - !class:{MOD}.FeFormat
    - !class:recordstream.flow.subgraph.Subgraph
      steps:
        count: !class:{MOD}.FeNeedsBoxes
""",
    )
    assert model.problems == []
    assert _wires(model, "stream.ops[1]") == [("stream.ops[0]", "target")]


def test_a_step_whose_format_cannot_be_built_stays_unasked_and_the_format_says_why(tmp_path: Path) -> None:
    model = _model(tmp_path, IN_PLACE.replace("FeFormat", "FeRefusing"))
    assert [out.name for out in model.node("stream.ops[0]").outputs if out.entry] == []
    assert [problem.message.split(":")[0] for problem in model.problems] == ["stream.ops[0].formats[0]"]
