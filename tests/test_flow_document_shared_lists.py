"""What a graph's drawing says of the things a document hands over whole.

A top-level LIST of steps several Streams read (``ops: !ref:prepare``), a slot that has an engine slot's name and takes
another card (a mixture's ``source``), a step of a library the engine calls its own way (``albumentations.Normalize``),
an outcome only a subgraph's inside is gated on, and an op that picks its entries out of the record.

Measured on the workspace's own 751 graphs before: 94 ``!ref:prepare names no node and no top-level value`` in 47 graphs
that all run, 53 ``cannot wire source.source.object (object) into source.source (Source)``, and a Stream with an
albumentations step in its ``ops`` that did not open at all (``ValueError: 's.ops[1]' is not in list``).
"""

from pathlib import Path
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np
import pytest
from confluid import configurable

from recordstream import Record
from recordstream.algorithm import Algorithm, returns
from recordstream.flow.document import Graph
from recordstream.matching import EntryMatch

MOD = __name__

SHARED_TEXT = f"""\
prepare:
  - !class:{MOD}.ShMakeMask {{}}
  - !class:{MOD}.ShCountMask {{}}
train_set: !class:recordstream.core.stream.Stream
  source: !class:{MOD}.ShPictures {{}}
  ops: !ref:prepare
val_set: !class:recordstream.core.stream.Stream
  source: !class:{MOD}.ShPictures {{}}
  ops: !ref:prepare
"""


@configurable(group="sh-test")
class ShTransmitter:
    """A transmitter: no source of records, whatever the slot it goes into is called."""


@configurable(category="source", group="sh-test")
class ShPictures:
    """One picture.

    Args:
        source: The transmitter the picture is of.
    """

    produces = {"picture": "Image"}

    def __init__(self, source: Optional[ShTransmitter] = None) -> None:
        self.source = source

    def __iter__(self) -> Any:
        yield {"picture": np.zeros((2, 2))}


@configurable(category="op", group="sh-test")
class ShMakeMask:
    """Makes the mask entry from the picture."""

    consumes = {"picture": "Image"}
    produces = {"mask": "Mask"}

    def __call__(self, record: Record) -> Record:
        return {**record, "mask": record["picture"]}


@configurable(category="op", group="sh-test")
class ShCountMask(Algorithm):
    """Counts a mask's cells."""

    @returns("counted", "cells")
    def compute(self, mask: Any) -> Tuple[int, np.ndarray]:
        """Count.

        Args:
            mask: The mask.

        Returns:
            counted: How many cells it has.
            cells: The cells themselves.
        """
        return int(np.size(mask)), np.asarray(mask)


@configurable(category="op", group="sh-test")
class ShReadsCells:
    """Reads the cells entry."""

    consumes = {"cells": "*"}

    def __call__(self, record: Record) -> Record:
        return record


@configurable(category="op", group="sh-test")
class ShRaises:
    """Raises one of two outcomes."""

    flags = ("bright", "dark")

    def __call__(self, record: Record) -> Record:
        return {**record, "bright": True}


@configurable(category="op", group="sh-test")
class ShGated:
    """Runs where its outcome was raised.

    Args:
        requires: The outcome it hangs off.
    """

    def __init__(self, requires: str = "") -> None:
        self.requires = requires

    def __call__(self, record: Record) -> Record:
        return record


@configurable(category="op", group="sh-test")
class ShEveryMask:
    """Works on every ``Mask`` the record holds."""

    consumes: Mapping[str, str] = {}
    produces: Mapping[str, str] = {}

    def match_entries(self, available: Mapping[str, str]) -> EntryMatch:
        masks = [entry for entry, kind in available.items() if kind == "Mask"]
        return EntryMatch({mask: mask for mask in masks}, {}, writes=dict.fromkeys(masks, "Mask"))

    def __call__(self, record: Record) -> Record:
        return record


def _open(tmp_path: Path, text: str) -> Graph:
    path = tmp_path / "graph.yaml"
    path.write_text(text)
    return Graph.open(path)


def _wires(doc: Graph, kind: str) -> List[Tuple[str, str, str, str]]:
    return [(w.source, w.source_socket, w.target, w.target_socket) for w in doc.model.wires if w.kind == kind]


class TestAListOfStepsSeveralStreamsShare:
    def test_every_stream_is_wired_to_every_step_and_nothing_is_a_problem(self, tmp_path: Path) -> None:
        doc = _open(tmp_path, SHARED_TEXT)
        assert doc.check() == []
        assert _wires(doc, "list") == [
            (f"prepare[{index}]", "op", stream, f"ops[{index}]")
            for stream in ("train_set", "val_set")
            for index in range(2)
        ]
        assert [socket.name for socket in doc.model.node("val_set").inputs] == ["source", "ops[0]", "ops[1]"]

    def test_the_steps_are_one_chain_drawn_once(self, tmp_path: Path) -> None:
        doc = _open(tmp_path, SHARED_TEXT)
        assert _wires(doc, "record") == [("prepare[0]", "record", "prepare[1]", "record")]
        assert sorted(_wires(doc, "entry")) == [
            ("prepare[0]", "mask", "prepare[1]", "mask"),
            ("train_set.source", "picture", "prepare[0]", "picture"),
            ("val_set.source", "picture", "prepare[0]", "picture"),
        ]

    def test_a_chain_that_does_not_hold_is_said_at_its_own_step(self, tmp_path: Path) -> None:
        count = f"  - !class:{MOD}.ShCountMask {{}}\n"
        doc = _open(tmp_path, SHARED_TEXT.replace(count, f"  - !class:{MOD}.ShReadsCells {{}}\n" + count))
        problems = doc.check()
        assert len(problems) == 2 and all("'cells'" in problem.message for problem in problems)  # one per Stream
        assert {problem.loc for problem in problems} == {doc.model.node("prepare[1]").loc}

    def test_a_list_that_is_not_there_is_still_a_problem(self, tmp_path: Path) -> None:
        doc = _open(tmp_path, SHARED_TEXT.replace("!ref:prepare", "!ref:elsewhere"))
        assert "!ref:elsewhere names no node and no top-level value" in doc.check()[0].message


class TestASlotNamedLikeAnEngineSlot:
    def test_it_takes_the_card_its_annotation_names(self, tmp_path: Path) -> None:
        doc = _open(tmp_path, f"pictures: !class:{MOD}.ShPictures\n  source: !class:{MOD}.ShTransmitter {{}}\n")
        assert doc.check() == []
        assert _wires(doc, "ref") == [("pictures.source", "object", "pictures", "source")]
        socket = doc.model.node("pictures").input("source")
        assert socket is not None and socket.type == "object"

    def test_a_streams_source_is_still_a_source(self, tmp_path: Path) -> None:
        socket = _open(tmp_path, SHARED_TEXT).model.node("train_set").input("source")
        assert socket is not None and socket.type == "Source"


class TestALibrarysStep:
    def test_a_stream_holding_one_opens_and_draws_it_as_a_step(self, tmp_path: Path) -> None:
        pytest.importorskip("albumentations")
        doc = _open(
            tmp_path,
            "stream: !class:recordstream.core.stream.Stream\n  ops:\n"
            f"    - !class:{MOD}.ShMakeMask {{}}\n    - !class:albumentations.HorizontalFlip {{p: 1.0}}\n",
        )
        assert doc.model.problems == [] and doc.model.node("stream.ops[1]").kind == "op"
        assert ("stream.ops[0]", "record", "stream.ops[1]", "record") in _wires(doc, "record")

    def test_a_member_that_is_no_step_is_a_problem_and_the_graph_opens(self, tmp_path: Path) -> None:
        doc = _open(
            tmp_path, f"stream: !class:recordstream.core.stream.Stream\n  ops:\n    - !class:{MOD}.ShTransmitter {{}}\n"
        )
        assert "the types do not meet" in doc.model.problems[0].message


class TestAnOutcomeOfASubgraph:
    TEXT = f"""\
flow:
  choose:
    op: !class:recordstream.flow.subgraph.Subgraph
      steps:
        judge: {{op: !class:{MOD}.ShRaises {{}}}}
        lit: {{op: !class:{MOD}.ShGated {{requires: bright}}}}
  after:
    op: !class:{MOD}.ShGated {{requires: GATE}}
"""

    def _outcomes(self, doc: Graph) -> List[str]:
        return [socket.name for socket in doc.model.node("choose").outputs if socket.name in ("bright", "dark")]

    def test_one_its_own_steps_answer_is_not_on_the_card(self, tmp_path: Path) -> None:
        doc = _open(tmp_path, self.TEXT.replace("GATE", "dark"))
        assert self._outcomes(doc) == ["dark"] and doc.check() == []
        assert _wires(doc, "gate") == [("choose", "dark", "after", "record")]

    def test_one_a_step_outside_is_gated_on_too_is(self, tmp_path: Path) -> None:
        doc = _open(tmp_path, self.TEXT.replace("GATE", "bright"))
        assert self._outcomes(doc) == ["dark", "bright"]
        assert _wires(doc, "gate") == [("choose", "bright", "after", "record")]


class TestAStepsEntries:
    def test_an_array_it_writes_is_no_source(self, tmp_path: Path) -> None:
        outputs = {socket.name: socket.type for socket in _open(tmp_path, SHARED_TEXT).model.node("prepare[1]").outputs}
        assert (outputs["counted"], outputs["cells"]) == ("integer", "object")

    def test_one_that_picks_them_itself_shows_the_ones_it_finds(self, tmp_path: Path) -> None:
        text = f"flow:\n  mask: {{op: !class:{MOD}.ShMakeMask {{}}}}\n  every: {{op: !class:{MOD}.ShEveryMask {{}}}}\n"
        doc = _open(tmp_path, text)
        every = doc.model.node("every")
        assert [s.entry for s in every.inputs if s.entry] == ["mask"] == [s.entry for s in every.outputs if s.entry]
        assert ("mask", "mask", "every", "mask") in _wires(doc, "entry") and every.note == ""

    def test_one_that_finds_none_says_the_run_shows_them(self, tmp_path: Path) -> None:
        doc = _open(tmp_path, f"flow:\n  every: {{op: !class:{MOD}.ShEveryMask {{}}}}\n")
        assert "the run shows which it read" in doc.model.node("every").note
