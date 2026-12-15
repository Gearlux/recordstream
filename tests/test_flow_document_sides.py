"""The two cards of a contract written as ``takes`` / ``gives`` (`recordstream.flow.side_cards`): what a graph takes
from the app and what it gives back, drawn from the blocks, and the wires into the ``gives`` card saved as the names
the blocks hold. A contract written as the maps is drawn as before (`tests/test_flow_document_contract.py`)."""

from pathlib import Path
from typing import Any, List, Set, Tuple

import numpy as np
import pytest
from confluid import configurable

from recordstream import Image, Label, Record
from recordstream.flow.document import HOST, WIRE_FROM_THE_HOST, Graph, Node, Row
from recordstream.flow.settings import load_graph
from recordstream.ops.contract import contract_of

CONTRACT = "!class:recordstream.ops.contract.GraphContract"
STREAM = "!class:recordstream.core.stream.Stream"
HERE = f"!class:{__name__}"


@configurable(category="source")
class Pictures:
    """Two pictures with a class, from a folder."""

    produces = {"image": "Image", "class": "Label"}

    def __init__(self, root: str = "") -> None:
        self.root = root

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Record:
        return {"image": Image(np.zeros((4, 4, 3), dtype=np.uint8)), "class": Label(value=index)}


@configurable(category="op")
class Scores:
    """Scores an image."""

    consumes = {"image": "Image"}
    produces = {"score": "float", "outlier": "bool"}

    def __init__(self, method: str = "iforest", share: float = 0.1, batch_size: int = 1) -> None:
        self.method, self.share, self.batch_size = method, share, batch_size

    def __call__(self, record: Record) -> Record:
        return {**record, "score": self.share, "outlier": False}


@configurable(category="op")
class Window:
    """Reads the drawn box."""

    consumes = {"image": "Image"}
    produces = {"found": "object"}

    def __init__(self, top: float = 0.0, bottom: float = 0.0) -> None:
        self.top, self.bottom = top, bottom

    def __call__(self, record: Record) -> Record:
        return {**record, "found": {"label": "cat"}}


SCORES = f"""batch_size: 8
# the pictures come from the app
stream: {STREAM}
  ops:
    - {HERE}.Scores {{batch_size: !ref:batch_size }}
contract: {CONTRACT}
  name: scores
  takes:
    dataset: {{parts: [train], record: {{image: Image}}}}
    methods:
      outliers: {{pick: Scores.method, parameters: [Scores.share]}}
    parameters: [batch_size]
  gives:
    dataset:
      from: stream  # what the app reads
      record:
        outlier: bool
        rating: {{type: float, from: score}}
        note: Optional[Any]
"""


def _graph(folder: Path, text: str) -> Graph:
    path = folder / "graph.yaml"
    path.write_text(text)
    return Graph.open(path)


def _clean(folder: Path, text: str) -> Graph:
    graph = _graph(folder, text)
    assert graph.check() == []
    return graph


def _cards(graph: Graph) -> Tuple[Node, Node]:
    return graph.model.node(HOST), graph.model.node("contract")


def _wires(graph: Graph, end: str) -> Set[Tuple[str, str, str, str, str]]:
    return {
        (w.source, w.source_socket, w.target, w.target_socket, w.kind)
        for level in graph.model.levels()
        for w in level.wires
        if end in (w.source, w.target)
    }


def _messages(graph: Graph) -> List[str]:
    return [problem.message for problem in graph.check()]


class TestWhatIsDrawn:
    def test_the_takes_card_lists_the_dataset_its_entries_and_what_a_person_sets(self, tmp_path: Path) -> None:
        takes, _gives = _cards(_clean(tmp_path, SCORES))
        assert takes.side == "takes"
        assert [(one.section, one.name, one.type) for one in takes.outputs] == [
            ("dataset · train", "records", "Stream"),
            ("dataset · train", "image", "Image"),
        ]
        assert takes.rows == [
            Row("method", "method · outliers", "stream.ops[0]", "method"),
            Row("share", "method · outliers", "stream.ops[0]", "share"),
            Row("batch_size", "parameters", "", "batch_size", 8, {"type": "integer"}),
        ]

    def test_the_gives_card_lists_the_dataset_and_its_entries(self, tmp_path: Path) -> None:
        _takes, gives = _cards(_clean(tmp_path, SCORES))
        assert (gives.side, gives.kind) == ("gives", "contract")
        assert [(one.section, one.name, one.type, one.required, one.optional) for one in gives.inputs] == [
            ("dataset", "stream", "Stream", True, False),
            ("dataset", "outlier", "boolean", False, False),
            ("dataset", "rating", "number", False, False),
            ("dataset", "note", "*", False, True),
        ]

    def test_the_wires_come_from_the_names(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES)
        assert _wires(graph, "contract") == {
            ("stream", "stream", "contract", "stream", "delivered"),
            ("stream.ops[0]", "outlier", "contract", "outlier", "entry"),
            ("stream.ops[0]", "score", "contract", "rating", "delivered"),
        }
        assert _wires(graph, HOST) == {
            (HOST, "records", "stream", "source", "host"),
            (HOST, "image", "stream.ops[0]", "image", "entry"),
        }

    def test_a_pane_takes_the_open_record_and_the_drawn_box(self, tmp_path: Path) -> None:
        graph = _clean(
            tmp_path,
            f"flow:\n  window:\n    op: {HERE}.Window {{}}\noutputs: window\ncontract: {CONTRACT}\n  name: pane\n"
            "  takes: {record: {image: Image}, selection: {y: [top, bottom]}}\n"
            "  gives: {plot: found, label: found.label, boxes: {seen: 'Optional[Boxes]'}}\n",
        )
        takes, gives = _cards(graph)
        assert [(one.section, one.name) for one in takes.outputs] == [("record", "image"), ("selection", "y")]
        assert [(one.section, one.name, one.optional) for one in gives.inputs] == [
            ("plot", "found", False),
            ("label", "found.label", False),
            ("boxes", "seen", True),
        ]
        assert _wires(graph, HOST) == {
            (HOST, "image", "window", "image", "entry"),
            (HOST, "y", "window", "top", "host"),
            (HOST, "y", "window", "bottom", "host"),
        }
        assert _wires(graph, "contract") == {
            ("window", "found", "contract", "found", "entry"),
            ("window", "found", "contract", "found.label", "entry"),
        }

    def test_a_training_takes_a_folder_and_gives_a_model_and_metrics(self, tmp_path: Path) -> None:
        graph = _clean(
            tmp_path,
            f"folder: /data\nsource: {HERE}.Pictures {{root: !ref:folder }}\nmodel: {HERE}.Scores {{}}\n"
            f"contract: {CONTRACT}\n  name: training\n"
            "  takes: {dataset: {to: folder, parts: [train, val], record: {image: Image}}, model: model}\n"
            "  gives: {model: checkpoints/model.safetensors, metrics: [val/map_50]}\n",
        )
        takes, gives = _cards(graph)
        assert [(one.section, one.name) for one in takes.outputs] == [
            ("dataset · train, val", "folder"),
            ("dataset · train, val", "image"),
        ]
        assert takes.rows == [Row("model", "model")]
        assert gives.rows == [Row("checkpoints/model.safetensors", "model"), Row("val/map_50", "metrics")]
        assert (HOST, "folder", "source", "root", "host") in _wires(graph, HOST)

    def test_several_datasets_are_named_apart(self, tmp_path: Path) -> None:
        graph = _graph(
            tmp_path,
            SCORES.replace(
                "    dataset: {parts: [train], record: {image: Image}}\n",
                "    datasets: {left: {record: {image: Image}}, right: {record: {image: Image}}}\n",
            ),
        )
        takes, _gives = _cards(graph)
        assert [(one.section, one.name, one.entry) for one in takes.outputs] == [
            ("dataset left", "left", ""),
            ("dataset left", "left.image", ""),
            ("dataset right", "right", ""),
            ("dataset right", "right.image", ""),
        ]


class TestWhatIsWrong:
    def test_a_name_that_is_nothing_of_the_graph_is_one_problem(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, SCORES.replace("from: stream ", "from: strem "))
        assert [one for one in _messages(graph) if "strem" in one] == _messages(graph)
        assert len(_messages(graph)) == 1

    def test_a_value_where_an_object_belongs(self, tmp_path: Path) -> None:
        messages = _messages(_graph(tmp_path, SCORES.replace("from: stream ", "from: batch_size ")))
        assert any("is a value and no object of the graph" in one for one in messages)

    def test_a_block_that_cannot_be_read_is_one_located_problem(self, tmp_path: Path) -> None:
        graph = _graph(tmp_path, SCORES.replace("outlier: bool", "outlier: "))
        messages = _messages(graph)
        assert len(messages) == 1
        assert "write its type" in messages[0] and "graph.yaml:" in messages[0]

    def test_a_type_nothing_registered(self, tmp_path: Path) -> None:
        messages = _messages(_graph(tmp_path, SCORES.replace("outlier: bool", "outlier: Bolean")))
        assert any("'Bolean', which is neither" in one for one in messages)


class TestAWireIntoTheGivesCard:
    def test_an_entry_is_read_from_another_key(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES)
        graph.add_wire("stream.ops[0]", "score", "contract", "note")
        assert "        note: {type: 'Optional[Any]', from: score}\n" in graph.text
        assert ("stream.ops[0]", "score", "contract", "note", "delivered") in _wires(graph, "contract")

    def test_removing_it_leaves_the_type(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES)
        graph.remove_wires([("stream.ops[0]", "score", "contract", "rating")])
        assert "        rating: float\n" in graph.text

    def test_wiring_the_entry_of_its_own_name_writes_the_type_alone(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES.replace("outlier: bool", "outlier: {type: Any, from: score}"))
        graph.add_wire("stream.ops[0]", "outlier", "contract", "outlier")
        assert "        outlier: Any\n" in graph.text

    def test_the_stream_is_taken_out_and_wired_again(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES)
        graph.remove_wires([("stream", "stream", "contract", "stream")])
        assert "from: stream" not in graph.text
        assert [one.split(" at ")[0] for one in _messages(graph)] == [
            "contract.stream (Stream) is required and nothing is wired into it"
        ]
        graph.add_wire("stream", "stream", "contract", "stream")
        assert "    dataset:\n      from: stream\n      record:\n" in graph.text
        assert graph.check() == []

    @pytest.mark.parametrize("dataset", ["{from: stream}", "{record: {score: float}, from: stream}"])
    def test_in_one_line(self, tmp_path: Path, dataset: str) -> None:
        head = SCORES[: SCORES.index("    dataset:\n      from")]
        graph = _clean(tmp_path, f"{head}    dataset: {dataset}\n")
        graph.remove_wires([("stream", "stream", "contract", "stream")])
        graph.add_wire("stream", "stream", "contract", "stream")
        assert graph.check() == []

    def test_a_sink_and_class_names(self, tmp_path: Path) -> None:
        text = SCORES + "    sink:\n    classes: {from: pictures}\n"
        sink = f"pictures: {HERE}.Pictures {{}}\nstore: !class:recordstream.storage.directory.DirectorySink {{}}\n"
        graph = _graph(tmp_path, text.replace("# the pictures", f"{sink}# the pictures"))
        graph.add_wire("store", "sink", "contract", "sink")
        assert "    sink: store\n" in graph.text
        graph.remove_wires([("store", "sink", "contract", "sink")])
        assert "    sink: \n" in graph.text
        assert [one.split(" (")[0] for one in _messages(graph) if "required" in one] == ["contract.sink"]

    def test_the_hosts_wires_cannot_be_removed(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES)
        with pytest.raises(ValueError, match=WIRE_FROM_THE_HOST.split("—")[0]):
            graph.remove_wires([(HOST, "records", "stream", "source")])
        with pytest.raises(ValueError, match="under its own name"):
            graph.remove_wires([("stream.ops[0]", "outlier", "contract", "outlier")])

    def test_what_is_saved_is_what_the_app_reads(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES)
        graph.add_wire("stream.ops[0]", "score", "contract", "note")
        graph.write()
        contract = contract_of(load_graph(graph.path))
        assert contract.wired_entries() == {"rating": "score", "note": "score"}


class TestNamesFollowTheCards:
    def test_a_renamed_stream(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES)
        graph.rename_node("stream", "images")
        assert "from: images  # what the app reads" in graph.text
        assert graph.check() == []

    def test_a_renamed_step_and_an_entry_of_its_name(self, tmp_path: Path) -> None:
        text = SCORES.replace(f"    - {HERE}.Scores {{batch_size: !ref:batch_size }}", "    - !ref:score ")
        text = text.replace("stream: ", f"score: {HERE}.Scores {{batch_size: !ref:batch_size }}\nstream: ", 1)
        graph = _clean(tmp_path, text.replace("Scores.method", "score.method").replace("Scores.share", "score.share"))
        graph.rename_node("score", "judge")
        assert "{pick: judge.method, parameters: [judge.share]}" in graph.text
        assert "rating: {type: float, from: score}" in graph.text
        assert graph.check() == []

    def test_a_removed_stream_leaves_the_card_unwired(self, tmp_path: Path) -> None:
        pictures = f"pictures: {STREAM} {{source: {HERE}.Pictures {{}}}}\n"
        text = SCORES.replace("batch_size: 8\n", f"batch_size: 8\n{pictures}").replace(
            "from: stream ", "from: pictures "
        )
        text = text.replace("        outlier: bool\n        rating: {type: float, from: score}\n", "")
        graph = _clean(tmp_path, text)
        graph.remove_step("pictures")
        assert "from: pictures" not in graph.text
        assert [one.split(" (")[0] for one in _messages(graph)] == ["contract.stream"]


class TestASettingAtTheTopOfTheGraph:
    def test_it_is_set_by_its_key(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES)
        graph.set_settings({"batch_size": 4})
        assert graph.setting_values() == {"Scores.method": "iforest", "Scores.share": 0.1, "batch_size": 4}
        takes, _gives = _cards(graph)
        assert takes.rows[-1].value == 4
        assert graph.model.node("stream.ops[0]").params["batch_size"].value == 4

    def test_it_is_set_as_the_takes_card_names_it(self, tmp_path: Path) -> None:
        graph = _clean(tmp_path, SCORES)
        graph.set_param("", "batch_size", 2)
        graph.write()
        assert "batch_size: 2" in (tmp_path / "graph.settings.yaml").read_text()
        assert _value(load_graph(graph.path)) == 2
        with pytest.raises(ValueError, match="takes no setting 'depth'"):
            graph.set_param("", "depth", 2)

    def test_the_card_that_reads_it_says_where_to_set_it(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="set batch_size on the takes card"):
            _clean(tmp_path, SCORES).set_param("stream.ops[0]", "batch_size", 2)


def _value(document: Any) -> Any:  # a built graph, and the plain value at its top
    return document["batch_size"]
