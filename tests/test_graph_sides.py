"""A contract written as two blocks: what a graph TAKES from the app and what it GIVES back (`recordstream.sides`).

The blocks are read once, where the contract is built, and the maps every reader asks (`inputs`, `outputs`,
`records`, …) are worked out from them, so a contract reads the same whichever way it is written. The blocks point at
the graph's objects by name. Measured 2026-12-15, pinned in `TestNoKeyOfABlockReachesAnObject`: with a `!ref:` inside
`gives`, confluid pushed the block's own `model` and `plot` into the object it named.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import confluid
import numpy as np
import pytest
import yaml
from confluid import configurable, load

from recordstream import Image, Label, Record, Stream
from recordstream.flow.box import BoxError, BoxFill, Growth, Pane, box_fill
from recordstream.flow.session import set_setting
from recordstream.flow.settings import SettingsError, declared, load_graph
from recordstream.ops.contract import ContractError, GraphContract, RecordContract, contract_in, contract_of
from recordstream.parts import PartError, part_records
from recordstream.sides import Method, axis_words, read_given, read_taken, register_axis, sides_lines, sides_of
from recordstream.views import ImageView, _plot_reads

CONTRACT = "!class:recordstream.ops.contract.GraphContract"
STREAM = "!class:recordstream.core.stream.Stream"


def _records() -> List[Record]:
    return [{"image": Image(np.zeros((4, 4, 3), dtype=np.uint8)), "class": Label(value=one)} for one in (1, 0)]


@configurable
class Scores:
    """A step with a method and a share, and the names the blocks use for settings of its own."""

    def __init__(self, method: str = "iforest", share: float = 0.1, model: str = "own", plot: str = "own") -> None:
        self.method, self.share, self.model, self.plot = method, share, model, plot

    def __call__(self, record: Record) -> Record:
        return {**record, "score": self.share, "outlier": self.share > 0.5}


@configurable
class Window:
    """A step that reads the drawn box."""

    def __init__(self, top: float = 0.0, bottom: float = 0.0, left: float = 0.0, right: float = 0.0) -> None:
        self.top, self.bottom, self.left, self.right = top, bottom, left, right

    def __call__(self, record: Record) -> Record:
        named = "wide" if self.right - self.left > 10.9 else ""
        return {**record, "found": {"label": named, "refused": ""}}


def _scores_graph(folder: Path, contract: str, body: str = "") -> Path:
    graph = folder / "scores.yaml"
    graph.write_text(
        f"batch_size: 8\nscores: !class:{__name__}.Scores {{}}\n{body}"
        f"stream: {STREAM}\n  ops:\n    - !ref:scores\ncontract: {CONTRACT}\n{contract}"
    )
    return graph


class TestTheMapsAreWorkedOut:
    def test_a_training_takes_a_dataset_a_model_and_parameters(self) -> None:
        contract = GraphContract(
            name="fcos",
            takes={
                "dataset": {
                    "to": "dataset_dir",
                    "parts": ["train", "val"],
                    "record": {"image": "Image", "target": "Boxes"},
                },
                "model": "runnable.model",
                "parameters": ["batch_size"],
            },
            gives={"model": "checkpoints/model.safetensors", "metrics": ["val/map_50"]},
        )
        contract.check_declaration()
        dataset = contract.taken.datasets["records"]
        assert (dataset.to, dataset.parts) == ("dataset_dir", ("train", "val"))
        assert dataset.record.types == {"image": "Image", "target": "Boxes"}
        assert contract.inputs == {"records": "Stream"}
        assert (contract.outputs, contract.records) == ({}, {})
        assert (contract.given.model, contract.given.metrics) == ("checkpoints/model.safetensors", ("val/map_50",))

    def test_a_dataset_says_what_reads_its_folder_and_what_such_a_folder_is_called(self) -> None:
        said = {"to": "dataset_dir", "read_by": "my_package.BoxFolder", "written_as": "a folder of boxes"}
        dataset = GraphContract(name="boxes", takes={"dataset": said}).taken.datasets["records"]
        assert (dataset.read_by, dataset.written_as) == (("my_package.BoxFolder",), "a folder of boxes")
        several = GraphContract(name="boxes", takes={"dataset": {"read_by": ["a.B", "c.D"]}})
        assert several.taken.datasets["records"].read_by == ("a.B", "c.D")

    def test_a_dataset_given_back_is_the_stream_and_its_entries(self) -> None:
        contract = GraphContract(
            gives={
                "dataset": {
                    "from": "stream",
                    "record": {
                        "outlier": "bool",
                        "projection": "Optional[Any]",
                        "target": {"type": "Label", "from": "class"},
                    },
                }
            }
        )
        assert contract.outputs == {"stream": "Stream"}
        assert contract.records == {"outlier": "bool", "target": "Label"}
        assert contract.optional_records == {"projection": "*"}
        assert contract.wired_entries() == {"target": "class"}

    def test_a_dataset_nothing_is_wired_into_is_what_the_graph_is_missing(self) -> None:
        contract = GraphContract(name="scores", gives={"dataset": {"record": {"outlier": "bool"}}})
        contract.check_declaration()
        assert contract.bound({}).missing() == ["stream"]
        with pytest.raises(ContractError, match="'stream' is not delivered"):
            contract.check()

    def test_a_pane_takes_the_open_record_and_gives_a_plot_a_label_and_boxes(self) -> None:
        contract = GraphContract(
            takes={"record": {"input": "Image", "annotations": "Boxes"}, "selection": {"y": ["top", "bottom"]}},
            gives={"plot": "psd", "label": "psd.label", "boxes": {"found": "Optional[Boxes]"}},
        )
        contract.check_declaration()
        assert contract.inputs == {"input": "Image", "annotations": "Boxes"}
        assert (contract.outputs, contract.optional) == ({}, {"found": "Boxes"})
        assert contract.records == {"psd": "*"}
        assert contract.given.label == "psd.label"

    def test_a_graph_may_take_several_datasets_and_other_values_by_name(self) -> None:
        both = GraphContract(takes={"datasets": {"candidate": {}, "reference": {}}, "values": {"files": "List[str]"}})
        both.check_declaration()
        assert both.inputs == {"candidate": "Stream", "reference": "Stream", "files": "List[str]"}

    def test_the_settings_are_the_methods_then_the_parameters(self) -> None:
        taken = read_taken({"methods": {"a": {"pick": "S.method", "parameters": ["S.share"]}}, "parameters": ["n"]})
        assert taken.methods == {"a": Method("S.method", ("S.share",))}
        assert taken.settings == ("S.method", "S.share", "n")

    def test_the_view_is_one_the_app_can_do_without_and_class_names_are_not(self) -> None:
        contract = GraphContract(gives={"view": "drawing", "classes": ["cat", "dog"], "sink": "kept"})
        assert contract.outputs == {"sink": "Sink", "classes": "List[str]"}
        assert contract.optional == {"view": "View"}
        assert contract.class_names == ["cat", "dog"]
        assert GraphContract(gives={"classes": {"type": "Optional[List[str]]"}}).optional == {"classes": "List[str]"}

    def test_a_contract_written_as_maps_is_as_it_was(self) -> None:
        contract = GraphContract(outputs={"stream": "Stream"}, records={"image": "Image"})
        assert not contract.two_sided
        assert contract.outputs == {"stream": "Stream"}
        assert contract_in({"contract": contract}) is contract


class TestWhatIsRefusedWhereItIsRead:
    @pytest.mark.parametrize(
        ("takes", "gives", "words"),
        [
            ({"data": {}}, None, "takes has no 'data' — it may say: dataset, datasets"),
            (
                {"dataset": {"folder": "x"}},
                None,
                "takes: dataset has no 'folder' — it may say: record, parts, to, read_by, written_as",
            ),
            ({"dataset": {}, "datasets": {}}, None, "both dataset and datasets"),
            ({"record": {"input": "*"}}, None, "any type is written Any"),
            ({"record": {"input": None}}, None, "takes: record: input is None"),
            ({"record": ["input"]}, None, "it is a block of names"),
            ({"methods": {"map": {"parameters": []}}}, None, "methods: map: pick is None"),
            ({"parameters": "batch_size"}, None, r"write a list, like \[batch_size\]"),
            ({"selection": {"grow": {"step": 0.1, "max": 1}}}, None, "names no axis"),
            ({"selection": {"y": ["top"]}}, None, "the two parameters its low and its high edge"),
            ({"selection": {"y": ["a", "b"], "grow": {"step": -1, "max": 1}}}, None, "grow: step is -1"),
            ({"record": {"x": "Image"}, "values": {"x": "str"}}, None, "names 'x' twice"),
            (None, {"dataset": {"from": ""}}, "gives: dataset: from is ''"),
            (None, {"dataset": {"from": "s"}, "plot": "psd"}, "both dataset and plot"),
            (None, {"sink": {"type": "View"}}, "gives: sink is a View — a graph's sink is a Sink"),
            (None, {"record": {"a": "Boxes"}, "boxes": {"a": "Boxes"}}, "as an entry and as boxes"),
        ],
    )
    def test_in_words(self, takes: Optional[Dict[str, Any]], gives: Optional[Dict[str, Any]], words: str) -> None:
        with pytest.raises(ContractError, match=words):
            GraphContract(name="g", takes=takes, gives=gives)

    def test_a_type_nobody_registered(self) -> None:
        contract = GraphContract(name="g", takes={"dataset": {"record": {"input": "Imag"}}})
        with pytest.raises(ContractError, match="g: takes 'input' of type 'Imag'"):
            contract.check_declaration()

    def test_maps_that_say_something_else_beside_the_blocks(self) -> None:
        with pytest.raises(ContractError, match="outputs is written beside takes and gives"):
            GraphContract(gives={"sink": "kept"}, outputs={"stream": "Stream"})


class TestAContractIsFoundInItsDocument:
    BLOCKS = "  gives:\n    dataset:\n      from: stream\n      record: {outlier: bool}\n"

    def test_its_names_are_looked_up(self, tmp_path: Path) -> None:
        built = load(_scores_graph(tmp_path, self.BLOCKS))
        contract = contract_of(built, "scores")
        assert contract.delivered["stream"] is built["stream"]
        assert built["contract"].delivered == {}, "the document's own object is left as it is"

    def test_a_host_feeds_its_records_and_gets_the_entries_back(self, tmp_path: Path) -> None:
        contract = contract_of(load(_scores_graph(tmp_path, self.BLOCKS)))
        fed = contract.with_stream(Stream(source=_records(), ops=contract.delivered["stream"].ops))
        assert [record["outlier"] for record in fed.stream()] == [False, False]
        assert contract.delivered["stream"].source is None

    def test_a_name_the_graph_does_not_hold(self, tmp_path: Path) -> None:
        graph = _scores_graph(tmp_path, "  name: g\n  gives: {dataset: {from: strem}}\n")
        words = r"g: gives stream is read from 'strem', which is nothing .* \(it holds: batch_size, scores, stream\)"
        with pytest.raises(ContractError, match=words):
            contract_of(load(graph))

    def test_a_dataset_put_where_the_graph_has_nothing(self, tmp_path: Path) -> None:
        with pytest.raises(ContractError, match="put in 'dataset_dir', which is nothing"):
            contract_of(load(_scores_graph(tmp_path, "  takes: {dataset: {to: dataset_dir}}\n")))

    def test_none_and_several(self) -> None:
        assert contract_in({"a": 1}) is None
        with pytest.raises(ContractError, match="g: the graph has no GraphContract"):
            contract_of({"a": 1}, "g")
        with pytest.raises(ContractError, match="g: the graph has 2 contracts"):
            contract_of({"a": GraphContract(), "b": GraphContract()}, "g")

    def test_one_looked_up_may_be_handed_on_without_its_graph(self, tmp_path: Path) -> None:
        contract = contract_of(load(_scores_graph(tmp_path, self.BLOCKS)))
        assert contract_of(contract) is contract
        with pytest.raises(ContractError, match="nothing at the top of the graph"):
            contract_of(GraphContract(name="g", gives={"dataset": {"from": "stream"}}))

    def test_one_whose_names_were_not_looked_up_says_so(self) -> None:
        with pytest.raises(ContractError, match=r"'stream', which was not looked up .* contract_of\(document\)"):
            GraphContract(gives={"dataset": {"from": "stream"}}).check()

    def test_the_view_the_class_names_and_the_sink_are_named_too(self) -> None:
        view = ImageView()
        contract = GraphContract(gives={"view": "drawing"})
        assert contract_of({"drawing": view, "contract": contract}).delivered["view"] is view


class TestNoKeyOfABlockReachesAnObject:
    GIVES = "  gives:\n    plot: psd\n    model: weights.bin\n"

    @pytest.mark.parametrize("first", [True, False])
    def test_wherever_the_contract_stands(self, tmp_path: Path, first: bool) -> None:
        contract, scores = f"contract: {CONTRACT}\n{self.GIVES}", f"scores: !class:{__name__}.Scores {{}}\n"
        graph = tmp_path / "g.yaml"
        graph.write_text(contract + scores if first else scores + contract)
        built = load(graph)
        assert (built["scores"].plot, built["scores"].model) == ("own", "own")

    def test_nor_does_a_key_at_the_top_of_the_graph_reach_the_contract(self, tmp_path: Path) -> None:
        graph = tmp_path / "g.yaml"
        graph.write_text(f"outputs: verdict\nrecords: 3\ncontract: {CONTRACT}\n  gives: {{plot: psd}}\n")
        contract = load(graph)["contract"]
        assert (contract.outputs, contract.records) == ({}, {"psd": "*"})

    def test_why_a_reference_would(self, tmp_path: Path) -> None:
        graph = tmp_path / "g.yaml"
        graph.write_text(
            f"contract: {CONTRACT}\n  delivered:\n    plot: psd\n    stream: !ref:scores\n"
            f"scores: !class:{__name__}.Scores {{}}\n"
        )
        assert load(graph)["scores"].plot == "psd", "confluid hands a block's keys to an object held inside it"


class TestADumpedContractLoadsBack:
    def test_it_says_the_same(self) -> None:
        contract = GraphContract(
            name="g",
            takes={"record": {"input": "Image"}, "parameters": ["n"]},
            gives={"record": {"psd": "Any", "more": "Optional[Any]"}},
        )
        back = load(confluid.dump({"contract": contract}, qualified=True))["contract"]
        assert (back.taken, back.given) == (contract.taken, contract.given)
        assert (back.inputs, back.records, back.optional_records) == ({"input": "Image"}, {"psd": "*"}, {"more": "*"})


class TestAPlainTypeOfARecordEntry:
    @pytest.mark.parametrize(
        ("type_name", "fits", "does_not"),
        [("bool", np.bool_(True), 1), ("float", np.float32(0.5), True), ("int", np.int64(3), 0.5), ("str", "a", 1)],
    )
    def test_is_checked(self, type_name: str, fits: Any, does_not: Any) -> None:
        contract = RecordContract({"entry": type_name}, name="g")
        assert contract({"entry": fits}) == {"entry": fits}
        with pytest.raises(ContractError, match=f"expected {type_name}"):
            contract({"entry": does_not})

    def test_an_optional_one_is_checked_when_it_is_there(self) -> None:
        given = {"dataset": {"from": "s", "record": {"outlier": "Optional[bool]"}}}
        contract = GraphContract(gives=given)
        good: List[Record] = [{"outlier": True}, {}]
        assert list(contract.with_stream(Stream(source=good)).stream()) == good
        with pytest.raises(ContractError, match="'outlier' is a int, expected bool"):
            list(contract.with_stream(Stream(source=[{"outlier": 3}])).stream())


class TestTheSettingsAreWhatItTakes:
    TAKES = (
        "  takes:\n    model: Scores.model\n"
        "    methods: {outliers: {pick: Scores.method, parameters: [scores.share]}}\n    parameters: [batch_size]\n"
    )

    def test_in_the_order_a_form_shows_them(self, tmp_path: Path) -> None:
        found = declared(_scores_graph(tmp_path, self.TAKES))
        assert found.problems == ()
        assert [(field.node, field.key) for field in found.fields] == [
            ("scores", "scores.model"),
            ("scores", "scores.method"),
            ("scores", "scores.share"),
            ("", "batch_size"),
        ]

    def test_one_is_set_in_the_graphs_settings_file(self, tmp_path: Path) -> None:
        graph = _scores_graph(tmp_path, self.TAKES)
        set_setting(graph, "scores.share", 0.9)
        set_setting(graph, "batch_size", 32)
        built = load_graph(graph)
        assert (built["scores"].share, built["batch_size"]) == (0.9, 32)
        with pytest.raises(SettingsError, match="scores.plot is not a setting"):
            set_setting(graph, "scores.plot", "x")

    def test_a_model_that_is_an_object_is_no_field_and_no_problem(self, tmp_path: Path) -> None:
        for model in ("scores", "stream.source"):
            found = declared(_scores_graph(tmp_path, f"  takes: {{model: {model}}}\n"))
            assert (found.fields, found.problems) == ((), ()), model

    def test_what_names_nothing_is_a_problem_at_its_place(self, tmp_path: Path) -> None:
        graph = _scores_graph(tmp_path, "  takes:\n    parameters: [Scores.shre, Score.share, size, scores]\n")
        messages = [message for message, _loc in declared(graph).problems]
        assert "the parameter Scores.shre names no parameter of Scores" in messages[0]
        assert messages[0].startswith(f"{graph}:8:18")
        assert "the parameter Score.share names no node of this graph" in messages[1]
        assert "the parameter size is nothing at the top of this graph" in messages[2]
        assert "the parameter scores is an object of this graph, not a value" in messages[3]

    def test_a_top_value_named_like_a_nodes_setting_is_a_problem(self, tmp_path: Path) -> None:
        graph = _scores_graph(tmp_path, "  takes:\n    parameters: [share, Scores.share]\n", "share: 0.2\n")
        found = declared(graph)
        assert [field.key for field in found.fields] == ["scores.share"]
        assert "a line share: could mean either" in found.problems[0][0]

    def test_settings_listed_twice_are_a_problem(self, tmp_path: Path) -> None:
        graph = _scores_graph(tmp_path, self.TAKES, "app:\n  inputs:\n    - [Scores, plot]\n")
        assert "lists its settings twice" in declared(graph).problems[0][0]


class TestTheSelectionIsThePanesBox:
    GROWS = {
        "y": ["top", "bottom"],
        "x": ["left", "right"],
        "grow": {"step": 0.05, "max": 0.2, "stop": "found.refused"},
    }

    def test_it_reads_as_the_app_block_did(self) -> None:
        contract = GraphContract(takes={"selection": self.GROWS}, gives={"label": "found.label"})
        app = {
            "box": {"y": ["top", "bottom"], "x": ["left", "right"]},
            "grow": {"step": 0.05, "max": 0.2, "named": "found.label", "refused": "found.refused"},
        }
        filled = box_fill({"contract": contract}, "g")
        assert filled == box_fill({"app": app}, "g")
        assert filled == BoxFill(
            {"y": ("top", "bottom"), "x": ("left", "right")}, Growth(0.05, 0.2, "found.label", "found.refused")
        )

    def test_a_pane_runs_over_a_box_and_grows_it(self, tmp_path: Path) -> None:
        graph = tmp_path / "pane.yaml"
        graph.write_text(
            f"stream: {STREAM}\n  ops:\n    - !class:{__name__}.Window {{}}\ncontract: {CONTRACT}\n"
            "  takes:\n    selection:\n      y: [top, bottom]\n      x: [left, right]\n"
            "      grow: {step: 0.1, max: 0.3}\n  gives:\n    label: found.label\n"
            "    boxes:\n      seen: Optional[Boxes]\n"
        )
        pane = Pane(graph)
        answer = pane.over({}, {"y0": 0.0, "y1": 1.0, "x0": 0.0, "x1": 10.0})
        assert (answer.tried, answer.named_at) == ([0, 10], 10)
        assert answer.band == pytest.approx((-0.5, 10.5))
        assert pane.optional == {"seen": "Boxes"}

    def test_a_growing_one_says_what_names(self) -> None:
        with pytest.raises(BoxError, match="say where under gives: label"):
            box_fill({"contract": GraphContract(takes={"selection": self.GROWS})}, "g")

    def test_a_box_stated_twice(self) -> None:
        contract = GraphContract(takes={"selection": {"y": ["top", "bottom"]}})
        with pytest.raises(BoxError, match="states its box twice"):
            box_fill({"contract": contract, "app": {"box": {"y": ["top", "bottom"]}}}, "g")

    def test_an_axis_goes_by_a_word_a_domain_registered(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("recordstream.sides._AXIS_WORDS", axis_words())
        contract = GraphContract(name="g", takes={"selection": {"depth": ["top", "bottom"]}})
        with pytest.raises(BoxError, match="a selection over 'depth' — an axis of a box is one of: y, x"):
            box_fill({"contract": contract}, "g")
        register_axis("depth", "y")
        assert box_fill({"contract": contract}, "g").pairs == {"y": ("top", "bottom")}
        with pytest.raises(ValueError, match="already names the axis y"):
            register_axis("depth", "x")
        twice = GraphContract(takes={"selection": {"depth": ["a", "b"], "y": ["c", "d"]}})
        with pytest.raises(ContractError, match="depth and y are the same axis"):
            twice.check_declaration()


class TestTheOtherReadersOfAContract:
    def test_a_plot_graph_says_what_it_draws(self, tmp_path: Path) -> None:
        graph = tmp_path / "plot.yaml"
        graph.write_text(f"contract: {CONTRACT}\n  takes: {{record: {{input: Image}}}}\n  gives: {{plot: psd}}\n")
        assert _plot_reads(graph) == "Image"

    def test_a_part_graph_without_a_contract_is_refused(self) -> None:
        record: Record = {"record_id": "a#1", "target": Label(value=1)}
        with pytest.raises(PartError, match="has no GraphContract"):
            list(part_records(record, "target", graph={"a": 1}))

    def test_a_block_of_nothing(self) -> None:
        assert read_taken(None).inputs == {}
        assert read_given(None).records == {}


class TestTheBlocksOfMaps:
    """A program that writes a graph knows its contract by slot and kind: `sides_of` says it as the two blocks."""

    @pytest.mark.parametrize(
        "maps",
        [
            {
                "outputs": {"stream": "Stream", "classes": "List[str]"},
                "records": {"input": "Image", "target": "Boxes"},
                "optional_records": {"note": "*"},
                "optional": {"view": "View"},
                "delivered": {"stream": "kept", "classes": "data", "view": "drawing", "input": "image", "note": "said"},
            },
            {
                "inputs": {"files": "List[str]"},
                "outputs": {"stream": "Stream"},
                "optional": {"classes": "List[str]"},
                "records": {"input": "Image"},
                "delivered": {"stream": "stream"},
            },
            {"inputs": {"input": "Image", "target": "Boxes"}, "optional": {"found": "Boxes"}},
            {"inputs": {"input": "Image"}, "records": {"curve": "*"}, "optional_records": {"beside": "*"}},
            {"inputs": {"reference": "Stream", "candidate": "Stream"}, "outputs": {"stream": "Stream"}},
            {"outputs": {"stream": "Stream", "classes": "List[str]"}, "delivered": {"classes": ["cat", "dog"]}},
            {},
        ],
    )
    def test_they_say_the_same(self, maps: Dict[str, Any]) -> None:
        takes, gives = sides_of(**maps)
        found = GraphContract(takes=takes, gives=gives)
        for name in ("inputs", "outputs", "records", "optional", "optional_records"):
            assert getattr(found, name) == maps.get(name, {}), name
        read = {**found._named_objects(), **found.given.record.read_from}
        read.update({slot: list(one.typed) for slot, one in found.given.slots.items() if one.typed is not None})
        assert read == maps.get("delivered", {})

    def test_written_as_yaml_they_read_back_the_same(self) -> None:
        takes, gives = sides_of(
            {"records": "Stream", "files": "List[str]"},
            {"stream": "Stream", "classes": "List[str]"},
            {"input": "Image", "class": "Label"},
            optional_records={"note": "*"},
            delivered={"stream": "stream", "classes": ["yes", "a dog"], "class": "label"},
            parameters=[f"reader.parameter_number_{one}" for one in range(6)],
        )
        lines = sides_lines(takes, gives)
        assert yaml.safe_load("\n".join(lines)) == {"takes": takes, "gives": gives}
        assert "    dataset: {}" in lines and "      - reader.parameter_number_0" in lines
        assert '        note: "Optional[Any]"' in lines and '    classes: ["yes", "a dog"]' in lines

    def test_a_block_saying_nothing_is_not_written(self) -> None:
        assert sides_lines(*sides_of(outputs={"stream": "Stream"}, delivered={"stream": "stream"})) == [
            "  gives:",
            "    dataset: {from: stream}",
        ]

    def test_what_a_sink_is_handed_is_said_of_the_dataset_it_takes(self) -> None:
        takes, gives = sides_of({"records": "Stream"}, {"sink": "Sink"}, {"input": "Image", "target": "Label"})
        assert takes == {"dataset": {"record": {"input": "Image", "target": "Label"}}} and gives == {
            "sink": {"type": "Sink"}
        }
        assert GraphContract(takes=takes, gives=gives).missing() == ["sink"]

    def test_the_parameters_a_person_sets(self) -> None:
        assert sides_of(parameters=["files.root"]) == ({"parameters": ["files.root"]}, {})
