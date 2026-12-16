"""GraphContract — what ONE graph must deliver, declared as data and checked in one place.

A consuming workspace opens several graphs (a source graph, a files graph, a sink graph, …) and each must give
something different: records carrying an image and a label, a sink, class names. One class states that per graph, in
two blocks (`takes`, `gives`), and `check()` is the single verification the editor and the workspace both call, so a
graph refused in one is refused in the other with the same words. How the blocks are read: `test_graph_sides`.
"""

from typing import Any, List, Optional

import numpy as np
import pytest
from confluid import input_specs, load

from recordstream import Image, Label, Record, Stream
from recordstream.ops.contract import (
    CLASS_VOCABULARY_SLOT,
    GRAPH_SLOT_KINDS,
    ClassNamesOutput,
    ContractError,
    GraphContract,
    RecordContract,
    contract_in,
    contract_of,
)
from recordstream.sources.files import FilesSource
from recordstream.views import ImageView


def _records() -> List[Record]:
    return [
        {"input": Image(np.zeros((4, 4, 3), dtype=np.uint8)), "target": Label(value=1)},
        {"input": Image(np.zeros((4, 4, 3), dtype=np.uint8)), "target": Label(value=0)},
    ]


def classification(stream: Any = None, classes: Any = None, **record: Any) -> GraphContract:
    """A source graph's contract with its names looked up: ``stream`` and ``classes`` are the graph's objects (a list
    of names is typed in the contract), ``record`` its entries when they are not `input` and `target`."""
    entries = {"input": "Image", "target": "Label", **record}
    dataset = {"record": entries} if stream is None else {"from": "stream", "record": entries}
    named = {"type": "List[str]"} if classes is None else classes if isinstance(classes, list) else "names"
    contract = GraphContract(name="classification source", gives={"dataset": dataset, "classes": named})
    return contract.bound({"stream": stream, "names": classes})


def given(gives: Any, name: str = "", **objects: Any) -> GraphContract:
    """A contract of one ``gives`` block, its names looked up in ``objects``."""
    return GraphContract(name=name, gives=gives).bound(objects)


class _NamesByMethod:
    """A producer that declares its vocabulary as a zero-arg METHOD rather than a property."""

    def class_names(self) -> List[str]:
        return ["bird", "fish"]


class TestDeclaration:
    def test_zero_arg_construction_declares_nothing_and_checks_clean(self) -> None:
        contract = GraphContract()
        assert contract.outputs == {} and contract.records == {} and contract.inputs == {}
        contract.check()  # nothing declared, nothing to refuse

    def test_every_output_is_required_there_is_no_second_list(self) -> None:
        """A slot is required unless its type is written `Optional[…]`."""
        assert classification().missing() == ["stream", "classes"]

    def test_what_a_host_hands_in_is_of_a_known_type(self) -> None:
        assert "Stream" in GRAPH_SLOT_KINDS and "List[str]" in GRAPH_SLOT_KINDS
        GraphContract(takes={"values": {"files": "List[str]", "picture": "Image"}}).check_declaration()
        with pytest.raises(ContractError, match=r"takes 'files' of type 'Paths', which is neither a graph slot type"):
            GraphContract(takes={"values": {"files": "Paths"}}).check()

    def test_what_it_says_is_read_and_never_set(self) -> None:
        """No key of a document fills `outputs`: a flow spells a top-level `outputs:` of its own."""
        contract = classification()
        for said in ("inputs", "outputs", "optional", "records", "optional_records", "delivered"):
            with pytest.raises(AttributeError):
                setattr(contract, said, {})

    def test_a_contract_that_says_nothing_is_refused_in_its_graph(self) -> None:
        with pytest.raises(ContractError) as refusal:
            contract_in({"contract": GraphContract(name="g")}, "scores.yaml")
        assert str(refusal.value) == (
            "scores.yaml: its GraphContract says neither what the graph takes nor what it gives — write the blocks "
            "takes: and gives: under it"
        )

    def test_the_class_vocabulary_slot_is_named_classes(self) -> None:
        assert CLASS_VOCABULARY_SLOT == "classes"


class TestCheck:
    def test_a_missing_output_is_refused_by_name_and_lists_what_the_graph_delivers(self) -> None:
        contract = classification(Stream(source=_records()))
        with pytest.raises(ContractError) as refusal:
            contract.check()
        assert str(refusal.value) == (
            "classification source: 'classes' is not delivered — wire it in the graph "
            "(this graph delivers: stream, classes)"
        )

    def test_a_stream_without_a_source_is_refused(self) -> None:
        contract = classification(Stream(), ["cat", "dog"])
        with pytest.raises(ContractError, match=r"the Stream delivered as 'stream' has no source — connect a Source"):
            contract.check()

    def test_a_source_where_a_stream_is_expected_is_refused_with_the_fix(self) -> None:
        contract = classification(_records(), ["cat", "dog"])
        with pytest.raises(ContractError, match=r"'stream' is a list, not a Stream — put a Stream between them"):
            contract.check()

    def test_an_empty_vocabulary_is_refused(self) -> None:
        contract = classification(Stream(source=_records()), [])
        with pytest.raises(ContractError, match=r"'classes' resolved to \[\] — wire a class_names output"):
            contract.check()

    def test_a_vocabulary_that_is_not_a_list_is_refused(self) -> None:
        contract = classification(Stream(source=_records()), "cat,dog")
        with pytest.raises(ContractError, match=r"'classes' is a str, not a list of names"):
            contract.check()

    def test_a_satisfied_contract_checks_clean(self) -> None:
        contract = classification(Stream(source=_records()), ["cat", "dog"])
        contract.check()
        assert contract.missing() == []


class TestTheClassVocabulary:
    """`classes` takes a typed list OR a wired producer that declares its own `class_names`."""

    def test_a_typed_list_is_read_as_strings_in_its_order(self) -> None:
        contract = classification(Stream(source=_records()), [0, 1, 2])
        contract.check()
        assert contract.class_names == ["0", "1", "2"]

    def test_a_wired_producer_is_accepted_and_its_declared_names_are_read(self) -> None:
        """The document keeps the PRODUCER — where the names came from stays visible."""
        contract = classification(Stream(source=_records()), ClassNamesOutput(names=["cat", "dog"]))
        contract.check()
        assert contract.class_names == ["cat", "dog"]

    def test_a_producer_may_declare_its_names_as_a_zero_arg_method(self) -> None:
        contract = classification(Stream(source=_records()), _NamesByMethod())
        contract.check()
        assert contract.class_names == ["bird", "fish"]

    def test_a_producer_that_declares_no_class_names_is_refused_by_name(self) -> None:
        """A FilesSource has no vocabulary: the refusal names the class and both ways out."""
        contract = classification(Stream(source=_records()), FilesSource(files=["a.png"]))
        with pytest.raises(ContractError) as refusal:
            contract.check()
        assert str(refusal.value) == (
            "classification source: 'classes' is delivered by a FilesSource, which declares no class names — "
            "wire a source that does (a HuggingFace source has one) or type the names as a list"
        )

    def test_a_producer_whose_declared_names_are_empty_is_refused_the_same_way(self) -> None:
        contract = classification(Stream(source=_records()), ClassNamesOutput())
        with pytest.raises(
            ContractError, match=r"'classes' is delivered by a ClassNamesOutput, which declares no class"
        ):
            contract.check()

    def test_a_graph_delivering_no_vocabulary_reads_as_an_empty_list(self) -> None:
        contract = given({"dataset": {"from": "s"}}, s=Stream(source=_records()))
        assert contract.class_names == []


class TestWhatItDelivers:
    def test_the_stream_carries_the_record_contract_as_its_last_op(self) -> None:
        contract = classification(Stream(source=_records()), ["cat", "dog"])
        stream = contract.stream()
        assert isinstance(stream.ops[-1], RecordContract)
        assert stream.ops[-1].fields == {"input": "Image", "target": "Label"}
        assert stream.ops[-1].name == "classification source"
        assert len(list(stream)) == 2  # both records pass

    def test_the_delivered_stream_object_is_not_mutated(self) -> None:
        delivered = Stream(source=_records(), ops=[])
        contract = classification(delivered, ["cat", "dog"])
        contract.stream()
        assert delivered.ops == []

    def test_a_record_violating_the_contract_is_refused_where_the_stream_is_read(self) -> None:
        contract = classification(Stream(source=[{"note": "no image, no label"}]), ["a"])
        with pytest.raises(ContractError) as refusal:
            list(contract.stream())
        assert str(refusal.value) == (
            "classification source: record #0 has no entry 'input' (expected Image); present: note[str]"
        )

    def test_a_contract_without_records_appends_nothing(self) -> None:
        contract = given({"dataset": {"from": "s"}}, s=Stream(source=_records()))
        assert contract.stream().ops == []

    def test_the_stream_carries_the_contracts_vocabulary(self) -> None:
        """Typed or wired, the delivered stream answers `class_names` with what the graph delivered."""
        for classes in (["cat", "dog"], ClassNamesOutput(names=["cat", "dog"])):
            contract = classification(Stream(source=_records()), classes)
            assert contract.stream().class_names == ["cat", "dog"]

    def test_a_stream_keeps_its_own_vocabulary_when_the_graph_delivers_none(self) -> None:
        contract = given({"dataset": {"from": "s"}}, s=Stream(source=_records(), class_names=["x", "y"]))
        assert contract.stream().class_names == ["x", "y"]

    def test_asking_for_a_stream_the_graph_does_not_deliver_is_refused(self) -> None:
        with pytest.raises(ContractError, match=r"delivers no stream"):
            GraphContract(name="sink", gives={"sink": "kept"}).stream()


def _source_spelled_records() -> List[Record]:
    """Records the way a dataset source spells them — `image` and `class`, not the root's `input` / `target`."""
    return [
        {
            "image": Image(np.zeros((4, 4, 3), dtype=np.uint8)),
            "class": Label(value=1),
            "hf_split": Label(value="train"),
        },
        {
            "image": Image(np.zeros((4, 4, 3), dtype=np.uint8)),
            "class": Label(value=0),
            "hf_split": Label(value="train"),
        },
    ]


class TestARecordEntryWiredIntoTheRoot:
    """An entry the graph gives may be READ from the entry a source writes: `input: {type: Image, from: image}`.

    The stream given then carries the entry under the contract's name, so a host reading `input` and `target` takes a
    source that writes `image` and `class` as it is, with no rename step drawn.
    """

    WIRED = """\
stream: !class:recordstream.core.stream.Stream
  source: [{a: 1}]
contract: !class:recordstream.ops.contract.GraphContract
  name: classification source
  gives:
    dataset:
      from: stream
      record:
        input: {type: Image, from: image}
        target: {type: Label, from: class}
    classes: [cat, dog]
"""
    IMAGE = {"type": "Image", "from": "image"}
    CLASS = {"type": "Label", "from": "class"}

    def test_wired_entries_leave_the_stream_under_the_roots_names(self) -> None:
        stream = Stream(source=_source_spelled_records())
        contract = classification(stream, ["cat", "dog"], input=self.IMAGE, target=self.CLASS)
        contract.check()
        records = list(contract.stream())
        assert [list(record) for record in records] == [["input", "target", "hf_split"]] * 2
        assert contract.wired_entries() == {"input": "image", "target": "class"}
        assert isinstance(contract.stream().ops[-1], RecordContract)  # the boundary check stays the last op
        assert contract.stream().ops[-1].fields == {"input": "Image", "target": "Label"}

    def test_the_saved_spelling_loads(self) -> None:
        contract = contract_of(load(self.WIRED))
        assert contract.wired_entries() == {"input": "image", "target": "class"}
        contract.check()

    def test_an_unwired_entry_is_read_under_its_own_name(self) -> None:
        """PRO, unchanged: a chain that already writes `input` / `target` needs no wire."""
        contract = classification(Stream(source=_records()), ["cat", "dog"])
        assert contract.wired_entries() == {}
        assert [type(op).__name__ for op in contract.stream().ops] == ["RecordContract"]  # no step added
        assert len(list(contract.stream())) == 2

    def test_a_wired_entry_the_records_lack_is_refused_naming_both(self) -> None:
        """CON: wired to `image`, but the source writes `picture`."""
        stream = Stream(source=[{"picture": Image(np.zeros((2, 2))), "class": Label(value=0)}])
        contract = classification(stream, ["a"], input=self.IMAGE, target=self.CLASS)
        with pytest.raises(ContractError) as refusal:
            list(contract.stream())
        assert str(refusal.value) == (
            "classification source: record #0 has no entry 'image' (wired into 'input', expected Image); "
            "present: picture[Image], class[Label]"
        )

    def test_a_wired_entry_of_the_wrong_type_names_both_keys(self) -> None:
        stream = Stream(source=[{"class": Label(value=1)}])
        contract = classification(stream, ["a"], input={"type": "Image", "from": "class"}, target=self.CLASS)
        with pytest.raises(ContractError) as refusal:
            list(contract.stream())
        assert str(refusal.value) == (
            "classification source: record #0 entry 'class' (wired into 'input') is a Label, expected Image; "
            "present: class[Label]"
        )

    def test_the_wired_entry_replaces_one_already_named_like_the_roots(self) -> None:
        image = Image(np.zeros((2, 2)))
        stream = Stream(source=[{"input": image, "target": Label(value="stale"), "class": Label(value="digit")}])
        contract = classification(stream, ["a"], target=self.CLASS)
        (record,) = list(contract.stream())
        assert record == {"input": image, "target": Label(value="digit")}

    def test_two_entries_may_swap_keys(self) -> None:
        record = {"a": {"type": "Any", "from": "b"}, "b": {"type": "Any", "from": "a"}}
        contract = given({"dataset": {"from": "s", "record": record}}, s=Stream(source=[{"a": 1, "b": 2}]))
        assert list(contract.stream()) == [{"b": 1, "a": 2}]

    def test_the_record_contract_every_pane_carries_is_unchanged(self) -> None:
        """The move lives in a step the root builds — RecordContract keeps its two settings and its pass-through."""
        assert [spec["name"] for spec in input_specs(RecordContract)] == ["fields", "name"]
        record = {"input": Image(np.zeros((2, 2)))}
        assert RecordContract(fields={"input": "Image"})(record) is record

    def test_the_key_it_is_read_from_is_a_word(self) -> None:
        with pytest.raises(ContractError, match="gives: dataset: record: input: from is 3"):
            classification(input={"type": "Image", "from": 3})

    def test_an_entry_named_like_a_slot_of_the_graph_is_refused(self) -> None:
        contract = GraphContract(name="g", gives={"dataset": {"record": {"stream": "Image"}}})
        with pytest.raises(ContractError) as refusal:
            contract.check_declaration()
        assert str(refusal.value) == (
            "g: 'stream' is declared both as an output and as a record entry — give them different names"
        )


class TestAnOptionalSlot:
    """A slot written ``Optional[…]`` is one a graph MAY give: the host has its own answer when it is left unwired.

    A graph of dropped files may give its own class list — or leave it to the host, which then uses the vocabulary of
    the workspace's source graph.
    """

    def files(self, classes: Any = None) -> GraphContract:
        optional = {"type": "Optional[List[str]]"}
        named = optional if classes is None else classes if isinstance(classes, list) else {**optional, "from": "names"}
        dataset = {"from": "stream", "record": {"input": "Image"}}
        contract = GraphContract(
            "classification files", {"values": {"files": "List[str]"}}, {"dataset": dataset, "classes": named}
        )
        return contract.bound({"stream": Stream(source=_records()), "names": classes})

    def test_left_unwired_it_is_not_missing_and_the_graph_checks_clean(self) -> None:
        contract = self.files()
        assert contract.missing() == []
        contract.check()
        assert contract.class_names == []

    def test_wired_it_is_read_like_an_output(self) -> None:
        for classes in (["cat", "dog"], ClassNamesOutput(names=["cat", "dog"])):
            contract = self.files(classes=classes)
            contract.check()
            assert contract.class_names == ["cat", "dog"]
            assert contract.stream().class_names == ["cat", "dog"]

    def test_wired_wrongly_it_is_refused_like_an_output(self) -> None:
        """CON: an empty list typed into it is a mistake, not "left to the host"."""
        with pytest.raises(ContractError) as refusal:
            self.files(classes=[]).check()
        assert str(refusal.value) == (
            "classification files: 'classes' resolved to [] — wire a class_names output (a HuggingFace source has "
            "one) or a Value list into it"
        )

    def test_the_saved_spelling_loads(self) -> None:
        document = """\
class_list: !class:recordstream.ops.contract.ClassNamesOutput {names: [cat, dog]}
stream: !class:recordstream.core.stream.Stream
  source: [{a: 1}]
contract: !class:recordstream.ops.contract.GraphContract
  name: classification files
  gives:
    dataset: {from: stream}
    classes: {type: "Optional[List[str]]", from: class_list}
"""
        contract = contract_of(load(document))
        contract.check()
        assert contract.optional == {"classes": "List[str]"}
        assert contract.class_names == ["cat", "dog"]


class TestAViewSlot:
    """``view``: a graph may state the drawing view its records are drawn by, with its settings. A host has its own
    answer when a graph names none: the views ``recordstream.views.views_for`` offers for a record's entries.
    """

    def drawn(self, view: Any = None) -> GraphContract:
        named = {"type": "Optional[View]"} if view is None else "view"
        gives = {"dataset": {"from": "stream"}, "view": named}
        return given(gives, "pictures", stream=Stream(source=_records()), view=view)

    def test_left_unwired_the_graph_checks_clean(self) -> None:
        contract = self.drawn()
        assert contract.missing() == []
        contract.check()

    def test_a_wired_view_is_delivered_as_it_was_built(self) -> None:
        view = ImageView(entry="image")
        contract = self.drawn(view=view)
        contract.check()
        assert contract.delivered["view"] is view

    def test_what_is_no_view_is_refused(self) -> None:
        """CON: a Stream wired into the slot draws nothing."""
        with pytest.raises(ContractError) as refusal:
            self.drawn(view=Stream(source=_records())).check()
        assert str(refusal.value) == (
            "pictures: 'view' is a Stream, not a View — wire a drawing view into it (a class registered under the "
            "category 'view')"
        )

    def test_the_saved_spelling_loads(self) -> None:
        document = """\
drawn_by: !class:recordstream.views.ImageView {entry: image}
stream: !class:recordstream.core.stream.Stream
  source: [{a: 1}]
contract: !class:recordstream.ops.contract.GraphContract
  name: pictures
  gives:
    dataset: {from: stream}
    view: drawn_by
"""
        contract = contract_of(load(document))
        contract.check()
        assert isinstance(contract.delivered["view"], ImageView)
        assert contract.delivered["view"].entry == "image"


class TestAnOptionalRecordEntry:
    """An entry written ``Optional[…]`` is one the host can do without: checked for its type when a record carries it,
    and a record without it passes. The host has its own answer for such a record (an app's map placed by another
    method)."""

    def analysis(self, source: List[Record], read_from: Optional[str] = None) -> GraphContract:
        entry = {"type": "Optional[Any]", **({"from": read_from} if read_from else {})}
        gives = {"dataset": {"from": "s", "record": {"projection": entry}}}
        return given(gives, "analysis", s=Stream(source=source))

    def test_wired_it_leaves_the_stream_under_the_hosts_name(self) -> None:
        contract = self.analysis([{"umap_map": [1.0, 2.0]}], "umap_map")
        contract.check()
        assert list(contract.stream()) == [{"projection": [1.0, 2.0]}]

    def test_a_record_without_it_passes(self) -> None:
        contract = self.analysis([{"umap_map": [1.0, 2.0]}, {"file": "x.png"}], "umap_map")
        assert list(contract.stream()) == [{"projection": [1.0, 2.0]}, {"file": "x.png"}]

    def test_unwired_it_is_read_under_its_own_name(self) -> None:
        contract = self.analysis([{"projection": [3.0, 4.0]}])
        contract.check()
        assert list(contract.stream()) == [{"projection": [3.0, 4.0]}]

    def test_present_it_is_checked_for_its_type(self) -> None:
        gives = {"dataset": {"from": "s", "record": {"picture": "Optional[Image]"}}}
        contract = given(gives, s=Stream(source=[{"picture": 1}]))
        with pytest.raises(ContractError, match="picture"):
            list(contract.stream())

    def test_the_saved_spelling_loads(self) -> None:
        document = """\
stream: !class:recordstream.core.stream.Stream
  source: [{umap_map: [1.0, 2.0]}]
contract: !class:recordstream.ops.contract.GraphContract
  name: analysis
  gives:
    dataset:
      from: stream
      record:
        projection: {type: "Optional[Any]", from: umap_map}
"""
        contract = contract_of(load(document))
        contract.check()
        assert contract.optional_records == {"projection": "*"}
        assert list(contract.stream()) == [{"projection": [1.0, 2.0]}]


class TestAWiredStreamSavesAndLoadsBack:
    """The stream a root hands on is SAVED by a host (a workspace file dumps the stream it lists), so the step that
    reads a wired entry must round-trip through confluid like every other op.

    Measured 2026-10-05 before the fix: ``dump: a live recordstream.ops.contract._WiredEntries has no reconstructible
    document spelling`` on save, then ``Failed to construct _WiredEntries … missing 3 required positional arguments``
    when the saved file was opened again.
    """

    def test_the_dumped_stream_loads_and_yields_the_same_records(self) -> None:
        from confluid import dump

        stream = Stream(source=[{"image": "pixels", "class": "label", "hf_split": "train"}])
        contract = classification(
            stream,
            ["cat", "dog"],
            input={"type": "Any", "from": "image"},
            target={"type": "Any", "from": "class"},
        )
        text = dump(contract.stream())
        assert "WiredEntries" in text and "_WiredEntries" not in text
        reloaded = load(text)
        assert (
            list(reloaded) == list(contract.stream()) == [{"input": "pixels", "target": "label", "hf_split": "train"}]
        )

    def test_the_step_is_no_node_of_the_palette(self) -> None:
        """Configurable so it round-trips, but no category: no editor offers it as a node to place."""
        from confluid import marks

        from recordstream.ops.contract import WiredEntries

        assert marks(WiredEntries).category is None
        assert list(WiredEntries()({"a": 1}).items()) == [("a", 1)]  # zero-arg: moves nothing
