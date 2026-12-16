"""A wire drawn on the canvas is SAVED, in the document's own spelling — and a wire is removed the same way.

Before this, a hand-drawn wire stayed a dashed proposal the editor never wrote. Now
``Graph.add_wire`` writes it as ONE edit (held until Save, one undo entry), and ``Graph.remove_wires`` takes
one or several wires out as ONE edit. Three spellings are written, each a text patch at the place it belongs —
never a re-dump:

(a) into a slot of what a ``GraphContract`` root gives — the producer's name (``classes: source``, ``dataset: {from:
    stream}``);
(b) into a single slot or parameter of any other card — ``<slot>: !ref:<producer>`` on that card's marker;
(c) from a source's (or a step's) RECORD ENTRY into a record entry of the root — ``<entry>: {type: …, from: <key>}``,
    the plain word the root reads the entry from, never a ``!ref:``.

A ``!ref:`` names a TOP-LEVEL key only (confluid refuses ``!ref:stream.source``), so a producer written inside
another card's slot (``stream.source``) is first MOVED OUT to a top-level key named after its CLASS, in snake case —
``hugging_face_source`` for a ``HuggingFaceSource``, or ``hugging_face_source_2`` when that name is taken — and its
slot then reads ``!ref:hugging_face_source``. The card keeps its place: its sidecar position and groups follow the
new name. A name is "taken" when it is a top-level key, a node, or a constructor parameter of ANY card of the
document, the slot's owner included: confluid hands a top-level key to every constructor taking a parameter of that
name (measured 2026-10-04: a top-level ``source`` reached a second Stream's ``source``, and overrode one written in a
card above it; 2026-10-05: ``second (no source written) got: FilesSource ['a.png']``).

A source's record-entry outputs are its ``produces`` (a HuggingFace source answers it from its settings and the
dataset's description), an op's its own (``ReadImage.produces`` follows its ``output``, read off the built op); no test
asks the Hub — ``tests/conftest.py`` answers every description with nothing.

A root's ``optional`` slots are inputs WITHOUT the required mark, after its record entries: wired and removed like an
output slot, never a problem while unwired. A rooted graph that declares ``inputs`` draws them on the HOST card
(``<host>``, never written), and where the host puts one when it runs the graph — the parameter of that name on
exactly one card of the delivered stream's source chain (a ``FilesSource``'s ``files``) — is a dashed ``host`` wire the
editor derives, never saves, and refuses to remove. The files graph a host workspace seeds is pinned whole here.

Everything else is refused before anything is written, with one plain line. The user's case — the source graph a
classification workspace seeds — is pinned end to end at the bottom: three wires, Save, and the saved text loads,
passes ``GraphContract.check()`` and reads ``input`` / ``target`` from ``image`` / ``class``.
"""

from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

import confluid
import pytest
from confluid import configurable, output

from recordstream import Image, Record
from recordstream.flow.document import DELIVERED_LITERALLY, Graph, Model, _snake
from recordstream.sources import huggingface

MOD = __name__


# ------------------------------------------------------------------------------------------------
# synthetic classes — the documents below spell them as !class:<MOD>.<Class>
# ------------------------------------------------------------------------------------------------


@configurable(category="source", group="wire-test")
class WireSource:
    """A source that declares the entries every record carries, and a class vocabulary.

    Args:
        root: Where the files are.
    """

    produces = {"image": "Image", "class": "Label"}

    def __init__(self, root: str = "") -> None:
        self.root = root

    def __iter__(self) -> Iterator[Record]:
        return iter(())

    @property
    @output
    def class_names(self) -> List[str]:
        """The class vocabulary."""
        return ["cat", "dog"]


@configurable(category="source", group="wire-test")
class WireWrap:
    """A source wrapping another one — a card with a card in its own slot.

    Args:
        inner: The wrapped source.
    """

    def __init__(self, inner: Any = None) -> None:  # any source object
        self.inner = inner

    def __iter__(self) -> Iterator[Record]:
        return iter(())


@configurable(category="value", group="wire-test")
class WireHolder:
    """A card with an untyped parameter a wire can fill.

    Args:
        thing: Anything.
        size: A number.
    """

    def __init__(self, thing: Any = None, size: int = 0) -> None:  # thing: any object a wire brings
        self.thing = thing
        self.size = size


@configurable(category="value", group="wire-test")
class WireNeeds:
    """A card whose constructor REFUSES to be built without its ``thing``.

    Args:
        thing: What it needs.
    """

    def __init__(self, thing: Any) -> None:  # any object a wire brings
        self.thing = thing


@configurable(category="value", group="wire-test")
class WirePreview:
    """A card with an ``Image`` output that is NOT a record entry — an object, not an entry of every record."""

    @property
    @output
    def picture(self) -> Image:
        """One picture."""
        return Image([[0]])


@configurable(category="op", group="wire-test")
class WireRename:
    """Rewrite the image entry — a step that writes ``image`` after the source does."""

    consumes = {"image": "Image"}
    produces = {"image": "Image"}

    def __call__(self, record: Record) -> Record:
        return record


@configurable(category="op", group="wire-test")
class WireDecode:
    """Write an image entry — the head of a flow."""

    produces = {"image": "Image"}

    def __call__(self, record: Record) -> Record:
        return record


@configurable(category="source", group="wire-test")
class WireLimit:
    """A source passing on the first records of the source it wraps — a card BETWEEN a Stream and the source the host
    fills.

    Args:
        source: The wrapped source.
        count: How many records it passes on.
    """

    def __init__(self, source: Any = None, count: int = 1) -> None:  # any source object
        self.source = source
        self.count = count

    def __iter__(self) -> Iterator[Record]:
        return iter(())


@configurable(category="source", group="wire-test")
class WireListed:
    """A source wrapping another one that takes ``files`` ITSELF — two cards of one chain then take the host's files.

    Args:
        source: The wrapped source.
        files: The paths it lists.
    """

    def __init__(self, source: Any = None, files: Optional[List[str]] = None) -> None:  # any source object
        self.source = source
        self.files = list(files or [])

    def __iter__(self) -> Iterator[Record]:
        return iter(())


class Thing:
    """A source whose class name in snake case, ``thing``, is a parameter of :class:`WireHolder` (a plain class: the
    editor resolves it by its dotted path)."""

    def __iter__(self) -> Iterator[Record]:
        return iter(())


class Source:
    """A source whose class name in snake case, ``source``, is a parameter of the ``Stream`` holding it."""

    def __iter__(self) -> Iterator[Record]:
        return iter(())


# ------------------------------------------------------------------------------------------------
# documents
# ------------------------------------------------------------------------------------------------

#: The user's graph: the source graph a classification workspace seeds (its contract root, its comments).
USER_SEED = """\
stream: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.huggingface.HuggingFaceSource {path: ylecun/mnist}
  ops: []
# The graph's ROOT — what this graph must deliver, declared by the workspace (its `graphs:`).
# Wire what each output needs; the workspace applies the graph through this root's own check.
contract: !class:recordstream.ops.contract.GraphContract
  name: "classification source"
  gives:
    dataset:
      from: stream
      record: {input: Image, target: Label}
    classes: {type: "List[str]"}
"""

#: After ``stream.source.class_names → contract.classes``: the source moved out above ``stream``, to a key named after
#: its class — ``HuggingFaceSource`` → ``hugging_face_source``.
USER_ONE = """\
hugging_face_source: !class:recordstream.sources.huggingface.HuggingFaceSource {path: ylecun/mnist}
stream: !class:recordstream.core.stream.Stream
  source: !ref:hugging_face_source
  ops: []
# The graph's ROOT — what this graph must deliver, declared by the workspace (its `graphs:`).
# Wire what each output needs; the workspace applies the graph through this root's own check.
contract: !class:recordstream.ops.contract.GraphContract
  name: "classification source"
  gives:
    dataset:
      from: stream
      record: {input: Image, target: Label}
    classes: hugging_face_source
"""

#: After ``source.image → contract.input`` too.
USER_TWO = USER_ONE.replace("input: Image", "input: {type: Image, from: image}")

#: After ``source.class → contract.target`` too — what Save writes.
USER_SAVED = USER_TWO.replace("target: Label", "target: {type: Label, from: class}")

#: A source graph of synthetic classes in the same shape, a holder card beside it.
WRAPPED = f"""\
stream: !class:recordstream.core.stream.Stream
  source: !class:{MOD}.WireWrap
    inner: !class:{MOD}.WireSource {{root: /a}}
  ops: []
holder: !class:{MOD}.WireHolder {{size: 1}}
"""

#: A top-level ``wire_source`` exists already: the moved-out ``WireSource`` takes ``wire_source_2``.
TAKEN = f"""\
wire_source: !class:{MOD}.WireHolder {{size: 1}}
stream: !class:recordstream.core.stream.Stream
  source: !class:{MOD}.WireSource {{root: /a}}
  ops: []
contract: !class:recordstream.ops.contract.GraphContract
  name: taken
  gives:
    dataset: {{from: stream}}
    classes: {{type: "List[str]"}}
"""

#: ``thing`` — the moved-out card's class name in snake case — is a parameter of ANOTHER card (``holder``): a top-level
#: ``thing`` would be pushed into it, so the card takes ``thing_2`` — inserted above ``stream`` AND the comment written
#: for it.
BROADCAST = f"""\
holder: !class:{MOD}.WireHolder {{size: 1}}
# the records
stream: !class:recordstream.core.stream.Stream
  source: !class:{MOD}.Thing {{}}
  ops: []
user: !class:{MOD}.WireHolder {{size: 2}}
"""

#: ``source`` — the moved-out card's class name in snake case — is a parameter of the very Stream whose slot held it.
OWNER = f"""\
stream: !class:recordstream.core.stream.Stream
  source: !class:{MOD}.Source {{}}
  ops: []
holder: !class:{MOD}.WireHolder {{size: 1}}
"""

#: A FilesSource written in the Stream's slot — the files graph before its source was moved out.
NESTED_FILES = f"""\
stream: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.files.FilesSource {{}}
  ops: []
holder: !class:{MOD}.WireHolder {{size: 1}}
"""

#: The files graph a host workspace seeds (2026-10-05): a FilesSource the host fills with the files a person drops, a
#: Stream reading each file as an image, and its root — the host's ``files`` as its input, an optional class list, the
#: record entry ``input`` read from ``image``.
FILES = """\
file_source: !class:recordstream.sources.files.FilesSource {}
stream: !class:recordstream.core.stream.Stream
  source: !ref:file_source
  ops:
    - !class:recordstream.ops.image.ReadImage {field: file, output: image}
contract: !class:recordstream.ops.contract.GraphContract
  name: classification files
  takes:
    values: {files: "List[str]"}
  gives:
    dataset:
      from: stream
      record:
        input: {type: Image, from: image}
    classes: {type: "Optional[List[str]]"}
"""

#: The optional ``classes`` slot as :data:`FILES` writes it, and wired to ``names``.
OPEN_CLASSES = 'classes: {type: "Optional[List[str]]"}'
WIRED_CLASSES = 'classes: {from: names, type: "Optional[List[str]]"}'

#: The files graph with a class list beside it, for the optional ``classes`` slot.
FILES_NAMES = FILES.replace(
    "contract: ", "names: !class:recordstream.ops.contract.ClassNamesOutput {names: [cat, dog]}\ncontract: ", 1
)

#: A top-level source, a holder in block form, a contract whose dataset names no stream yet.
TOP = f"""\
source: !class:{MOD}.WireSource {{root: /a}}
stream: !class:recordstream.core.stream.Stream
  source: !ref:source
  ops: []
holder: !class:{MOD}.WireHolder
  size: 1
contract: !class:recordstream.ops.contract.GraphContract
  name: fresh
  gives:
    dataset:
      record: {{input: Image}}
    classes: {{type: "List[str]"}}
"""

#: The vocabulary typed as a list, which a drawn wire replaces.
LITERAL = f"""\
source: !class:{MOD}.WireSource {{root: /a}}
stream: !class:recordstream.core.stream.Stream
  source: !ref:source
  ops: []
contract: !class:recordstream.ops.contract.GraphContract
  name: literal
  gives:
    dataset: {{from: stream}}
    classes: [cat, dog]
"""

#: A Stream whose step rewrites ``image`` after the source, a spare source, a preview card and a spare op.
STEPS = f"""\
source: !class:{MOD}.WireSource {{root: /a}}
spare: !class:{MOD}.WireSource {{root: /b}}
preview: !class:{MOD}.WirePreview {{}}
extra: !class:{MOD}.WireRename {{}}
holder: !class:{MOD}.WireHolder {{size: 1}}
stream: !class:recordstream.core.stream.Stream
  source: !ref:source
  ops:
    - !class:{MOD}.WireRename {{}}
    - !class:recordstream.ops.random_apply.RandomApply
      op: !class:{MOD}.WireRename {{}}
contract: !class:recordstream.ops.contract.GraphContract
  name: steps
  gives:
    dataset:
      from: stream
      record: {{input: Image, target: Label}}
"""

#: A flow: its wires are ``from:`` / ``bind:`` / gates.
FLOW = f"""\
holder: !class:{MOD}.WireHolder {{size: 1}}
flow:
  decode:
    op: !class:{MOD}.WireDecode {{}}
  rename:
    op: !class:{MOD}.WireRename {{}}
    from: decode
  prep:
    op: !class:recordstream.flow.subgraph.Subgraph
      steps:
        first:
          op: !class:{MOD}.WireRename {{}}
        second:
          op: !class:{MOD}.WireRename {{}}
          from: first
      result: second
    from: rename
outputs: prep
"""

#: A document that is ONE object: no top-level name a ``!ref:`` could point at.
ONE_OBJECT = f"""\
!class:recordstream.core.stream.Stream
source: !class:{MOD}.WireSource {{root: /a}}
ops: []
"""

#: A card whose constructor needs what a wire brings it.
NEEDS = f"""\
source: !class:{MOD}.WireSource {{root: /a}}
needs: !class:{MOD}.WireNeeds
  thing: !ref:source
"""


def _write(tmp_path: Path, text: str, name: str = "graph.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def _open(tmp_path: Path, text: str, name: str = "graph.yaml") -> Graph:
    return Graph.open(_write(tmp_path, text, name))


def _wires(model: Model, kind: Optional[str] = None) -> List[Tuple[str, str, str, str]]:
    return [(w.source, w.source_socket, w.target, w.target_socket) for w in model.wires if kind in (None, w.kind)]


def _refused(document: Graph, wire: Tuple[str, str, str, str]) -> str:
    """Add ``wire`` and answer the refusal's message — and that nothing was written."""
    before = document.text
    with pytest.raises(ValueError) as refused:
        document.add_wire(*wire)
    assert document.text == before
    return str(refused.value)


# ------------------------------------------------------------------------------------------------
# the sockets a wire is drawn between
# ------------------------------------------------------------------------------------------------


class TestTheSockets:
    def test_the_root_has_an_input_per_line_of_its_gives_block(self, tmp_path: Path) -> None:
        contract = _open(tmp_path, USER_SEED).model.node("contract")
        assert [(s.name, s.type, s.required, s.entry) for s in contract.inputs] == [
            ("stream", "Stream", True, ""),
            ("input", "Image", False, "input"),
            ("target", "Label", False, "target"),
            ("classes", "List[str]", True, ""),
        ]

    def test_a_source_has_an_output_per_entry_it_declares_after_its_stream(self, tmp_path: Path) -> None:
        source = _open(tmp_path, USER_SEED).model.node("stream.source")
        assert [(s.name, s.type, s.entry) for s in source.outputs] == [
            ("stream", "Source", ""),
            ("image", "Image", "image"),
            ("class", "Label", "class"),
            ("class_names", "List[str]", ""),
            ("record", "Record", ""),  # the records it reads, into its stream box's first op (`StreamBox`)
        ]

    def test_a_sources_entry_outputs_follow_its_settings(self, tmp_path: Path) -> None:
        """``HuggingFaceSource.produces`` is answered by the BUILT source from its settings: a metadata column it is
        set to keep is one more entry output, after a setting edit like any other."""
        document = _open(tmp_path, USER_SEED)
        document.set_param("stream.source", "metadata_features", ["coarse_label"])
        assert [(s.name, s.type, s.entry) for s in document.model.node("stream.source").outputs] == [
            ("stream", "Source", ""),
            ("image", "Image", "image"),
            ("class", "Label", "class"),
            ("coarse_label", "Label", "coarse_label"),
            ("class_names", "List[str]", ""),
            ("record", "Record", ""),
        ]

    def test_a_sources_entry_outputs_follow_the_dataset_it_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With every column kept (``"*"``, the default) the dataset's own description decides — CIFAR-100's."""
        monkeypatch.setattr(
            huggingface,
            "described_columns",
            lambda path, name=None, revision=None: ("img", "fine_label", "coarse_label"),
        )
        text = USER_SEED.replace(
            "{path: ylecun/mnist}", "{path: uoft-cs/cifar100, input_feature: img, target_feature: fine_label}"
        )
        outputs = _open(tmp_path, text).model.node("stream.source").outputs
        assert [s.name for s in outputs if s.entry] == ["image", "class", "coarse_label"]

    def test_a_source_that_declares_no_entries_has_its_stream_only(self, tmp_path: Path) -> None:
        # and, in its stream box, the records it reads (`StreamBox`)
        wrap = _open(tmp_path, WRAPPED).model.node("stream.source")
        assert [s.name for s in wrap.outputs] == ["stream", "record"]

    def test_a_record_entry_read_from_a_declared_key_is_drawn_from_the_card_that_writes_it(
        self, tmp_path: Path
    ) -> None:
        model = _open(tmp_path, USER_SAVED).model
        assert _wires(model, "delivered") == [
            ("stream", "stream", "contract", "stream"),
            ("hugging_face_source", "class_names", "contract", "classes"),
            ("hugging_face_source", "image", "contract", "input"),
            ("hugging_face_source", "class", "contract", "target"),
        ]
        assert [w.type for w in model.wires if w.target == "contract"] == ["Stream", "List[str]", "Image", "Label"]

    def test_the_last_step_writing_the_key_is_the_card_it_is_read_from(self, tmp_path: Path) -> None:
        text = STEPS.replace("input: Image", "input: {type: Image, from: image}")
        model = _open(tmp_path, text).model
        assert ("stream.ops[0]", "image", "contract", "input") in _wires(model, "delivered")
        assert not [w for w in model.wires if w.target_socket == "input" and w.source == "source"]

    def test_a_key_no_card_declares_draws_no_wire_and_fills_the_socket(self, tmp_path: Path) -> None:
        document = _open(tmp_path, USER_SEED.replace("input: Image", "input: {type: Image, from: pixels}"))
        model = document.model
        assert not [w for w in model.wires if w.target_socket == "input"]
        assert model.node("contract").params["input"].value == "pixels"
        # the one problem is the vocabulary nobody wired yet — the entry is filled, not open
        assert [p.message.split(" at ")[0] for p in document.check()] == [
            "contract.classes (List[str]) is required and nothing is wired into it"
        ]


# ------------------------------------------------------------------------------------------------
# (a) into a root's output slot; the move-out
# ------------------------------------------------------------------------------------------------


class TestIntoARootsOutputSlot:

    def test_the_dataset_names_its_stream(self, tmp_path: Path) -> None:
        document = _open(tmp_path, TOP)
        assert document.add_wire("stream", "stream", "contract", "stream") == "stream"
        assert document.text.endswith(
            '    dataset:\n      from: stream\n      record: {input: Image}\n    classes: {type: "List[str]"}\n'
        )

    def test_a_slot_that_held_a_typed_list_is_replaced(self, tmp_path: Path) -> None:
        document = _open(tmp_path, LITERAL)
        document.add_wire("source", "class_names", "contract", "classes")
        assert document.text.endswith("    dataset: {from: stream}\n    classes: source\n")


# ------------------------------------------------------------------------------------------------
# the moved-out card is named after its class
# ------------------------------------------------------------------------------------------------


class TestTheMovedOutCardIsNamedAfterItsClass:
    """The key a card moved out of a slot takes: its class name in snake case — ``_`` before an uppercase letter that
    follows a lowercase letter or a digit, and before the last uppercase of an uppercase run that a lowercase follows —
    then ``_2``, ``_3`` … while it is TAKEN: a top-level key, a node, or a constructor parameter of any card, the
    slot's owner included."""

    @pytest.mark.parametrize(
        "class_path, key",
        [
            ("recordstream.sources.huggingface.HuggingFaceSource", "hugging_face_source"),
            ("recordstream.sources.files.FilesSource", "files_source"),
            ("somewhere.HTTPSource", "http_source"),
            ("somewhere.Mp3Source", "mp3_source"),
        ],
    )
    def test_the_key_is_the_class_name_in_snake_case(self, class_path: str, key: str) -> None:
        assert _snake(class_path) == key

    def test_a_files_source_moves_out_as_files_source(self, tmp_path: Path) -> None:
        document = _open(tmp_path, NESTED_FILES)
        assert document.add_wire("stream.source", "stream", "holder", "thing") == "files_source"
        assert document.text == (
            "files_source: !class:recordstream.sources.files.FilesSource {}\n"
            "stream: !class:recordstream.core.stream.Stream\n"
            "  source: !ref:files_source\n"
            "  ops: []\n"
            f"holder: !class:{MOD}.WireHolder {{size: 1, thing: !ref:files_source }}\n"
        )

    def test_a_taken_name_gets_the_next_free_suffix(self, tmp_path: Path) -> None:
        document = _open(tmp_path, TAKEN)
        assert document.add_wire("stream.source", "class_names", "contract", "classes") == "wire_source_2"
        assert document.text == (
            f"wire_source: !class:{MOD}.WireHolder {{size: 1}}\n"
            f"wire_source_2: !class:{MOD}.WireSource {{root: /a}}\n"
            "stream: !class:recordstream.core.stream.Stream\n"
            "  source: !ref:wire_source_2\n"
            "  ops: []\n"
            "contract: !class:recordstream.ops.contract.GraphContract\n"
            "  name: taken\n"
            "  gives:\n"
            "    dataset: {from: stream}\n"
            '    classes: {from: wire_source_2, type: "List[str]"}\n'
        )

    def test_a_class_named_like_a_parameter_of_another_card_is_taken(self, tmp_path: Path) -> None:
        """The CON case of the plain class name: ``holder`` takes a ``thing``, so a top-level ``thing`` would be handed
        to it too — the moved card takes ``thing_2``, and ``holder`` stays without one."""
        document = _open(tmp_path, BROADCAST)
        assert document.add_wire("stream.source", "stream", "user", "thing") == "thing_2"
        assert document.text == (
            f"holder: !class:{MOD}.WireHolder {{size: 1}}\n"
            f"thing_2: !class:{MOD}.Thing {{}}\n"
            "# the records\n"
            "stream: !class:recordstream.core.stream.Stream\n"
            "  source: !ref:thing_2\n"
            "  ops: []\n"
            f"user: !class:{MOD}.WireHolder {{size: 2, thing: !ref:thing_2 }}\n"
        )
        built = confluid.load(document.text)
        assert built["holder"].thing is None
        assert isinstance(built["user"].thing, Thing)
        assert built["stream"].source is built["user"].thing

    def test_a_class_named_like_a_parameter_of_the_slots_owner_is_taken(self, tmp_path: Path) -> None:
        """The owner is no exception: ``Source`` is ``source``, a parameter of the Stream that held it. Named
        ``source``, the card would stay in that Stream through confluid after the person removed the wire; as
        ``source_2`` the removal leaves the Stream without a source."""
        document = _open(tmp_path, OWNER)
        assert document.add_wire("stream.source", "stream", "holder", "thing") == "source_2"
        assert document.text.startswith(f"source_2: !class:{MOD}.Source {{}}\n")
        assert "  source: !ref:source_2\n" in document.text
        document.remove_wires([("source_2", "stream", "stream", "source")])
        built = confluid.load(document.text)
        assert built["stream"].source is None
        assert isinstance(built["holder"].thing, Source)


class TestTheMovedCardKeepsItsPlace:

    def test_the_wrapped_text_moves_whole_and_dedented(self, tmp_path: Path) -> None:
        document = _open(tmp_path, WRAPPED)
        document.add_wire("stream.source", "stream", "holder", "thing")
        assert document.text == (
            f"wire_wrap: !class:{MOD}.WireWrap\n"
            f"  inner: !class:{MOD}.WireSource {{root: /a}}\n"
            "stream: !class:recordstream.core.stream.Stream\n"
            "  source: !ref:wire_wrap\n"
            "  ops: []\n"
            f"holder: !class:{MOD}.WireHolder {{size: 1, thing: !ref:wire_wrap }}\n"
        )
        assert [node.name for node in document.model.nodes] == ["wire_wrap", "wire_wrap.inner", "stream", "holder"]


# ------------------------------------------------------------------------------------------------
# (b) into a slot or a parameter of any other card
# ------------------------------------------------------------------------------------------------


class TestIntoACardsSlot:
    def test_a_parameter_the_card_does_not_spell_is_inserted_as_a_reference(self, tmp_path: Path) -> None:
        document = _open(tmp_path, TOP)
        assert document.add_wire("source", "stream", "holder", "thing") == "source"
        assert f"holder: !class:{MOD}.WireHolder\n  thing: !ref:source\n  size: 1\n" in document.text
        assert ("source", "stream", "holder", "thing") in _wires(document.model, "ref")

    def test_a_value_the_card_spelled_is_replaced(self, tmp_path: Path) -> None:
        document = _open(tmp_path, WRAPPED.replace("{size: 1}", "{size: 1, thing: 5}"))
        document.add_wire("stream.source", "stream", "holder", "thing")
        assert f"holder: !class:{MOD}.WireHolder {{size: 1, thing: !ref:wire_wrap }}\n" in document.text

    def test_a_streams_source_slot_takes_a_top_level_source(self, tmp_path: Path) -> None:
        document = _open(tmp_path, STEPS)
        document.add_wire("spare", "stream", "stream", "source")
        assert "  source: !ref:spare\n" in document.text
        assert ("spare", "stream", "stream", "source") in _wires(document.model, "ref")


# ------------------------------------------------------------------------------------------------
# (c) a record entry into a record entry of the root
# ------------------------------------------------------------------------------------------------


class TestARecordEntry:
    def test_it_is_saved_as_the_key_the_entry_is_read_from(self, tmp_path: Path) -> None:
        document = _open(tmp_path, USER_ONE)
        assert document.add_wire("hugging_face_source", "image", "contract", "input") == "hugging_face_source"
        assert document.text == USER_TWO

    def test_a_nested_source_is_not_moved_out_for_it(self, tmp_path: Path) -> None:
        document = _open(tmp_path, USER_SEED)
        assert document.add_wire("stream.source", "image", "contract", "input") == "stream.source"
        assert document.text == USER_SEED.replace("input: Image", "input: {type: Image, from: image}")
        assert ("stream.source", "image", "contract", "input") in _wires(document.model, "delivered")

    def test_from_the_last_step_that_writes_it(self, tmp_path: Path) -> None:
        document = _open(tmp_path, STEPS)
        document.add_wire("stream.ops[0]", "image", "contract", "input")
        assert document.text.endswith("      record: {input: {type: Image, from: image}, target: Label}\n")


# ------------------------------------------------------------------------------------------------
# refused: what the editor cannot save yet
# ------------------------------------------------------------------------------------------------


class TestRefused:

    def test_an_unknown_node_names_the_nodes_there_are(self, tmp_path: Path) -> None:
        with pytest.raises(KeyError, match="no node 'nosuch'"):
            _open(tmp_path, TOP).add_wire("nosuch", "stream", "holder", "thing")


# ------------------------------------------------------------------------------------------------
# removing
# ------------------------------------------------------------------------------------------------


class TestRemoving:
    def test_an_entrys_wire_drops_the_key_it_is_read_from(self, tmp_path: Path) -> None:
        document = _open(tmp_path, USER_SAVED)
        document.remove_wires([("hugging_face_source", "image", "contract", "input")])
        assert document.text == USER_SAVED.replace("{type: Image, from: image}", "Image")

    def test_a_wire_into_a_required_slot_is_removed_although_the_slot_is_then_open(self, tmp_path: Path) -> None:
        document = _open(tmp_path, USER_SAVED)
        document.remove_wires([("hugging_face_source", "class_names", "contract", "classes")])
        assert "classes: hugging_face_source" not in document.text
        assert [p.message.split(" at ")[0] for p in document.check()] == [
            "contract.classes (List[str]) is required and nothing is wired into it"
        ]

    def test_a_reference_drops_its_pair_and_the_parameter_returns_to_its_default(self, tmp_path: Path) -> None:
        document = _open(tmp_path, TOP.replace("  size: 1\n", "  thing: !ref:source\n  size: 1\n"))
        document.remove_wires([("source", "stream", "holder", "thing")])
        assert document.text == TOP
        assert document.model.node("holder").params["thing"].spelled is False

    def test_a_card_whose_class_is_named_like_the_slot_moves_out_with_a_suffix(self, tmp_path: Path) -> None:
        """The CON case of the removal: ``Source`` is ``source``, the very parameter the removal empties — named
        ``source``, confluid would hand the card straight back into the Stream and keep the wire the person removed."""
        document = _open(tmp_path, OWNER)
        document.remove_wires([("stream.source", "stream", "stream", "source")])
        assert document.text.startswith(f"source_2: !class:{MOD}.Source {{}}\nstream: ")
        assert confluid.load(document.text)["stream"].source is None

    def test_a_record_wire_is_refused(self, tmp_path: Path) -> None:
        document = _open(tmp_path, STEPS)
        with pytest.raises(ValueError) as refused:
            document.remove_wires([("stream.ops[0]", "record", "stream.ops[1]", "record")])
        assert str(refused.value) == "This wire would change the order of the steps — the editor can't save that yet."

    def test_a_flow_wire_is_refused(self, tmp_path: Path) -> None:
        document = _open(tmp_path, FLOW)
        with pytest.raises(ValueError) as refused:
            document.remove_wires([("decode", "record", "rename", "record")])
        assert str(refused.value) == "The editor can't save wires in this kind of graph yet."


# ------------------------------------------------------------------------------------------------
# one edit, one undo
# ------------------------------------------------------------------------------------------------


# ------------------------------------------------------------------------------------------------
# a root's optional slots
# ------------------------------------------------------------------------------------------------


class TestAnOptionalSlot:
    """``classes: {type: "Optional[List[str]]"}`` — a slot the graph MAY deliver (the host has its own answer when
    it is left unwired): an input of the root without the required mark, after its record entries, saved and
    removed like an output slot."""

    def test_it_is_an_input_without_the_required_mark_after_the_record_entries(self, tmp_path: Path) -> None:
        contract = _open(tmp_path, FILES).model.node("contract")
        assert [(s.name, s.type, s.required, s.entry) for s in contract.inputs] == [
            ("stream", "Stream", True, ""),
            ("input", "Image", False, "input"),
            ("classes", "List[str]", False, ""),
        ]

    def test_left_unwired_it_is_no_problem(self, tmp_path: Path) -> None:
        """The CON case beside a required slot: ``stream`` unwired IS a problem, ``classes`` unwired is not."""
        assert _open(tmp_path, FILES).check() == []
        open_stream = _open(tmp_path, FILES.replace("      from: stream\n", ""), "open.yaml")
        assert [p.message.split(" at ")[0] for p in open_stream.check()] == [
            "contract.stream (Stream) is required and nothing is wired into it"
        ]

    def test_a_wire_into_it_is_saved_with_its_type(self, tmp_path: Path) -> None:
        document = _open(tmp_path, FILES_NAMES)
        assert document.add_wire("names", "class_names", "contract", "classes") == "names"
        assert document.text == FILES_NAMES.replace(OPEN_CLASSES, WIRED_CLASSES)
        assert ("names", "class_names", "contract", "classes") in _wires(document.model, "delivered")
        assert document.check() == []

    def test_removing_it_leaves_its_type_and_no_problem(self, tmp_path: Path) -> None:
        document = _open(tmp_path, FILES_NAMES.replace(OPEN_CLASSES, WIRED_CLASSES))
        document.remove_wires([("names", "class_names", "contract", "classes")])
        assert document.text == FILES_NAMES
        assert document.check() == []

    def test_a_typed_list_fills_it(self, tmp_path: Path) -> None:
        document = _open(tmp_path, FILES.replace(OPEN_CLASSES, "classes: [cat, dog]"))
        classes = document.model.node("contract").params["classes"]
        assert (classes.type, classes.value, classes.doc) == ("List[str]", ["cat", "dog"], DELIVERED_LITERALLY)
        assert document.check() == []


DRAWN = """\
drawn_by: !class:recordstream.views.ImageView
  entry: image
stream: !class:recordstream.core.stream.Stream
  source: [{a: 1}]
  ops: []
contract: !class:recordstream.ops.contract.GraphContract
  name: pictures
  gives:
    dataset: {from: stream}
    view: {type: "Optional[View]"}
"""


class TestAViewSlot:
    """``view: {type: "Optional[View]"}`` — the drawing view a graph's records are drawn by: a view's card offers a
    ``View``, and only a view meets the slot."""

    def test_a_views_card_offers_a_view(self, tmp_path: Path) -> None:
        view = _open(tmp_path, DRAWN).model.node("drawn_by")
        assert (view.kind, [(s.name, s.type) for s in view.outputs]) == ("value", [("object", "View")])

    def test_a_wire_from_a_view_is_saved_by_its_name(self, tmp_path: Path) -> None:
        document = _open(tmp_path, DRAWN)
        assert document.add_wire("drawn_by", "object", "contract", "view") == "drawn_by"
        assert document.text == DRAWN.replace("{type:", "{from: drawn_by, type:")
        assert document.check() == []

    def test_what_is_no_view_does_not_meet_it(self, tmp_path: Path) -> None:
        """CON: the stream is no view."""
        document = _open(tmp_path, DRAWN)
        assert "the types do not meet" in _refused(document, ("stream", "stream", "contract", "view"))
        assert document.text == DRAWN


# ------------------------------------------------------------------------------------------------
# the host card and its dashed wire — the files graph a host workspace seeds
# ------------------------------------------------------------------------------------------------

#: The line every removal of a host wire is refused with.
HOST_WIRE_REFUSED = "The host fills this when it runs the graph — it isn't a wire you can remove."


class TestTheFilesGraph:
    """The files graph a host workspace seeds, opened in the editor: the host card ``files`` —dashed→
    ``file_source.files``; ``file_source.stream → stream.source``; the read-image card's ``op → stream.ops[0]``;
    ``stream.stream → contract.stream``; ``stream.ops[0].image → contract.input``; ``contract.classes`` optional and
    unwired — and no problem."""

    def test_it_draws_the_host_card_the_dashed_wire_and_the_delivered_wires(self, tmp_path: Path) -> None:
        document = _open(tmp_path, FILES)
        model = document.model
        assert [(node.name, node.kind) for node in model.nodes] == [
            ("file_source", "source"),
            ("stream", "engine"),
            ("stream.ops[0]", "op"),
            ("contract", "contract"),
            ("<host>", "host"),
        ]
        assert [(w.kind, w.source, w.source_socket, w.target, w.target_socket) for w in model.wires] == [
            ("list", "stream.ops[0]", "op", "stream", "ops[0]"),
            ("ref", "file_source", "stream", "stream", "source"),
            ("delivered", "stream", "stream", "contract", "stream"),
            ("delivered", "stream.ops[0]", "image", "contract", "input"),
            ("host", "<host>", "files", "file_source", "files"),
        ]
        assert document.check() == []

    def test_the_host_card_carries_the_contracts_inputs_and_the_root_none(self, tmp_path: Path) -> None:
        model = _open(tmp_path, FILES).model
        host = model.node("<host>")
        assert (host.class_path, host.loc, host.params, host.inputs) == ("", "", {}, [])
        assert [(s.name, s.type, s.entry) for s in host.outputs] == [("files", "List[str]", "")]
        assert model.node("contract").outputs == []

    def test_a_graph_that_takes_nothing_has_an_empty_host_card(self, tmp_path: Path) -> None:
        """The CON case: a root without a ``takes`` block takes nothing from its host — an empty card, no host wire."""
        model = _open(tmp_path, FILES.replace('  takes:\n    values: {files: "List[str]"}\n', "")).model
        assert model.node("<host>").outputs == []
        assert _wires(model, "host") == []

    def test_read_images_image_is_read_off_the_built_op(self, tmp_path: Path) -> None:
        """``ReadImage.produces`` is a property that follows ``output`` — readable on the built op only, never on the
        class: the card shows ``image · Image``, and with ``output: picture`` it shows ``picture`` instead."""
        model = _open(tmp_path, FILES).model
        assert [(s.name, s.type, s.entry) for s in model.node("stream.ops[0]").outputs] == [
            ("record", "Record", ""),
            ("op", "Op", ""),
            ("image", "Image", "image"),
        ]
        renamed = _open(tmp_path, FILES.replace("output: image}", "output: picture}"), "renamed.yaml").model
        assert [s.name for s in renamed.node("stream.ops[0]").outputs if s.entry] == ["picture"]

    def test_drawing_read_images_image_into_input_saves_input_image(self, tmp_path: Path) -> None:
        document = _open(tmp_path, FILES.replace("{type: Image, from: image}", "Image"))
        assert document.add_wire("stream.ops[0]", "image", "contract", "input") == "stream.ops[0]"
        assert document.text == FILES
        assert ("stream.ops[0]", "image", "contract", "input") in _wires(document.model, "delivered")
        assert document.check() == []


class TestTheHostWire:
    """Where the host puts what it hands in: the parameter of that name on EXACTLY ONE card of the delivered stream's
    source chain — the stream, the card in its ``source`` slot, that card's own ``source`` … — the rule a host fills a
    graph's ``files`` by. Derived from the document's shape, never written, never removable."""

    def test_one_card_of_the_chain_takes_it_one_wire(self, tmp_path: Path) -> None:
        model = _open(tmp_path, FILES).model
        assert _wires(model, "host") == [("<host>", "files", "file_source", "files")]
        assert [w.type for w in model.wires if w.kind == "host"] == ["List[str]"]

    def test_the_chain_is_followed_through_a_card_between(self, tmp_path: Path) -> None:
        text = FILES.replace(
            "file_source: !class:recordstream.sources.files.FilesSource {}\n",
            f"file_source: !class:{MOD}.WireLimit\n  source: !class:recordstream.sources.files.FilesSource {{}}\n",
        )
        model = _open(tmp_path, text).model
        assert _wires(model, "host") == [("<host>", "files", "file_source.source", "files")]

    def test_two_cards_of_the_chain_take_it_no_wire(self, tmp_path: Path) -> None:
        text = FILES.replace(
            "file_source: !class:recordstream.sources.files.FilesSource {}\n",
            f"file_source: !class:{MOD}.WireListed\n  source: !class:recordstream.sources.files.FilesSource {{}}\n",
        )
        document = _open(tmp_path, text)
        assert _wires(document.model, "host") == []
        assert [s.name for s in document.model.node("<host>").outputs] == ["files"]  # the card is still drawn

    def test_no_card_of_the_chain_takes_it_no_wire(self, tmp_path: Path) -> None:
        text = FILES.replace("recordstream.sources.files.FilesSource {}", f"{MOD}.WireSource {{root: /a}}")
        document = _open(tmp_path, text)
        assert _wires(document.model, "host") == []
        assert document.check() == []


# ------------------------------------------------------------------------------------------------
# the user's case, end to end
# ------------------------------------------------------------------------------------------------


class TestTheUsersSourceGraph:

    def test_the_saved_text_names_every_wire_in_the_documents_own_spelling(self) -> None:
        """What a reader of the file sees: every wire as a plain name."""
        assert USER_SAVED.split("  gives:\n")[1] == (
            "    dataset:\n"
            "      from: stream\n"
            "      record: {input: {type: Image, from: image}, target: {type: Label, from: class}}\n"
            "    classes: hugging_face_source\n"
        )


def test_the_first_opening_in_a_process_knows_the_item_types_of_the_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A contract's entry of an item type whose module only the graph's step imports: the app's card hands it to the
    step that reads it by its type, on the first opening as on any other."""
    from recordstream import items

    (tmp_path / "late_probe_steps.py").write_text(
        "from confluid import configurable\n"
        "from recordstream.algorithm import Algorithm\n"
        "from recordstream.items import NDArrayItem, register_item\n\n\n"
        "@register_item\n"
        "class LateProbe(NDArrayItem):\n"
        '    """An item type no module of the package knows."""\n\n\n'
        '@configurable(category="op")\n'
        "class ReadLateProbe(Algorithm):\n"
        '    """Read it."""\n\n'
        "    def compute(self, probe: LateProbe) -> LateProbe:\n"
        "        return probe\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(items, "_ITEM_TYPES", dict(items._ITEM_TYPES))
    graph = tmp_path / "late.yaml"
    graph.write_text(
        "contract: !class:recordstream.ops.contract.GraphContract\n"
        "  name: late\n"
        "  takes:\n"
        "    record: {input: LateProbe}\n"
        "flow:\n"
        "  read:\n"
        "    op: !class:late_probe_steps.ReadLateProbe {}\n"
    )
    for _opening in range(2):
        wires = Graph.open(graph).model.wires
        assert [(w.source_socket, w.target) for w in wires if w.source == "<host>"] == [("input", "read")]
