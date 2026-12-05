"""A node is drawn from what its class DECLARES: its kind and its sockets.

The drawing (``flow/document.py``) gives every node a kind and typed sockets. A class declares them: its confluid
category names the kind (``op``, ``source`` …), or ``node_kind`` does when no category says it — a category is also
what puts a class in an editor's palette, so a class kept out of palettes declares ``node_kind``. ``sockets`` types
each wired slot and each ``@output`` that the engine grammar (``source``, ``ops`` …) does not. A class that declares
nothing is still drawn, from its shape and its annotations (``guesses`` lists what was guessed): a reader without
Python's introspection reads only the declarations, so recordstream's own classes guess nothing.
"""

from pathlib import Path
from typing import Dict, List, Optional

from confluid import configurable, get_registry, load_configurables, output

from recordstream import Image, Record
from recordstream.flow.document import Graph, guesses

MOD = __name__


@configurable(group="declarations-test")
class Callable:
    """Callable with a record, and declared a runnable: the declaration wins over the shape."""

    node_kind = "runnable"

    def run(self) -> None:
        return None

    def __call__(self, record: Record) -> Record:
        return record


@configurable(group="declarations-test")
class Shaped:
    """Declares nothing: drawn by its shape (callable with one argument: an op)."""

    def __call__(self, record: Record) -> Record:
        return record


@configurable(category="value", group="declarations-test")
class Typed:
    """A slot and an output typed by ``sockets``, not by their annotations.

    Args:
        picture: A picture handed in.
        other: An image the class does not wire: ``sockets`` does not name it.
    """

    sockets = {"picture": "Image", "level": "number"}

    def __init__(self, picture: object = None, other: Optional[Image] = None) -> None:
        self.picture = picture
        self.other = other

    @property
    @output
    def level(self) -> float:
        """The level found."""
        return 0.0


@configurable(category="value", group="declarations-test")
class Annotated:
    """Declares no sockets: its annotated slot is a socket by its annotation.

    Args:
        picture: A picture handed in.
    """

    def __init__(self, picture: Optional[Image] = None) -> None:
        self.picture = picture


def _model_of(tmp_path: Path, text: str) -> Graph:
    path = tmp_path / "graph.yaml"
    path.write_text(text)
    return Graph.open(path)


class TestKind:
    def test_a_declared_node_kind_is_the_nodes_kind_whatever_its_shape(self, tmp_path: Path) -> None:
        node = _model_of(tmp_path, f"thing: !class:{MOD}.Callable {{}}\n").model.node("thing")
        assert node.kind == "runnable"
        assert guesses(Callable) == []

    def test_a_class_that_declares_no_kind_is_drawn_by_its_shape_and_says_so(self, tmp_path: Path) -> None:
        node = _model_of(tmp_path, f"thing: !class:{MOD}.Shaped {{}}\n").model.node("thing")
        assert node.kind == "op"
        assert guesses(Shaped) == ["its kind, op, by its shape"]


class TestSockets:
    def test_a_declared_socket_types_a_slot_and_an_output(self, tmp_path: Path) -> None:
        node = _model_of(tmp_path, f"thing: !class:{MOD}.Typed {{}}\n").model.node("thing")
        assert [(s.name, s.type) for s in node.inputs] == [("picture", "Image")]
        assert ("level", "number") in [(s.name, s.type) for s in node.outputs]
        assert guesses(Typed) == []

    def test_a_class_without_sockets_has_its_slots_read_from_their_annotations(self, tmp_path: Path) -> None:
        node = _model_of(tmp_path, f"thing: !class:{MOD}.Annotated {{}}\n").model.node("thing")
        assert [(s.name, s.type) for s in node.inputs] == [("picture", "Image")]
        assert guesses(Annotated) == ["the slot picture, Image, by its annotation"]


def _own_classes(package: str) -> Dict[str, type]:
    load_configurables()
    registry = get_registry()
    found: Dict[str, type] = {}
    for name in registry.list_classes():
        try:
            cls = registry.get_class(name)
        except Exception:
            continue
        if isinstance(cls, type) and cls.__module__.split(".")[0] == package:
            found[f"{cls.__module__}.{cls.__qualname__}"] = cls
    return found


def test_recordstreams_own_classes_declare_what_they_are_drawn_as() -> None:
    guessed: List[str] = [
        f"{name}: {guess}" for name, cls in sorted(_own_classes("recordstream").items()) for guess in guesses(cls)
    ]
    assert guessed == []
