"""``ExamplePicture`` — the example record a host shows a step on."""

import numpy as np
import pytest
from confluid import get_registry

from recordstream import Boxes, Image, item_data
from recordstream.ops.target import ResizeDetection
from recordstream.sources.example import ExamplePicture


def test_it_is_offered_as_an_example() -> None:
    registry = get_registry()
    offered = [registry.get_class(key) for key in registry.list_classes(category="source", role="example")]
    assert ExamplePicture in offered


def test_its_one_record_is_a_picture_with_three_boxes() -> None:
    source = ExamplePicture()
    record = source[0]
    assert len(source) == 1 and item_data(record["image"]).shape == (480, 640, 3)
    assert record["target"].canvas == (480, 640) and len(record["target"].boxes) == 3
    with pytest.raises(IndexError):
        source[1]


def test_it_declares_its_two_entries() -> None:
    assert ExamplePicture.produces == {"image": "Image", "target": "Boxes"}


def test_a_resize_moves_its_boxes_with_it() -> None:
    resized = ResizeDetection(width=320, height=320)(ExamplePicture()[0])
    assert np.asarray(resized["target"].boxes)[0] == pytest.approx([32, 32, 112, 138.67], abs=0.01)


def test_each_read_is_the_example_as_shipped() -> None:
    first = ExamplePicture()[0]
    item_data(first["image"])[:] = 0
    assert item_data(ExamplePicture()[0]["image"]).any()
