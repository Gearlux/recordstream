"""``DrawView`` — the op that writes a record's drawing as a plain picture entry."""

from typing import Any, Dict

import numpy as np
import pytest

from recordstream.items import Image
from recordstream.ops.view import DrawView
from recordstream.views import ImageView, ViewError, views_of
from tests.view_items import Wave, WaveView


def _wave() -> Wave:
    return Wave(samples=np.linspace(-1.0, 1.0, 32, dtype=np.float32))


def _drawn(record: Dict[str, Any], **settings: Any) -> Dict[str, Any]:
    out = DrawView(**settings)(record)
    assert out is not None
    return out


def test_a_record_without_the_entry_gets_its_drawing_without_layers() -> None:
    record = {"wave": _wave()}
    raster = WaveView(entry="wave").render(record)
    out = _drawn(record)
    picture = out["image"]
    assert isinstance(picture, Image) and picture.dtype == np.uint8
    assert picture.shape == (1, 32, 3)
    assert np.array_equal(np.asarray(picture), raster.rgb("viridis", low=raster.low, high=raster.high))
    assert out["wave"] is record["wave"]


def test_a_picture_in_colour_is_written_as_it_is_without_its_boxes() -> None:
    pixels = np.random.default_rng(1).integers(0, 255, (6, 7, 3), dtype=np.uint8)
    record = {"image": Image(pixels)}
    out = _drawn(record, output="drawing")
    assert np.array_equal(np.asarray(out["drawing"]), pixels)
    assert out["image"] is record["image"]


def test_a_record_holding_the_entry_is_left_as_it_is() -> None:
    record = {"wave": _wave(), "image": Image(np.zeros((2, 2, 3), dtype=np.uint8))}
    out = DrawView()(record)
    assert out is not None and out["image"] is record["image"] and out == record


def test_a_view_given_draws_instead_of_the_records_own() -> None:
    plane = np.linspace(0.0, 1.0, 12, dtype=np.float32).reshape(3, 4)
    record = {"plane": Image(plane), "wave": _wave()}
    view = ImageView(entry="plane", colormap="magma")
    out = _drawn(record, view=view)
    raster = view.render(record)
    assert np.array_equal(np.asarray(out["image"]), raster.rgb("magma", low=raster.low, high=raster.high))
    assert not np.array_equal(np.asarray(out["image"]), np.asarray(_drawn(record)["image"]))
    assert views_of(record, own=view).drawing is view


def test_the_picture_entry_is_where_the_records_default_picture_is_looked_for() -> None:
    pixels = np.full((2, 3, 3), 9, dtype=np.uint8)
    out = _drawn({"photo": Image(pixels)}, output="drawing", picture="photo")
    assert np.array_equal(np.asarray(out["drawing"]), pixels)


def test_a_record_nothing_draws_is_refused_in_words() -> None:
    with pytest.raises(ViewError) as caught:
        DrawView()({"note": "a quiet start", "count": 3})
    words = str(caught.value)
    assert "note" in words and "count" in words and "nothing draws" in words


def test_the_op_says_the_entry_it_leaves_a_picture_in() -> None:
    assert DrawView(output="colour").produces == {"colour": "Image"}
