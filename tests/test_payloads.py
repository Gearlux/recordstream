"""The payloads a drawing view answers with: a raster before it is coloured, and the boxes lying on it."""

import numpy as np
import pytest

from recordstream.frames import IDENTITY
from recordstream.ops.image import Colormap, ConvertToImage, value_to_image
from recordstream.payloads import Axis, Overlay, Raster


def _plane(seed: int = 0, shape: "tuple[int, int]" = (12, 20)) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


class TestAnAxis:
    def test_a_cell_covers_one_step_of_the_axis(self) -> None:
        axis = Axis(label="x", unit="px", start=0.0, step=2.5)
        assert axis.cell(5.0) == 2.0
        assert axis.cell(np.array([0.0, 2.5, 10.0])).tolist() == [0.0, 1.0, 4.0]

    def test_an_axis_may_start_anywhere(self) -> None:
        assert Axis(label="time", unit="s", start=10.0, step=0.5).cell(11.0) == 2.0

    def test_an_axis_says_nothing_until_told(self) -> None:
        assert Axis() == Axis(label="", unit="", start=0.0, step=1.0)


class TestARasterIsColoured:
    def test_a_colour_picture_is_its_own_pixels_whatever_the_colormap(self) -> None:
        pixels = np.random.default_rng(1).integers(0, 255, (6, 8, 3), dtype=np.uint8)
        raster = Raster(data=pixels)
        assert raster.kind == "picture" and raster.low is None and raster.high is None
        assert np.array_equal(raster.rgb("viridis"), pixels)
        assert np.array_equal(raster.rgb("gray", low=10.0, high=20.0), pixels)

    @pytest.mark.parametrize("colormap", ["viridis", "gray", "magma"])
    def test_a_plane_is_coloured_over_its_own_range_as_the_one_renderer_colours_it(self, colormap: Colormap) -> None:
        plane = _plane()
        raster = Raster(data=plane, kind="values", low=float(plane.min()), high=float(plane.max()))
        assert np.array_equal(raster.rgb(colormap), value_to_image(plane, colormap=colormap, max_size=0))

    def test_another_range_colours_the_same_data_again(self) -> None:
        plane = _plane(2)
        raster = Raster(data=plane, kind="values", low=float(plane.min()), high=float(plane.max()))
        paint = ConvertToImage(colormap="magma", vmin=-0.5, vmax=1.5, width=None, height=None, field="v", output="out")
        expected = np.asarray(paint({"v": plane})["out"])
        assert np.array_equal(raster.rgb("magma", low=-0.5, high=1.5), expected)
        assert not np.array_equal(raster.rgb("magma"), expected)

    def test_one_end_given_keeps_the_other(self) -> None:
        plane = _plane(3)
        low, high = float(plane.min()), float(plane.max())
        raster = Raster(data=plane, kind="values", low=low, high=high)
        assert np.array_equal(raster.rgb("gray", high=high), raster.rgb("gray"))
        assert np.array_equal(raster.rgb("gray", low=0.0), raster.rgb("gray", low=0.0, high=high))

    def test_a_plane_one_cell_high_is_still_coloured(self) -> None:
        strip = np.linspace(0.0, 1.0, 16, dtype=np.float32).reshape(1, 16)
        drawn = Raster(data=strip, kind="values", low=0.0, high=1.0).rgb("gray")
        assert (
            drawn.shape == (1, 16, 3) and drawn[0, 0].tolist() == [0, 0, 0] and drawn[0, -1].tolist() == [255, 255, 255]
        )

    def test_a_plane_that_is_not_finite_anywhere_is_drawn_dark(self) -> None:
        nothing = np.full((4, 4), np.nan, dtype=np.float32)
        assert np.array_equal(
            Raster(data=nothing, kind="values", low=0.0, high=0.0).rgb("gray"), np.zeros((4, 4, 3), dtype=np.uint8)
        )


class TestAnOverlay:
    def _overlay(self) -> Overlay:
        return Overlay(
            name="detections",
            boxes=np.array([[4.0, 6.0, 20.0, 30.0], [1.0, 2.0, 3.0, 4.0]]),
            canvas=(48, 64),
            columns={"label": ["dog", "cat"], "score": [0.875, 0.25], "snr_db": [12.5, -3.0]},
        )

    def test_a_row_per_box_with_every_column(self) -> None:
        assert self._overlay().rows() == [
            {"box": [4.0, 6.0, 20.0, 30.0], "label": "dog", "score": 0.875, "snr_db": 12.5},
            {"box": [1.0, 2.0, 3.0, 4.0], "label": "cat", "score": 0.25, "snr_db": -3.0},
        ]

    def test_boxes_stated_in_the_rasters_own_pixels_are_placed_where_they_are(self) -> None:
        overlay = self._overlay()
        assert overlay.into == IDENTITY
        assert overlay.placed().tolist() == overlay.boxes.tolist()

    def test_boxes_stated_in_another_raster_are_placed_through_the_mapping(self) -> None:
        overlay = Overlay(
            name="b", boxes=np.array([[8.0, 12.0, 40.0, 60.0]]), canvas=(96, 128), into=(0.5, 0.5, 0.0, 0.0)
        )
        assert overlay.placed().tolist() == [[4.0, 6.0, 20.0, 30.0]]
        assert overlay.rows() == [{"box": [8.0, 12.0, 40.0, 60.0]}]  # a row states the box as the set states it

    def test_a_set_without_boxes_has_no_rows(self) -> None:
        empty = Overlay(name="b", boxes=np.zeros((0, 4)), canvas=(8, 8), columns={"label": []})
        assert empty.rows() == [] and empty.placed().shape == (0, 4)


class TestAMaskAsAnOverlay:
    def _overlay(self) -> Overlay:
        return Overlay(
            name="mask",
            boxes=np.zeros((0, 4)),
            canvas=(4, 4),
            kind="mask",
            cells=np.array([[0, 0], [2, -1]]),
            classes=["a", "b", "c"],
            columns={"value": [0, 2], "label": ["a", "c"], "share": [0.5, 0.25]},
        )

    def test_a_row_per_class_it_holds_and_no_box(self) -> None:
        assert self._overlay().rows() == [
            {"value": 0, "label": "a", "share": 0.5},
            {"value": 2, "label": "c", "share": 0.25},
        ]

    def test_it_places_no_boxes(self) -> None:
        assert self._overlay().placed().shape == (0, 4)

    def test_a_set_of_boxes_is_the_kind_an_overlay_is_unless_told(self) -> None:
        boxes = Overlay(name="b", boxes=np.array([[0.0, 0.0, 1.0, 1.0]]), canvas=(4, 4))
        assert boxes.kind == "boxes" and boxes.cells is None and boxes.classes is None
