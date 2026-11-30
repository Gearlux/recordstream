"""The payloads a drawing view answers with: a raster before it is coloured, and the boxes lying on it."""

import json
from typing import Any

import numpy as np
import pytest

from recordstream.frames import IDENTITY
from recordstream.ops.image import Colormap, ConvertToImage, value_to_image
from recordstream.payloads import (
    BOX_COLOURS,
    MASK_COLOURS,
    Axis,
    Overlay,
    PayloadError,
    Raster,
    Scatter,
    Series,
    Table,
    payload_from_json,
    payload_json,
)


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


def _boxes(name: str, *rows: "list[float]") -> Overlay:
    return Overlay(name=name, boxes=np.array(rows, dtype=np.float64).reshape(-1, 4), canvas=(1000, 1000))


def _ring(shape: "tuple[int, int]", left: int, top: int, right: int, bottom: int, colour: Any) -> np.ndarray:
    """A black picture with one outline drawn by hand: the cells from ``left`` to ``right`` and ``top`` to ``bottom``,
    both ends included."""
    drawn = np.zeros(shape + (3,), dtype=np.uint8)
    drawn[top, left : right + 1] = colour
    drawn[bottom, left : right + 1] = colour
    drawn[top : bottom + 1, left] = colour
    drawn[top : bottom + 1, right] = colour
    return drawn


class TestTheBoxesAreOutlinedOverTheColouredRaster:
    def _raster(self, shape: "tuple[int, int]", *overlays: Overlay, x: Axis = Axis(), y: Axis = Axis()) -> Raster:
        return Raster(data=np.zeros(shape + (3,), dtype=np.uint8), x=x, y=y, overlays=list(overlays))

    def test_a_box_is_outlined_on_the_cells_it_covers(self) -> None:
        raster = self._raster((12, 16), _boxes("found", [2, 3, 8, 7]))
        # half-open: the box covers columns 2 to 7 and rows 3 to 6
        assert np.array_equal(raster.outlined(raster.rgb()), _ring((12, 16), 2, 3, 7, 6, BOX_COLOURS[0]))

    def test_on_a_smaller_raster_it_is_outlined_on_the_cells_its_place_falls_in(self) -> None:
        # a 1024-cell picture drawn 256 cells wide: one cell is 4 of its pixels
        quarter = Axis(label="x", unit="px", step=4.0)
        raster = self._raster((256, 256), _boxes("found", [100, 40, 300, 200]), x=quarter, y=quarter)
        assert np.array_equal(raster.outlined(raster.rgb()), _ring((256, 256), 25, 10, 74, 49, BOX_COLOURS[0]))

    def test_a_box_part_of_a_cell_wide_is_the_cells_it_touches(self) -> None:
        halves = Axis(step=2.0)
        raster = self._raster((6, 8), _boxes("found", [3, 3, 8, 7]), x=halves, y=halves)
        # columns 1.5 to 4: cells 1 to 3; rows 1.5 to 3.5: cells 1 to 3
        assert np.array_equal(raster.outlined(raster.rgb()), _ring((6, 8), 1, 1, 3, 3, BOX_COLOURS[0]))

    def test_on_an_axis_that_falls_a_box_is_outlined_on_the_cells_it_covers(self) -> None:
        # a waterfall's frequency, highest at the top: row i covers 10 - i down to 9 - i, so 3 to 6 is rows 4 to 6
        falling = Axis(label="frequency", unit="Hz", start=10.0, step=-1.0)
        raster = self._raster((10, 16), _boxes("found", [2, 3, 8, 6]), y=falling)
        assert np.array_equal(raster.outlined(raster.rgb()), _ring((10, 16), 2, 4, 7, 6, BOX_COLOURS[0]))

    def test_a_box_smaller_than_a_cell_is_the_one_cell_it_lies_in(self) -> None:
        raster = self._raster((6, 8), _boxes("found", [2.2, 3.1, 2.4, 3.3]))
        assert np.array_equal(raster.outlined(raster.rgb()), _ring((6, 8), 2, 3, 2, 3, BOX_COLOURS[0]))

    def test_on_a_part_of_the_picture_a_box_reaching_out_of_it_is_cut_at_its_edge(self) -> None:
        # the part from x = 8 to 16: the box from 4 to 12 has no left side in it; a box from 20 to 24 is not in it
        part = Axis(label="x", unit="px", start=8.0, step=1.0)
        raster = self._raster((8, 8), _boxes("found", [4, 2, 12, 6], [20, 2, 24, 6]), x=part)
        expected = np.zeros((8, 8, 3), dtype=np.uint8)
        expected[2, 0:4] = BOX_COLOURS[0]
        expected[5, 0:4] = BOX_COLOURS[0]
        expected[2:6, 3] = BOX_COLOURS[0]
        assert np.array_equal(raster.outlined(raster.rgb()), expected)

    def test_each_set_of_boxes_is_outlined_in_its_own_colour_and_a_mask_in_none(self) -> None:
        mask = Overlay(name="mask", boxes=np.zeros((0, 4)), canvas=(12, 16), kind="mask", cells=np.ones((12, 16)))
        truth, found = _boxes("truth", [1, 1, 5, 5]), _boxes("found", [8, 4, 14, 10])
        raster = self._raster((12, 16), truth, mask, found)
        assert raster.box_colours() == {"truth": BOX_COLOURS[0], "found": BOX_COLOURS[1]}
        expected = _ring((12, 16), 1, 1, 4, 4, BOX_COLOURS[0]) + _ring((12, 16), 8, 4, 13, 9, BOX_COLOURS[1])
        assert np.array_equal(raster.outlined(raster.rgb()), expected)

    def test_past_the_last_colour_the_colours_come_round_again(self) -> None:
        sets = [_boxes(f"set{index}", [0, 0, 1, 1]) for index in range(len(BOX_COLOURS) + 1)]
        colours = self._raster((4, 4), *sets).box_colours()
        assert list(colours.values()) == [*BOX_COLOURS, BOX_COLOURS[0]]

    def test_a_raster_without_boxes_is_its_colours_as_they_are(self) -> None:
        pixels = np.random.default_rng(4).integers(0, 255, (6, 8, 3), dtype=np.uint8)
        plain = Raster(data=pixels)
        empty = Raster(data=pixels, overlays=[_boxes("none")])
        assert plain.box_colours() == {} and np.array_equal(plain.outlined(plain.rgb()), pixels)
        assert np.array_equal(empty.outlined(empty.rgb()), pixels)

    def test_the_colours_handed_in_and_the_raster_are_never_drawn_on(self) -> None:
        pixels = np.zeros((6, 8, 3), dtype=np.uint8)
        raster = Raster(data=pixels, overlays=[_boxes("found", [1, 1, 4, 4])])
        coloured = raster.rgb()  # a colour picture's colours are its own pixels
        assert raster.outlined(coloured).any()
        assert not coloured.any() and not raster.data.any()

    def test_a_box_whose_place_is_not_a_number_is_not_drawn(self) -> None:
        raster = self._raster((6, 8), _boxes("found", [np.nan, 1, 4, 4], [1, 1, 3, 3]))
        assert np.array_equal(raster.outlined(raster.rgb()), _ring((6, 8), 1, 1, 2, 2, BOX_COLOURS[0]))

    def test_colours_of_another_raster_are_refused(self) -> None:
        raster = self._raster((6, 8), _boxes("found", [1, 1, 3, 3]))
        with pytest.raises(PayloadError, match=r"colours of shape \(8, 6, 3\) — this raster is coloured \(6, 8, 3\)"):
            raster.outlined(np.zeros((8, 6, 3), dtype=np.uint8))


def _mask(name: str, cells: "list[list[int]]", values: "list[int] | None" = None) -> Overlay:
    """A mask lying on a raster of its own size; ``values`` are the classes its rows name (the whole mask's)."""
    ids = np.array(cells, dtype=np.int64)
    columns = {"value": list(values)} if values is not None else {}
    return Overlay(name=name, boxes=np.zeros((0, 4)), canvas=ids.shape, kind="mask", cells=ids, columns=columns)


class TestTheMasksAreTintedOverTheColouredRaster:
    def _grey(self, shape: "tuple[int, int]" = (2, 3)) -> np.ndarray:
        """A picture of one colour, (100, 101, 0) in every cell."""
        return np.broadcast_to(np.array([100, 101, 0], dtype=np.uint8), shape + (3,)).copy()

    def test_a_cell_is_half_its_colour_and_half_its_classs_a_half_rounded_up(self) -> None:
        raster = Raster(data=self._grey(), overlays=[_mask("mask", [[0, 1, 0], [1, 0, 1]])])
        tinted = raster.tinted(raster.rgb())
        # class 0: (100 + 31 + 1) // 2, (101 + 119 + 1) // 2, (0 + 180 + 1) // 2
        # class 1: (100 + 255 + 1) // 2, (101 + 127 + 1) // 2, (0 + 14 + 1) // 2
        assert MASK_COLOURS[0] == (31, 119, 180) and MASK_COLOURS[1] == (255, 127, 14)
        assert tinted[0, 0].tolist() == [66, 110, 90] and tinted[1, 1].tolist() == [66, 110, 90]
        assert tinted[0, 1].tolist() == [178, 114, 7] and tinted[1, 0].tolist() == [178, 114, 7]

    def test_a_negative_id_is_background_and_keeps_its_colour(self) -> None:
        raster = Raster(data=self._grey(), overlays=[_mask("mask", [[-1, 0, -1], [-1, -1, -1]])])
        tinted = raster.tinted(raster.rgb())
        assert tinted[0, 1].tolist() == [66, 110, 90]
        untouched = np.ones((2, 3), dtype=bool)
        untouched[0, 1] = False
        assert (tinted[untouched] == [100, 101, 0]).all()

    def test_each_class_has_its_colour_by_its_id_and_past_the_last_the_colours_come_round_again(self) -> None:
        last = len(MASK_COLOURS)
        mask = _mask("mask", [[0, 1, last]], values=[0, 1, last])
        raster = Raster(data=self._grey((1, 3)), overlays=[_boxes("found", [0, 0, 1, 1]), mask])
        assert raster.mask_colours() == {"mask": {0: MASK_COLOURS[0], 1: MASK_COLOURS[1], last: MASK_COLOURS[0]}}
        tinted = raster.tinted(raster.rgb())
        assert tinted[0, 2].tolist() == tinted[0, 0].tolist()

    def test_the_colours_are_every_class_the_whole_mask_holds_whatever_part_is_drawn(self) -> None:
        # the part drawn holds class 0 alone; the mask's rows name 0 and 2
        raster = Raster(data=self._grey((1, 2)), overlays=[_mask("mask", [[0, 0]], values=[0, 2])])
        assert raster.mask_colours() == {"mask": {0: MASK_COLOURS[0], 2: MASK_COLOURS[2]}}

    def test_a_mask_without_rows_is_coloured_by_the_classes_its_cells_hold(self) -> None:
        raster = Raster(data=self._grey(), overlays=[_mask("mask", [[3, -1, 3], [5, 5, -1]])])
        assert raster.mask_colours() == {"mask": {3: MASK_COLOURS[3], 5: MASK_COLOURS[5]}}

    def test_masks_are_tinted_in_the_records_order_each_over_the_one_before(self) -> None:
        first, second = _mask("first", [[0]]), _mask("second", [[1]])
        raster = Raster(data=self._grey((1, 1)), overlays=[first, second])
        # (100, 101, 0) half with class 0 gives (66, 110, 90); that half with class 1 gives (161, 119, 52)
        assert raster.tinted(raster.rgb())[0, 0].tolist() == [161, 119, 52]

    def test_a_raster_without_a_mask_is_its_colours_as_they_are(self) -> None:
        pixels = np.random.default_rng(5).integers(0, 255, (6, 8, 3), dtype=np.uint8)
        raster = Raster(data=pixels, overlays=[_boxes("found", [1, 1, 4, 4])])
        assert raster.mask_colours() == {} and np.array_equal(raster.tinted(raster.rgb()), pixels)

    def test_the_colours_handed_in_and_the_raster_are_never_drawn_on(self) -> None:
        pixels = self._grey()
        raster = Raster(data=pixels, overlays=[_mask("mask", [[0, 0, 0], [0, 0, 0]])])
        coloured = raster.rgb()  # a colour picture's colours are its own pixels
        assert not np.array_equal(raster.tinted(coloured), pixels)
        assert (coloured == [100, 101, 0]).all() and (raster.data == [100, 101, 0]).all()

    def test_colours_of_another_raster_are_refused(self) -> None:
        raster = Raster(data=self._grey(), overlays=[_mask("mask", [[0, 0, 0], [0, 0, 0]])])
        with pytest.raises(PayloadError, match=r"colours of shape \(3, 2, 3\) — this raster is coloured \(2, 3, 3\)"):
            raster.tinted(np.zeros((3, 2, 3), dtype=np.uint8))


class TestASeriesIsLinesOverOneAxis:
    def test_it_holds_its_positions_in_the_order_given_rising_or_falling(self) -> None:
        falling = np.array([2.43e9, 2.42e9, 2.41e9, 2.40e9])
        series = Series(x=falling, lines={"level": [-90.0, -62.0, -60.0, -91.0]}, x_label="frequency", x_unit="Hz")
        assert series.x.tolist() == falling.tolist() and series.lines["level"].tolist() == [-90.0, -62.0, -60.0, -91.0]
        assert (series.x_label, series.x_unit, series.y_label, series.y_unit, series.step) == (
            "frequency",
            "Hz",
            "",
            "",
            None,
        )

    def test_several_lines_share_the_axis_in_the_order_given(self) -> None:
        series = Series(x=[0, 1, 2], lines={"held": [1, 2, 3], "1": [3, 2, 1]})
        assert list(series.lines) == ["held", "1"]

    def test_a_line_of_another_length_is_refused(self) -> None:
        with pytest.raises(PayloadError, match=r"the line 'level' has 3 values for 4 positions"):
            Series(x=[0, 1, 2, 3], lines={"level": [1, 2, 3]})

    def test_a_series_without_a_line_is_refused(self) -> None:
        with pytest.raises(PayloadError, match="a Series holds one or more lines"):
            Series(x=[0, 1, 2], lines={})

    def test_positions_that_are_no_row_of_numbers_are_refused(self) -> None:
        with pytest.raises(PayloadError, match=r"x is one row of numbers, got shape \(2, 2\)"):
            Series(x=[[0, 1], [2, 3]], lines={"a": [1, 2]})


class TestAScatterIsPointsWithAnId:
    def test_it_holds_an_id_and_two_coordinates_per_point(self) -> None:
        scatter = Scatter(ids=["set#0", "set#1"], x=[1.0, 2.0], y=[3.0, 4.0], value=["cat", "dog"], value_label="class")
        assert (
            scatter.ids == ["set#0", "set#1"] and scatter.x.tolist() == [1.0, 2.0] and scatter.y.tolist() == [3.0, 4.0]
        )
        assert scatter.z is None and scatter.value == ["cat", "dog"]

    def test_counts_that_differ_are_refused(self) -> None:
        with pytest.raises(PayloadError, match=r"2 ids, 2 x, 3 y"):
            Scatter(ids=["a", "b"], x=[1, 2], y=[1, 2, 3])
        with pytest.raises(PayloadError, match=r"1 values for 2 points"):
            Scatter(ids=["a", "b"], x=[1, 2], y=[1, 2], value=[0.5])
        with pytest.raises(PayloadError, match=r"3 z for 2 points"):
            Scatter(ids=["a", "b"], x=[1, 2], y=[1, 2], z=[1, 2, 3])

    def test_an_id_used_twice_is_refused_by_name(self) -> None:
        with pytest.raises(PayloadError, match=r"the id 'set#0' names more than one point"):
            Scatter(ids=["set#0", "set#1", "set#0"], x=[1, 2, 3], y=[1, 2, 3])


class TestATableIsColumnsOrAMatrix:
    def test_named_columns_give_a_row_per_place(self) -> None:
        table = Table(columns={"class": ["cat", "dog"], "boxes": [3, 1]})
        assert table.rows() == [{"class": "cat", "boxes": 3}, {"class": "dog", "boxes": 1}]

    def test_columns_of_different_lengths_are_refused(self) -> None:
        with pytest.raises(PayloadError, match=r"the column 'boxes' has 1 values and 'class' has 2"):
            Table(columns={"class": ["cat", "dog"], "boxes": [3]})

    def test_a_matrix_has_a_label_per_row_and_per_column(self) -> None:
        table = Table(matrix=[[5, 1], [0, 7], [2, 2]], row_labels=["a", "b", "c"], column_labels=["x", "y"])
        assert table.matrix is not None and table.matrix.shape == (3, 2)
        assert (table.row_title, table.column_title) == ("", "")
        assert table.rows() == [{"": "a", "x": 5, "y": 1}, {"": "b", "x": 0, "y": 7}, {"": "c", "x": 2, "y": 2}]

    def test_a_side_that_does_not_match_its_labels_is_refused(self) -> None:
        with pytest.raises(
            PayloadError, match=r"the matrix has 2 rows and 2 row labels, 2 columns and 3 column labels"
        ):
            Table(matrix=[[1, 2], [3, 4]], row_labels=["a", "b"], column_labels=["x", "y", "z"])

    def test_a_table_is_one_or_the_other(self) -> None:
        with pytest.raises(PayloadError, match="a Table holds named columns or a matrix, not both"):
            Table(columns={"a": [1]}, matrix=[[1]], row_labels=["r"], column_labels=["c"])
        with pytest.raises(PayloadError, match="a Table holds named columns or a matrix — it was given neither"):
            Table()


class TestAPayloadsJsonForm:
    def _three(self) -> "list[Any]":
        return [
            Series(x=[0.0, 0.5, 1.0], lines={"a": [1.0, 2.0, 3.0], "b": [3, 2, 1]}, x_label="t", x_unit="s", step=0.5),
            Scatter(
                ids=["s#0@boxes.0", "s#1@boxes.0"],
                x=[4.0, 8.0],
                y=[2.0, 6.0],
                z=[0.0, 1.0],
                value=["cat", 2],
                x_label="width",
                x_unit="px",
                y_label="height",
                y_unit="px",
                value_label="class",
            ),
            Table(columns={"class": ["cat", "dog"], "boxes": [3, 1]}),
            Table(
                matrix=[[5, 1], [0, 7]],
                row_labels=["cat", "dog"],
                column_labels=["cat", "dog"],
                row_title="true",
                column_title="predicted",
            ),
        ]

    def test_the_form_says_what_the_payload_is(self) -> None:
        assert [payload_json(payload)["payload"] for payload in self._three()] == [
            "series",
            "scatter",
            "table",
            "table",
        ]

    def test_the_form_is_plain_json(self) -> None:
        for payload in self._three():
            json.loads(json.dumps(payload_json(payload), allow_nan=False))

    def test_a_payload_read_back_from_its_form_is_the_same_payload(self) -> None:
        for payload in self._three():
            again = payload_from_json(json.loads(json.dumps(payload_json(payload))))
            assert type(again) is type(payload) and payload_json(again) == payload_json(payload)
        series = payload_from_json(payload_json(self._three()[0]))
        assert isinstance(series, Series) and list(series.lines) == ["a", "b"] and series.step == 0.5

    def test_lines_keep_their_order_whatever_their_names(self) -> None:
        form = payload_json(Series(x=[0, 1], lines={"10": [1, 2], "2": [3, 4]}))
        assert [line["name"] for line in form["lines"]] == ["10", "2"]

    def test_a_number_that_is_not_finite_is_a_gap(self) -> None:
        form = payload_json(Series(x=[0.0, 1.0, 2.0], lines={"a": [1.0, float("nan"), float("inf")]}))
        assert form["lines"][0]["values"] == [1.0, None, None]
        again = payload_from_json(form)
        assert isinstance(again, Series) and np.isnan(again.lines["a"][1:]).all()

    def test_a_form_of_no_known_payload_is_refused(self) -> None:
        with pytest.raises(PayloadError, match=r"'pie' is no payload — a form says series, scatter or table"):
            payload_from_json({"payload": "pie"})

    def test_a_raster_has_no_json_form(self) -> None:
        with pytest.raises(PayloadError, match="a Raster is sent as a picture"):
            payload_json(Raster(data=np.zeros((2, 2), dtype=np.uint8)))  # type: ignore[arg-type]  # the refusal
