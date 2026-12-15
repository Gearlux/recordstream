"""A record's picture as a payload: rendered once, coloured as often as asked, with the boxes that lie on it.

The pixels are the one renderer's (``recordstream.ops.image.value_to_image``): every test that says "as the one
renderer draws it" compares byte for byte.
"""

import io
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Dict, Tuple

import confluid
import numpy as np
import pytest
from confluid import configurable
from confluid.registry import get_registry
from PIL import Image as PILImage

from recordstream import items as items_module
from recordstream import views as views_module
from recordstream.describe import Field, describe_record
from recordstream.exceptions import RecordstreamError
from recordstream.items import Boxes, Image, Mask, item_value
from recordstream.ops.image import Colormap, ConvertToImage, value_to_image
from recordstream.payloads import Axis, Overlay, Raster
from recordstream.views import ImageView, View, ViewError, default_view, layer_shown, layers, views_for, views_of
from tests import view_items
from tests.view_items import Wave, WaveView

RNG = np.random.default_rng(7)


def _pixels(*shape: int) -> np.ndarray:
    return RNG.integers(0, 255, shape, dtype=np.uint8)


def _numbers(*shape: int) -> np.ndarray:
    return RNG.normal(size=shape).astype(np.float32)


def _holed() -> np.ndarray:
    plane = _numbers(20, 30)
    plane[0, 0], plane[1, 1], plane[2, 2] = np.nan, np.inf, -np.inf
    return plane


def _drawn(value: Any, size: Any = None) -> Raster:
    return ImageView(entry="v").render({"v": value}, size=size)


#: A value and what its raster is: a picture (uint8, bool or colour) or values (one plane of measured numbers).
VALUES: Dict[str, Tuple[Any, str]] = {
    "uint8 colour": (Image(_pixels(20, 30, 3)), "picture"),
    "uint8 plane": (Image(_pixels(20, 30)), "picture"),
    "float plane": (Image(_numbers(20, 30)), "values"),
    "float plane with holes": (_holed(), "values"),
    "int16 plane": (Image(RNG.integers(-500, 500, (20, 30)).astype(np.int16)), "values"),
    "float64 plane": (RNG.normal(size=(20, 30)), "values"),
    "bool mask": (Mask(RNG.random((20, 30)) > 0.5), "picture"),
    "class mask": (Mask(RNG.integers(0, 4, (20, 30))), "values"),
    "one plane last": (Image(_numbers(20, 30, 1)), "values"),
    "one plane first, bare": (_numbers(1, 20, 30), "values"),
    "planes first, bare": (_pixels(3, 20, 30), "picture"),
    "four planes first, bare": (_pixels(4, 20, 30), "picture"),
    "RGBA": (Image(_pixels(20, 30, 4)), "picture"),
    "two planes": (Image(_pixels(20, 30, 2)), "picture"),
    "nine planes": (_numbers(20, 30, 9), "picture"),
    "float colour": (Image(RNG.random((20, 30, 3)).astype(np.float32)), "picture"),
    "uint16 colour": (Image(RNG.integers(0, 4000, (20, 30, 3)).astype(np.uint16)), "picture"),
    "constant plane": (np.zeros((20, 30), dtype=np.float32), "values"),
}


class TestTheTwoStepsDrawWhatTheOneRendererDraws:
    @pytest.mark.parametrize("colormap", ["viridis", "gray"])
    @pytest.mark.parametrize("name", list(VALUES))
    def test_rendered_then_coloured_byte_for_byte(self, name: str, colormap: Colormap) -> None:
        value, _ = VALUES[name]
        expected = value_to_image(item_value(value), colormap=colormap, max_size=0)
        assert np.array_equal(_drawn(value).rgb(colormap), expected)

    @pytest.mark.parametrize("name", list(VALUES))
    def test_the_record_is_described_with_the_size_that_is_drawn(self, name: str) -> None:
        value, _ = VALUES[name]
        assert describe_record({"v": value})["v"].raster == _drawn(value).data.shape[:2]

    @pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
    def test_a_pil_picture(self, mode: str) -> None:
        picture = PILImage.fromarray(_pixels(20, 30, 3)).convert(mode)
        raster = _drawn(picture)
        assert raster.kind == "picture" and raster.data.shape == (20, 30, 3)
        assert np.array_equal(raster.rgb(), value_to_image(picture, max_size=0))
        described = describe_record({"v": picture})["v"]
        assert described.raster == (20, 30) and described.type != "Image"  # PIL's class is named like the item

    def test_a_tensor(self) -> None:
        torch = pytest.importorskip("torch")
        planes = torch.rand((3, 20, 30))
        heat = torch.randn((20, 30))
        assert np.array_equal(_drawn(planes).rgb(), value_to_image(planes, max_size=0))
        assert np.array_equal(_drawn(heat).rgb("magma"), value_to_image(heat, colormap="magma", max_size=0))
        assert _drawn(heat).kind == "values"


class TestPictureOrValues:
    @pytest.mark.parametrize("name", list(VALUES))
    def test_values_are_one_plane_of_numbers_that_are_neither_uint8_nor_yes_or_no(self, name: str) -> None:
        value, kind = VALUES[name]
        raster = _drawn(value)
        assert raster.kind == kind
        if kind == "values":
            assert raster.data.dtype == np.float32 and raster.data.ndim == 2
        else:
            assert raster.data.dtype == np.uint8

    def test_a_plane_keeps_its_range_and_a_colour_picture_has_none(self) -> None:
        plane = _holed()
        raster = _drawn(plane)
        finite = plane[np.isfinite(plane)]
        assert (raster.low, raster.high) == (float(finite.min()), float(finite.max()))
        grey = _drawn(Image(np.array([[3, 9], [200, 40]], dtype=np.uint8)))
        assert (grey.low, grey.high) == (3.0, 200.0)
        colour = _drawn(Image(_pixels(4, 4, 3)))
        assert colour.low is None and colour.high is None

    def test_values_are_kept_as_they_were_measured(self) -> None:
        plane = _holed()
        assert np.array_equal(_drawn(plane).data, plane, equal_nan=True)


class TestAnImageDeclaringPlanesFirstIsReadAsDeclared:
    def test_where_the_shape_alone_says_the_same_nothing_changes(self) -> None:
        declared = Image(_pixels(3, 20, 30), layout="CHW")
        assert np.array_equal(_drawn(declared).rgb(), value_to_image(item_value(declared), max_size=0))

    def test_three_planes_three_wide(self) -> None:
        planes = _pixels(3, 8, 3)
        raster = _drawn(Image(planes, layout="CHW"))
        assert np.array_equal(raster.data, np.transpose(planes, (1, 2, 0)))
        assert value_to_image(planes, max_size=0).shape[:2] == (3, 8)  # read by its shape alone: 3 high, 8 wide

    def test_two_planes_show_the_first(self) -> None:
        planes = _pixels(2, 8, 10)
        raster = _drawn(Image(planes, layout="CHW"))
        assert raster.data.shape == (8, 10, 3)
        assert all(np.array_equal(raster.data[..., plane], planes[0]) for plane in range(3))

    def test_five_planes_three_high_show_the_first_three(self) -> None:
        planes = _pixels(5, 3, 7)
        raster = _drawn(Image(planes, layout="CHW"))
        assert np.array_equal(raster.data, np.transpose(planes, (1, 2, 0))[..., :3])

    def test_one_plane_is_a_plane(self) -> None:
        plane = _numbers(1, 8, 10)
        raster = _drawn(Image(plane, layout="CHW"))
        assert raster.kind == "values" and np.array_equal(raster.data, plane[0])

    @pytest.mark.parametrize("shape", [(3, 20, 30), (3, 8, 3), (2, 8, 10), (5, 3, 7), (1, 8, 10), (4, 4, 4)])
    def test_the_record_is_described_with_the_size_that_is_drawn(self, shape: Tuple[int, ...]) -> None:
        declared = Image(_pixels(*shape), layout="CHW")
        assert describe_record({"v": declared})["v"].raster == _drawn(declared).data.shape[:2] == shape[1:]


class TestAtMostASize:
    @pytest.mark.parametrize("size", [7, 16, 30, 64])
    @pytest.mark.parametrize("name", ["uint8 colour", "RGBA", "planes first, bare", "float colour", "two planes"])
    def test_a_colour_picture_is_the_one_renderers_at_that_size(self, name: str, size: int) -> None:
        value, _ = VALUES[name]
        expected = value_to_image(item_value(value), max_size=size)
        assert np.array_equal(_drawn(value, size).rgb(), expected)

    @pytest.mark.parametrize("name", ["uint8 plane", "float plane with holes", "int16 plane", "bool mask"])
    def test_a_plane_within_the_size_is_the_one_renderers(self, name: str) -> None:
        value, _ = VALUES[name]
        expected = value_to_image(item_value(value), colormap="magma", max_size=30)
        assert np.array_equal(_drawn(value, 30).rgb("magma"), expected)

    @pytest.mark.parametrize("size", [7, 16, 29])
    def test_values_are_resized_before_they_are_coloured_and_keep_the_whole_pictures_range(self, size: int) -> None:
        plane = _holed()
        raster = _drawn(plane, size)
        finite = plane[np.isfinite(plane)]
        low, high = float(finite.min()), float(finite.max())
        height, width = value_to_image(plane, max_size=size).shape[:2]
        folded = np.nan_to_num(plane, nan=low, posinf=high, neginf=low)
        resized = np.asarray(
            PILImage.fromarray(folded).resize((width, height), PILImage.Resampling.BILINEAR), dtype=np.float32
        )
        assert raster.kind == "values" and (raster.low, raster.high) == (low, high)
        assert np.array_equal(raster.data, resized)
        paint = ConvertToImage(
            colormap="viridis", vmin=low, vmax=high, width=None, height=None, keys={"array": "v", "image": "o"}
        )
        assert np.array_equal(raster.rgb("viridis"), np.asarray(paint({"v": resized})["o"]))

    def test_a_grey_picture_is_resized_as_grey(self) -> None:
        grey = _pixels(20, 30)
        raster = _drawn(Image(grey), 15)
        expected = np.asarray(PILImage.fromarray(grey).resize((15, 10), PILImage.Resampling.BILINEAR))
        assert raster.kind == "picture" and np.array_equal(raster.data, expected)
        assert (raster.low, raster.high) == (float(grey.min()), float(grey.max()))

    def test_a_picture_is_never_enlarged(self) -> None:
        assert _drawn(Image(_pixels(20, 30, 3)), 512).data.shape == (20, 30, 3)

    def test_the_axes_say_where_a_cell_lies_in_the_stored_picture(self) -> None:
        whole = _drawn(Image(_pixels(20, 30, 3)))
        assert whole.x == Axis(label="x", unit="px", start=0.0, step=1.0)
        assert whole.y == Axis(label="y", unit="px", start=0.0, step=1.0)
        small = _drawn(Image(_pixels(20, 30, 3)), 7)
        assert small.data.shape[:2] == (4, 7)
        assert small.x == Axis(label="x", unit="px", start=0.0, step=30 / 7)
        assert small.y == Axis(label="y", unit="px", start=0.0, step=5.0)

    @pytest.mark.parametrize("size", [0, -3])
    def test_a_size_under_one_is_refused(self, size: int) -> None:
        with pytest.raises(ViewError, match=f"size must be 1 or more, got {size}"):
            _drawn(Image(_pixels(4, 4, 3)), size)


class TestWhichEntryIsDrawn:
    def _record(self) -> Dict[str, Any]:
        return {"crop": Image(_pixels(4, 6, 3)), "image": Image(_pixels(8, 10, 3)), "file": "a/1.png"}

    def test_the_default_picture_when_none_is_named(self) -> None:
        record = self._record()
        assert np.array_equal(ImageView().render(record).data, np.asarray(record["image"]))

    def test_the_entry_named(self) -> None:
        record = self._record()
        assert np.array_equal(ImageView(entry="crop").render(record).data, np.asarray(record["crop"]))

    def test_the_default_picture_may_be_another_entry(self) -> None:
        record = self._record()
        assert np.array_equal(ImageView(picture="crop").render(record).data, np.asarray(record["crop"]))

    def test_without_an_image_entry_the_first_image(self) -> None:
        record = {"heat": _numbers(4, 4), "input": Image(_pixels(4, 6, 3))}
        assert np.array_equal(ImageView().render(record).data, np.asarray(record["input"]))

    def test_any_entry_with_a_raster_can_be_named(self) -> None:
        record = {"image": Image(_pixels(4, 6, 3)), "heat": _numbers(4, 4)}
        assert ImageView(entry="heat").render(record).kind == "values"

    def test_the_record_is_left_as_it_was(self) -> None:
        record = self._record()
        before = {key: (id(value), np.array(value, copy=True)) for key, value in record.items()}
        ImageView().render(record, size=4)
        assert list(record) == list(before)
        assert all(
            id(record[key]) == held and np.array_equal(record[key], copy) for key, (held, copy) in before.items()
        )


class TestWhatCannotBeDrawnIsRefused:
    def test_it_is_a_recordstream_error_and_a_value_error(self) -> None:
        assert issubclass(ViewError, RecordstreamError) and issubclass(ViewError, ValueError)

    def test_an_entry_the_record_lacks(self) -> None:
        with pytest.raises(ViewError, match=r"the record has no entry 'nope' — it has: image, file"):
            ImageView(entry="nope").render({"image": Image(_pixels(4, 4, 3)), "file": "a.png"})

    def test_a_record_without_a_picture(self) -> None:
        with pytest.raises(
            ViewError, match=r"the record holds no picture: no entry 'image' with a raster and no Image — it has: file"
        ):
            ImageView().render({"file": "a.png"})

    def test_text(self) -> None:
        with pytest.raises(ViewError, match=r"the entry 'file' \(str\) has no raster — a picture is drawn of"):
            ImageView(entry="file").render({"file": "a/1.png"})

    def test_an_array_of_another_shape_names_its_shape(self) -> None:
        with pytest.raises(ViewError, match=r"the entry 'embedding' \(ndarray, shape \(16,\), float32\) has no raster"):
            ImageView(entry="embedding").render({"embedding": _numbers(16)})

    def test_complex_numbers(self) -> None:
        with pytest.raises(ViewError, match=r"the entry 'iq' \(ndarray, shape \(4, 4\), complex64\) has no raster"):
            ImageView(entry="iq").render({"iq": np.zeros((4, 4), dtype=np.complex64)})


class TestTheBoxesOnAPicture:
    def _record(self) -> Dict[str, Any]:
        return {
            "image": Image(_pixels(48, 64, 3)),
            "model_input": Image(_pixels(24, 32, 3)),
            "boxes": Boxes(boxes=[[4, 6, 20, 30]], labels=[1], canvas=(48, 64), classes=["cat", "dog"]),
            "detections": Boxes(boxes=[[2, 3, 10, 15]], labels=[0], scores=[0.9], canvas=(24, 32)),
            "far": Boxes(boxes=[[8, 12, 40, 60]], canvas=(96, 128)),
            "loose": Boxes(boxes=[[1, 2, 3, 4]]),
        }

    def test_each_picture_gets_the_sets_lying_on_it_in_the_records_order(self) -> None:
        record = self._record()
        assert [overlay.name for overlay in ImageView().render(record).overlays] == ["boxes", "far", "loose"]
        assert [overlay.name for overlay in ImageView(entry="model_input").render(record).overlays] == ["detections"]

    def test_a_set_is_placed_in_the_pictures_pixels(self) -> None:
        on = {overlay.name: overlay for overlay in ImageView().render(self._record()).overlays}
        assert on["boxes"].canvas == (48, 64) and on["boxes"].placed().tolist() == [[4.0, 6.0, 20.0, 30.0]]
        assert on["far"].canvas == (96, 128) and on["far"].into == (0.5, 0.5, 0.0, 0.0)
        assert on["far"].placed().tolist() == [[4.0, 6.0, 20.0, 30.0]]
        assert on["loose"].canvas == (48, 64) and on["loose"].placed().tolist() == [[1.0, 2.0, 3.0, 4.0]]

    def test_a_smaller_raster_keeps_the_boxes_where_they_are_stated(self) -> None:
        raster = ImageView().render(self._record(), size=32)
        placed = raster.overlays[0].placed()
        assert raster.data.shape[:2] == (24, 32) and placed.tolist() == [[4.0, 6.0, 20.0, 30.0]]
        assert raster.x.cell(placed[:, [0, 2]]).tolist() == [[2.0, 10.0]]
        assert raster.y.cell(placed[:, [1, 3]]).tolist() == [[3.0, 15.0]]

    def test_a_row_per_box_with_its_columns(self) -> None:
        boxes = Boxes(
            boxes=np.array([[4, 6, 20, 30], [1, 2, 3, 4]], dtype=np.float32),
            labels=np.array([1, 0]),
            scores=np.array([0.875, 0.25], dtype=np.float32),
            canvas=(48, 64),
            extras={"snr_db": np.array([12.5, -3.0]), "note": "of the whole set", "pair": (1, 2), "three": [1, 2, 3]},
            classes=["cat", "dog"],
        )
        overlay = ImageView().render({"image": Image(_pixels(48, 64, 3)), "found": boxes}).overlays[0]
        assert overlay.rows() == [
            {"box": [4.0, 6.0, 20.0, 30.0], "label": "dog", "score": 0.875, "snr_db": 12.5},
            {"box": [1.0, 2.0, 3.0, 4.0], "label": "cat", "score": 0.25, "snr_db": -3.0},
        ]

    def test_a_label_is_named_only_by_classes_that_reach_it(self) -> None:
        def labels(**given: Any) -> Any:
            boxes = Boxes(boxes=[[0, 0, 1, 1], [0, 0, 2, 2], [0, 0, 3, 3]], canvas=(8, 8), **given)
            return ImageView().render({"image": Image(_pixels(8, 8, 3)), "b": boxes}).overlays[0].columns.get("label")

        assert labels(labels=[1, 0, 5], classes=["cat", "dog"]) == ["dog", "cat", 5]
        assert labels(labels=[1, 0, 5]) == [1, 0, 5]
        assert labels(labels=["dog", "cat", "bird"], classes=["cat", "dog"]) == ["dog", "cat", "bird"]
        assert labels(labels=[True, False, True], classes=["cat", "dog"]) == [True, False, True]
        assert labels() is None

    def test_a_set_without_boxes_is_still_on_its_picture(self) -> None:
        record = {"image": Image(_pixels(8, 8, 3)), "none": Boxes(boxes=[], labels=[], canvas=(8, 8))}
        overlay = ImageView().render(record).overlays[0]
        assert overlay.boxes.shape == (0, 4) and overlay.rows() == []

    def test_boxes_held_as_tensors(self) -> None:
        torch = pytest.importorskip("torch")
        boxes = Boxes(
            boxes=torch.tensor([[4.0, 6.0, 20.0, 30.0]]),
            labels=torch.tensor([1]),
            scores=torch.tensor([0.5]),
            canvas=(48, 64),
            classes=["cat", "dog"],
        )
        overlay = ImageView().render({"image": Image(_pixels(48, 64, 3)), "found": boxes}).overlays[0]
        assert overlay.rows() == [{"box": [4.0, 6.0, 20.0, 30.0], "label": "dog", "score": 0.5}]

    def test_a_picture_of_values_holds_boxes_too(self) -> None:
        record = {"image": Image(_numbers(48, 64)), "boxes": Boxes(boxes=[[4, 6, 20, 30]], canvas=(48, 64))}
        raster = ImageView().render(record)
        assert raster.kind == "values" and raster.overlays[0].placed().tolist() == [[4.0, 6.0, 20.0, 30.0]]


class TestTheViewIsConfigured:
    def test_it_builds_with_no_argument(self) -> None:
        view = ImageView()
        assert (view.entry, view.picture) == ("", "image")

    def test_it_comes_back_from_yaml_with_its_settings(self) -> None:
        back = confluid.load(confluid.dump(ImageView(entry="crop", picture="spectrum")))
        assert isinstance(back, ImageView) and (back.entry, back.picture) == ("crop", "spectrum")

    def test_a_view_states_the_colormap_its_planes_are_drawn_in(self) -> None:
        """Every view carries ``colormap``: what draws its payload asks ``rgb(view.colormap)``."""
        assert (View().colormap, ImageView().colormap, StripView().colormap) == ("viridis", "viridis", "viridis")
        record = {"heat": Image(_numbers(6, 8))}
        view = ImageView(entry="heat", colormap="plasma")
        raster = view.render(record)
        assert np.array_equal(raster.rgb(view.colormap), raster.rgb("plasma"))
        assert not np.array_equal(raster.rgb(view.colormap), raster.rgb())  # CON: recordstream's own colours

    def test_its_colormap_comes_back_from_yaml(self) -> None:
        back = confluid.load(confluid.dump(ImageView(entry="heat", colormap="magma")))
        assert isinstance(back, ImageView) and back.colormap == "magma"


@configurable(category="view")
class StripView(View):
    """A view a domain might ship: a vector drawn as a strip one cell high.

    Args:
        entry: The record entry to draw.
    """

    def __init__(self, entry: str = "") -> None:
        super().__init__(entry=entry)

    @classmethod
    def draws(cls, field: Field) -> bool:
        return field.shape is not None and len(field.shape) == 1

    def render(self, record: Dict[str, Any], *, size: Any = None) -> Raster:
        strip = np.asarray(record[self.entry], dtype=np.float32).reshape(1, -1)
        return Raster(data=strip, kind="values", low=float(strip.min()), high=float(strip.max()))


class TestWhichViewsADatasetAllows:
    def _record(self) -> Dict[str, Any]:
        return {
            "image": Image(_pixels(8, 10, 3)),
            "heat": _numbers(8, 10),
            "boxes": Boxes(boxes=[[1, 2, 3, 4]], canvas=(8, 10)),
            "embedding": _numbers(16),
            "file": "a/1.png",
        }

    def test_each_entry_a_view_draws_names_its_views_and_the_rest_are_left_out(self) -> None:
        allowed = views_for(describe_record(self._record()))
        assert allowed == {"image": [ImageView], "heat": [ImageView], "embedding": [StripView]}

    def test_a_view_named_for_an_entry_draws_it(self) -> None:
        record = self._record()
        for entry, views in views_for(describe_record(record)).items():
            raster = views[0](entry=entry).render(record)
            assert isinstance(raster, Raster), entry

    def test_the_image_view_draws_what_has_a_raster(self) -> None:
        assert ImageView.draws(Field(type="ndarray", shape=(8, 10), dtype="float32", raster=(8, 10)))
        assert not ImageView.draws(Field(type="ndarray", shape=(16,), dtype="float32"))
        assert not ImageView.draws(Field(type="str"))
        assert not ImageView.draws(Field(type="Boxes", frame="image", canvas=(8, 10)))

    def test_a_view_is_found_by_its_category(self) -> None:
        registry = get_registry()
        assert {"ImageView", "StripView"} <= registry.list_classes(category="view")
        assert issubclass(ImageView, View) and getattr(ImageView, "__confluid_category__") == "view"

    def test_a_view_that_draws_nothing_and_renders_nothing_says_so(self) -> None:
        assert View.draws(Field(type="Image", raster=(8, 10))) is False
        with pytest.raises(NotImplementedError, match="View draws nothing itself"):
            View(entry="image").render(self._record())

    def test_a_class_in_the_category_that_cannot_say_what_it_draws_is_refused_by_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class Lost:
            pass

        registry = get_registry()
        listed, found = registry.list_classes, registry.get_class

        def with_lost(*args: Any, **kwargs: Any) -> Any:
            names = listed(*args, **kwargs)
            return names | {"Lost"} if kwargs.get("category") == "view" else names

        monkeypatch.setattr(registry, "list_classes", with_lost)
        monkeypatch.setattr(registry, "get_class", lambda name, **kw: Lost if name == "Lost" else found(name, **kw))
        with pytest.raises(ViewError, match=r"Lost is registered as a view and has no draws\(field\)"):
            views_for(describe_record(self._record()))


class TestTheDefaultView:
    """``default_view``: the view a record is drawn by when no one names one — built, naming its entry."""

    def test_a_record_holding_a_picture_is_drawn_by_the_image_view(self) -> None:
        view = default_view({"image": Image(_pixels(8, 10, 3)), "embedding": _numbers(16)})
        assert type(view) is ImageView and view.entry == ""

    def test_a_record_without_a_picture_is_drawn_by_the_first_view_offered_for_its_first_entry(self) -> None:
        view = default_view({"file": "a/1.png", "embedding": _numbers(16)})
        assert type(view) is StripView and view.entry == "embedding"

    def test_a_record_no_view_draws_has_none(self) -> None:
        assert default_view({"file": "a/1.png"}) is None


class TestWhichLayerIsShown:
    """``layer_shown``: a layer is drawn as the person switched it, else a set of boxes is and a mask is not."""

    def _overlay(self, name: str, kind: str) -> Any:
        return type("Layer", (), {"name": name, "kind": kind})()

    def test_unswitched_boxes_are_drawn_and_a_mask_is_not(self) -> None:
        assert layer_shown(self._overlay("boxes", "boxes"), {}) is True
        assert layer_shown(self._overlay("mask", "mask"), {}) is False

    def test_a_switch_wins(self) -> None:
        assert layer_shown(self._overlay("boxes", "boxes"), {"boxes": False}) is False
        assert layer_shown(self._overlay("mask", "mask"), {"mask": True}) is True


def _part(array: np.ndarray, extent: Tuple[float, float, float, float], size: Tuple[int, int]) -> np.ndarray:
    """The part ``extent`` of the WHOLE ``array`` at ``size`` (width, height), as PIL makes it in one call."""
    made = PILImage.fromarray(array).resize(size, PILImage.Resampling.BILINEAR, box=extent)
    return np.asarray(made, dtype=array.dtype)


#: Parts of a picture 60 high and 96 wide: all of it, an inner part, one between pixels, each corner and edge.
EXTENTS = [
    (0, 0, 96, 60),
    (20, 10, 68, 40),
    (10.5, 20.25, 70.75, 50.5),
    (0, 0, 12, 9),
    (84, 51, 96, 60),
    (0, 30, 96, 31),
    (40, 0, 41, 60),
]
SIZES = [(64, 40), (256, 256), (7, 5), (96, 60)]


class TestAPartOfAPicture:
    @pytest.mark.parametrize("size", SIZES)
    @pytest.mark.parametrize("extent", EXTENTS)
    def test_a_part_in_colour_is_the_whole_picture_resampled_over_that_part(
        self, extent: Tuple[float, float, float, float], size: Tuple[int, int]
    ) -> None:
        pixels = _pixels(60, 96, 3)
        tile = ImageView().render({"image": Image(pixels)}, extent=extent, size=size)
        assert tile.kind == "picture" and tile.data.shape == (size[1], size[0], 3)
        assert np.array_equal(tile.data, _part(pixels, extent, size))

    @pytest.mark.parametrize("size", SIZES)
    @pytest.mark.parametrize("extent", EXTENTS)
    def test_a_part_of_values_is_the_whole_plane_resampled_and_keeps_the_whole_range(
        self, extent: Tuple[float, float, float, float], size: Tuple[int, int]
    ) -> None:
        plane = _numbers(60, 96)
        tile = ImageView().render({"image": plane}, extent=extent, size=size)
        assert tile.kind == "values" and (tile.low, tile.high) == (float(plane.min()), float(plane.max()))
        assert np.array_equal(tile.data, _part(plane, extent, size))

    def test_a_part_of_a_grey_picture(self) -> None:
        grey = _pixels(60, 96)
        tile = ImageView().render({"image": Image(grey)}, extent=(20, 10, 68, 40), size=(64, 40))
        assert tile.kind == "picture" and np.array_equal(tile.data, _part(grey, (20, 10, 68, 40), (64, 40)))

    def test_a_cell_that_is_not_finite_is_read_as_the_low_end_before_the_part_is_made(self) -> None:
        plane = _numbers(60, 96)
        plane[25, 40] = np.nan
        finite = plane[np.isfinite(plane)]
        folded = np.nan_to_num(plane, nan=float(finite.min()))
        tile = ImageView().render({"image": plane}, extent=(20, 10, 68, 40), size=(64, 40))
        assert np.isfinite(tile.data).all() and np.array_equal(tile.data, _part(folded, (20, 10, 68, 40), (64, 40)))

    def test_a_part_without_a_size_is_cut_out_as_it_is(self) -> None:
        pixels, plane = _pixels(60, 96, 3), _numbers(60, 96)
        assert np.array_equal(
            ImageView().render({"image": Image(pixels)}, extent=(20, 10, 68, 40)).data, pixels[10:40, 20:68]
        )
        assert np.array_equal(ImageView().render({"image": plane}, extent=(20, 10, 68, 40)).data, plane[10:40, 20:68])

    def test_a_number_as_the_size_bounds_the_longest_side_of_the_part_and_never_enlarges_it(self) -> None:
        pixels = _pixels(60, 96, 3)
        small = ImageView().render({"image": Image(pixels)}, extent=(20, 10, 68, 40), size=16)
        assert small.data.shape == (10, 16, 3) and np.array_equal(small.data, _part(pixels, (20, 10, 68, 40), (16, 10)))
        kept = ImageView().render({"image": Image(pixels)}, extent=(20, 10, 68, 40), size=512)
        assert np.array_equal(kept.data, pixels[10:40, 20:68])

    def test_a_pair_as_the_size_gives_exactly_that_many_cells_of_the_whole_picture(self) -> None:
        pixels = _pixels(60, 96, 3)
        whole = ImageView().render({"image": Image(pixels)}, size=(200, 50))
        assert whole.data.shape == (50, 200, 3) and np.array_equal(whole.data, _part(pixels, (0, 0, 96, 60), (200, 50)))

    def test_the_axes_say_which_part_the_cells_cover(self) -> None:
        tile = ImageView().render({"image": Image(_pixels(60, 96, 3))}, extent=(20, 10, 68, 40), size=(96, 15))
        assert tile.x == Axis(label="x", unit="px", start=20.0, step=0.5)
        assert tile.y == Axis(label="y", unit="px", start=10.0, step=2.0)

    def test_the_boxes_stay_where_they_are_stated_and_the_axes_find_them_in_the_part(self) -> None:
        record = {"image": Image(_pixels(60, 96, 3)), "boxes": Boxes(boxes=[[30, 20, 50, 30]], canvas=(60, 96))}
        tile = ImageView().render(record, extent=(20, 10, 68, 40), size=(96, 15))
        placed = tile.overlays[0].placed()
        assert placed.tolist() == [[30.0, 20.0, 50.0, 30.0]]
        assert tile.x.cell(placed[:, [0, 2]]).tolist() == [[20.0, 60.0]]
        assert tile.y.cell(placed[:, [1, 3]]).tolist() == [[5.0, 10.0]]

    @pytest.mark.parametrize(
        ("extent", "said"),
        [
            ((20, 10, 20, 40), r"the extent \(20, 10, 20, 40\) has no area"),
            ((20, 40, 68, 10), r"the extent \(20, 40, 68, 10\) has no area"),
            (
                (-1, 0, 50, 50),
                r"the extent \(-1, 0, 50, 50\) reaches outside the picture, which is 96 wide and 60 high",
            ),
            ((0, 0, 97, 60), r"the extent \(0, 0, 97, 60\) reaches outside the picture, which is 96 wide and 60 high"),
            ((0, 0, 50), r"an extent is \(x0, y0, x1, y1\) in the picture's pixels, got \(0, 0, 50\)"),
            ((0, 0, float("nan"), 5), r"an extent is \(x0, y0, x1, y1\) in the picture's pixels"),
        ],
        ids=["no width", "upside down", "left of the picture", "right of it", "three numbers", "not a number"],
    )
    def test_a_part_that_is_no_part_of_the_picture_is_refused(self, extent: Any, said: str) -> None:
        with pytest.raises(ViewError, match=said):
            ImageView().render({"image": Image(_pixels(60, 96, 3))}, extent=extent, size=(8, 8))

    @pytest.mark.parametrize(
        "size", [(0, 5), (5, -1), (5,), (1.5, 2)], ids=["no width", "under one", "one number", "a half"]
    )
    def test_a_size_that_is_no_number_of_cells_is_refused(self, size: Any) -> None:
        with pytest.raises(
            ViewError, match=r"size is the longest side \(a number\) or \(width, height\), each 1 or more"
        ):
            ImageView().render({"image": Image(_pixels(60, 96, 3))}, size=size)


def _held_records() -> Dict[str, Dict[str, Any]]:
    """A record of each kind of picture 60 high and 96 wide, with boxes and a mask lying on it."""
    planes = _pixels(3, 60, 96)
    holed = _numbers(60, 96)
    holed[5, 7], holed[30, 40], holed[59, 95] = np.nan, np.inf, -np.inf
    lying = {
        "boxes": Boxes(boxes=[[30, 20, 50, 30], [0, 0, 96, 60]], canvas=(60, 96)),
        "mask": Mask(np.repeat(np.arange(6, dtype=np.int64), 10)[:, None].repeat(96, axis=1)),
    }
    return {
        "colour": {"image": Image(_pixels(60, 96, 3)), **lying},
        "grey": {"image": Image(_pixels(60, 96)), **lying},
        "values": {"image": _numbers(60, 96), **lying},
        "values not finite": {"image": holed, **lying},
        "planes first": {"image": Image(planes, layout="CHW"), **lying},
    }


def _same_raster(held: Raster, rendered: Raster) -> None:
    assert held.data.dtype == rendered.data.dtype and np.array_equal(held.data, rendered.data, equal_nan=True)
    assert (held.kind, held.low, held.high, held.x, held.y) == (
        rendered.kind,
        rendered.low,
        rendered.high,
        rendered.x,
        rendered.y,
    )
    assert [(o.name, o.kind) for o in held.overlays] == [(o.name, o.kind) for o in rendered.overlays]
    for mine, theirs in zip(held.overlays, rendered.overlays):
        assert np.array_equal(mine.placed(), theirs.placed())
        if mine.cells is None or theirs.cells is None:
            assert mine.cells is None and theirs.cells is None
        else:
            assert np.array_equal(mine.cells, theirs.cells)


class TestAHeldPicture:
    """A caller drawing many parts of one picture holds it: each part as ``render`` draws it, the whole picture read
    once."""

    @pytest.mark.parametrize("kind", list(_held_records()))
    def test_every_part_of_one_held_picture_is_what_render_draws(self, kind: str) -> None:
        record = _held_records()[kind]
        held = ImageView().held(record)
        for extent in EXTENTS:
            for size in [*SIZES, 16, None]:
                _same_raster(
                    held.render(extent=extent, size=size), ImageView().render(record, extent=extent, size=size)
                )
        for size in [None, 16, (200, 50)]:
            _same_raster(held.render(size=size), ImageView().render(record, size=size))

    def test_a_held_picture_of_values_keeps_the_whole_planes_range_and_its_missing_cells_read_as_the_ends(self) -> None:
        record = _held_records()["values not finite"]
        plane = record["image"]
        finite = plane[np.isfinite(plane)]
        low, high = float(finite.min()), float(finite.max())
        held = ImageView().held(record)
        tile = held.render(extent=(0, 0, 12, 9), size=(24, 18))
        folded = np.nan_to_num(plane, nan=low, posinf=high, neginf=low)
        assert (tile.low, tile.high) == (low, high)
        assert np.array_equal(tile.data, _part(folded, (0, 0, 12, 9), (24, 18)))

    def test_the_range_is_read_and_the_picture_made_ready_for_resizing_once_for_every_part(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        counted = {"ranges": 0, "made ready": 0}
        extremes, fromarray = views_module._extremes, PILImage.fromarray

        def counting_extremes(plane: np.ndarray) -> Tuple[float, float]:
            counted["ranges"] += 1
            return extremes(plane)

        def counting_fromarray(*args: Any, **kwargs: Any) -> PILImage.Image:
            counted["made ready"] += 1
            return fromarray(*args, **kwargs)

        monkeypatch.setattr(views_module, "_extremes", counting_extremes)
        monkeypatch.setattr(PILImage, "fromarray", counting_fromarray)
        held = ImageView().held(_held_records()["values not finite"])
        held.render()
        held.render(extent=(20, 10, 68, 40))  # on whole pixels at its own size: cut out, nothing resized
        assert counted == {"ranges": 1, "made ready": 0}
        for extent in EXTENTS:
            held.render(extent=extent, size=(64, 40))
        assert counted == {"ranges": 1, "made ready": 1}

    def test_holding_a_record_that_holds_no_picture_is_refused_as_render_refuses_it(self) -> None:
        with pytest.raises(ViewError, match=r"the record has no entry 'other'"):
            ImageView(entry="other").held({"image": Image(_pixels(8, 8, 3))})


class TestAMaskOnAPicture:
    def _record(self) -> Dict[str, Any]:
        mask = np.full((8, 8), -1, dtype=np.int64)
        mask[0:4, 0:4] = 0  # the top left quarter
        mask[4:8, 4:6] = 2  # an eighth, lower right
        return {"image": Image(_pixels(8, 8, 3)), "mask": Mask(mask, classes=["a", "b", "c"])}

    def test_it_is_an_overlay_of_cells_on_the_rasters_own_grid(self) -> None:
        record = self._record()
        (overlay,) = ImageView().render(record).overlays
        assert (overlay.name, overlay.kind, overlay.canvas, overlay.classes) == (
            "mask",
            "mask",
            (8, 8),
            ["a", "b", "c"],
        )
        assert overlay.cells is not None and np.array_equal(overlay.cells, np.asarray(record["mask"]))

    def test_its_rows_are_the_classes_the_whole_mask_holds_with_their_share(self) -> None:
        (overlay,) = ImageView().render(self._record(), extent=(0, 0, 2, 2), size=(4, 4)).overlays
        assert overlay.rows() == [{"value": 0, "label": "a", "share": 0.25}, {"value": 2, "label": "c", "share": 0.125}]

    def test_a_smaller_raster_takes_the_cell_under_each_of_its_cells_centre(self) -> None:
        record = self._record()
        raster = ImageView().render(record, size=4)
        cells = raster.overlays[0].cells
        assert cells is not None and raster.data.shape[:2] == cells.shape == (4, 4)
        assert np.array_equal(cells, np.asarray(record["mask"])[1::2, 1::2])  # never a mix of two class ids

    def test_a_part_of_the_picture_takes_that_part_of_the_mask(self) -> None:
        record = self._record()
        cells = ImageView().render(record, extent=(2, 2, 6, 8)).overlays[0].cells
        assert cells is not None and np.array_equal(cells, np.asarray(record["mask"])[2:8, 2:6])
        zoomed = ImageView().render(record, extent=(2, 2, 6, 8), size=(8, 12)).overlays[0].cells
        assert zoomed is not None
        assert np.array_equal(zoomed, np.repeat(np.repeat(np.asarray(record["mask"])[2:8, 2:6], 2, axis=0), 2, axis=1))

    def test_a_mask_of_another_size_is_stretched_over_the_picture(self) -> None:
        coarse = np.array([[0, 1], [2, -1]])
        record = {"image": Image(_pixels(8, 8, 3)), "mask": Mask(coarse)}
        (overlay,) = ImageView().render(record).overlays
        assert overlay.canvas == (2, 2) and overlay.into == (4.0, 4.0, 0.0, 0.0)
        assert overlay.cells is not None
        assert np.array_equal(overlay.cells, np.repeat(np.repeat(coarse, 4, axis=0), 4, axis=1))
        assert overlay.rows() == [
            {"value": 0, "label": 0, "share": 0.25},
            {"value": 1, "label": 1, "share": 0.25},
            {"value": 2, "label": 2, "share": 0.25},
        ]

    def test_yes_or_no_cells_are_the_classes_none_and_one(self) -> None:
        held = np.zeros((8, 8), dtype=bool)
        held[0:2, :] = True
        (overlay,) = ImageView().render({"image": Image(_pixels(8, 8, 3)), "mask": Mask(held)}).overlays
        assert overlay.cells is not None and overlay.cells.dtype == np.int64
        assert overlay.rows() == [{"value": 0, "label": 0, "share": 0.75}, {"value": 1, "label": 1, "share": 0.25}]

    def test_boxes_and_masks_come_in_the_records_order(self) -> None:
        record = {
            "image": Image(_pixels(8, 8, 3)),
            "found": Boxes(boxes=[[1, 1, 3, 3]], canvas=(8, 8)),
            "mask": Mask(np.zeros((8, 8), dtype=np.int64)),
            "truth": Boxes(boxes=[[2, 2, 4, 4]], canvas=(8, 8)),
        }
        overlays = ImageView().render(record).overlays
        assert [(o.name, o.kind) for o in overlays] == [("found", "boxes"), ("mask", "mask"), ("truth", "boxes")]

    def test_a_mask_drawn_as_the_picture_is_not_laid_over_itself(self) -> None:
        record = {"image": Image(_pixels(8, 8, 3)), "mask": Mask(np.zeros((8, 8), dtype=np.int64))}
        assert ImageView(entry="mask").render(record).overlays == []


class TestARecordRenderedForAReader:
    """``rendered``: the one size rule readers share — shape kept for one unit, filled for two."""

    def test_a_drawing_in_one_unit_keeps_its_shape_at_the_longest_side(self) -> None:
        record = {"image": Image(_pixels(20, 40))}
        raster = views_module.rendered(ImageView(entry="image"), record, (30, 30))
        assert raster.data.shape[:2] == (15, 30)

    def test_a_drawing_in_two_units_fills_the_size_asked(self) -> None:
        class Hertz(View):
            def render(self, record: Any, *, size: Any = None) -> Raster:
                width, height = size if isinstance(size, tuple) else (size, 1)
                return Raster(
                    data=np.zeros((height, width), dtype=np.float32),
                    kind="values",
                    x=Axis(label="frequency", unit="Hz"),
                    y=Axis(label="time", unit="s"),
                )

        raster = views_module.rendered(Hertz(), {}, (30, 20))
        assert raster.data.shape == (20, 30)


class TestARecordDrawnAsAPng:
    """``drawn_png``: a view's drawing in the steps every reader takes, as a PNG, an overlay left off when not shown."""

    def _record(self) -> Dict[str, Any]:
        boxes = Boxes(boxes=np.array([[2, 2, 10, 8]], dtype=np.float32), labels=[0], canvas=(20, 30))
        return {"image": Image(_pixels(20, 30)), "boxes": boxes}

    def test_the_png_is_the_drawing_coloured_tinted_and_outlined(self) -> None:
        view = ImageView(entry="image")
        record = self._record()
        drawn = views_module.drawn_png(view, record, size=(60, 60))
        raster = view.render(record, size=60)  # one unit both ways: the shape kept, at the longest side
        expected = raster.outlined(raster.tinted(raster.rgb(view.colormap)))
        assert np.array_equal(np.asarray(PILImage.open(io.BytesIO(drawn.png))), expected)
        assert [one.name for one in drawn.raster.overlays] == ["boxes"]

    def test_an_overlay_not_shown_is_left_off_the_png_and_still_listed(self) -> None:
        view = ImageView(entry="image")
        record = self._record()
        drawn = views_module.drawn_png(view, record, size=(30, 20), shown=lambda overlay: overlay.kind != "boxes")
        bare = view.render(record, size=30)
        assert np.array_equal(np.asarray(PILImage.open(io.BytesIO(drawn.png))), bare.rgb(view.colormap))
        assert [one.name for one in drawn.raster.overlays] == ["boxes"]

    def test_without_the_picture_the_overlays_lie_on_black(self) -> None:
        view = ImageView(entry="image")
        record = self._record()
        drawn = views_module.drawn_png(view, record, size=(30, 20), picture=False)
        pixels = np.asarray(PILImage.open(io.BytesIO(drawn.png)))
        raster = view.render(record, size=30)
        assert pixels.shape == raster.rgb(view.colormap).shape
        outlined = pixels.any(axis=2)
        assert outlined.any() and not outlined.all()  # the box's outline, and black everywhere else
        assert drawn.raster.low == raster.low  # the drawing's own range and axes are still answered

    def test_the_picture_cannot_be_switched_off_where_nothing_lies_on_it(self) -> None:
        view = ImageView(entry="image")
        bare = {"image": Image(_pixels(20, 30))}
        off = views_module.drawn_png(view, bare, size=(30, 20), picture=False)
        on = views_module.drawn_png(view, bare, size=(30, 20), picture=True)
        assert off.png == on.png
        assert np.asarray(PILImage.open(io.BytesIO(off.png))).any()
        # with overlays, switching it off still blacks the picture
        record = self._record()
        blacked = views_module.drawn_png(view, record, size=(30, 20), picture=False)
        assert blacked.png != views_module.drawn_png(view, record, size=(30, 20)).png


class TestWhichPlotGraphsDrawAnEntry:
    """``plots_for(fields, graphs)``: a plot graph draws an entry whose type is its contract's one input type — read
    off the contract as written, the graph never built."""

    @staticmethod
    def _plot(folder: Any, name: str, inputs: str, body: str = "") -> Any:
        path = folder / f"{name}.yaml"
        path.write_text(
            "stream: !class:recordstream.core.stream.Stream\n"
            "  ops: []\n"
            f"{body}"
            "contract: !class:recordstream.ops.contract.GraphContract\n"
            f"  name: {name}\n"
            f"  inputs: {inputs}\n"
            "  outputs: {}\n"
            f"  records: {{{name}: '*'}}\n"
        )
        return path

    def test_each_entry_is_drawn_by_the_graphs_reading_its_type_in_the_order_given(self, tmp_path: Any) -> None:
        from recordstream.describe import Field
        from recordstream.views import plots_for

        graphs = {
            "brightness": self._plot(tmp_path, "brightness", "{input: Image}"),
            "coverage": self._plot(tmp_path, "coverage", "{input: Mask}"),
            "histogram": self._plot(tmp_path, "histogram", "{picture: Image}"),
        }
        fields = {"image": Field(type="Image"), "mask": Field(type="Mask"), "label": Field(type="Label")}
        assert plots_for(fields, graphs) == {"image": ["brightness", "histogram"], "mask": ["coverage"]}

    def test_the_graph_is_never_built(self, tmp_path: Any) -> None:
        """An op no package defines would refuse the build; the contract alone says what the graph draws."""
        from recordstream.describe import Field
        from recordstream.views import plots_for

        body = "unbuilt: !class:nowhere.NoSuchOp {}\n"
        graphs = {"brightness": self._plot(tmp_path, "brightness", "{input: Image}", body)}
        assert plots_for({"image": Field(type="Image")}, graphs) == {"image": ["brightness"]}

    def test_a_graph_reading_two_entries_or_holding_no_contract_draws_none(self, tmp_path: Any) -> None:
        from recordstream.describe import Field
        from recordstream.views import plots_for

        bare = tmp_path / "bare.yaml"
        bare.write_text("stream: !class:recordstream.core.stream.Stream\n  ops: []\n")
        graphs = {"pair": self._plot(tmp_path, "pair", "{a: Image, b: Image}"), "bare": bare}
        assert plots_for({"image": Field(type="Image")}, graphs) == {}


class TestTheViewsOfAnEntryWithTheirSettings:
    """``describe_views(fields)``: each entry's views as a program offers them — name, class path, the docstring's
    first line, and the settings as the JSON-schema properties of the constructor, ``entry`` left out (the answer is
    keyed by it)."""

    def test_a_picture_is_offered_the_image_view_with_its_settings(self) -> None:
        from recordstream.describe import Field
        from recordstream.views import ImageView, describe_views

        answer = describe_views({"image": Field(type="Image", raster=(4, 4)), "label": Field(type="Label")})
        assert list(answer) == ["image"]
        (view,) = [one for one in answer["image"] if one["name"] == "ImageView"]
        assert view["class_path"] == "recordstream.views.ImageView"
        assert view["doc"] == (ImageView.__doc__ or "").strip().split("\n", 1)[0]
        assert "entry" not in view["settings"]
        assert view["settings"]["colormap"]["default"] == "viridis"
        assert "turbo" in view["settings"]["colormap"]["enum"]

    def test_the_answer_is_plain_json(self) -> None:
        import json

        from recordstream.describe import Field
        from recordstream.views import describe_views

        json.dumps(describe_views({"image": Field(type="Image", raster=(4, 4))}))


class TestAPictureStatesTheRangeItIsReadOver:
    """``Image(low=, high=)``: the range a plane's values are meant to be read over. A stated end is the raster's
    ``low`` / ``high`` for the whole picture, a part and a smaller copy alike; an unset end is the plane's own."""

    @staticmethod
    def _plane() -> Any:
        plane = np.linspace(-90.0, -10.0, 40 * 60, dtype=np.float32).reshape(40, 60)
        plane[0, 0] = np.nan
        return plane

    def test_stated_ends_are_carried_through_every_render(self) -> None:
        from recordstream.items import Image
        from recordstream.views import ImageView

        record = {"image": Image(self._plane(), low=-70.0, high=-20.0)}
        view = ImageView(entry="image")
        for raster in (
            view.render(record),
            view.render(record, size=16),
            view.render(record, extent=(10.0, 5.0, 30.0, 25.0)),
            view.render(record, size=(8, 8)),
            view.held(record).render(extent=(0.0, 0.0, 20.0, 20.0)),
        ):
            assert (raster.low, raster.high) == (-70.0, -20.0)

    def test_one_stated_end_keeps_the_planes_own_other_end(self) -> None:
        from recordstream.items import Image
        from recordstream.views import ImageView

        raster = ImageView(entry="image").render({"image": Image(self._plane(), low=-70.0)})
        assert raster.low == -70.0
        assert raster.high == pytest.approx(-10.0)

    def test_unset_ends_are_the_planes_lowest_and_highest_finite_value(self) -> None:
        from recordstream.items import Image
        from recordstream.views import ImageView

        plane = self._plane()
        for raster in (
            ImageView(entry="image").render({"image": Image(plane)}),
            ImageView(entry="image").render({"image": Image(plane)}, extent=(10.0, 5.0, 30.0, 25.0)),
        ):
            assert raster.low == pytest.approx(float(np.nanmin(plane)))
            assert raster.high == pytest.approx(-10.0)

    def test_the_ends_survive_numpy_operations(self) -> None:
        from recordstream.items import Image

        image = Image(self._plane(), low=-70.0, high=-20.0)
        cut = image[2:10]
        assert isinstance(cut, Image)
        assert (cut.low, cut.high) == (-70.0, -20.0)


class TestTheLayersOfADrawing:
    """``layers``: what a page lists beside a drawing — the drawing itself first, then each thing lying on it, each
    with whether it is shown and the colours its types are drawn in."""

    @staticmethod
    def _raster() -> Raster:
        boxes = Overlay(name="boxes", boxes=np.array([[1.0, 1.0, 5.0, 5.0]]), canvas=(8, 8))
        cells = np.full((8, 8), -1)
        cells[6:, 6:] = 1
        mask = Overlay(name="mask", boxes=np.zeros((0, 4)), canvas=(8, 8), kind="mask", cells=cells)
        axis = Axis(label="", unit="px", start=0.0, step=1.0)
        return Raster(data=np.zeros((8, 8), dtype=np.float32), kind="values", x=axis, y=axis, overlays=[boxes, mask])

    def test_the_drawing_is_listed_first_then_each_overlay_by_its_entry(self) -> None:
        assert [(one["name"], one["kind"]) for one in layers(self._raster())] == [
            ("picture", "base"),
            ("boxes", "boxes"),
            ("mask", "mask"),
        ]

    def test_unswitched_boxes_are_shown_and_masks_are_not(self) -> None:
        assert [one["shown"] for one in layers(self._raster())] == [True, True, False]

    def test_a_switched_layer_is_listed_as_switched(self) -> None:
        switched = {"mask": True, "boxes": False, "picture": False}
        assert [one["shown"] for one in layers(self._raster(), switched)] == [False, False, True]

    def test_each_layer_carries_the_colours_its_types_are_drawn_in(self) -> None:
        raster = self._raster()
        listed = layers(raster)
        assert listed[0]["colours"] == []
        assert listed[1]["colours"] == raster.legend()["boxes"] != []
        assert listed[2]["colours"] == raster.legend()["mask"]

    def test_a_drawing_with_nothing_on_it_has_no_layers(self) -> None:
        assert layers(replace(self._raster(), overlays=[])) == []

    def test_switched_layers_are_names_to_truth_values(self) -> None:
        with pytest.raises(ViewError, match="true or false"):
            layers(self._raster(), {"boxes": "yes"})  # type: ignore[dict-item]
        with pytest.raises(ViewError, match="true or false"):
            layers(self._raster(), ["mask"])  # type: ignore[arg-type]


#: The folder of the test item types that say how they are drawn: their plot graphs lie in ``plots/`` beside it.
VIEW_ITEMS = Path(view_items.__file__).resolve().parent


def _wave() -> Wave:
    return Wave(samples=np.linspace(-1.0, 1.0, 32, dtype=np.float32))


def _wave_only() -> Dict[str, Any]:
    """A record holding a wave and no picture, the wave after an entry no type declares anything for."""
    return {"note": "a quiet start", "wave": _wave()}


def _wave_and_picture() -> Dict[str, Any]:
    """A record holding a wave and, after it, a picture."""
    return {"wave": _wave(), "image": Image(_pixels(8, 10, 3))}


class Ripple(Wave):
    """A ``Wave`` of ANOTHER module than its parent, declaring nothing of its own: it inherits the parent's drawing and
    plots, the plots read beside the module of the class that sets them (``tests/view_items``), not beside this one."""


class TestWhatDrawsARecord:
    """``views_of(record, own, inherited).drawing``: the first of the graph's own view (when it draws the record), an
    ``ImageView`` of the record's picture, the view of the dataset a version reads (when it draws the record), the
    drawing the record's item types declare, the first view ``views_for`` offers — ``None`` when nothing draws it."""

    def test_the_graphs_own_view_comes_first(self) -> None:
        own = WaveView(entry="wave", colormap="magma")
        assert views_of(_wave_and_picture(), own=own).drawing is own

    def test_a_view_that_does_not_draw_the_record_is_passed_over(self) -> None:
        """A view naming an entry is asked of that entry; a view naming none, of any entry."""
        drawing = views_of(_wave_only(), own=ImageView(entry="image"), inherited=ImageView()).drawing
        assert type(drawing) is WaveView and drawing.entry == "wave"

    def test_a_picture_the_record_holds_comes_before_a_declared_drawing(self) -> None:
        drawing = views_of(_wave_and_picture()).drawing
        assert isinstance(drawing, ImageView) and drawing.entry == "image"

    def test_a_picture_comes_before_the_view_of_the_dataset_a_version_reads_and_takes_its_colormap(self) -> None:
        drawing = views_of(_wave_and_picture(), inherited=WaveView(entry="wave", colormap="magma")).drawing
        assert isinstance(drawing, ImageView) and (drawing.entry, drawing.colormap) == ("image", "magma")

    def test_the_picture_takes_the_colormap_of_a_view_that_draws_the_record_never_of_one_that_does_not(self) -> None:
        """As a version is drawn today: a view that draws nothing of the record is dropped before its colormap is
        taken, so the picture is drawn in the colormap of the first of ``own`` and ``inherited`` that draws it."""
        missing = WaveView(entry="missing", colormap="plasma")  # names an entry the record lacks: it draws nothing
        drawing = views_of(_wave_and_picture(), own=missing, inherited=WaveView(entry="wave", colormap="magma")).drawing
        assert isinstance(drawing, ImageView) and (drawing.entry, drawing.colormap) == ("image", "magma")

    def test_a_picture_no_given_view_draws_takes_the_image_views_own_colormap(self) -> None:
        picture_only = {"image": Image(_pixels(8, 10, 3))}
        own = WaveView(entry="wave", colormap="plasma")
        for given, inherited in ((None, None), (own, None), (None, WaveView(colormap="magma")), (own, own)):
            drawing = views_of(picture_only, own=given, inherited=inherited).drawing
            assert isinstance(drawing, ImageView) and drawing.colormap == ImageView().colormap, (given, inherited)

    def test_a_datasets_view_draws_its_versions_records_without_a_picture(self) -> None:
        inherited = WaveView(entry="wave", colormap="magma")
        assert views_of(_wave_only(), inherited=inherited).drawing is inherited

    def test_a_declared_drawing_draws_a_record_without_a_picture(self) -> None:
        drawing = views_of(_wave_only()).drawing
        assert type(drawing) is WaveView and drawing.entry == "wave"
        assert drawing.colormap == View().colormap  # the view's own default: the type names a class, no settings

    def test_a_subclass_inherits_its_parents_drawing(self) -> None:
        drawing = views_of({"note": "text", "ripple": Ripple(samples=np.zeros(8))}).drawing
        assert type(drawing) is WaveView and drawing.entry == "ripple"

    def test_a_declared_drawing_comes_before_the_first_view_offered(self) -> None:
        """``StripView`` draws the embedding, which comes first; the wave's type names its own drawing."""
        drawing = views_of({"embedding": _numbers(16), "wave": _wave()}).drawing
        assert type(drawing) is WaveView and drawing.entry == "wave"

    def test_a_record_no_type_declares_a_drawing_for_is_drawn_by_the_first_view_offered(self) -> None:
        drawing = views_of({"note": "text", "embedding": _numbers(16)}).drawing
        assert type(drawing) is StripView and drawing.entry == "embedding"

    def test_the_first_view_offered_answers_only_where_it_is_asked_to(self) -> None:
        record = {"note": "text", "embedding": _numbers(16)}
        assert views_of(record, offered=False).drawing is None
        assert type(views_of(record).drawing) is StripView
        assert type(views_of(_wave_only(), offered=False).drawing) is WaveView  # a declared drawing needs no offer

    def test_a_record_nothing_draws_has_no_drawing(self) -> None:
        assert views_of({"note": "text"}).drawing is None

    def test_the_picture_is_looked_for_under_the_entry_named(self) -> None:
        """A bare array is a picture only where it is named one; otherwise the first view offered draws the first
        entry it draws."""
        record = {"heat": _numbers(8, 10), "photo": _pixels(8, 10, 3)}
        drawing = views_of(record, picture="photo").drawing
        assert isinstance(drawing, ImageView) and (drawing.entry, drawing.picture) == ("photo", "photo")
        unnamed = views_of(record).drawing
        assert unnamed is not None and unnamed.entry == "heat"

    def test_a_drawing_that_cannot_be_imported_is_refused_naming_the_type_and_the_path(self) -> None:
        class Lost(Wave):
            drawing: ClassVar[str] = "nowhere.NoSuchView"

        with pytest.raises(ViewError, match=r"Lost .*'nowhere\.NoSuchView'.*cannot be imported"):
            views_of({"lost": Lost()})

    def test_a_drawing_whose_module_fails_as_it_is_imported_is_refused_naming_the_type_and_why(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing(name: str, **_: Any) -> Any:
            raise RuntimeError(f"{name} broke at import")

        monkeypatch.setattr(confluid.registry, "resolve_class", failing)
        with pytest.raises(ViewError, match=r"Wave .*'tests\.view_items\.WaveView'.*RuntimeError: .* broke at import"):
            views_of(_wave_only())

    def test_a_drawing_that_is_no_class_path_is_refused_as_not_one(self) -> None:
        class Direct(Wave):
            drawing: ClassVar[str] = WaveView  # type: ignore[assignment]  # the class itself, not its path

        with pytest.raises(ViewError, match=r"Direct .*WaveView.*, which is not a class path"):
            views_of({"direct": Direct()})

    def test_a_drawing_that_is_no_view_is_refused_naming_the_type_and_the_path(self) -> None:
        class Odd(Wave):
            drawing: ClassVar[str] = "pathlib.Path"

        with pytest.raises(ViewError, match=r"Odd .*'pathlib\.Path'.*no View"):
            views_of({"odd": Odd()})


class TestThePlotsOfARecord:
    """``views_of(record).plots``: the plot graphs the item types of the record's entries declare, in entry order and
    each type's own order, each kept where its contract reads that entry's type."""

    def test_the_declared_plots_in_their_order_each_naming_the_entry_it_reads(self) -> None:
        assert [(p.name, p.entry) for p in views_of(_wave_only()).plots] == [("level", "wave"), ("spread", "wave")]

    def test_a_plot_file_is_read_beside_the_module_that_declares_it(self) -> None:
        plots = views_of(_wave_only()).plots
        assert [plot.file for plot in plots] == [
            VIEW_ITEMS / "plots" / "level.yaml",
            VIEW_ITEMS / "plots" / "spread.yaml",
        ]

    def test_a_record_of_two_declaring_entries_lists_each_entrys_plots_in_entry_order(self) -> None:
        plots = views_of({"wave": _wave(), "echo": _wave()}).plots
        assert [(p.name, p.entry) for p in plots] == [
            ("level", "wave"),
            ("spread", "wave"),
            ("level", "echo"),
            ("spread", "echo"),
        ]

    def test_a_subclass_inherits_its_parents_plots_read_beside_its_parents_module(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``Ripple`` lies in this module and ``Wave``, which sets ``plots``, in ``tests/view_items``: read beside
        ``Ripple``'s own module, the files would not exist."""
        monkeypatch.setitem(items_module._ITEM_TYPES, "Ripple", Ripple)  # plots_for matches item types by name
        plots = views_of({"ripple": Ripple(samples=np.zeros(8))}).plots
        assert [(p.name, p.entry, p.file.parent) for p in plots] == [
            ("level", "ripple", VIEW_ITEMS / "plots"),
            ("spread", "ripple", VIEW_ITEMS / "plots"),
        ]

    def test_a_declared_plot_that_reads_another_type_is_left_out(self, monkeypatch: pytest.MonkeyPatch) -> None:
        @dataclass
        class Tone:
            plots: ClassVar[Tuple[str, ...]] = (str(VIEW_ITEMS / "plots" / "level.yaml"),)  # reads a Wave

        monkeypatch.setitem(items_module._ITEM_TYPES, "Tone", Tone)
        assert views_of({"tone": Tone()}).plots == []

    def test_a_record_whose_types_declare_none_has_no_plots(self) -> None:
        assert views_of({"image": Image(_pixels(8, 10, 3)), "note": "text"}).plots == []

    def test_a_declared_plot_file_that_does_not_exist_is_refused_naming_it(self) -> None:
        class Gone(Wave):  # sets its own plots: read beside THIS module, where there is none
            plots: ClassVar[Tuple[str, ...]] = ("plots/gone.yaml",)

        with pytest.raises(ViewError, match=r"Gone .*'plots/gone\.yaml'.*does not exist"):
            views_of({"gone": Gone()})

    def test_a_plot_beside_a_module_with_no_file_is_refused_naming_the_module(self) -> None:
        class Fileless(Wave):
            plots: ClassVar[Tuple[str, ...]] = ("plots/level.yaml",)

        Fileless.__module__ = "not_a_module_xyz"
        with pytest.raises(
            ViewError,
            match=r"Fileless declares the plot 'plots/level\.yaml' \(plots\) beside its module 'not_a_module_xyz', "
            r"which has no file — name the graph by an absolute path$",
        ):
            views_of({"fileless": Fileless()})
