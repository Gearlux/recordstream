"""What a record holds, entry by entry: its type, the raster a picture of it is drawn from, the classes it names
and the picture a set of boxes lies on."""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pytest

from recordstream.describe import Field, default_picture, describe_record
from recordstream.frames import Frames
from recordstream.items import Boxes, Image, Label, Mask, MultiLabel
from recordstream.ops.image import value_to_image

RNG = np.random.default_rng(0)


def _pixels(*shape: int) -> np.ndarray:
    return RNG.integers(0, 255, shape, dtype=np.uint8)


class TestARecordsFields:
    def test_every_entry_is_described_in_the_records_order(self) -> None:
        record = {
            "image": Image(_pixels(48, 64, 3)),
            "mask": Mask(RNG.integers(0, 3, (48, 64)), classes=["a", "b", "c"]),
            "embedding": RNG.normal(size=(16,)).astype(np.float32),
            "class": Label(1, classes=["cat", "dog"]),
            "tags": MultiLabel(["x"], classes=["x", "y"]),
            "file": "a/1.png",
            "samplerate": 30.72e6,
            "frames": Frames(),
        }
        fields = describe_record(record)
        assert list(fields) == list(record)
        assert fields["image"] == Field(type="Image", shape=(48, 64, 3), dtype="uint8", layout="HWC", raster=(48, 64))
        assert fields["mask"] == Field(
            type="Mask", shape=(48, 64), dtype="int64", raster=(48, 64), classes=["a", "b", "c"]
        )
        assert fields["embedding"] == Field(type="ndarray", shape=(16,), dtype="float32")
        assert fields["class"] == Field(type="Label", classes=["cat", "dog"])
        assert fields["tags"] == Field(type="MultiLabel", classes=["x", "y"])
        assert fields["file"] == Field(type="str")
        assert fields["samplerate"] == Field(type="float")
        assert fields["frames"] == Field(type="Frames")

    def test_an_image_says_its_layout_only_when_it_has_planes(self) -> None:
        fields = describe_record({"grey": Image(_pixels(8, 10)), "chw": Image(_pixels(3, 8, 10), layout="CHW")})
        assert fields["grey"].layout is None and fields["grey"].raster == (8, 10)
        assert fields["chw"].layout == "CHW" and fields["chw"].raster == (8, 10)

    def test_describing_reads_no_pixel(self) -> None:
        class Untouchable(np.ndarray):
            def __array_finalize__(self, obj: Any) -> None:
                return None

            def __getitem__(self, key: Any) -> Any:  # pragma: no cover - the test fails when it runs
                raise AssertionError("describing a record read its pixels")

        plane = np.zeros((6, 8), dtype=np.float32).view(Untouchable)
        assert describe_record({"heat": plane})["heat"].raster == (6, 8)


#: A value, and the (H, W) of the picture the one renderer draws of it — ``None`` for a value it draws as text.
RASTERS: Dict[str, Tuple[Any, Optional[Tuple[int, int]]]] = {
    "uint8 HWC": (Image(_pixels(8, 10, 3)), (8, 10)),
    "uint8 2-D": (Image(_pixels(8, 10)), (8, 10)),
    "float32 2-D bare": (RNG.normal(size=(8, 10)).astype(np.float32), (8, 10)),
    "bool mask": (Mask(RNG.random((8, 10)) > 0.5), (8, 10)),
    "one plane last": (Image(RNG.normal(size=(8, 10, 1)).astype(np.float32)), (8, 10)),
    "one plane first, bare": (RNG.normal(size=(1, 8, 10)).astype(np.float32), (8, 10)),
    "three planes first, bare": (_pixels(3, 8, 10), (8, 10)),
    "four planes first, bare": (_pixels(4, 8, 10), (8, 10)),
    "RGBA": (Image(_pixels(8, 10, 4)), (8, 10)),
    "two planes": (Image(_pixels(8, 10, 2)), (8, 10)),
    "nine planes": (_pixels(8, 10, 9), (8, 10)),
    "a vector": (RNG.normal(size=(16,)), None),
    "four dimensions": (_pixels(2, 3, 8, 10), None),
    "text": ("a/1.png", None),
    "a number": (3.5, None),
    "a list": ([1, 2, 3], None),
    "nothing": (None, None),
}


class TestWhichValuesHaveARaster:
    @pytest.mark.parametrize("name", list(RASTERS))
    def test_the_raster_is_the_size_the_one_renderer_draws(self, name: str) -> None:
        value, expected = RASTERS[name]
        assert describe_record({"entry": value})["entry"].raster == expected
        if expected is not None:
            assert value_to_image(np.asarray(value), max_size=0).shape[:2] == expected

    def test_an_image_declaring_planes_first_is_read_as_declared(self) -> None:
        fooled = Image(_pixels(3, 8, 3), layout="CHW")  # read by its shape alone it is 3 high, 8 wide
        two = Image(_pixels(2, 8, 10), layout="CHW")
        fields = describe_record({"fooled": fooled, "two": two})
        assert fields["fooled"].raster == (8, 3) and fields["two"].raster == (8, 10)

    @pytest.mark.parametrize(
        "value",
        [
            np.zeros((0, 8), dtype=np.float32),
            np.zeros((4, 4), dtype=np.complex64),
            np.array([["a", "b"], ["c", "d"]]),
            np.array([[object(), object()]], dtype=object),
        ],
        ids=["empty", "complex", "text", "objects"],
    )
    def test_an_array_that_is_no_numbers_has_none(self, value: np.ndarray) -> None:
        assert describe_record({"entry": value})["entry"].raster is None

    def test_a_tensor_is_described_without_being_copied(self) -> None:
        torch = pytest.importorskip("torch")
        fields = describe_record({"planes": torch.zeros((3, 8, 10)), "heat": torch.zeros((8, 10), dtype=torch.float64)})
        assert fields["planes"] == Field(type="Tensor", shape=(3, 8, 10), dtype="float32", raster=(8, 10))
        assert fields["heat"] == Field(type="Tensor", shape=(8, 10), dtype="float64", raster=(8, 10))


class TestTheDefaultPicture:
    def test_it_is_the_entry_named_image(self) -> None:
        record = {"crop": Image(_pixels(4, 4, 3)), "image": Image(_pixels(8, 8, 3))}
        assert default_picture(record) == "image"

    def test_the_entry_named_may_hold_any_raster(self) -> None:
        assert default_picture({"image": RNG.normal(size=(8, 8))}) == "image"
        assert default_picture({"spectrum": RNG.normal(size=(8, 8)), "image": Image(_pixels(4, 4))}, "spectrum") == (
            "spectrum"
        )

    def test_without_it_the_first_image_is(self) -> None:
        record = {"heat": RNG.normal(size=(8, 8)), "input": Image(_pixels(8, 8, 3)), "target": Image(_pixels(8, 8, 3))}
        assert default_picture(record) == "input"

    def test_an_entry_named_that_has_no_raster_is_passed_over(self) -> None:
        assert default_picture({"image": "a/1.png", "decoded": Image(_pixels(8, 8, 3))}) == "decoded"

    def test_a_record_without_a_picture_has_none(self) -> None:
        assert default_picture({"heat": RNG.normal(size=(8, 8)), "file": "a.png"}) is None


class TestWhichPictureASetOfBoxesLiesOn:
    def _record(self, boxes: Boxes) -> Dict[str, Any]:
        return {"image": Image(_pixels(48, 64, 3)), "model_input": Image(_pixels(24, 32, 3)), "boxes": boxes}

    def test_a_set_stating_a_pictures_size_lies_on_that_picture(self) -> None:
        on_image = describe_record(self._record(Boxes(boxes=[[4, 6, 20, 30]], labels=[1], canvas=(48, 64))))["boxes"]
        on_model = describe_record(self._record(Boxes(boxes=[[2, 3, 10, 15]], labels=[0], canvas=(24, 32))))["boxes"]
        assert (on_image.frame, on_image.canvas) == ("image", (48, 64))
        assert (on_model.frame, on_model.canvas) == ("model_input", (24, 32))

    def test_a_set_stating_no_pictures_size_lies_on_the_default_picture_and_keeps_its_canvas(self) -> None:
        field = describe_record(self._record(Boxes(boxes=[[8, 12, 40, 60]], canvas=(96, 128))))["boxes"]
        assert (field.frame, field.canvas) == ("image", (96, 128))

    def test_a_set_stating_no_canvas_lies_on_the_default_picture_pixel_for_pixel(self) -> None:
        field = describe_record(self._record(Boxes(boxes=[[4, 6, 20, 30]])))["boxes"]
        assert (field.frame, field.canvas) == ("image", (48, 64))

    def test_of_two_pictures_of_one_size_the_default_comes_first_then_the_records_order(self) -> None:
        record = {
            "early": Image(_pixels(48, 64, 3)),
            "image": Image(_pixels(48, 64, 3)),
            "small_a": Image(_pixels(24, 32, 3)),
            "small_b": Image(_pixels(24, 32, 3)),
            "on_default": Boxes(boxes=[[0, 0, 1, 1]], canvas=(48, 64)),
            "on_small": Boxes(boxes=[[0, 0, 1, 1]], canvas=(24, 32)),
        }
        fields = describe_record(record)
        assert fields["on_default"].frame == "image" and fields["on_small"].frame == "small_a"

    def test_the_default_picture_is_the_one_named(self) -> None:
        record = self._record(Boxes(boxes=[[1, 2, 3, 4]]))
        field = describe_record(record, picture="model_input")["boxes"]
        assert (field.frame, field.canvas) == ("model_input", (24, 32))

    def test_only_a_picture_holds_boxes_never_another_array_of_the_same_size(self) -> None:
        record = {
            "heat": RNG.normal(size=(24, 32)).astype(np.float32),
            "mask": Mask(np.zeros((24, 32), dtype=np.int64)),
            "image": Image(_pixels(48, 64, 3)),
            "boxes": Boxes(boxes=[[2, 3, 10, 15]], canvas=(24, 32)),
        }
        assert describe_record(record)["boxes"].frame == "image"

    def test_a_record_without_a_picture_gives_its_boxes_no_frame(self) -> None:
        stated = describe_record({"boxes": Boxes(boxes=[[1, 2, 3, 4]], canvas=(8, 8))})["boxes"]
        bare = describe_record({"boxes": Boxes(boxes=[[1, 2, 3, 4]])})["boxes"]
        assert (stated.frame, stated.canvas) == (None, (8, 8))
        assert (bare.frame, bare.canvas) == (None, None)

    def test_a_set_of_boxes_says_its_classes(self) -> None:
        field = describe_record(self._record(Boxes(boxes=[], classes=["cat", "dog"], canvas=(48, 64))))["boxes"]
        assert field == Field(type="Boxes", classes=["cat", "dog"], frame="image", canvas=(48, 64))
