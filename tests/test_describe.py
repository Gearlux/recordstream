"""What a record holds, entry by entry: its type, the raster a picture of it is drawn from, the classes it names
and the picture a set of boxes lies on."""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pytest
from confluid import load

from recordstream import RangeSource, Stream
from recordstream.describe import DatasetSpec, DescribeError, Field, default_picture, describe, describe_record
from recordstream.exceptions import RecordstreamError
from recordstream.frames import Frames
from recordstream.items import Boxes, Image, Label, Mask, MultiLabel
from recordstream.ops.contract import GraphContract
from recordstream.ops.image import value_to_image
from recordstream.ops.structure import CopyField
from recordstream.summaries import ClassCounts, summaries_for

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
            type="Mask",
            shape=(48, 64),
            dtype="int64",
            raster=(48, 64),
            classes=["a", "b", "c"],
            frame="image",
            canvas=(48, 64),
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


class Listed:
    """A dataset of records held in a list, counting every record it is asked for."""

    def __init__(self, records: Any, **said: Any) -> None:
        self.records = list(records)
        self.read: list = []
        for name, value in said.items():
            setattr(self, name, value)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Any:
        self.read.append(index)
        return self.records[index]

    def __iter__(self) -> Any:
        return (self[index] for index in range(len(self)))


class Walked:
    """A dataset that can only be walked, as often as asked: no length, no index."""

    def __init__(self, records: Any) -> None:
        self.records = list(records)
        self.walks = 0

    def __iter__(self) -> Any:
        self.walks += 1
        return iter(self.records)


def _records(count: int = 3) -> list:
    return [
        {
            "image": Image(_pixels(48, 64, 3)),
            "boxes": Boxes(boxes=[[4, 6, 20, 30]], labels=[1], canvas=(48, 64), classes=["cat", "dog"]),
            "class": Label(index % 2, classes=["cat", "dog"]),
            "file": f"a/{index}.png",
        }
        for index in range(count)
    ]


class TestADataset:
    def test_it_says_which_dataset_how_many_records_and_what_each_holds(self) -> None:
        records = _records()
        source = Listed(records, dataset_uri="file:///data/pets", class_names=["cat", "dog"])
        spec = describe(source)
        assert isinstance(spec, DatasetSpec)
        assert (spec.identity, spec.length, spec.class_names) == ("file:///data/pets", 3, ["cat", "dog"])
        assert spec.fields == describe_record(records[0])
        assert spec.fields["boxes"] == Field(type="Boxes", classes=["cat", "dog"], frame="image", canvas=(48, 64))

    def test_exactly_one_record_is_read(self) -> None:
        source = Listed(_records(50))
        describe(source)
        assert source.read == [0]

    def test_a_dataset_that_names_nothing_has_no_identity_and_no_classes(self) -> None:
        spec = describe(Listed(_records()))
        assert (spec.identity, spec.class_names, spec.length) == (None, None, 3)

    def test_a_view_is_the_dataset_it_shows_at_its_own_length(self) -> None:
        source = Listed(_records(5), dataset_uri="file:///data/pets", class_names=["cat", "dog"])
        spec = describe(Stream(source=RangeSource(source=source, start=1, stop=3)))
        assert (spec.identity, spec.length, spec.class_names) == ("file:///data/pets", 2, ["cat", "dog"])
        assert spec.fields["file"] == Field(type="str") and source.read == [1]

    def test_a_stream_is_described_as_its_ops_leave_its_records(self) -> None:
        stream = Stream(source=Listed(_records()), ops=[CopyField(src="image", dst="copy")])
        fields = describe(stream).fields
        assert fields["copy"] == fields["image"] and list(fields)[-1] == "copy"

    def test_the_classes_are_the_first_the_chain_carries(self) -> None:
        source = Listed(_records(), class_names=["cat", "dog"])
        assert describe(Stream(source=source)).class_names == ["cat", "dog"]
        assert describe(Stream(source=source, class_names=["kitten", "puppy"])).class_names == ["kitten", "puppy"]

    def test_a_dataset_that_can_only_be_walked_has_no_length_and_is_walked_once(self) -> None:
        source = Walked(_records())
        spec = describe(source)
        assert spec.length is None and spec.fields == describe_record(source.records[0]) and source.walks == 1

    def test_the_default_picture_may_be_another_entry(self) -> None:
        record = {
            "image": Image(_pixels(48, 64, 3)),
            "small": Image(_pixels(24, 32, 3)),
            "b": Boxes(boxes=[[0, 0, 1, 1]]),
        }
        assert describe(Listed([record])).fields["b"].frame == "image"
        assert describe(Listed([record]), picture="small").fields["b"].frame == "small"

    def test_an_iterator_is_refused_because_reading_it_would_lose_a_record(self) -> None:
        with pytest.raises(DescribeError, match="an iterator would lose the record read"):
            describe(iter(_records()))
        assert issubclass(DescribeError, RecordstreamError) and issubclass(DescribeError, TypeError)

    def test_a_first_record_that_is_no_record_is_refused(self) -> None:
        with pytest.raises(DescribeError, match=r"the first record is a tuple, not a record \(a dict of entries\)"):
            describe(Listed([(1, 2)]))

    @pytest.mark.parametrize(
        ("declared", "fields"),
        [
            ({"image": "Image", "class": "Label"}, {"image": Field(type="Image"), "class": Field(type="Label")}),
            (("file", "group_size"), {"file": Field(type="*"), "group_size": Field(type="*")}),
            (None, {}),
        ],
        ids=["entries with their types", "entries alone", "nothing declared"],
    )
    def test_a_dataset_without_records_answers_what_it_declares(self, declared: Any, fields: Any) -> None:
        source = Listed([], dataset_uri="file:///data/empty") if declared is None else Listed([], produces=declared)
        spec = describe(source)
        assert spec.length == 0 and spec.fields == fields

    def test_a_source_still_deferred_in_a_config_is_built_first(self) -> None:
        document = load("source:\n  _target_: recordstream.sources.concat.ConcatSource\n  _partial_: true\n")
        assert describe(document["source"]) == DatasetSpec(identity=None, length=0, fields={}, class_names=None)


class TestWhatAGraphsContractDeclares:
    """A dataset is described from its first record, and that record may lack an entry the others carry — a
    picture not labelled yet. The graph says what its records may carry in its contract; an entry declared there
    with a type, and absent from the first record, is listed as that type alone."""

    BOXES = Field(type="Boxes", classes=["cat", "dog"], frame="image", canvas=(48, 64))

    def _unlabelled_first(self) -> list:
        records = _records()
        del records[0]["boxes"]  # the first picture is not labelled yet
        return records

    def _delivered(self, source: Any, **said: Any) -> Any:
        """The stream a graph hands on: what its contract delivers, with the contract's entries."""
        root = GraphContract(name="pictures", outputs={"stream": "Stream"}, delivered={"stream": Stream(source=source)})
        for name, value in said.items():
            setattr(root, name, value)
        return root.stream()

    def test_an_entry_the_first_record_lacks_is_listed_as_its_type(self) -> None:
        stream = self._delivered(
            self._unlabelled_first(), records={"image": "Image"}, optional_records={"boxes": "Boxes"}
        )
        fields = describe(stream).fields
        assert fields["boxes"] == Field(type="Boxes")
        assert list(fields) == ["image", "class", "file", "boxes"]  # the record's own first, as it holds them

    def test_the_class_count_is_offered_for_it(self) -> None:
        stream = self._delivered(self._unlabelled_first(), optional_records={"boxes": "Boxes"})
        assert ClassCounts in summaries_for(describe(stream).fields)["boxes"]

    def test_an_entry_the_first_record_carries_is_described_from_the_record(self) -> None:
        stream = self._delivered(_records(), records={"image": "Image"}, optional_records={"boxes": "Boxes"})
        assert describe(stream).fields["boxes"] == self.BOXES

    def test_an_entry_wired_from_another_key_is_listed_under_the_roots_name(self) -> None:
        stream = self._delivered(self._unlabelled_first(), optional_records={"target": "Boxes"})
        assert "target" in describe(stream).fields and "boxes" not in describe(stream).fields
        root = GraphContract(
            name="pictures",
            outputs={"stream": "Stream"},
            optional_records={"target": "Boxes"},
            delivered={"stream": Stream(source=_records()), "target": "boxes"},
        )
        assert describe(root.stream()).fields["target"] == self.BOXES  # carried: read from `boxes`, described

    def test_still_exactly_one_record_is_read(self) -> None:
        source = Listed(self._unlabelled_first())
        describe(self._delivered(source, optional_records={"boxes": "Boxes"}))
        assert source.read == [0]

    def test_an_entry_declared_without_a_type_is_not_listed(self) -> None:
        root = GraphContract(
            name="pictures",
            outputs={"stream": "Stream"},
            optional_records={"target": "*"},
            delivered={"stream": Stream(source=self._unlabelled_first()), "target": "boxes"},
        )
        assert "target" not in describe(root.stream()).fields  # no type to choose a view or a summary by

    def test_a_stream_without_a_contract_is_described_from_its_first_record(self) -> None:
        assert "boxes" not in describe(Stream(source=self._unlabelled_first())).fields

    def test_what_a_source_declares_is_not_taken_for_a_dataset_with_records(self) -> None:
        """A reader's ``produces`` says what it reads, not what the ops after it hand on: it answers for a dataset
        without records only."""
        source = Listed(self._unlabelled_first(), produces={"image": "Image", "boxes": "Boxes"})
        assert "boxes" not in describe(source).fields
        assert "boxes" not in describe(Stream(source=source)).fields


class TestWhichPictureAMaskLiesOn:
    def _mask(self, *shape: int) -> Mask:
        return Mask(RNG.integers(-1, 3, shape), classes=["a", "b", "c"])

    def test_the_picture_of_its_own_size(self) -> None:
        record = {"image": Image(_pixels(48, 64, 3)), "small": Image(_pixels(24, 32, 3)), "mask": self._mask(24, 32)}
        field = describe_record(record)["mask"]
        assert (field.frame, field.canvas) == ("small", (24, 32))

    def test_the_default_picture_stretched_when_none_is_its_size(self) -> None:
        record = {"image": Image(_pixels(48, 64, 3)), "mask": self._mask(12, 16)}
        field = describe_record(record)["mask"]
        assert (field.frame, field.canvas) == ("image", (12, 16))

    def test_none_in_a_record_without_a_picture(self) -> None:
        field = describe_record({"mask": self._mask(12, 16)})["mask"]
        assert (field.frame, field.canvas) == (None, None)

    def test_a_mask_that_is_the_picture_lies_on_nothing(self) -> None:
        field = describe_record({"image": self._mask(12, 16)})["image"]
        assert field.raster == (12, 16) and (field.frame, field.canvas) == (None, None)

    @pytest.mark.parametrize(
        "held",
        [Mask(RNG.random((48, 64)).astype(np.float32)), Mask(RNG.integers(0, 3, (2, 48, 64)))],
        ids=["numbers that are no class ids", "several planes"],
    )
    def test_only_one_plane_of_class_ids_is_laid_over_a_picture(self, held: Mask) -> None:
        field = describe_record({"image": Image(_pixels(48, 64, 3)), "mask": held})["mask"]
        assert (field.frame, field.canvas) == (None, None)

    def test_yes_or_no_cells_are_class_ids_too(self) -> None:
        record = {"image": Image(_pixels(48, 64, 3)), "mask": Mask(RNG.random((48, 64)) > 0.5)}
        assert describe_record(record)["mask"].frame == "image"
