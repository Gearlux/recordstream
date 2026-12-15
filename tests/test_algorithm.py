"""An ``Algorithm`` is its settings as fields and one typed ``compute``; the recordstream op is derived.

The author writes::

    class BackgroundLevel(Algorithm):
        percentile: float = 25.0                                  # a setting (constructor argument)

        @returns("background")                                     # what it gives, by name
        def compute(self, image: Image) -> float: ...             # an input, and the value given

and never sees a record: finding the inputs in one — by name, then by type — checking them, and writing the
outputs back is the base class's job, done once for every algorithm. Everything else a tool needs — the
constructor, the settings schema, the output sockets, the chain checker's ``consumes`` / ``produces`` — is
derived from the same class.
"""

import inspect
import os
import pickle
import re
from typing import Any, ClassVar, Dict, List, Optional, Tuple, TypedDict

import confluid
import numpy as np
import pytest
from annotated_types import Interval
from confluid import configurable, output_specs, parse_param_docs, to_pydantic
from typing_extensions import Annotated

import recordstream
from recordstream import Boxes, FlowGraph, Image, Mask, Stream
from recordstream.algorithm import Algorithm, algorithm_spec, returns
from recordstream.formats import ABSENT
from recordstream.ops.contract import ANY_TYPE, ChainContractError, check_chain
from recordstream.ops.numpy import Threshold

Percent = Annotated[float, Interval(ge=0.0, le=100.0)]


@configurable(category="op", group="test")
class BackgroundLevel(Algorithm):
    """Estimate an image's background level: a low percentile of its per-row medians.

    Args:
        percentile: Percentile rank in [0, 100] across the per-row medians.
    """

    percentile: Percent = 25.0

    @returns("background")
    def compute(self, image: Image) -> float:
        """Read one image.

        Args:
            image: The image to read.

        Returns:
            background: The background level, in the image's own units.
        """
        per_row = np.median(np.asarray(image, dtype=np.float64), axis=1)
        return float(np.percentile(per_row, self.percentile))


@configurable(category="op", group="test")
class KeepCentredBoxes(Algorithm):
    """Keep the boxes whose centre pixel is ON in a mask."""

    @returns("kept")
    def compute(self, mask: Mask, boxes: Boxes) -> Boxes:
        return _centred(mask, boxes)


@configurable(category="op", group="test")
class DropOffMaskBoxes(Algorithm):
    """The same filter, written back over the boxes it read: the result is named as the input is."""

    def compute(self, mask: Mask, boxes: Boxes) -> Boxes:
        return _centred(mask, boxes)


class WhereWasIRun(Algorithm):
    """Report the process that computed the record — proves a record crossed into a worker."""

    @returns("pid")
    def compute(self, tag: int) -> int:
        return os.getpid()


class ScaleWithOptionalMask(Algorithm):
    """Multiply an image; where a mask is given, only under the mask."""

    factor: float = 2.0

    @returns("scaled")
    def compute(self, image: Image, mask: Optional[Mask] = None) -> np.ndarray:
        pixels = np.asarray(image, dtype=np.float64)
        where = np.ones(pixels.shape, bool) if mask is None else np.asarray(mask, bool)
        return np.where(where, pixels * self.factor, pixels)


class Sum(Algorithm):
    """Two numbers, the second one scaling the first."""

    offset: float = 0.0

    @returns("sum")
    def compute(self, a: float, scale: float) -> float:
        """Add them up.

        Returns:
            The scaled number and the offset.
        """
        return a * scale + self.offset


def _centred(mask: Mask, boxes: Boxes) -> Boxes:
    keep = [b for b in boxes.boxes if mask[int((b[1] + b[3]) / 2), int((b[0] + b[2]) / 2)]]
    return Boxes(boxes=keep, canvas=boxes.canvas)


def _image() -> Image:
    rng = np.random.default_rng(0)
    pixels = 10.0 + rng.standard_normal((32, 48))
    pixels[4:8, :] += 50.0  # a bright band the low percentile must ignore
    return Image(pixels, layout="HWC")


def _mask_and_boxes() -> Dict[str, Any]:
    mask = Mask(np.zeros((10, 10), bool))
    mask[0:5, 0:5] = True
    return {"mask": mask, "boxes": Boxes(boxes=[[0, 0, 4, 4], [6, 6, 9, 9]], canvas=(10, 10))}


def _expected_background(image: Image, percentile: float) -> float:
    return float(np.percentile(np.median(np.asarray(image, dtype=np.float64), axis=1), percentile))


# --------------------------------------------------------------------------------------------
# standalone: no record anywhere
# --------------------------------------------------------------------------------------------


class TestStandalone:
    def test_run_returns_every_output_by_name(self) -> None:
        image = _image()
        assert BackgroundLevel(percentile=30.0).run(image=image) == {"background": _expected_background(image, 30.0)}

    def test_the_output_is_readable_after_a_run_and_none_before(self) -> None:
        algo = BackgroundLevel()
        assert getattr(algo, "background") is None
        algo.run(image=_image())
        assert getattr(algo, "background") == _expected_background(_image(), 25.0)

    def test_run_refuses_an_input_that_is_not_declared(self) -> None:
        with pytest.raises(
            TypeError, match=r"BackgroundLevel\.run\(\): unknown input\(s\) \['picture'\]; inputs are \['image'\]"
        ):
            BackgroundLevel().run(picture=_image())

    def test_run_refuses_a_missing_required_input(self) -> None:
        with pytest.raises(TypeError, match=r"BackgroundLevel\.run\(\): missing input 'image'"):
            BackgroundLevel().run()

    def test_an_optional_input_left_out_gets_its_default(self) -> None:
        image = Image(np.ones((2, 2)), layout="HWC")
        assert ScaleWithOptionalMask().run(image=image)["scaled"].tolist() == [[2.0, 2.0], [2.0, 2.0]]
        mask = Mask(np.array([[True, False], [False, False]]))
        assert ScaleWithOptionalMask().run(image=image, mask=mask)["scaled"].tolist() == [[2.0, 1.0], [1.0, 1.0]]

    def test_the_instance_keeps_no_input_values(self) -> None:
        """An input is an argument, so the configured object never holds a record's arrays."""
        algo = BackgroundLevel()
        algo.run(image=_image())
        algo({"image": _image()})
        assert "image" not in vars(algo)

    def test_a_result_that_is_one_value_is_an_output_too(self) -> None:
        assert Sum(offset=1.0).run(a=2.0, scale=3.0) == {"sum": 7.0}


class TestCompute:
    def test_several_outputs_are_the_values_of_a_tuple_in_order(self) -> None:
        class Levels(Algorithm):
            @returns("floor", "level")
            def compute(self, x: float) -> Tuple[float, float]:
                return x, x + 6.0

        assert Levels().run(x=1.0) == {"floor": 1.0, "level": 7.0}
        assert Levels()({"x": 1.0}) == {"x": 1.0, "floor": 1.0, "level": 7.0}

    def test_returning_too_few_values_is_refused(self) -> None:
        class Two(Algorithm):
            @returns("a", "b")
            def compute(self, x: float) -> Tuple[float, float]:
                return (x,)  # type: ignore[return-value]

        with pytest.raises(
            TypeError, match=r"Two\.compute\(\) returned a tuple of 1; it must return a tuple of 2: a, b"
        ):
            Two().run(x=1.0)

    def test_returning_too_many_values_is_refused(self) -> None:
        class More(Algorithm):
            @returns("a", "b")
            def compute(self, x: float) -> Tuple[float, float]:
                return x, x, 1.0  # type: ignore[return-value]

        with pytest.raises(TypeError, match=r"More\.compute\(\) returned a tuple of 3; it must return a tuple of 2"):
            More().run(x=1.0)

    def test_returning_one_value_where_several_are_named_is_refused(self) -> None:
        class Bare(Algorithm):
            @returns("a", "b")
            def compute(self, x: float) -> Tuple[float, float]:
                return x  # type: ignore[return-value]

        with pytest.raises(TypeError, match=r"Bare\.compute\(\) returned a float; it must return a tuple of 2: a, b"):
            Bare().run(x=1.0)

    def test_a_single_named_result_may_itself_be_a_tuple_or_a_mapping(self) -> None:
        class Pair(Algorithm):
            @returns("span")
            def compute(self, x: float) -> Tuple[float, float]:
                return x, x

        class Table(Algorithm):
            @returns("table")
            def compute(self, x: float) -> Dict[str, float]:
                return {"x": x}

        assert Pair().run(x=1.0) == {"span": (1.0, 1.0)}
        assert Table().run(x=1.0) == {"table": {"x": 1.0}}

    def test_an_algorithm_without_compute_says_so(self) -> None:
        class Unwritten(Algorithm):
            level: float = 1.0

        with pytest.raises(NotImplementedError, match=r"Unwritten must implement compute\(\)"):
            Unwritten().run()

    def test_one_that_returns_nothing_writes_nothing(self) -> None:
        seen: List[float] = []

        class Looks(Algorithm):
            def compute(self, x: float) -> None:
                seen.append(x)

        assert Looks()({"x": 1.0}) == {"x": 1.0} and seen == [1.0]


# --------------------------------------------------------------------------------------------
# settings: the generated constructor
# --------------------------------------------------------------------------------------------


class TestSettings:
    def test_params_are_keyword_constructor_arguments_with_their_defaults(self) -> None:
        assert BackgroundLevel().percentile == 25.0
        assert BackgroundLevel(percentile=30.0).percentile == 30.0
        assert list(inspect.signature(BackgroundLevel).parameters) == ["percentile", "keys"]
        assert all(
            p.kind is inspect.Parameter.KEYWORD_ONLY for p in inspect.signature(BackgroundLevel).parameters.values()
        )

    def test_a_setting_without_default_is_required(self) -> None:
        class NeedsPath(Algorithm):
            path: str

            @returns("needs_path")
            def compute(self) -> str:
                return self.path

        assert NeedsPath(path="x").run() == {"needs_path": "x"}
        with pytest.raises(TypeError, match=r"NeedsPath\(\) missing parameter 'path'"):
            NeedsPath()  # type: ignore[call-arg]

    def test_a_mutable_default_is_not_shared_between_instances(self) -> None:
        class Collects(Algorithm):
            names: List[str] = []

            @returns("collects")
            def compute(self) -> int:
                return len(self.names)

        first, second = Collects(), Collects()
        first.names.append("a")
        assert second.names == []

    def test_an_unknown_parameter_is_refused(self) -> None:
        class Plain(Algorithm):
            level: float = 1.0

            @returns("plain")
            def compute(self) -> float:
                return self.level

        with pytest.raises(TypeError, match=r"Plain\(\) got unknown parameter\(s\) \['levle'\]"):
            Plain(levle=2.0)  # type: ignore[call-arg]

    def test_an_unknown_parameter_is_refused_by_confluid_too(self) -> None:
        with pytest.raises(ValueError, match="percentil"):
            BackgroundLevel(percentil=30.0)  # type: ignore[call-arg]

    def test_a_class_variable_a_private_name_and_an_unannotated_one_are_no_settings(self) -> None:
        class Plain(Algorithm):
            level: float = 1.0
            rated_power: ClassVar[float] = 2.0
            _cache: Optional[int] = None
            reports = "plain"

            @returns("plain")
            def compute(self) -> float:
                return self.level

        assert [slot.name for slot in algorithm_spec(Plain).params] == ["level"]

    def test_a_subclass_may_give_a_setting_another_default(self) -> None:
        class Lower(BackgroundLevel):
            percentile = 5.0

        assert Lower().percentile == 5.0 and BackgroundLevel().percentile == 25.0
        assert algorithm_spec(Lower).params[0].doc == algorithm_spec(BackgroundLevel).params[0].doc

    def test_a_number_given_as_text_is_the_number_below_an_unregistered_base(self) -> None:
        class Base(Algorithm):
            band_hz: float = 0.0

        @configurable
        class AddsNoSetting(Base):
            @returns("band")
            def compute(self) -> float:
                return self.band_hz

        assert AddsNoSetting(band_hz="1.0e6").run() == {"band": 1e6}  # type: ignore[arg-type]

    def test_an_input_is_not_a_constructor_argument(self) -> None:
        with pytest.raises(ValueError, match="image"):
            BackgroundLevel(image=_image())  # type: ignore[call-arg]


# --------------------------------------------------------------------------------------------
# as a recordstream op
# --------------------------------------------------------------------------------------------


class TestAsAnOp:
    def test_it_reads_inputs_by_name_and_writes_outputs_by_name(self) -> None:
        image = _image()
        record = {"image": image, "samplerate": 1.0}
        out = BackgroundLevel(percentile=30.0)(record)
        assert out["background"] == _expected_background(image, 30.0)
        assert out["image"] is image and out["samplerate"] == 1.0
        assert "background" not in record  # the incoming record is not mutated

    def test_the_op_and_run_give_the_same_answer(self) -> None:
        image = _image()
        assert BackgroundLevel()({"image": image})["background"] == BackgroundLevel().run(image=image)["background"]

    def test_keys_remaps_an_input_and_an_output(self) -> None:
        image = _image()
        out = BackgroundLevel(keys={"image": "photo", "background": "level"})({"photo": image})
        assert set(out) == {"photo", "level"}
        assert out["level"] == _expected_background(image, 25.0)

    def test_two_inputs_one_output(self) -> None:
        out = KeepCentredBoxes()(_mask_and_boxes())
        assert out["kept"].boxes == [[0, 0, 4, 4]]
        assert out["boxes"].boxes == [[0, 0, 4, 4], [6, 6, 9, 9]]

    def test_an_optional_input_absent_from_the_record_gets_its_default(self) -> None:
        out = ScaleWithOptionalMask()({"image": Image(np.ones((2, 2)), layout="HWC")})
        assert out["scaled"].tolist() == [[2.0, 2.0], [2.0, 2.0]]

    def test_an_entry_a_cheap_reading_knows_is_absent_is_not_there(self) -> None:
        image = Image(np.ones((2, 2)), layout="HWC")
        out = ScaleWithOptionalMask()({"image": image, "mask": ABSENT})
        assert out["scaled"].tolist() == [[2.0, 2.0], [2.0, 2.0]]
        assert out["mask"] is ABSENT
        with pytest.raises(ValueError, match="needs the input 'image'"):
            ScaleWithOptionalMask()({"image": ABSENT})

    def test_a_value_that_is_not_an_item_type_is_passed_as_is(self) -> None:
        """Only a registered ITEM type is checked; a float input accepts a numpy float32."""

        class Double(Algorithm):
            @returns("double")
            def compute(self, x: float) -> float:
                return x * 2

        assert Double()({"x": np.float32(1.5)})["double"] == 3.0
        assert Double()({"x": np.array(1.5)})["double"] == 3.0  # a 0-d array serves as a number under the name


class TestFindingAnInput:
    """The entry of the input's name, else the first of its type that no other input takes."""

    def test_the_name_first_then_the_type_in_record_order(self) -> None:
        assert Sum()({"level": 2.0, "scale": 3.0})["sum"] == 6.0
        assert Sum()({"scale": 3.0, "level": 2.0})["sum"] == 6.0  # scale is taken by its name, wherever it stands
        noted = Sum(offset=-1.0)({"x": 5.0, "y": 2.0, "z": 100.0})
        assert noted["sum"] == 9.0  # neither name is there: the first number, then the next

    def test_an_item_stored_under_another_name_is_found(self) -> None:
        image = _image()
        assert BackgroundLevel()({"id": "r1", "photo": image})["background"] == _expected_background(image, 25.0)

    def test_an_entry_of_the_name_but_another_type_is_passed_over(self) -> None:
        image = _image()
        record = {"image": np.zeros((4, 4)), "photo": image}
        assert BackgroundLevel()(record)["background"] == _expected_background(image, 25.0)

    def test_an_entry_keys_names_is_never_taken_by_another_input(self) -> None:
        assert Sum(keys={"scale": "x"})({"x": 3.0, "y": 2.0})["sum"] == 6.0

    def test_an_input_left_without_an_entry_is_refused(self) -> None:
        with pytest.raises(ValueError, match="Sum needs the input 'a'.*nor another entry of type float.*it has: scale"):
            Sum()({"scale": 3.0})

    def test_a_flag_is_no_number(self) -> None:
        with pytest.raises(ValueError, match="Sum needs the input 'a'"):
            Sum()({"valid": True, "scale": 3.0})

    def test_an_optional_input_is_taken_by_its_name_only(self) -> None:
        """Not carrying it is its other answer: a mask about something else must not become this one."""
        record = {"image": Image(np.ones((1, 2)), layout="HWC"), "other": Mask(np.array([[True, False]]))}
        assert ScaleWithOptionalMask()(record)["scaled"].tolist() == [[2.0, 2.0]]

    def test_a_text_is_taken_by_its_name_only(self) -> None:
        class Reads(Algorithm):
            @returns("reads")
            def compute(self, folder: str) -> str:
                return folder

        with pytest.raises(ValueError, match="Reads needs the input 'folder'"):
            Reads()({"id": "r1"})


class TestNamingAnOutput:
    def test_an_item_result_is_named_by_its_type_and_any_other_by_returns(self) -> None:
        assert list(DropOffMaskBoxes().produces) == ["boxes"]
        assert list(KeepCentredBoxes().produces) == ["kept"]  # @returns names an item result too
        assert list(Sum().produces) == ["sum"]

    def test_one_named_like_an_input_writes_back_where_that_was_read(self) -> None:
        out = DropOffMaskBoxes()(_mask_and_boxes())
        assert set(out) == {"mask", "boxes"}
        assert out["boxes"].boxes == [[0, 0, 4, 4]]

    def test_it_follows_the_input_to_the_entry_it_was_found_in(self) -> None:
        record = _mask_and_boxes()
        record = {"mask": record["mask"], "predictions": record["boxes"]}
        for op in (DropOffMaskBoxes(keys={"boxes": "predictions"}), DropOffMaskBoxes()):
            out = op(record)
            assert set(out) == {"mask", "predictions"}
            assert out["predictions"].boxes == [[0, 0, 4, 4]]


class TestWhatTheUserReadsWhenTheRecordIsWrong:
    def test_no_entry_can_feed_the_input(self) -> None:
        message = (
            "BackgroundLevel needs the input 'image' (Image) from the record entry 'image', which this record "
            "does not carry, nor another entry of type Image (it has: photo) — if it is stored under another name, set "
            "keys: {image: <entry>}"
        )
        with pytest.raises(ValueError, match=f"^{_escaped(message)}$"):
            BackgroundLevel()({"photo": np.zeros((4, 4))})

    def test_keys_names_an_entry_the_record_does_not_carry(self) -> None:
        message = (
            "BackgroundLevel needs the input 'image' (Image) from the record entry 'picture', which this record "
            "does not carry (it has: photo)"
        )
        with pytest.raises(ValueError, match=f"^{_escaped(message)}$"):
            BackgroundLevel(keys={"image": "picture"})({"photo": _image()})

    def test_the_entry_has_the_wrong_item_type(self) -> None:
        message = (
            "BackgroundLevel: the input 'image' must be of type Image, but the record entry 'image' is of type "
            "ndarray, and no other entry is of that type (it has: image)"
        )
        with pytest.raises(ValueError, match=f"^{_escaped(message)}$"):
            BackgroundLevel()({"image": np.zeros((4, 4))})

    def test_keys_names_a_slot_that_does_not_exist(self) -> None:
        message = (
            "BackgroundLevel: keys names ['imgae'], which are not inputs or outputs; those are ['background', 'image']"
        )
        with pytest.raises(ValueError, match=f"^{_escaped(message)}$"):
            BackgroundLevel(keys={"imgae": "photo"})({"photo": _image()})

    def test_keys_must_be_a_mapping(self) -> None:
        """confluid refuses it when the object is built; the op refuses it too when it arrives later."""
        with pytest.raises(ValueError, match="keys"):
            BackgroundLevel(keys=["photo"])  # type: ignore[arg-type]
        algo = BackgroundLevel()
        algo.keys = ["photo"]  # type: ignore[assignment]
        message = "BackgroundLevel: keys must map an input or output name to a record entry; got a value of type list"
        with pytest.raises(ValueError, match=f"^{_escaped(message)}$"):
            algo({"photo": _image()})


def _escaped(text: str) -> str:
    return re.escape(text)


# --------------------------------------------------------------------------------------------
# declaring: what a class may and may not say
# --------------------------------------------------------------------------------------------


class TestDeclaring:
    def test_a_hand_written_constructor_is_refused(self) -> None:
        with pytest.raises(TypeError, match=r"Custom: an Algorithm's constructor is generated from its fields"):

            class Custom(Algorithm):
                level: float = 1.0

                def __init__(self, level: float = 1.0) -> None:
                    self.level = level

    def test_a_setting_may_not_shadow_the_base_class(self) -> None:
        with pytest.raises(TypeError, match=r"Shadow: the name\(s\) \['run'\] are taken by Algorithm itself"):

            class Shadow(Algorithm):
                run: float = 1.0  # type: ignore[assignment]

    def test_a_name_is_a_setting_or_an_input_never_both(self) -> None:
        with pytest.raises(TypeError, match=r"Twice: \['level'\] name both a setting and an input or output"):

            class Twice(Algorithm):
                level: float = 1.0

                @returns("twice")
                def compute(self, level: float) -> float:
                    return level

    def test_what_compute_takes_and_gives_must_be_said(self) -> None:
        with pytest.raises(TypeError, match=r"Untyped\.compute\(\): say the type of the input 'x'"):

            class Untyped(Algorithm):
                @returns("untyped")
                def compute(self, x) -> float:  # type: ignore[no-untyped-def]
                    return 1.0

        with pytest.raises(TypeError, match=r"Silent\.compute\(\): say what it returns"):

            class Silent(Algorithm):
                def compute(self, x: float):  # type: ignore[no-untyped-def]
                    return x

        with pytest.raises(TypeError, match=r"Loose\.compute\(\): the result type .*Dict.* names no outputs"):

            class Loose(Algorithm):
                def compute(self, x: float) -> Dict[str, Any]:
                    return {"a": x}

        with pytest.raises(TypeError, match=r"Star\.compute\(\): write each input as an argument of its own"):

            class Star(Algorithm):
                @returns("star")
                def compute(self, **inputs: float) -> float:
                    return 1.0

    def test_a_result_that_is_no_item_needs_a_name(self) -> None:
        with pytest.raises(
            TypeError, match=r'Loose\.compute\(\): a result of type float needs a name — write @returns\("<name>"\)'
        ):

            class Loose(Algorithm):
                def compute(self, x: float) -> float:
                    return x

        with pytest.raises(TypeError, match=r"Pairs\.compute\(\): a tuple result names no outputs"):

            class Pairs(Algorithm):
                def compute(self, x: float) -> Tuple[float, float]:
                    return x, x

    def test_a_typed_dict_result_is_refused(self) -> None:
        class Levels(TypedDict):
            a: float

        with pytest.raises(TypeError, match=r"Gives\.compute\(\): the result type Levels names no outputs — name each"):

            class Gives(Algorithm):
                def compute(self, x: float) -> Levels:
                    return {"a": x}

    def test_returns_names_one_output_per_value_of_the_tuple(self) -> None:
        with pytest.raises(
            TypeError, match=r"@returns names 2 outputs \(a, b\), so it returns Tuple\[\.\.\.\] of 2 types"
        ):

            class Three(Algorithm):
                @returns("a", "b")
                def compute(self, x: float) -> Tuple[float, float, float]:
                    return x, x, x

        with pytest.raises(TypeError, match=r"@returns names 2 outputs"):

            class Open(Algorithm):
                @returns("a", "b")
                def compute(self, x: float) -> Tuple[float, ...]:
                    return x, x

        with pytest.raises(TypeError, match=r"@returns names a, but compute returns None"):

            class Nothing(Algorithm):
                @returns("a")
                def compute(self, x: float) -> None:
                    return None

    def test_returns_refuses_a_name_that_is_no_identifier_or_given_twice(self) -> None:
        with pytest.raises(TypeError, match=r"each output name must be an identifier, not 'a b'"):
            returns("a b")
        with pytest.raises(TypeError, match=r"the output name\(s\) \['a'\] are given twice"):
            returns("a", "a")
        with pytest.raises(TypeError, match="name at least one output"):
            returns()

    def test_a_subclass_inherits_the_settings_and_may_add_more(self) -> None:
        class Tuned(BackgroundLevel):
            gain: float = 1.0

            @returns("background")
            def compute(self, image: Image) -> float:
                """What it gives.

                Returns:
                    background: The background level, in the image's own units.
                """
                return super().compute(image) * self.gain

        image = _image()
        assert list(inspect.signature(Tuned).parameters) == ["percentile", "gain", "keys"]
        assert algorithm_spec(Tuned).inputs[0].doc == "The image to read."  # the parent documented it
        assert Tuned(gain=2.0)({"image": image})["background"] == 2.0 * _expected_background(image, 25.0)

    def test_a_subclass_without_new_settings_keeps_the_parent_constructor(self) -> None:
        """Regenerating it would drop confluid's validation wrapper around the parent's constructor."""

        class Renamed(BackgroundLevel):
            pass

        assert Renamed.__init__ is BackgroundLevel.__init__


# --------------------------------------------------------------------------------------------
# what every tool reads — derived, never written twice
# --------------------------------------------------------------------------------------------


class TestIntrospection:
    def test_algorithm_spec_lists_the_three_kinds_of_slot(self) -> None:
        spec = algorithm_spec(BackgroundLevel)
        assert [(s.name, s.doc, s.required) for s in spec.params] == [
            ("percentile", "Percentile rank in [0, 100] across the per-row medians.", False)
        ]
        assert spec.params[0].default == 25.0
        assert [(s.name, s.annotation, s.doc, s.required) for s in spec.inputs] == [
            ("image", Image, "The image to read.", True)
        ]
        assert [(s.name, s.annotation, s.doc) for s in spec.outputs] == [
            ("background", float, "The background level, in the image's own units.")
        ]

    def test_algorithm_spec_reads_an_instance_like_its_class(self) -> None:
        assert algorithm_spec(BackgroundLevel()) == algorithm_spec(BackgroundLevel)

    def test_algorithm_spec_names_optional_inputs(self) -> None:
        assert [(s.name, s.required, s.default) for s in algorithm_spec(ScaleWithOptionalMask).inputs] == [
            ("image", True, None),
            ("mask", False, None),
        ]

    def test_a_result_that_is_one_value_is_documented_by_compute(self) -> None:
        (total,) = algorithm_spec(Sum).outputs
        assert (total.name, total.annotation, total.doc) == ("sum", float, "The scaled number and the offset.")

    def test_each_of_several_outputs_is_documented_by_its_entry_in_returns(self) -> None:
        class Levels(Algorithm):
            @returns("floor", "level")
            def compute(self, x: float) -> Tuple[float, float]:
                """Two levels.

                Returns:
                    floor: The floor, in dB.
                    level: The level six dB above
                        the floor.
                """
                return x, x + 6.0

        assert [(slot.name, slot.annotation, slot.doc) for slot in algorithm_spec(Levels).outputs] == [
            ("floor", float, "The floor, in dB."),
            ("level", float, "The level six dB above the floor."),
        ]

    def test_confluid_sees_the_params_and_keys_as_settings_and_nothing_else(self) -> None:
        fields = to_pydantic(BackgroundLevel).model_json_schema()["properties"]
        assert set(fields) == {"percentile", "keys"}
        assert fields["percentile"]["minimum"] == 0.0 and fields["percentile"]["maximum"] == 100.0
        assert fields["percentile"]["default"] == 25.0
        assert fields["percentile"]["description"] == "Percentile rank in [0, 100] across the per-row medians."

    def test_confluid_sees_the_outputs_as_output_sockets(self) -> None:
        assert [(o["name"], o["type"]) for o in output_specs(BackgroundLevel)] == [("background", "float")]
        assert output_specs(BackgroundLevel)[0]["description"] == "The background level, in the image's own units."

    def test_the_param_docs_reach_the_args_block_every_gui_reads(self) -> None:
        docs = parse_param_docs(BackgroundLevel)
        assert docs["percentile"] == "Percentile rank in [0, 100] across the per-row medians."
        assert set(docs) == {"percentile", "keys"}

    def test_the_type_checker_is_told_the_fields_are_the_constructor(self) -> None:
        """mypy/pyright read ``__dataclass_transform__``: with the fields as plain annotations,
        ``BackgroundLevel(percentil=30.0)`` (typo), ``BackgroundLevel(percentile="high")`` (wrong type) and
        ``BackgroundLevel(image=...)`` (an input is not a setting) are errors (measured with mypy)."""
        assert Algorithm.__dataclass_transform__["kw_only_default"] is True  # type: ignore[attr-defined]


class TestChainContract:
    def test_consumes_names_the_record_entries_of_the_required_inputs(self) -> None:
        assert BackgroundLevel().consumes == {"image": "Image"}
        assert BackgroundLevel(keys={"image": "photo"}).consumes == {"photo": "Image"}
        assert ScaleWithOptionalMask().consumes == {"image": "Image"}

    def test_produces_names_the_record_entries_the_outputs_land_in(self) -> None:
        assert BackgroundLevel().produces == {"background": ANY_TYPE}
        assert KeepCentredBoxes().produces == {"kept": "Boxes"}
        assert DropOffMaskBoxes(keys={"boxes": "predictions"}).produces == {"predictions": "Boxes"}

    def test_match_entries_answers_for_types_as_a_record_does_for_values(self) -> None:
        found = DropOffMaskBoxes().match_entries({"mask": "Mask", "predictions": "Boxes"})
        assert found.reads == {"mask": "mask", "boxes": "predictions"} and found.missing == {}
        assert found.writes == {"predictions": "Boxes"}
        assert Sum().match_entries({"level": "number", "scale": "number"}).reads == {"a": "level", "scale": "scale"}
        # nothing says what "level" holds: only a run can tell whether it is the number
        assert Sum().match_entries({"level": "*", "scale": "*"}).undecided == {"a": "*"}

    def test_a_trace_leaves_an_input_made_by_a_step_declaring_only_its_type_to_the_run(self) -> None:
        from recordstream.flow import Tracer
        from recordstream.ops.numpy import ConnectedComponents
        from tests._subgraph_ops import SgMaskByType

        tracer = Tracer(Stream(ops=[SgMaskByType(), ConnectedComponents(), BackgroundLevel()]))
        _, groups, level = tracer.check({"image": Image(np.ones((4, 4)), layout="HWC")})
        assert groups["verdict"] == "unverifiable" and "finds 'mask' by its type" in groups["note"]
        assert level["verdict"] == "ok"

    def test_the_chain_checker_refuses_an_input_nothing_provides(self) -> None:
        with pytest.raises(ChainContractError, match=r"pane\.yaml: BackgroundLevel needs the record entry 'image'"):
            check_chain([BackgroundLevel()], provided={"signal": "Boxes"}, where="pane.yaml")

    def test_the_chain_checker_finds_an_input_by_its_type(self) -> None:
        check_chain([BackgroundLevel()], provided={"photo": "Image"})
        check_chain([BackgroundLevel()], provided=["photo"])  # a name alone does not say: the run decides
        with pytest.raises(ChainContractError, match="needs an entry of type Image: 'image' is of type Boxes"):
            check_chain([BackgroundLevel()], provided={"image": "Boxes"})

    def test_the_chain_checker_follows_keys_and_earlier_outputs(self) -> None:
        check_chain([BackgroundLevel(keys={"image": "photo"})], provided=["photo"])

        class Brighten(Algorithm):
            @returns("brighter")
            def compute(self, image: Image) -> Image:
                return Image(np.asarray(image) + 1.0, layout="HWC")

        check_chain([Brighten(), BackgroundLevel(keys={"image": "brighter"})], provided=["image"])


# --------------------------------------------------------------------------------------------
# in the engine: YAML, flow graphs, spawn workers
# --------------------------------------------------------------------------------------------


def _class_tag(cls: type) -> str:
    return f"!class:{cls.__module__}.{cls.__qualname__}"


class TestInTheEngine:
    def test_it_sits_in_a_yaml_ops_list_and_dumps_back(self) -> None:
        text = f"""
stream: !class:recordstream.core.stream.Stream
  ops:
    - {_class_tag(BackgroundLevel)}
      percentile: 30
      keys: {{image: photo, background: level}}
"""
        op = confluid.load(text)["stream"].ops[0]
        image = _image()
        out = op({"photo": image})
        assert list(out) == ["photo", "level"]
        assert out["level"] == _expected_background(image, 30.0)
        rebuilt = confluid.load(confluid.dump(op))
        assert (rebuilt.percentile, rebuilt.keys) == (30, {"image": "photo", "background": "level"})

    def test_a_later_flow_step_binds_the_live_output(self) -> None:
        text = f"""
flow:
  level: {_class_tag(BackgroundLevel)} {{percentile: 50}}
  bright:
    op: !class:recordstream.ops.numpy.Threshold {{keys: {{array: image, mask: bright}}}}
    bind:
      low_level: level.background
"""
        image = _image()
        out = next(iter(FlowGraph.from_yaml(text, source=[{"image": image}])))
        level = _expected_background(image, 50.0)
        assert out["background"] == level
        expected = Threshold(keys={"array": "image", "mask": "bright"}, low_level=level)({"image": image})["bright"]
        assert np.array_equal(out["bright"], expected)

    def test_it_pickles_and_runs_in_spawn_workers(self) -> None:
        op = KeepCentredBoxes(keys={"kept": "boxes"})
        back = pickle.loads(pickle.dumps(op))
        assert back.keys == {"kept": "boxes"}
        records = []
        for i in range(6):
            mask = Mask(np.zeros((10, 10), bool))
            mask[: i + 1, : i + 1] = True
            records.append({"mask": mask, "boxes": Boxes(boxes=[[0, 0, 2, 2], [2, 2, 6, 6], [6, 6, 9, 9]])})
        serial = [len(r["boxes"].boxes) for r in Stream(source=records, ops=[op])]
        parallel = [len(r["boxes"].boxes) for r in Stream(source=records, ops=[op]).parallel(2)]
        assert serial == [0, 1, 1, 1, 2, 2]
        assert parallel == serial
        pids = {r["pid"] for r in Stream(source=[{"tag": i} for i in range(4)], ops=[WhereWasIRun()]).parallel(2)}
        assert os.getpid() not in pids, "the records were computed in this process, not in spawn workers"


def test_the_surface_is_exported_from_the_package() -> None:
    for name in ("Algorithm", "algorithm_spec", "AlgorithmSpec", "AlgorithmSlot", "returns"):
        assert getattr(recordstream, name) is getattr(recordstream.algorithm, name)
        assert name in recordstream.__all__
