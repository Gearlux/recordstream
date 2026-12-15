"""Typed items — array-subclass attribute preservation, wrappers, payload accessors, registry.

Only the MODALITY-NEUTRAL core items live in recordstream (Image / Mask / Boxes / Label). The
data-bearing-wrapper and multi-attribute-array paths (which the signal-domain items in a domain
package exercise for real) are covered here with small test-local item types, so the core stays
tested without importing a domain package.
"""

import pickle
from dataclasses import dataclass
from typing import List, Type

import numpy as np
import pytest

from recordstream import FlowGraph, Record, Stream, Transform
from recordstream.io import decode_item, encode_item
from recordstream.items import (
    Boxes,
    Embedding,
    FeatureMap,
    Image,
    Label,
    Logits,
    Mask,
    NDArrayItem,
    Probabilities,
    get_item_type,
    is_item,
    item_data,
    item_type_names,
    item_types,
    register_item,
    with_data,
)


@register_item
@dataclass
class _Blob:
    """A test-local data-bearing wrapper item (the shape a signal item takes)."""

    data: object = None
    tag: str = "x"


class _Multi(NDArrayItem):
    """A test-local array item with two extra attributes (a spectrogram-like shape)."""

    _item_attrs = ("a", "b")
    a: int = 1
    b: object = None


class TestArrayItems:
    def test_default_and_explicit_attr(self) -> None:
        assert Image(np.zeros((2, 3, 3))).layout == "HWC"
        assert Image(np.zeros((3, 2, 3)), layout="CHW").layout == "CHW"

    def test_attr_survives_numpy_ops(self) -> None:
        img = Image(np.arange(2 * 3 * 3).reshape(2, 3, 3), layout="HWC")
        flipped = np.flip(img, axis=1)
        assert isinstance(flipped, Image) and flipped.layout == "HWC"
        doubled = img * 2
        assert isinstance(doubled, Image) and doubled.layout == "HWC"
        assert isinstance(img[0], Image)  # slicing keeps the subclass + attr

    def test_multiple_attrs_survive_ufunc(self) -> None:
        item = _Multi(np.zeros((4, 8)), a=7, b={"n": 8})
        assert item.a == 7 and item.b == {"n": 8}
        shifted = item + 1  # attrs carried through the ufunc
        assert isinstance(shifted, _Multi) and shifted.a == 7 and shifted.b == {"n": 8}

    def test_unknown_attr_rejected(self) -> None:
        with pytest.raises(TypeError, match="unexpected attributes"):
            Image(np.zeros((2, 2, 3)), colorspace="rgb")

    def test_mask_has_no_extra_attrs(self) -> None:
        assert isinstance(Mask(np.zeros((4, 4))), NDArrayItem)


#: Every array item type this suite sees at collection time (the registered ones — Image, Mask —
#: plus the unregistered multi-attribute ``_Multi``), so a new core array item is covered unasked.
_ARRAY_ITEM_TYPES = [t for t in item_types() if issubclass(t, NDArrayItem)] + [_Multi]


class _EchoAndBuild(Transform):
    """Runs INSIDE a spawn worker: reports the layout it RECEIVED and builds a fresh CHW Image.

    Module-level so the spawn routes can pickle it by reference.
    """

    def __call__(self, record: Record) -> Record:
        return {**record, "seen_layout": record["image"].layout, "built": Image(np.zeros((3, 2, 2)), layout="CHW")}


class TestWhatAModelGivesHasATypeOfItsOwn:
    """A model's vector, feature map, logits and probabilities: array items a stage names (``type: Embedding``)."""

    def test_the_four_are_registered_under_the_names_a_stage_writes(self) -> None:
        names = ("Embedding", "FeatureMap", "Logits", "Probabilities")
        assert [get_item_type(name) for name in names] == [Embedding, FeatureMap, Logits, Probabilities]

    def test_each_keeps_what_it_says_of_itself_through_storage(self) -> None:
        planes = FeatureMap(np.zeros((8, 7, 7), dtype=np.float32), stride=32)
        scores = Logits(np.array([2.0, -1.0, 0.5]), classes=["cat", "dog", "bird"])
        kept: List[NDArrayItem] = [
            Embedding(np.arange(4, dtype=np.float32), space="encoder:1f3a"),
            planes,
            scores,
            Probabilities(np.array([0.7, 0.1, 0.2]), classes=["cat", "dog", "bird"]),
        ]
        for item in kept:
            back = decode_item(encode_item(item))
            assert type(back) is type(item) and np.array_equal(back, item)
            assert {name: getattr(back, name) for name in type(item)._item_attrs} == {
                name: getattr(item, name) for name in type(item)._item_attrs
            }
        assert planes.stride == 32 and scores.classes == ["cat", "dog", "bird"]

    def test_an_embedding_keeps_its_space_through_numpy_and_pickle(self) -> None:
        vector = Embedding(np.arange(4, dtype=np.float32), space="encoder:1f3a")
        rows = Embedding(np.zeros((3, 4)), space="encoder:1f3a")
        assert {getattr(kept, "space") for kept in (vector[:2], vector * 2, rows[1])} == {"encoder:1f3a"}
        assert pickle.loads(pickle.dumps(vector)).space == "encoder:1f3a"

    def test_an_embedding_of_no_stated_space_says_none(self) -> None:
        assert Embedding(np.zeros(3)).space is None

    def test_a_feature_map_of_unknown_stride_and_scores_of_no_named_classes_say_none(self) -> None:
        assert FeatureMap(np.zeros((2, 3, 3))).stride is None
        assert Logits(np.zeros(3)).classes is None and Probabilities(np.zeros(3)).classes is None


class TestPickle:
    """numpy's own pickle carries only the array; an item must carry its declared attrs too.

    The failure this pins was silent: a CHW ``Image`` crossing a spawn worker arrived as
    ``layout == "HWC"`` (the class default), because unpickling rebuilds the array without
    ``__new__`` and ``__array_finalize__`` sees no source object.
    """

    @pytest.mark.parametrize("item_type", _ARRAY_ITEM_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
    def test_every_array_item_round_trips_with_its_attrs(self, item_type: Type[NDArrayItem], protocol: int) -> None:
        # A mutable, nested value unequal to every class default — proves the value itself travels.
        attrs = {name: {"owner": item_type.__name__, "attr": name} for name in item_type._item_attrs}
        item = item_type(np.arange(12, dtype=np.float32).reshape(3, 4), **attrs)

        back = pickle.loads(pickle.dumps(item, protocol=protocol))

        assert type(back) is item_type
        assert np.array_equal(back, item) and back.dtype == item.dtype and back.shape == item.shape
        assert {name: getattr(back, name) for name in item_type._item_attrs} == attrs

    def test_a_non_contiguous_view_round_trips_with_its_attrs(self) -> None:
        view = Image(np.arange(4 * 4 * 3).reshape(4, 4, 3), layout="CHW")[::2, 1:3]
        assert not view.flags.c_contiguous

        back = pickle.loads(pickle.dumps(view))

        assert type(back) is Image and back.layout == "CHW" and np.array_equal(back, view)

    @pytest.mark.parametrize("route", ["Stream", "FlowGraph"])
    def test_attrs_cross_a_spawn_worker_in_both_directions(self, route: str) -> None:
        records = [{"image": Image(np.zeros((3, 2, 2)), layout="CHW")} for _ in range(2)]
        runner = (
            Stream(source=records, ops=[_EchoAndBuild()])
            if route == "Stream"
            else FlowGraph(source=records, flow={"echo": _EchoAndBuild()})
        )

        out = list(runner.parallel(2))

        assert [r["seen_layout"] for r in out] == ["CHW", "CHW"]  # parent -> worker
        assert [r["built"].layout for r in out] == ["CHW", "CHW"]  # born in the worker -> parent
        assert [r["image"].layout for r in out] == ["CHW", "CHW"]  # parent -> worker -> parent


class TestWrapperItems:
    def test_wrapper_fields(self) -> None:
        blob = _Blob(np.ones(8), tag="sig")
        assert blob.tag == "sig" and np.asarray(blob.data).sum() == 8

    def test_zero_arg_construction(self) -> None:
        # Wrappers build with no args (fields defaulted) — the workspace lazy/zero-arg convention.
        assert _Blob().data is None and Boxes().boxes == [] and Label().value is None


class TestPayloadAccessors:
    def test_item_data_array(self) -> None:
        img = Image(np.arange(4).reshape(2, 2))
        data = item_data(img)
        assert type(data) is np.ndarray and np.array_equal(data, [[0, 1], [2, 3]])

    def test_item_data_wrapper(self) -> None:
        assert np.array_equal(item_data(_Blob(np.ones(3))), np.ones(3))

    def test_item_data_no_payload_returns_self(self) -> None:
        reg = Boxes(boxes=[[0, 0, 1, 1]])
        assert item_data(reg) is reg  # no `.data` slot — returns the item

    def test_item_data_plain_value_passes_through(self) -> None:
        assert item_data(3.5) == 3.5 and item_data("s") == "s"  # non-items pass through verbatim

    def test_with_data_array_preserves_attrs(self) -> None:
        img = Image(np.zeros((2, 2, 3)), layout="CHW")
        rebuilt = with_data(img, np.ones((2, 2, 3)))
        assert isinstance(rebuilt, Image) and rebuilt.layout == "CHW" and rebuilt.sum() == 12

    def test_with_data_wrapper_preserves_meta(self) -> None:
        rebuilt = with_data(_Blob(np.zeros(4), tag="t"), np.ones(4))
        assert isinstance(rebuilt, _Blob) and rebuilt.tag == "t" and np.asarray(rebuilt.data).sum() == 4

    def test_with_data_without_payload_raises(self) -> None:
        with pytest.raises(TypeError, match="no payload slot"):
            with_data(Boxes(boxes=[]), [[0, 0, 1, 1]])


class TestRegistry:
    def test_builtins_registered(self) -> None:
        names = item_type_names()
        for name in ("Image", "Mask", "Boxes", "Label"):
            assert name in names
        assert Image in item_types()

    def test_get_item_type_and_miss(self) -> None:
        assert get_item_type("Image") is Image
        with pytest.raises(KeyError, match="no item type registered"):
            get_item_type("Nope")

    def test_is_item(self) -> None:
        assert is_item(Image(np.zeros((1, 1, 3)))) and is_item(Label())
        assert not is_item(np.zeros((2, 2))) and not is_item(42)

    def test_register_custom_type(self) -> None:
        @register_item
        class Keypoints:  # a user type — one class + one decorator, no core edit
            def __init__(self, points: list) -> None:
                self.points = points

        assert "Keypoints" in item_type_names() and get_item_type("Keypoints") is Keypoints


class TestResolveEntry:
    """resolve_entry/resolve_item — THE field-or-first record-key resolution."""

    def _record(self) -> dict:
        import numpy as np

        from recordstream import Image, Label

        return {"class": Label("cat"), "picture": Image(np.zeros((4, 6, 3), dtype=np.uint8)), "samplerate": 1.0}

    def test_explicit_field_returns_key_and_value(self) -> None:
        from recordstream import Image, resolve_entry

        key, item = resolve_entry(self._record(), "picture", Image, owner="Op", param="image_field")
        assert key == "picture" and isinstance(item, Image)

    def test_blank_field_falls_back_to_first_of_type(self) -> None:
        from recordstream import Image, resolve_item

        item = resolve_item(self._record(), "", Image, owner="Op")
        assert isinstance(item, Image)

    def test_missing_explicit_field_raises_naming_owner_param_and_keys(self) -> None:
        import pytest

        from recordstream import Image, resolve_item

        with pytest.raises(ValueError, match=r"Op: image_field 'nope' not in record \(keys: .*picture"):
            resolve_item(self._record(), "nope", Image, owner="Op", param="image_field")

    def test_wrong_type_raises_naming_actual_and_expected(self) -> None:
        import pytest

        from recordstream import Image, resolve_item

        with pytest.raises(ValueError, match="Op: field 'class' is Label, expected Image"):
            resolve_item(self._record(), "class", Image, owner="Op")

    def test_no_match_raises_naming_the_type(self) -> None:
        import pytest

        from recordstream import Mask, resolve_item

        with pytest.raises(ValueError, match=r"Op: no Mask entry in record"):
            resolve_item(self._record(), "", Mask, owner="Op")

    def test_fallback_false_makes_blank_field_an_error(self) -> None:
        import pytest

        from recordstream import Image, resolve_item

        with pytest.raises(ValueError, match="Op: image_field '' not in record"):
            resolve_item(self._record(), "", Image, owner="Op", param="image_field", fallback=False)

    def test_required_false_turns_every_miss_into_none(self) -> None:
        from recordstream import Image, Mask, resolve_item

        record = self._record()
        assert resolve_item(record, "nope", Image, owner="Op", required=False) is None
        assert resolve_item(record, "class", Image, owner="Op", required=False) is None
        assert resolve_item(record, "", Mask, owner="Op", required=False) is None
        assert resolve_item(record, "", Image, owner="Op", required=False) is not None


class TestBoxesCarryTheirVocabulary:
    def test_classes_name_the_integer_labels(self) -> None:
        from recordstream.items import Boxes

        boxes = Boxes(boxes=[(0, 0, 1, 1)], labels=[1], classes=["drone", "bird"])
        assert boxes.classes is not None and boxes.labels is not None
        assert boxes.classes[boxes.labels[0]] == "bird"

    def test_classes_default_to_none_like_labels(self) -> None:
        from recordstream.items import Boxes

        assert Boxes(boxes=[(0, 0, 1, 1)]).classes is None
