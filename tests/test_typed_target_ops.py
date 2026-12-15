"""The tensorization + target-shaping ops over dict records.

Pins the native transforms that build a classification pipeline's model INPUT array and its
encoded TARGET ``Label`` on plain record dicts:

* :class:`recordstream.ops.torch.ToTensor` — array-bearing key → a LIVE CHW ``torch.Tensor`` of the same element type
  (a plain record value);
* :class:`recordstream.ops.target.EncodeTarget` / ``DecodeTarget`` — class-name ↔ class-id ``Label``.

Each op REUSES its shared conversion helper, so the op output is pinned identical to the
helper (parity). recordstream-only — no domain-package import.
"""

import numpy as np
import pytest
import torch
from confluid.registry import get_registry, resolve_class

from recordstream import Image, Label, Mask, collate_records, item_data
from recordstream.ops.image import ConvertToImage
from recordstream.ops.numpy import Scale
from recordstream.ops.structure import CopyField
from recordstream.ops.target import DecodeTarget, EncodeTarget
from recordstream.ops.torch import ToTensor, to_tensor

_MAP = {"cat": 0, "dog": 1, "fox": 2}
_INV = {0: "cat", 1: "dog", 2: "fox"}


def _hwc_uint8() -> np.ndarray:
    return (np.arange(4 * 5 * 3).reshape(4, 5, 3) % 256).astype(np.uint8)


# --------------------------------------------------------------------------- #
# ToTensor
# --------------------------------------------------------------------------- #
class TestToTensor:
    """``ToTensor`` CONVERTS: an array (or PIL image) becomes a CHW tensor of the SAME element type.

    It used to scale too (``normalize``), dividing by 255 whenever the largest value was above 1 —
    which squashed an already-standardized image to ``[-0.008, 0.010]`` with no error. Range and
    type are now ``Scale`` / ``ToType``, and the channel coercion is ``ConvertMode``.
    """

    def test_produces_a_chw_tensor_of_the_payloads_own_type(self) -> None:
        arr = _hwc_uint8()
        tensor = ToTensor()({"image": Image(arr)})["image"]
        assert isinstance(tensor, torch.Tensor)
        assert tuple(tensor.shape) == (3, 4, 5)  # HWC -> CHW
        assert tensor.dtype == torch.uint8
        assert np.array_equal(tensor.numpy(), arr.transpose(2, 0, 1)), "the values are not scaled"

    def test_a_standardized_image_is_passed_through_unscaled(self) -> None:
        """The CON case that removed ``normalize``: these values used to come out divided by 255."""
        arr = np.array([[[-2.12, 0.0, 2.64]]], dtype=np.float32)
        tensor = ToTensor()({"image": Image(arr)})["image"]
        assert tensor.dtype == torch.float32
        assert np.allclose(tensor.numpy().ravel(), [-2.12, 0.0, 2.64])

    def test_a_2d_array_gets_a_leading_channel_axis(self) -> None:
        tensor = to_tensor(np.zeros((4, 5), dtype=np.uint8))
        assert tuple(tensor.shape) == (1, 4, 5)

    def test_a_pil_image_is_converted(self) -> None:
        from PIL import Image as PILImage

        tensor = to_tensor(PILImage.fromarray(_hwc_uint8()))
        assert tuple(tensor.shape) == (3, 4, 5) and tensor.dtype == torch.uint8

    def test_a_uint16_image_converts(self) -> None:
        """The removed rescale called ``max()`` on the tensor, which torch has no kernel for on uint16."""
        tensor = to_tensor(np.array([[[0, 2048, 4095]]], dtype=np.uint16))
        assert tensor.dtype == torch.uint16 and tuple(tensor.shape) == (3, 1, 1)

    def test_it_takes_no_normalize_and_no_mode(self) -> None:
        import inspect

        assert list(inspect.signature(ToTensor).parameters) == ["field", "output"]
        assert list(inspect.signature(to_tensor).parameters) == ["img"]

    def test_parity_with_to_tensor_helper(self) -> None:
        arr = _hwc_uint8()
        out = ToTensor()({"image": Image(arr)})
        assert np.array_equal(np.asarray(out["image"]), to_tensor(arr).numpy())

    def test_output_is_a_plain_live_tensor(self) -> None:
        # The record model holds arbitrary values: the tensor rides AS-IS (no Image wrap — an
        # NDArrayItem coerces via np.asarray and cannot hold a live tensor). item_data passes
        # a plain value through unchanged.
        out = ToTensor()({"image": Image(_hwc_uint8())})
        assert isinstance(out["image"], torch.Tensor)
        assert not isinstance(out["image"], Image)
        assert item_data(out["image"]) is out["image"]

    def test_new_output_key_keeps_source(self) -> None:
        arr = _hwc_uint8()
        out = ToTensor(output="tensor")({"image": Image(arr)})
        assert np.asarray(out["tensor"]).shape == (3, 4, 5)
        # original entry left as-is (HWC uint8)
        assert np.asarray(out["image"]).shape == (4, 5, 3)

    def test_explicit_field(self) -> None:
        rec = {"a": Mask(np.zeros((2, 2), dtype=np.uint8)), "b": Image(_hwc_uint8())}
        out = ToTensor(field="b")(rec)
        assert np.asarray(out["b"]).shape == (3, 4, 5)

    def test_default_picks_first_array_key(self) -> None:
        rec = {"lbl": Label("cat"), "image": Image(_hwc_uint8())}
        out = ToTensor()(rec)
        assert np.asarray(out["image"]).shape == (3, 4, 5)

    def test_missing_explicit_field_raises(self) -> None:
        with pytest.raises(ValueError, match="field 'nope' not in record"):
            ToTensor(field="nope")({"image": Image(_hwc_uint8())})

    def test_no_array_field_raises(self) -> None:
        with pytest.raises(ValueError, match="no array-bearing field"):
            ToTensor()({"lbl": Label("cat")})

    def test_record_collate_stacks_payloads(self) -> None:
        # The record collate stacks the CHW tensors into a batched array.
        a = ToTensor()({"image": Image(_hwc_uint8())})
        b = ToTensor()({"image": Image(_hwc_uint8())})
        batch = collate_records([a, b])
        assert np.asarray(batch["image"]).shape == (2, 3, 4, 5)


# --------------------------------------------------------------------------- #
# EncodeTarget / DecodeTarget
# --------------------------------------------------------------------------- #
class TestEncodeDecodeTarget:
    def test_encode_name_to_id(self) -> None:
        out = EncodeTarget(mapping=_MAP)({"y": Label("cat")})
        assert isinstance(out["y"], Label)
        assert out["y"].value == 0

    def test_encode_maps_every_name(self) -> None:
        for name in _MAP:
            out = EncodeTarget(mapping=_MAP)({"y": Label(name)})
            assert out["y"].value == _MAP[name]

    def test_encode_preserves_classes_vocab(self) -> None:
        out = EncodeTarget(mapping=_MAP)({"y": Label("dog", classes=list(_MAP))})
        assert out["y"].value == 1
        assert out["y"].classes == list(_MAP)

    def test_encode_keeps_the_name_when_the_entry_is_copied_first(self) -> None:
        copied = CopyField(src="y", dst="target_id")({"y": Label("fox")})
        out = EncodeTarget(mapping=_MAP, keys={"label": "target_id"})(copied)
        assert out["target_id"].value == 2
        assert out["y"].value == "fox"  # source left intact

    def test_encode_ignore_unknown(self) -> None:
        out = EncodeTarget(mapping=_MAP, ignore_unknown=True, default=-1)({"y": Label("bird")})
        assert out["y"].value == -1

    def test_encode_unknown_raises(self) -> None:
        with pytest.raises(KeyError):
            EncodeTarget(mapping=_MAP)({"y": Label("bird")})

    def test_encode_empty_mapping_raises_lazily(self) -> None:
        op = EncodeTarget()  # constructible with no mapping (lazy)
        with pytest.raises(ValueError, match="at least one entry"):
            op({"y": Label("cat")})

    def test_decode_id_to_name(self) -> None:
        for cid in _INV:
            out = DecodeTarget(mapping=_INV)({"y": Label(cid)})
            assert out["y"].value == _INV[cid]

    def test_encode_then_decode_round_trip(self) -> None:
        encoded = EncodeTarget(mapping=_MAP)({"y": Label("dog")})
        assert encoded["y"].value == 1
        decoded = DecodeTarget(mapping=_INV)(encoded)
        assert decoded["y"].value == "dog"

    def test_decode_empty_mapping_raises_lazily(self) -> None:
        with pytest.raises(ValueError, match="at least one entry"):
            DecodeTarget()({"y": Label(0)})

    def test_encode_non_label_field_raises(self) -> None:
        with pytest.raises(ValueError, match="must be of type Label, but the record entry 'image' is of type Image"):
            EncodeTarget(mapping=_MAP, keys={"label": "image"})({"image": Image(_hwc_uint8())})

    def test_encode_no_label_field_raises(self) -> None:
        with pytest.raises(ValueError, match="nor another entry of type Label or MultiLabel"):
            EncodeTarget(mapping=_MAP)({"image": Image(_hwc_uint8())})


# --------------------------------------------------------------------------- #
# End-to-end classification input/target path (recordstream-only).
# --------------------------------------------------------------------------- #
def test_classification_input_and_target_chain() -> None:
    # Source-shaped record: an HWC image + a class-NAME label — key names carry meaning.
    record = {"image": Image(_hwc_uint8()), "class": Label("cat", classes=list(_MAP))}
    # Build the model INPUT (0..1 floats, CHW) and the encoded TARGET id. The range is Scale's job;
    # ToTensor only converts.
    out = EncodeTarget(mapping=_MAP, keys={"label": "class"})(ToTensor(field="image")(Scale()(record)))

    # Input entry: a LIVE CHW-float tensor (a plain record value).
    assert isinstance(out["image"], torch.Tensor)
    assert tuple(out["image"].shape) == (3, 4, 5)
    assert out["image"].dtype == torch.float32

    # Target entry: an int-id Label carrying the vocabulary.
    assert isinstance(out["class"], Label)
    assert out["class"].value == 0
    assert out["class"].classes == list(_MAP)


def test_convert_then_tensor_chain() -> None:
    # A raw 2-D array entry runs ConvertToImage -> ToTensor into a CHW-float input.
    arr = np.arange(6 * 4).reshape(6, 4).astype(np.float32)
    out = ToTensor(field="image")(ConvertToImage(colormap="gray")({"spec": Mask(arr)}))
    assert isinstance(out["image"], torch.Tensor)
    assert tuple(out["image"].shape) == (3, 6, 4)


# --------------------------------------------------------------------------- #
# Discovery + zero-arg construction.
# --------------------------------------------------------------------------- #
def test_zero_arg_constructible() -> None:
    assert ToTensor().output == ""
    assert EncodeTarget().mapping is None
    assert DecodeTarget().mapping is None


@pytest.mark.parametrize(
    ("name", "cls", "group"),
    [
        ("ToTensor", ToTensor, "torch"),
        ("EncodeTarget", EncodeTarget, "structure"),
        ("DecodeTarget", DecodeTarget, "structure"),
    ],
)
def test_discovery_tags(name: str, cls: type, group: str) -> None:
    assert cls.__confluid_category__ == "op"  # type: ignore[attr-defined]
    assert cls.__confluid_group__ == group  # type: ignore[attr-defined]
    assert resolve_class(name) is cls
    registry = get_registry()
    assert name in registry.list_classes(category="op")
    assert name in registry.list_classes(group=group)
