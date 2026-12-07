"""The picture augmentations offered as steps: albumentations' own classes, values only, registered as augmentations."""

import albumentations as A
import numpy as np
from confluid import marks
from confluid.registry import get_registry

from recordstream.core import _apply_op
from recordstream.items import Boxes, Image
from recordstream.ops.augmentations import PICTURE_AUGMENTATIONS


def test_each_is_registered_as_an_augmentation_op() -> None:
    listed = {get_registry().get_class(key) for key in get_registry().list_classes(category="op", role="augment")}
    assert PICTURE_AUGMENTATIONS and set(PICTURE_AUGMENTATIONS) <= listed
    assert all(marks(one).role == "augment" for one in PICTURE_AUGMENTATIONS)


def test_none_moves_a_pixel_so_boxes_stay_right() -> None:
    assert all(issubclass(one, A.ImageOnlyTransform) for one in PICTURE_AUGMENTATIONS)
    assert not any(issubclass(one, A.DualTransform) for one in PICTURE_AUGMENTATIONS)


def test_one_changes_the_picture_and_leaves_the_boxes_as_they_were() -> None:
    picture = np.random.default_rng(1).integers(0, 255, (32, 48, 3), dtype=np.uint8)
    boxes = Boxes(boxes=np.array([[4.0, 4.0, 20.0, 16.0]]), labels=np.array([0]))
    record = {"image": Image(data=picture.copy()), "target": boxes}
    made = _apply_op(record, A.GaussianBlur(sigma_limit=(3.0, 3.0), p=1.0))
    assert made is not None and isinstance(made["image"], Image)
    assert made["image"].data.shape == picture.shape and not np.array_equal(made["image"].data, picture)
    assert made["target"] is boxes
