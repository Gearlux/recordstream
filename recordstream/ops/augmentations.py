"""Picture augmentations offered as steps: a named list of albumentations transforms, registered as they are.

Each one changes a picture's VALUES only — blur, noise, brightness, colour, compression — never where a pixel
lies, so a record's boxes and masks stay right without being touched. They run through the albumentations op family
(:mod:`recordstream.core.families`), which hands a transform the record's ``image`` entry: no wrapper class, the
library's own class is the op a graph names.

A transform that moves pixels (a flip, a rotation, a crop) is NOT listed: the family moves the picture and leaves a
``Boxes`` entry where it was. Such a step is an op that moves both, as ``recordstream.ops.target.ResizeDetection``.

Registering a class marks it ``role="augment"`` — an op a host may offer as an augmentation step — and changes
nothing in the class.
"""

from typing import Any, List

import albumentations as A
from confluid import register

#: The transforms offered, each a class of albumentations that changes values only (an ``ImageOnlyTransform``).
PICTURE_AUGMENTATIONS: List[Any] = [
    A.GaussianBlur,
    A.MotionBlur,
    A.GaussNoise,
    A.RandomBrightnessContrast,
    A.RandomGamma,
    A.HueSaturationValue,
    A.CLAHE,
    A.ToGray,
    A.ImageCompression,
]

for _transform in PICTURE_AUGMENTATIONS:
    register(_transform, category="op", group="augment", role="augment")
