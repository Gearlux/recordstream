"""``ExamplePicture`` — an example record a host shows a step on."""

from typing import Any, Dict

import numpy as np
from confluid import configurable

from recordstream.items import Boxes, Image, Record

_BOXES = [[64, 48, 224, 208], [320, 96, 448, 160], [480, 288, 608, 432]]
_COLOURS = [(220, 60, 60), (60, 180, 75), (60, 90, 220)]


@configurable(category="source", role="example")
class ExamplePicture:
    """A 640 × 480 picture with three boxes, a, b and c: what a step does to a picture and its boxes.

    One record of round numbers, built anew on each read, so a host can run a step on it to show what the step does.
    The picture is mid grey and each box is filled one flat colour. The entries are ``image`` and ``target``.
    """

    produces: Dict[str, Any] = {"image": Image, "target": Boxes}

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Record:
        if index != 0:
            raise IndexError(f"ExamplePicture holds one record; got index {index}")
        pixels = np.full((480, 640, 3), 128, dtype=np.uint8)
        for (x0, y0, x1, y1), colour in zip(_BOXES, _COLOURS):
            pixels[y0:y1, x0:x1] = colour
        target = Boxes(
            boxes=[list(box) for box in _BOXES], labels=[0, 1, 2], classes=["a", "b", "c"], canvas=(480, 640)
        )
        return {"image": Image(pixels), "target": target}
