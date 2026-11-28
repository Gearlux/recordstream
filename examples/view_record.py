"""Describing a record and drawing it — the runnable twin of ``docs/views.md``.

Shows the four things a viewer asks of a record:

1. ``describe_record`` — what each entry holds, and which picture a set of boxes lies on.
2. ``ImageView.render`` — an entry as a ``Raster``: the pixels or values BEFORE any colour, their axes and range.
3. ``Raster.rgb`` — the same raster coloured again under another colormap or range, without going back to the record.
4. ``Raster.overlays`` — the boxes lying on the picture, placed in its pixels, each with its columns.

Runs end-to-end with no external data.
"""

import numpy as np

from recordstream import Boxes, Image, ImageView, Label, ViewError, describe_record
from recordstream.ops.image import value_to_image


def main() -> None:
    rng = np.random.default_rng(0)
    record = {
        "image": Image(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)),
        "heat": Image(rng.normal(size=(48, 64)).astype(np.float32)),  # one plane of measured numbers
        "boxes": Boxes(boxes=[[4, 6, 20, 30]], labels=[1], canvas=(48, 64), classes=["cat", "dog"]),
        "far": Boxes(boxes=[[8, 12, 40, 60]], labels=[0], canvas=(96, 128), classes=["cat", "dog"]),
        "class": Label("dog", classes=["cat", "dog"]),
        "file": "a/1.png",
    }

    # 1. What the record holds.
    fields = describe_record(record)
    for name, held in fields.items():
        print(f"{name:6s} {held}")
    assert fields["image"].raster == (48, 64) and fields["image"].layout == "HWC"
    assert fields["boxes"].frame == "image" and fields["boxes"].canvas == (48, 64)
    assert fields["far"].frame == "image" and fields["far"].canvas == (96, 128)  # no picture is 96 x 128
    assert fields["class"].classes == ["cat", "dog"] and fields["file"].raster is None

    # 2. The record's picture, before any colour. Rendered then coloured is what the one renderer draws.
    picture = ImageView().render(record)
    print(f"picture: {picture.kind} {picture.data.shape} {picture.data.dtype}")
    assert picture.kind == "picture" and picture.low is None
    assert np.array_equal(picture.rgb(), value_to_image(np.asarray(record["image"]), max_size=0))

    heat = ImageView(entry="heat").render(record)
    print(f"heat:    {heat.kind} {heat.data.shape} {heat.data.dtype}, {heat.low:.2f} .. {heat.high:.2f}")
    assert heat.kind == "values" and heat.data.dtype == np.float32
    assert np.array_equal(heat.rgb("magma"), value_to_image(np.asarray(record["heat"]), colormap="magma", max_size=0))

    # 3. Another range colours the same raster again: everything above 1.0 takes the last colour.
    clipped = heat.rgb("gray", low=0.0, high=1.0)
    assert clipped.shape == (48, 64, 3)
    assert (clipped[np.asarray(record["heat"]) >= 1.0] == 255).all()

    # A thumbnail is the same call with a size: the values are made smaller as values, the range stays the picture's.
    thumb = ImageView(entry="heat").render(record, size=16)
    print(f"thumb:   {thumb.data.shape}, one cell is {thumb.x.step:g} x {thumb.y.step:g} px of the stored picture")
    assert thumb.data.shape == (12, 16) and (thumb.low, thumb.high) == (heat.low, heat.high)

    # 4. The boxes on the picture: both sets lie on it, the far one stretched from its own canvas.
    for overlay in picture.overlays:
        print(f"{overlay.name:6s} stated {overlay.boxes.tolist()} placed {overlay.placed().tolist()} {overlay.rows()}")
    near, far = picture.overlays
    assert near.rows() == [{"box": [4.0, 6.0, 20.0, 30.0], "label": "dog"}]
    assert far.placed().tolist() == [[4.0, 6.0, 20.0, 30.0]] and far.rows()[0]["label"] == "cat"

    # On a smaller raster a box is found through the axes: a position in the stored picture -> a cell.
    small = ImageView().render(record, size=32)
    x0, y0, x1, y1 = small.overlays[0].placed()[0]
    cells = [float(small.x.cell(x0)), float(small.y.cell(y0)), float(small.x.cell(x1)), float(small.y.cell(y1))]
    print(f"on the {small.data.shape[1]} x {small.data.shape[0]} raster the box covers cells {cells}")
    assert cells == [2.0, 3.0, 10.0, 15.0]

    # What has no raster is refused in words, never drawn as text.
    try:
        ImageView(entry="file").render(record)
    except ViewError as refusal:
        print(f"refused: {refusal}")
    else:
        raise AssertionError("an entry holding text was drawn")


if __name__ == "__main__":
    main()
