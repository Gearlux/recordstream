"""Describing a dataset and a record, and drawing a record — the runnable twin of ``docs/views.md``.

Shows what a viewer asks of a dataset and of one of its records:

1. ``describe_record`` — what each entry holds, and which picture a set of boxes lies on.
2. ``ImageView.render`` — an entry as a ``Raster``: the pixels or values BEFORE any colour, their axes and range.
3. ``Raster.rgb`` — the same raster coloured again under another colormap or range, without going back to the record.
4. ``Raster.overlays`` — the boxes lying on the picture, placed in its pixels, each with its columns.
5. ``describe`` — the same for a whole dataset, from ONE record read: which dataset, how many records, what each holds.
6. ``views_for`` — which drawing views its entries allow, a view of your own among them.
7. ``render(extent=, size=(w, h))`` — a part of a picture at an exact size (a tile), on the whole picture's scale.
8. A ``Mask`` on its picture — an ``Overlay`` of class ids on the raster's own grid, with the legend as its rows.

Runs end-to-end with no external data.
"""

from typing import Optional, Tuple, Union

import numpy as np
from confluid import configurable

from recordstream import (
    Boxes,
    Field,
    Image,
    ImageView,
    Label,
    Mask,
    Raster,
    Record,
    Stream,
    View,
    ViewError,
    describe,
    describe_record,
    views_for,
)
from recordstream.ops.image import value_to_image


@configurable(category="view")
class StripView(View):
    """A view of one's own: a vector drawn as a strip one cell high.

    Args:
        entry: The record entry to draw.
    """

    def __init__(self, entry: str = "") -> None:
        super().__init__(entry=entry)

    @classmethod
    def draws(cls, field: Field) -> bool:
        return field.shape is not None and len(field.shape) == 1

    def render(self, record: Record, *, size: Optional[Union[int, Tuple[int, int]]] = None) -> Raster:
        strip = np.asarray(record[self.entry], dtype=np.float32).reshape(1, -1)
        return Raster(data=strip, kind="values", low=float(strip.min()), high=float(strip.max()))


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

    # 5. A whole dataset: one record is read, the rest is what the source already says of itself.
    records = [{**record, "embedding": rng.normal(size=16).astype(np.float32), "file": f"a/{n}.png"} for n in range(5)]
    spec = describe(Stream(source=records, class_names=["cat", "dog"]))
    print(f"dataset: {spec.length} records, classes {spec.class_names}, entries {list(spec.fields)}")
    assert (spec.identity, spec.length, spec.class_names) == (None, 5, ["cat", "dog"])
    assert spec.fields["boxes"].frame == "image" and spec.fields["embedding"].shape == (16,)

    # 6. Which views its entries allow: the picture and the plane of values by ImageView, the vector by StripView.
    allowed = views_for(spec.fields)
    print({entry: [view.__name__ for view in views] for entry, views in allowed.items()})
    assert allowed == {"image": [ImageView], "heat": [ImageView], "embedding": [StripView]}
    strip = allowed["embedding"][0](entry="embedding").render(records[0])
    assert strip.data.shape == (1, 16) and strip.rgb("gray").shape == (1, 16, 3)

    # 7. A part of a picture at an exact size. Every part of the plane of values is on the WHOLE picture's scale.
    tile = ImageView(entry="heat").render(record, extent=(16, 12, 48, 36), size=(256, 192))
    print(f"tile: {tile.data.shape}, from x = {tile.x.start:g} px in steps of {tile.x.step:g} px")
    assert tile.data.shape == (192, 256) and (tile.low, tile.high) == (heat.low, heat.high)
    assert (tile.x.start, tile.x.step, tile.y.start, tile.y.step) == (16.0, 0.125, 12.0, 0.125)
    cut = ImageView().render(record, extent=(16, 12, 48, 36))  # no size: the part cut out as it is
    assert np.array_equal(cut.data, np.asarray(record["image"])[12:36, 16:48])

    # 8. A mask of class ids on its picture: an overlay on the raster's own grid, its rows the legend.
    ids = np.full((48, 64), -1)
    ids[0:24, 0:32] = 0
    ids[24:48, 32:48] = 2
    masked = {"image": record["image"], "mask": Mask(ids, classes=["road", "kerb", "car"])}
    (overlay,) = ImageView().render(masked, size=32).overlays
    assert overlay.kind == "mask" and overlay.cells is not None and overlay.cells.shape == (24, 32)
    print(f"mask: {overlay.kind}, cells {overlay.cells.shape}, {overlay.rows()}")
    assert np.array_equal(overlay.cells, ids[1::2, 1::2])  # each cell takes the mask cell under its centre
    assert overlay.rows() == [
        {"value": 0, "label": "road", "share": 0.25},
        {"value": 2, "label": "car", "share": 0.125},
    ]


if __name__ == "__main__":
    main()
