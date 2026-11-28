# Describing a record and drawing it (`describe_record`, `ImageView`)

> Runnable tour: [`examples/view_record.py`](../examples/view_record.py) — one record described, its picture
> rendered once and coloured three ways, a thumbnail, and its boxes placed on the picture.

A viewer asks the same things of every record: which entries are pictures, how large they are, whether a picture is
a photograph or a plane of measured numbers, and which boxes lie on it. `describe_record` answers the first set;
`ImageView` draws an entry as a **payload** — what is drawn, before it is coloured — so the same answer serves a
thumbnail, a preview, another colormap and another range.

(A *drawing view* is not a *view source*. A view source — a split, a range, a filter — shows part of a dataset; see
[sources.md](sources.md). A drawing view shows one record.)

```python
import numpy as np
from recordstream import Boxes, Image, ImageView, Label, describe_record

rng = np.random.default_rng(0)
record = {
    "image": Image(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)),
    "heat": Image(rng.normal(size=(48, 64)).astype(np.float32)),
    "boxes": Boxes(boxes=[[4, 6, 20, 30]], labels=[1], canvas=(48, 64), classes=["cat", "dog"]),
    "far": Boxes(boxes=[[8, 12, 40, 60]], labels=[0], canvas=(96, 128), classes=["cat", "dog"]),
    "class": Label("dog", classes=["cat", "dog"]),
    "file": "a/1.png",
}
```

## What a record holds (`describe_record`)

```python
fields = describe_record(record)
fields["image"]   # Field(type='Image', shape=(48, 64, 3), dtype='uint8', layout='HWC', raster=(48, 64), ...)
fields["heat"]    # Field(type='Image', shape=(48, 64), dtype='float32', raster=(48, 64), ...)
fields["boxes"]   # Field(type='Boxes', classes=['cat', 'dog'], frame='image', canvas=(48, 64), ...)
fields["far"]     # Field(type='Boxes', classes=['cat', 'dog'], frame='image', canvas=(96, 128), ...)
fields["class"]   # Field(type='Label', classes=['cat', 'dog'], ...)
fields["file"]    # Field(type='str', ...)
```

Every entry gets a `Field`, in the record's order:

| attribute | what it says |
| --- | --- |
| `type` | the value's class name: an item type's (`Image`, `Boxes`, `Label`), else the Python type's (`ndarray`, `str`) |
| `shape`, `dtype` | an array's shape as stored and its element type |
| `layout` | `HWC` or `CHW`, for an `Image` of three dimensions |
| `raster` | the `(H, W)` of the picture drawn of the value; `None` when it has none |
| `classes` | the class names the value carries (a `Label`'s, a `Boxes`', a `Mask`'s) |
| `frame` | for a set of boxes: the entry of the picture it lies on |
| `canvas` | for a set of boxes: the `(H, W)` its boxes are stated in |

Describing reads no pixel: every answer comes from a shape, a type or an attribute, so it costs the same for a
thumbnail and for a picture of a hundred megapixels.

### Which values have a raster

An array of numbers, or of yes/no cells, with two dimensions, or with three holding its planes. A PIL picture and a
torch tensor count as their arrays. Text, a vector, an array of four dimensions, an empty array and complex numbers
have none.

Sides of one cell are dropped first, so `(48, 64, 1)` and `(1, 48, 64)` are both a plane of 48 by 64.

### Which way the planes run

- An `Image` that declares `layout="CHW"` is read planes first, whatever its shape suggests.
- Every other array of three dimensions is read by its shape: planes first when it leads with 1, 3 or 4 and does not
  end with one of them, else planes last.

So `Image(planes, layout="CHW")` of shape `(3, 8, 3)` is 8 high and 3 wide; the same array without the declaration
is 3 high and 8 wide. Declare the layout when the shape alone could be read both ways.

### The record's pictures, and where its boxes lie

A record's **default picture** is the entry named `image` when it has a raster, else the record's first `Image`.
Its pictures are the default one, then every other `Image`, in the record's order. Another entry holds the default
picture when you name it: `describe_record(record, picture="spectrum")`.

A set of boxes lies on one picture:

| the set states | it lies on | example above |
| --- | --- | --- |
| a `canvas` that is a picture's size | the first picture of that size | `boxes`: `canvas=(48, 64)` → `image` |
| a `canvas` that is no picture's size | the default picture, stretched over it | `far`: `canvas=(96, 128)` → `image` |
| no `canvas` | the default picture, pixel for pixel | |

A record without a picture gives its boxes no frame.

## A record's picture as a payload (`ImageView`)

```python
picture = ImageView().render(record)          # the default picture
picture.kind                                  # 'picture'
picture.data.shape, picture.data.dtype        # (48, 64, 3), uint8
picture.rgb()                                 # the pixels, (48, 64, 3) uint8

heat = ImageView(entry="heat").render(record)
heat.kind                                     # 'values'
heat.data.dtype                               # float32 — the numbers as they were measured
heat.low, heat.high                           # the plane's lowest and highest finite value
heat.rgb("magma")                             # (48, 64, 3) uint8, coloured over low .. high
```

`render` gives a `Raster`:

| attribute | what it holds |
| --- | --- |
| `data` | `(H, W, 3)` uint8 for a picture in colour; `(H, W)` uint8 for a picture of one plane; `(H, W)` float32 for values. Row 0 is the top row. |
| `kind` | `picture`, or `values`: one plane of numbers that are neither `uint8` nor yes/no |
| `x`, `y` | an `Axis` each: `label`, `unit`, `start`, `step` — in the stored picture's pixels |
| `low`, `high` | the lowest and highest finite value of the whole plane; `None` for a picture in colour |
| `overlays` | the sets of boxes lying on the picture |

`ImageView` has two settings:

| setting | default | what it does |
| --- | --- | --- |
| `entry` | blank | the entry to draw; blank draws the record's default picture |
| `picture` | `image` | the entry holding the default picture — the one drawn when `entry` is blank, and where a set of boxes stating no picture's size lies |

### One renderer

The pixels are the ones `value_to_image` draws ([image.md](image.md)):
`ImageView(entry=name).render(record).rgb(colormap)` is byte for byte
`value_to_image(record[name], colormap=colormap, max_size=0)`. Three things differ, on purpose:

- an `Image` declaring `CHW` is read planes first (above);
- a plane larger than `size` is made smaller before it is coloured (below);
- a value with no raster is refused, where `value_to_image` draws its `repr` as text.

### Another colormap, another range

A raster is coloured as often as you ask, without going back to the record:

```python
heat.rgb("viridis")                      # over the plane's own range
heat.rgb("gray", low=0.0, high=1.0)      # 0.0 black, 1.0 and above white
heat.rgb("gray", high=2.0)               # one end given, the other the plane's own
```

A picture in colour is its own pixels whatever the colormap. A picture of one plane (`uint8`, or yes/no cells drawn
as 0 and 255) is coloured through the colormap over its own range, like values; `rgb("gray", low=0, high=255)` on a
`uint8` plane draws it as stored.

A cell holding no number (NaN) is drawn in the first colour, an infinite one in the colour at its end of the range.
`data` keeps both as they are.

### A thumbnail, a preview (`size`)

```python
thumb = ImageView(entry="heat").render(record, size=16)
thumb.data.shape           # (12, 16) — the longest side is 16, the shape is kept
thumb.low, thumb.high      # the WHOLE picture's range, not the smaller copy's
thumb.x.step, thumb.y.step # 4.0, 4.0 — one cell covers 4 px of the stored picture
```

`size` is the longest side the raster may have. A larger picture is made smaller; a smaller one is never enlarged.
Values are made smaller as values, and coloured afterwards — so a thumbnail, a preview and the whole picture of one
record share one colour scale, and another range still applies to each. A cell that is not finite is read as the
nearest end of the range before the picture is made smaller.

### The boxes on a picture

```python
for overlay in picture.overlays:
    overlay.name, overlay.canvas, overlay.placed().tolist(), overlay.rows()
# ('boxes', (48, 64),  [[4.0, 6.0, 20.0, 30.0]], [{'box': [4.0, 6.0, 20.0, 30.0], 'label': 'dog'}])
# ('far',   (96, 128), [[4.0, 6.0, 20.0, 30.0]], [{'box': [8.0, 12.0, 40.0, 60.0], 'label': 'cat'}])
```

An `Overlay` is one set of `Boxes` lying on the picture drawn:

| member | what it holds |
| --- | --- |
| `name` | the record entry holding the set |
| `boxes` | the boxes as the set states them, `[N, 4]` rows of `[x0, y0, x1, y1]` |
| `canvas` | the `(H, W)` they are stated in |
| `into` | the mapping from that canvas into the picture's pixels ([frames](record-model.md#frames-getting-a-box-back-to-the-stored-picture)): the identity for a set stated in the picture's own pixels |
| `columns` | what each box carries, one value per box: `label`, `score`, and every per-box entry of the set's `extras` |
| `placed()` | the boxes in the picture's pixels — where a drawing puts them |
| `rows()` | a row per box: `box` as stated, then every column |

A label is given as its class name where the set's `classes` reach it, and as it is otherwise. An entry of `extras`
is a column when it holds one value per box; text, a pair and a list of another length say something of the whole
set and are left out.

On a smaller raster a box is found through the axes — a position in the stored picture is a cell of the raster:

```python
small = ImageView().render(record, size=32)            # 24 x 32 cells
x0, y0, x1, y1 = small.overlays[0].placed()[0]         # 4.0, 6.0, 20.0, 30.0 in the stored picture
small.x.cell(x0), small.y.cell(y0)                     # 2.0, 3.0
small.x.cell(x1), small.y.cell(y1)                     # 10.0, 15.0
```

## What cannot be drawn

Every refusal is a `ViewError` — a `RecordstreamError` and a `ValueError` — naming the entry and why:

| asked | the refusal |
| --- | --- |
| an entry the record lacks | `the record has no entry 'nope' — it has: image, file` |
| a record without a picture | `the record holds no picture: no entry 'image' with a raster and no Image — it has: file` |
| text | `the entry 'file' (str) has no raster — a picture is drawn of an array of numbers with two dimensions, or three holding its planes` |
| a vector | `the entry 'embedding' (ndarray, shape (16,), float32) has no raster — …` |
| `size=0` | `size must be 1 or more, got 0` |

## A view in a config

`ImageView` is a configurable class like any other, so its settings are written where a config needs them:

```yaml
view: !class:recordstream.views.ImageView
  entry: heat
```

Why a payload and not a picture: [architecture.md](architecture.md#38-a-record-is-drawn-in-two-steps-a-payload-then-its-colours-recordstreampayloads-imageview-2026-11-28).
