# Describing a dataset and drawing its records (`describe`, `describe_record`, `ImageView`)

> Runnable tour: [`examples/view_record.py`](../examples/view_record.py) — one record described, its picture
> rendered once and coloured three ways, a thumbnail, its boxes placed on the picture; then a whole dataset
> described and the views its entries allow, a view of one's own among them.
> [`examples/summarize_dataset.py`](../examples/summarize_dataset.py) — a dataset summarized as a table, a
> series and a scatter, a part of it summarized, each answer written as JSON that names its kind.

A viewer asks the same things of every dataset: which entries its records hold, which of them are pictures, how
large they are, whether a picture is a photograph or a plane of measured numbers, and which boxes lie on it.
`describe` answers for a dataset and `describe_record` for one record; `ImageView` draws an entry as a **payload** —
what is drawn, before it is coloured — so the same answer serves a thumbnail, a preview, another colormap and
another range; `views_for` says which views a dataset's entries allow. A dataset as a whole is summarized by
`ClassCounts`, `Histogram` and `BoxSizes`, which answer the payloads that are no picture: a `Table`, a `Series`
and a `Scatter`.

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

## What a dataset holds (`describe`)

```python
from recordstream import Stream, describe

records = [dict(record, file=f"a/{n}.png") for n in range(5)]
spec = describe(Stream(source=records, class_names=["cat", "dog"]))
spec.identity        # None — a list of records names no dataset; a source that does answers its dataset_uri
spec.length          # 5
spec.class_names     # ['cat', 'dog']
spec.fields          # the same Field per entry describe_record gives, read off the first record
```

| attribute | what it says |
| --- | --- |
| `identity` | the dataset's canonical URI ([`dataset_uri`](sources.md#identifying-a-dataset)); `None` for one that names none |
| `length` | how many records it gives; `None` for a dataset that can only be walked |
| `fields` | its entries, described from its **first record**; then every entry the contract of its graph declares with a type and that record lacks, as its type alone |
| `class_names` | the class names it carries: the stream's own, else those of the source it reads |

`describe` takes a source, a view of one, a stream or a list of records. **One record is read**, the first; the
rest comes from what the source already says of itself, so describing costs the same for ten records and ten
million. A stream is described as its ops leave its records: an entry an op adds is a field, one it drops is not.
A source still deferred in a config is built first.

A dataset without records answers what its source declares
([`produces`](sources.md#what-a-sources-records-carry-produces)), as types alone — `Field(type='Image')`, or
`Field(type='*')` for a source that names its entries without their types.

The fields are the first record's. A dataset whose records differ — pictures of several sizes, a set of boxes on
some records only — is described as its first record is; describe a record of your choice with `describe_record`.

A graph says what its first record may lack. An entry its contract declares with a type under
[`optional_records`](graph-contract.md#a-record-entry-a-record-may-lack-optional_records) — one a record may lack —
is a field of the dataset also where the first record does not carry it, as its type alone:

```python
contract = GraphContract(
    name="pictures",
    outputs={"stream": "Stream"},
    records={"image": "Image"},
    optional_records={"boxes": "Boxes"},
    delivered={"stream": Stream(source=[{"image": picture}, {"image": picture, "boxes": boxes}])},
)
spec = describe(contract.stream())      # still one record read
spec.fields["boxes"]                    # Field(type='Boxes') — declared; the first picture is not labelled yet
summaries_for(spec.fields)["boxes"]     # [BoxSizes, ClassCounts]
```

An entry the first record carries is described from the record. One declared without a type (`"*"`) is
not listed: nothing says what it holds. A stream no contract delivered is described from its first record alone.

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
| `low`, `high` | the range the values are read over: the `Image`'s stated `low` / `high`, else the lowest and highest finite value of the whole plane; `None` for a picture in colour |
| `overlays` | what lies on the picture: sets of boxes and masks, in the record's order |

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

A view states the colormap its planes are meant to be drawn in — `colormap`, a setting every view carries,
`viridis` unless given. A host that draws a view's payload asks for those colours:

```python
view = ImageView(entry="heat", colormap="plasma")
view.render(record).rgb(view.colormap)   # the colours the view states
```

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

### A schematic of records (`schematic_svg`)

A schematic draws what a step did to the frame and the boxes of a record, never its values: frames and boxes to one
scale, as one SVG, made from the `Raster`s of the views alone. A label is the same colour in every frame of one schematic.

```python
from recordstream.views import same_frame_and_boxes, schematic_svg

svg = schematic_svg(before, [after_one, after_two], more=3)   # a str: one SVG document
same_frame_and_boxes(before, after_one)                      # False: the step changed the frame or a box
```

- A frame is what the raster spans (`Raster.extent()`: `(x_low, y_low, x_high, y_high)` in its axes' units). A box is
  where its `Overlay.placed()` puts it, in its `Raster.box_colours()` colour; a mask is not drawn.
- Frames are laid left to right, top-aligned: `before`, an arrow, then each of `after`. Where every raster shares one
  x unit and one y unit, they share one scale per axis, so sizes can be compared. Where the two axes are the same
  unit (`px`), one scale serves both and a frame keeps its shape. Rasters in other units each take a scale of their
  own, and the drawing says `other units` under the arrow.
- A frame is never drawn thinner or shorter than `MIN_FRAME_PX`.
- Under each frame stands what it spans, on two lines, across first (`span_text`: `640 px` over `480 px`, `20 MHz`
  over `9.98 ms`). The text is centred under its frame where it fits. Where frames are too narrow for their texts,
  the texts move apart just enough, and none leaves the drawing. With `more`, `and 3 more` follows the last frame and
  the last text.

A 640 x 480 picture resized to 320 x 320 is drawn as a frame twice as wide and one and a half times as high as the
one after it, each with the spans written under it.

`same_frame_and_boxes(one, other)` is true when both span the same extent and every set of boxes is placed alike,
whatever the values.

### A part of a picture (`extent`)

A viewer that pans and zooms asks for a part of the picture at the size of its window:

```python
tile = ImageView().render(record, extent=(16, 12, 48, 36), size=(256, 192))
tile.data.shape            # (192, 256, 3) — exactly the size asked
tile.x                     # Axis(label='x', unit='px', start=16.0, step=0.125)
tile.y                     # Axis(label='y', unit='px', start=12.0, step=0.125)
```

- `extent` is `(x0, y0, x1, y1)` in the stored picture's pixels, x rightward and y downward, as a `Boxes` states
  its boxes. It may lie between pixels.
- `size` as a pair `(width, height)` gives exactly that many cells, whatever the part's shape — larger than the
  part's pixels too. As a number it bounds the part's longest side and never enlarges it; left out, a part is cut
  out at its own pixels.
- The part is the WHOLE picture resampled over it, so the cells at its edge read the pixels beyond it and two
  neighbouring parts meet without a seam.
- A part of values keeps the whole picture's `low` and `high`: every part of one picture is on one colour scale.
- A picture may state the range its values are meant to be read over — a measured noise floor as `low`, say:
  `Image(plane, low=-70.0)`. A stated end is the raster's `low` / `high` for the whole picture, every part and every
  smaller copy; an end left unset is the plane's own lowest or highest finite value.
  In a graph, the op `SetRange` states it, each end a number or a record entry an earlier op wrote:
  `!class:recordstream.ops.structure.SetRange {field: image, low: picture_floor}`.
- The axes say which part the cells cover, so `x.cell()` and `y.cell()` find a box in it as on any smaller raster.

An extent with no area, or reaching outside the picture, is refused; the picture's size is the `raster` of its
field (`describe_record`).

A viewer drawing many parts of one picture — its tiles — holds the picture once and asks each part of it:

```python
picture = ImageView().held(record)
tile = picture.render(extent=(16, 12, 48, 36), size=(256, 192))   # what ImageView().render(record, ...) answers
whole = picture.render()                                           # and the whole picture, as render(record)
```

The plane's range is read when the picture is held, and the picture is made ready for resizing on the first part
and kept, so every further part costs only its resize: a 512 × 512 part of a 24-megapixel colour picture took
8.4 ms each without holding it and 1.2 ms held. Holding costs memory — four bytes a pixel for a colour picture or a
plane of values, none for a grey picture — so let it go with the record. Hold it while the record's arrays stay as
they are: a part drawn after they changed may show them as they were.

### The boxes on a picture

```python
for overlay in picture.overlays:
    overlay.name, overlay.canvas, overlay.placed().tolist(), overlay.rows()
# ('boxes', (48, 64),  [[4.0, 6.0, 20.0, 30.0]], [{'box': [4.0, 6.0, 20.0, 30.0], 'label': 'dog'}])
# ('far',   (96, 128), [[4.0, 6.0, 20.0, 30.0]], [{'box': [8.0, 12.0, 40.0, 60.0], 'label': 'cat'}])
```

An `Overlay` of `kind` `boxes` is one set of `Boxes` lying on the picture drawn:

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

For a reader that only looks at the picture, the boxes are outlined over the colours as a third step:

```python
drawn = small.outlined(small.rgb("viridis"))           # (24, 32, 3): the colours, each box outlined in its type's
small.box_colours()                                    # {'boxes': {'dog': (…)}, 'far': {'cat': (…)}}
small.legend()                                         # {'boxes': [{'label': 'dog', 'colour': '#…'}], 'far': […]}
```

- A box is outlined one cell wide on the cells its place falls in, half-open: the box above covers cells 2 to 9
  across and 3 to 14 down. A box smaller than a cell is the one cell it lies in.
- An axis may fall (a negative `step`: a waterfall's frequency, highest in the top row, drawn by a domain's view).
  A box then covers the cells from its higher edge's to its lower edge's.
- ONE COLOUR PER TYPE: each box is outlined in its label's colour (`box_colours()`, `{set: {label: colour}}`), the
  same in every set and every record. A class id — and a name the set's `classes` hold — is its mask class's colour
  (`MASK_COLOURS[id]`); any other name is a colour of `LABEL_COLOURS` (eighteen) by a hash of its text (CRC-32),
  and of two names in one picture that hash alike, the later by name takes the next colour free. A box without a
  label is its set's colour (`BOX_COLOURS`: red, green, blue, yellow, by the set's place). A later set is drawn over
  an earlier one. A mask is not drawn here: `tinted` draws it (the next section).
- A reader that leaves sets out draws in the colours of the WHOLE drawing — `part.outlined(rgb,
  whole.box_colours())` — so a set switched off changes no other's colours (`drawn_png` does). `legend()` says what
  each colour stands for, per set and per mask, as JSON (`colour` `#rrggbb`), for a page's list of layers.
- On a part of the picture a box reaching out of it is cut at its edge: only its sides inside the part are drawn.
- The colours handed in are never drawn on: `outlined` answers a new array.

### A mask on a picture

A record's `Mask` of class ids lies on a picture as a set of boxes does: on the first picture of the mask's own
size, else on the default picture, stretched over it. It is an `Overlay` of `kind` `mask`:

```python
from recordstream import Mask

ids = np.full((48, 64), -1)                  # a negative id is background
ids[0:24, 0:32] = 0
ids[24:48, 32:48] = 2
masked = {"image": record["image"], "mask": Mask(ids, classes=["road", "kerb", "car"])}

raster = ImageView().render(masked, size=32)          # 24 x 32 cells
(overlay,) = raster.overlays
overlay.kind                 # 'mask'
overlay.cells.shape          # (24, 32) — the raster's own grid, a class id per cell
overlay.classes              # ['road', 'kerb', 'car']
overlay.rows()               # [{'value': 0, 'label': 'road', 'share': 0.25}, {'value': 2, 'label': 'car', 'share': 0.125}]
```

| member | what it holds |
| --- | --- |
| `cells` | a class id per cell of the raster drawn — the same shape as `raster.data`, at any `size` and `extent` |
| `classes` | the names the mask gives its ids; `None` for a mask that names none |
| `canvas`, `into` | the mask's own size, and the mapping from its cells into the picture's pixels |
| `rows()` | a row per class the WHOLE mask holds: `value` (the id), `label` (its name, the id itself when unnamed) and `share` of the mask's cells |

Each cell of the raster takes the mask cell under its centre — the nearest one, never a mix of two ids — so a
smaller raster, a part and an enlarged part all line up with the picture cell for cell. The rows describe the
whole mask whatever part is drawn: they are the legend.

A mask is laid over a picture when it is one plane of class ids — whole numbers, or yes/no cells (the classes 0
and 1). A mask of several planes, or of numbers that are no ids, is not; a mask drawn as the picture itself
(`ImageView(entry="mask")`) is not laid over itself.

For a reader that only looks at the picture, the masks are tinted over the colours, before the boxes are
outlined:

```python
drawn = raster.outlined(raster.tinted(raster.rgb("viridis")))   # the classes tinted, then the boxes outlined
raster.mask_colours()                  # {'mask': {0: (31, 119, 180), 2: (44, 160, 44)}}
```

- A cell of class `id` becomes half its colour and half the class's, a half rounded up:
  `(colour + class colour + 1) // 2` per channel. A cell of a negative id (background) keeps its colour.
- Each class has its colour by its id (`MASK_COLOURS`: blue, orange, green, red, purple, brown, pink, grey, olive,
  cyan, then round again), the same in every mask. `mask_colours()` names the colour of every class the WHOLE mask
  holds — its rows, the legend — whatever part is drawn.
- Several masks are tinted in the record's order, each over the one before.
- The colours handed in are never drawn on: `tinted` answers a new array.

## Which views a dataset allows (`views_for`)

```python
from recordstream import views_for

views_for(spec.fields)          # {'image': [ImageView], 'heat': [ImageView]}
view = views_for(spec.fields)["heat"][0](entry="heat")
view.render(records[0], size=256)
```

`views_for` answers, per entry, the view classes that draw it; an entry no view draws — a label, a file name, a set
of boxes, which is drawn ON a picture — is left out. `ImageView` draws every entry that has a raster.

The views are the classes registered under the discovery category `view`, so a discovery service lists them as it
lists sources and ops, and reads a view's settings off its constructor.

### The views of an entry with their settings (`describe_views`)

What a program offers a person — each entry's views, each with its settings — in one plain-JSON answer:

```python
from recordstream.views import describe_views

describe_views(describe_record(record))
# {'image': [{'name': 'ImageView', 'class_path': 'recordstream.views.ImageView', 'doc': '…',
#             'settings': {'picture': {…}, 'colormap': {'default': 'viridis', 'enum': [...], 'type': 'string', …}}}]}
```

`settings` are the JSON-schema properties of the view's constructor (confluid's schema of the class), `entry` left
out: the answer is keyed by it. How a program lays them out — a popup's list, a form — is its own.

### Which plot graphs draw an entry (`plots_for`)

A PLOT GRAPH is a graph that reads one entry and delivers one plot (a `Series`, `Scatter` or `Table`); its
`GraphContract` says which: `inputs: {input: Signal}`, `records: {psd: '*'}`. Which graphs a program offers is its own
(a workspace type's files, an editor's plugins); `plots_for` answers which of them draw which entry, off each
contract as written — nothing is built:

```python
from recordstream.views import plots_for

plots_for(describe_record(record), {"psd": "signal/psd.yaml", "time": "signal/time.yaml"})
# {'iq': ['psd', 'time']}        an entry whose type is the contract's input type, or a subclass of it
```

A graph that reads more than one entry, holds no contract or cannot be read draws none (the log says why).

### What draws a record, and its plots (`views_of`)

An item type says how it is drawn where nothing else says: `drawing`, a `View`'s class path, and `plots`, its plot
graphs in order — paths read beside the module of the class that sets the attribute, as a part graph is
([parts.md](parts.md)). A subclass inherits both.

```python
@register_item
@dataclass
class Wave:                                     # an item type of a domain package, mydomain/items.py
    drawing: ClassVar[str] = "mydomain.views.WaveView"
    plots: ClassVar[Tuple[str, ...]] = ("plots/level.yaml", "plots/spread.yaml")   # mydomain/plots/
    samples: Any = None
```

`views_of(record, own=None, inherited=None, *, picture="image")` is the one answer every program asks. Its `drawing`
is the first of:

1. `own`, the view the dataset's graph states, when it draws the record (its `draws` asked of the entry it names, of
   any entry for a view naming none);
2. an `ImageView` of the record's default picture under `picture`, in the colormap of `inherited` when it draws the
   record, else its own (a view that draws nothing of the record states no colormap for it);
3. `inherited`, the view of the dataset a version reads, when it draws the record;
4. the `drawing` the type of the first entry declaring one names, built naming that entry;
5. the first view `views_for` offers (left out where `offered=False` is passed, for a caller that has not yet imported
   every package's views) — `None` when nothing draws the record.

`default_view(record)` answers (2), then (5), and reads no declaration. The `plots` are each entry's type's `plots`,
in entry order, kept where `plots_for` says the graph reads that entry, each a `Plot(name, file, entry)` named by its
file's stem; a declared graph that cannot be read, or reads more than one entry, is left out (the log says why, at
debug level). A drawing that is no class path, cannot be imported or is no `View`, and a plot file that does not
exist, are refused in words naming the type.

### The drawing as a picture entry (`DrawView`)

`recordstream.ops.view.DrawView(view=None, output="image", picture="image")` writes the record's drawing (`views_of`,
`view` as `own`) to `output` as an `Image` of `(H, W, 3)` uint8, at its own size, in the drawing's colormap over its
`low` / `high`, with no boxes or masks on it. A record already holding `output` is passed on as it is; a record
nothing draws is refused with a `ViewError` naming its entries. It declares `produces = {output: "Image"}`, so a graph's stage checks (curaitor's, over
an embedding graph) go on past it.

### A view of your own

A view is a class that says which entries it draws and draws one:

```python
import numpy as np
from confluid import configurable
from recordstream import Field, Raster, View

@configurable(category="view")
class StripView(View):
    """A vector drawn as a strip one cell high.

    Args:
        entry: The record entry to draw.
    """

    def __init__(self, entry: str = "") -> None:
        super().__init__(entry=entry)

    @classmethod
    def draws(cls, field: Field) -> bool:
        return field.shape is not None and len(field.shape) == 1

    def render(self, record, *, size=None) -> Raster:
        strip = np.asarray(record[self.entry], dtype=np.float32).reshape(1, -1)
        return Raster(data=strip, kind="values", low=float(strip.min()), high=float(strip.max()))
```

Once the class is imported, `views_for` offers it for every entry it draws — here a record's `embedding` of 16
numbers: `{'embedding': [StripView], …}`. Its settings are its constructor parameters. A package that ships views
names their module under the `confluid.configurables` entry-point group, as it does for its other classes, so a
discovery service finds them without importing the package by hand.

`draws` is asked of an entry's `Field`, never of the record: it reads a shape, a type, the classes — no pixel.

`rendered(view, record, size=(width, height))` is the size rule every reader shares: a drawing whose two axes share a
unit keeps its shape inside `size`, one in two units (hertz across, seconds down) fills it.
`drawn_png(view, record, size=(width, height), shown=None, picture=True)` draws a record by a view as a PNG in the
reader's steps — `render`, `rgb(view.colormap)`, `tinted`, `outlined` — and answers it with the payload (`Drawn.png`,
`Drawn.raster`: its axes, its range, every overlay), at the size `rendered` gives. `shown` asks each overlay whether it
is drawn; the raster still lists them all. `picture=False`
draws the overlays shown on black, a picture of the same size: what lies on a spectrogram, without the spectrogram.
A drawing with no overlay on it is always drawn with its picture: it lists no layer, so nothing could switch it back.

## What cannot be drawn or described

Every refusal is a `ViewError` — a `RecordstreamError` and a `ValueError` — naming the entry and why:

| asked | the refusal |
| --- | --- |
| an entry the record lacks | `the record has no entry 'nope' — it has: image, file` |
| a record without a picture | `the record holds no picture: no entry 'image' with a raster and no Image — it has: file` |
| text | `the entry 'file' (str) has no raster — a picture is drawn of an array of numbers with two dimensions, or three holding its planes` |
| a vector | `the entry 'embedding' (ndarray, shape (16,), float32) has no raster — …` |
| `size=0` | `size must be 1 or more, got 0` |
| `size=(0, 5)` | `size is the longest side (a number) or (width, height), each 1 or more — got (0, 5)` |
| an extent with no area | `the extent (20, 10, 20, 40) has no area — x1 lies right of x0 and y1 below y0` |
| an extent reaching outside | `the extent (0, 0, 97, 60) reaches outside the picture, which is 96 wide and 60 high — ask for the part inside (0, 0, 96, 60)` |

`describe` refuses with a `DescribeError` — a `RecordstreamError` and a `TypeError`:

| handed | the refusal |
| --- | --- |
| an iterator (`iter(source)`) | `describe reads a dataset's first record, and an iterator would lose the record read — hand it the source (a stream, a view, a list of records), not iter(source)` |
| a source whose records are no dicts | `the first record is a tuple, not a record (a dict of entries) — describe reads what a source or a stream of records gives` |

A class registered as a view that cannot say what it draws is refused by name when `views_for` is asked:
`Lost is registered as a view and has no draws(field) — a drawing view says which entries it draws`.

## What is no picture (`Series`, `Scatter`, `Table`)

Lines, points and tables are payloads too, and each says what it is. Two arrays do not: read by their shape alone
they may be a line, points, or a line with its axes swapped. A reader that guessed "the rising array is the axis"
drew a spectrum whose frequencies fall as points, and four constellation points listed in the order of their first
coordinate as a line.

| payload | holds | refused where it is built |
| --- | --- | --- |
| `Series` | `x` — every sample's position, rising or falling — and one or more named `lines` of that length; a label and a unit for each direction; `step` when the values count bins | `the line 'level' has 3 values for 4 positions`; no line at all |
| `Scatter` | an id per point, `x` and `y` (and `z`), optionally a `value` per point — a number or a class name —, `lines` over the points (`{name: (x, y)}`) and `bands` of `x` marked behind them (`(low, high, label)`) | `the id 'a' names more than one point`; counts that differ; a band whose low end is not its lower |
| `Table` | named `columns` of one length — or a `matrix` with a label per row and per column | `the column 'boxes' has 1 values and 'class' has 2`; `the matrix has 2 rows and 2 row labels, 2 columns and 3 column labels`; both forms at once, or neither |

Every refusal is a `PayloadError` — a `RecordstreamError` and a `ValueError`.

### One JSON form

`payload_json` writes a payload as plain JSON that names its kind under `payload`, and `payload_from_json` reads it
back. A page or a tool reads that word, never the shape:

```python
from recordstream import Series, payload_from_json, payload_json

spectrum = Series(x=[2.43e9, 2.42e9, 2.41e9], lines={"level": [-90.0, -62.0, float("nan")]},
                  x_label="frequency", x_unit="Hz", y_label="level", y_unit="dBm")
payload_json(spectrum)
# {"payload": "series",
#  "x": {"label": "frequency", "unit": "Hz", "values": [2430000000.0, 2420000000.0, 2410000000.0]},
#  "y": {"label": "level", "unit": "dBm"},
#  "lines": [{"name": "level", "values": [-90.0, -62.0, null]}]}
payload_from_json(payload_json(spectrum))        # a Series again
```

Lines and columns are lists, so their order survives a reader that sorts keys. A number that is not finite is
`null` — a gap — and is NaN when read back. A table of columns is `{"payload": "table", "columns": [{"name", "values"}, …]}`;
a matrix is `{"payload": "table", "matrix": {"values", "rows": {"title", "labels"}, "columns": {"title", "labels"}}}`.
A `Raster` has no JSON form: it is sent as a picture (`Raster.rgb`), with its axes and overlays beside it.

## A dataset, counted (`summaries_for`, `ClassCounts`, `Histogram`, `BoxSizes`)

A view draws one record. A summary reads one entry of every record and answers one of the payloads above:

```python
from recordstream import BoxSizes, ClassCounts, Histogram, describe, summaries_for

summaries_for(describe(pictures).fields)
# {'boxes': [BoxSizes, ClassCounts], 'label': [ClassCounts], 'sharpness': [Histogram]}

ClassCounts(entry="boxes").summarize(pictures).rows()          # a Table
# [{'class': 'cat', 'boxes': 2, 'records': 2}, {'class': 'dog', 'boxes': 4, 'records': 3},
#  {'class': 'bird', 'boxes': 0, 'records': 0}]

spread = Histogram(entry="sharpness", bins=4).summarize(pictures)   # a Series
spread.x.tolist(), spread.lines["records"].tolist(), spread.step
# ([0.1, 0.3, 0.5, 0.7], [2, 0, 0, 2], 0.2)

sizes = BoxSizes(entry="boxes").summarize(pictures)            # a Scatter
sizes.ids[:2], sizes.x.tolist()[:2], sizes.y.tolist()[:2], sizes.value[:2]
# (['pets#0@boxes.0', 'pets#0@boxes.1'], [10.0, 20.0], [20.0, 10.0], ['cat', 'dog'])
```

| summary | reads | answers |
| --- | --- | --- |
| `ClassCounts` | a set of boxes, or a label | a `Table`: per class its boxes and the records holding one — of a label, the records of that class. A class the entry names and nothing is counted for has a row of zeros. With `first=True`, a `first` column too: the place of the first record holding the class, `None` where none does — an example of each class, found in the same walk. |
| `Histogram` | one number a record: the entry itself, or what a `Label` naming no classes holds | a `Series`: the records falling into each of `bins` equal bins; `x` is each bin's leading edge, `step` its width. A number that is not finite is left out. |
| `BoxSizes` | a set of boxes | a `Scatter`: a point per box at its width and height, its value the box's class. A point's id is the box's own — `<record id>@<entry>.<place>`, what a [record made of that box](sources.md#a-record-per-box-boxestorecords) carries. |

A summary reads only the entry it names (through the source's own projection where it has one), and runs on what it
is handed. A part of a dataset is summarized as that part, and its boxes keep the ids they have in the whole:

```python
part = RangeSource(pictures, start=2)
ClassCounts(entry="boxes").summarize(part).rows()[1]     # {'class': 'dog', 'boxes': 2, 'records': 1}
BoxSizes(entry="boxes").summarize(part).ids              # ['pets#3@boxes.0', 'pets#3@boxes.1', 'pets#3@boxes.2']
```

A record without the entry — a picture not labelled yet — is left out, and the rest are counted: of four pictures
of which two carry `boxes`, `ClassCounts` counts the boxes of those two. The records without it are a dataset of
their own, as the [sources page](sources.md) shows (`FilterSource` with `drop_missing`, taken out of the whole by a
`DifferenceSource`).

Where NO record carries the entry yet — a folder of pictures before the first one is labelled — the answer depends
on the graph. An entry its contract declares is counted as none: `ClassCounts` answers a row of zeros per class the
dataset names, `BoxSizes` no point. An entry it does not declare is refused (below), so a misspelled entry is never
an empty answer.

The summaries are the classes registered under the discovery category `summary`, found as the views are. One of
your own says which entries it reads (`reads(field)`) and folds a dataset (`summarize(source)`), and is registered
with `@configurable(category="summary")`; its settings are its constructor parameters.

A summary refuses with a `SummaryError` — a `RecordstreamError` and a `ValueError`:

| asked | the refusal |
| --- | --- |
| an entry no record holds and the graph's contract does not declare | `no record has an entry 'nope' — record 0 has: boxes, image, label, sharpness` |
| an entry of another kind | `record 0 holds a float under 'sharpness' — BoxSizes reads a set of boxes` |
| a histogram of what is no number | `record 0 holds a Label under 'label' — a histogram counts one number a record` |
| boxes without labels, counted by class | `the boxes of record 0 under 'boxes' carry no labels` |
| `bins=0` | `bins must be 1 or more, got 0` |

## A view in a config

`ImageView` is a configurable class like any other, so its settings are written where a config needs them:

```yaml
view: !class:recordstream.views.ImageView
  entry: heat
```

A graph states the view its records are drawn by the same way, wired into a `View` slot of its contract:
[graph-contract.md](graph-contract.md#the-view-a-graphs-records-are-drawn-by-view).

Why a payload and not a picture: [architecture.md](architecture.md#38-a-record-is-drawn-in-two-steps-a-payload-then-its-colours-recordstreampayloads-imageview).
