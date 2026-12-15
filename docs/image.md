# Image conversion (`recordstream.ops.image`)

The single, modality-agnostic "any value → image" layer — generic so every consuming project (spectrogram previews, dataset browsers, GUI viewers) reuses one implementation. Domain-specific rendering (overlays, signal plots) stays in the consuming package.

```python
from recordstream.ops.image import ConvertToImage, value_to_image

# Op: an array-bearing record value (2-D map / CHW tensor / PIL / bool mask) -> an Image item.
op = ConvertToImage(
    colormap="viridis",   # closed `Colormap` Literal -> enumerable in GUIs / schemas
    width=1024, height=512,  # exact resize when both > 0; None keeps that side as it is; 0 follows the other side
                             # (aspect kept); 0 and 0 (the default) bound the longest side by max_size
    flip_vertical=True,      # e.g. a spectrogram stores row 0 = f_min but display wants f_max on top
    vmin=0.0, vmax=1.0,      # pin the grey scale: 0 is black, 1 is white, for every record (None = the array's own min/max)
    keys={"array": "spec"},  # the entry it reads; without it the first array of the record. The result is `image`
)
record = op(record)          # adds record["image"]; the pixel dimensions live in its array shape

# Library function for ad-hoc previews (PIL / tensor / ndarray / mask -> (H, W, 3) uint8):
rgb = value_to_image(some_value, colormap="magma", max_size=512)

# normalize_to_uint8: the standalone min-max value -> uint8 quantization step
# (decoupled from colormap / PIL). vmin/vmax default None = per-array auto-contrast;
# set them to pin a fixed scale across records (out-of-range values clamp).
from recordstream.ops.image import normalize_to_uint8

u8 = normalize_to_uint8(arr)                          # auto per-array min/max
u8 = normalize_to_uint8(arr, vmin=-80.0, vmax=0.0)    # fixed dB window across a dataset
```

Without `vmin` / `vmax` the op stretches each array to its own extremes — right for a preview, wrong for a value a step before it already put on a chosen scale (a surface normalized to 0..1 would be stretched again). Given together, `vmax` must be above `vmin`; values outside are clamped.

`record_to_image(record, ...)` renders a record's first array-bearing (2-D / 3-D) value the same way — the ad-hoc whole-record preview for viewer tooling. Pillow is a runtime dependency; matplotlib is imported lazily (only non-`gray` colormaps need it).

## Channel layout, range and type (`ConvertMode`, `Scale`, `ToType`)

`ToTensor` converts an array to a CHW tensor of the **same** element type and does nothing else —
`uint8` pixels arrive as a `uint8` tensor. Each value change is an op of its own, placed before it:

| op | changes | example |
|---|---|---|
| `recordstream.ops.image.ConvertMode` | the channel layout (PIL's `RGB` / `RGBA` / `L`) | RGBA → RGB, grayscale → RGB |
| `recordstream.ops.numpy.Scale` | the value range, `[source_min, source_max]` → `[target_min, target_max]` | `uint8` `0..255` → `0..1` |
| `recordstream.ops.numpy.ToType` | the element type, values unchanged | `uint8` → `float64` (still `0..255`) |

```yaml
ops:
  - !class:recordstream.ops.image.ConvertMode {mode: RGB}   # a dataset mixing RGB, RGBA and grayscale rows
  - !class:recordstream.ops.numpy.Scale {}                  # uint8 0..255 -> float32 0..1
  - !class:recordstream.ops.torch.ToTensor {}               # HWC -> CHW, float32 stays float32
```

- **`Scale`** defaults a blank source bound to the integer type's full range, so a bare `Scale {}`
  takes `uint8` to `0..1`. A 12-bit sensor stored as `uint16` names its own range
  (`Scale {source_max: 4095}`) — left blank it would divide by `65535` and read dark. A float has
  no full range, so a blank bound on a float is refused, never guessed. Nothing is clipped, and the
  result is floating point (`float32` for an integer input).
- **`ToType {dtype: ...}`** casts to one of `float16`, `float32`, `float64`, `complex64`,
  `complex128`, `uint8`, `int16`, `int32`, `int64`. It refuses the two casts numpy would get
  silently wrong — complex → real (drops the imaginary part) and a value an integer type cannot
  hold (wraps round) — and truncates a fraction toward zero, as numpy does.
- **`ConvertMode`** goes through PIL, which holds `uint8` pixels only, so it runs before `Scale`
  or `ToType`; a float image is refused with that instruction.

All three change every `Image` in the record when `field` is blank — never a `Mask`, whose class
ids must stay integers — and exactly the named entry when `field` is set (a mask, a spectrogram,
a signal's payload).

## Per-channel standardization (`Normalize`)

The normalization node between an image conversion and a model — the same math as the
albumentations transform of the same name (`(x - mean*max_value) / (std*max_value)`), with
the ImageNet statistics as defaults:

```yaml
ops:
  - !class:recordstream.ops.image.ConvertToImage {width: 224, height: 224}
  - !class:recordstream.ops.image.Normalize {}      # ImageNet mean/std over uint8 input
  - !class:recordstream.ops.torch.ToTensor {}
```

A bare `!class:albumentations.Normalize` in a YAML `ops:` list computes the identical
result; this op exists so a **drawn** pipeline has a node for the step. Output keeps the
item type in float32; a 2-D map with per-channel statistics is refused by name (convert it
first, or pass single-element `mean`/`std`).

## Boxes (`ConvertToBoxes` / `ConvertFromBoxes`)

The record model speaks ONE box format by contract — the `Boxes` item: absolute-pixel,
half-open `[x0, y0, x1, y1]` (y down), with `labels`, `scores`, `classes` and `canvas`
beside the rows. That single target is what keeps every consumer interoperable, so the
conversion pair varies only the OTHER side:

```yaml
ops:
  - !class:recordstream.ops.image.ConvertToBoxes    # any source layout -> the canonical
    keys: {objects: class}  # a HF `objects` dict (seen through its Label wrapper), a bare [N, 4] array, or a
                            # mis-made Boxes; a Label or Boxes is found without it, a bare dict or array is not
    format: xywh            # rows in COCO xywh / cxcywh / xyxy, `normalized: true` for [0, 1] rows
  - !class:recordstream.ops.image.ConvertFromBoxes  # the canonical -> a sink's layout
    keys: {objects: class}  # the entry the dataset keeps them under
    format: xywh          # e.g. write reviewed annotations back in the dataset's shape
    container: objects    # {'bbox', 'category', 'score'} — or `array` for rows only
```

`ConvertToBoxes` stamps the image's `(H, W)` as the canvas and carries a class vocabulary
when given one (or when the source item already holds it); a trainer wanting normalized
cxcywh converts at its own sink/collate — never by storing non-canonical rows in a `Boxes`.

A box's own picture — the picture cut to each box, one record per box — is `CutBoxes`, the step of the graph a
`Boxes` names for its parts: [docs/parts.md](parts.md#boxes-the-picture-cut-to-each-box-cutboxes).

## Padding a picture to a size (`PadImage`)

A picture shorter than its fixed size — a recording that ends before the picture's span does — is padded where it
ENDS, never stretched: `PadImage` adds rows at the bottom and columns at the right, every added pixel `value` (0:
black). Its `Boxes` are absolute pixels from the top-left corner, so they and their outlines stay where they were; only
their `canvas` becomes the new size, which a writer normalizes them by. Run it after the step that makes the boxes.

```yaml
- !class:recordstream.ops.image.PadImage {height: 1032, value: 0}   # a 504 x 590 picture -> 504 x 1032, rows 590+ black
```

| setting | meaning |
| --- | --- |
| `height`, `width` | the size after the pad, in pixels; `0` keeps that side |
| `value` | every added pixel, in the picture's own scale |
| `keys` | the entries, where they are not `image` (HWC or 2-D) and `target` (its `Boxes`): `{image: picture, target: truth}`; a record without boxes is padded alone |

A picture already larger than the size is refused — `PadImage: the picture is 3 x 4 (height x width),
larger than the 2 x 4 it is padded to — a pad never cuts` — and so is a CHW picture (pad before `ToTensor`).

## Stitching pictures into one (`StitchImages`)

Several pictures of one record become ONE: side by side (`row`), top to bottom (`column`) or in rows of ⌈√n⌉
(`grid`), each keeping its own pixels — never resampled. A row is as tall as its tallest panel and a column as wide
as its widest; a smaller panel sits in its cell's top-left corner on the background. With `titles`, each panel gets a
strip above it holding its name.

```yaml
- !class:recordstream.ops.image.StitchImages
  fields: [picture, boxed]          # two 300 x 400 pictures -> one 300 x 804 (4 px gap)
  layout: row
  titles: [picture, boxed]          # adds a 20 px strip above each
  output: side_by_side
```

| setting | meaning |
| --- | --- |
| `fields` | the record entries holding the pictures, in the order laid out |
| `layout` | `row`, `column` or `grid` |
| `titles` | one name per field, drawn in a strip above its panel; none by default |
| `gap`, `background` | pixels between panels and their colour (a PIL colour name, `black`) |
| `title_color`, `font_size` | the titles' lettering |
| `output` | the entry the stitched picture is written to (`image`) |

A field the record lacks is left out, and a record holding none of them passes through without `output` — a chain
over records that carry some pictures and not others stitches what each has. A field holding something other than an
`Image` is refused: `StitchImages: field 'other' is int, not an Image`.

## Masks (`ConvertToMask`)

The segmentation counterpart, and the same shape of op — read one value, write a differently-typed item. A segmentation dataset ships its target as a greyscale/paletted PNG whose pixel values *are* the class ids (an Oxford-IIIT Pet trimap, Cityscapes label ids, a VOC segmentation map); this turns that payload into the `int64` `[H, W]` `Mask` every per-pixel loss expects.

```python
from recordstream.ops.image import ConvertToMask

op = ConvertToMask(
    keys={"array": "segmentation_mask"},  # the entry it reads; without it the first array of the record
)                                         # writes the int64 Mask as `mask`
```

It converts and **nothing else**, because the rest of the chain is ops that already exist:

| you want | use |
| --- | --- |
| remap the ids (a 1-based trimap → 0-based) | `FormulaOp(field="mask", formula="a - 1")` |
| remap through a lookup table (Cityscapes id → trainId) | `EncodeTarget` |
| resize / augment it **together with the image** | a bare `albumentations` transform in the same ops list |
| drop the source column | `DropField(key="segmentation_mask")` |

That fourth row is why it writes `mask`: it is albumentations' own key vocabulary, so the engine's op-family dispatch hands `image` **and** `mask` to one call — a single joint draw moves both, and the `Mask` type survives the round trip. An image-only transform (`Normalize`) still touches the image alone.

```yaml
# the target half of a segmentation `preprocess` chain
- !class:recordstream.ops.image.ConvertToMask {keys: {array: segmentation_mask}}
- !class:recordstream.ops.formula.FormulaOp   {field: mask, formula: a - 1}
- !class:recordstream.ops.structure.DropField {key: segmentation_mask}
- !class:albumentations.Resize                {height: 224, width: 224}   # image AND mask
```

`int64` is not a knob: a class-id map is integer by definition, and it is what `torch.nn.CrossEntropyLoss` requires (it rejects int32 with *"expected target dtype to be Long or Byte, but got Int"*). Libraries that cast on the way past — albumentations returns int32 — are corrected at the model boundary with `batch_tensor(batch, "mask", dtype=torch.int64)`, where the caller names the contract. An RGB-encoded mask is **refused** rather than collapsed: picking one of three channels is a decision the op must not make silently.

## Introspection helpers

Pure library functions (not ops) also live here, backing viewer tooling: `select_channel` (reduce an array/tensor to a 2-D float32 map for one channel; negative = mean across channels), `channel_count`, `array_histogram` (finite-only binning + summary stats, JSON-safe), `confusion_matrix_payload` / `confusion_matrices_payload` (render payloads for every confusion-matrix-shaped entry in a metrics result), and `draw_text` (text → `(H, W, 3)` uint8 image with word-wrap and 9-grid anchoring, plus the closed `TextPosition` Literal).
