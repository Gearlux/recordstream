# Algorithms — write a typed `compute`; the op is derived

An **algorithm** is a class with its settings as fields and one method, `compute`, that says by its signature what
it reads and what it gives:

```python
class Sum(Algorithm):
    offset: float = 0.0

    def compute(self, a: float, scale: float) -> float:
        return a * scale + self.offset

Sum(offset=1.0)({"level": 2.0, "scale": 3.0})      # {'level': 2.0, 'scale': 3.0, 'sum': 7.0}
```

It never sees a record. Run as a recordstream op, `Algorithm` finds each argument of `compute` in the record
([how](#how-an-input-is-found)), calls it, and adds what it returns. The same signature also gives the constructor,
the settings schema a visual editor or tool generator reads, the sockets, and what the chain checker needs.

Why the mechanism exists and which alternatives were rejected: [architecture.md §21](architecture.md#21-an-algorithm-is-a-typed-compute-the-op-is-derived-algorithm).

## Writing one

```python
import numpy as np
from annotated_types import Interval
from confluid import configurable
from typing_extensions import Annotated

from recordstream import Algorithm, Image, returns

Percent = Annotated[float, Interval(ge=0.0, le=100.0)]


@configurable(category="op", group="image")
class BackgroundLevel(Algorithm):
    """Estimate an image's background level: a low percentile of its per-row medians.

    Args:
        percentile: Percentile rank in [0, 100] across the per-row medians.
    """

    percentile: Percent = 25.0

    @returns("background")
    def compute(self, image: Image) -> float:
        """Read one image.

        Args:
            image: The image to read.

        Returns:
            background: The background level, in the image's own units.
        """
        per_row = np.median(np.asarray(image, dtype=np.float64), axis=1)
        return float(np.percentile(per_row, self.percentile))
```

| What | How it is written | Its documentation |
|---|---|---|
| setting | A field, `name: type = default`: a keyword constructor argument, `BackgroundLevel(percentile=30.0)`. Without a default it is required. | `Args:` of the class |
| input | An argument of `compute`. With a default it is optional. | `Args:` of `compute` |
| output | What `compute` returns, named by `@returns(...)` above it: one name for one value, several for the values of a tuple ([below](#naming-what-it-gives)). | `Returns:` of `compute`, a `name: line` entry per output |

Don't write `__init__`; it is generated from the settings, plus one more argument, `keys`
([below](#naming-the-entry-yourself-keys)). A `ClassVar`, a name starting with `_` and an attribute without a type are
no settings.

## Running it without a record

```python
pixels = np.full((4, 6), 10.0)
pixels[0, :] = 90.0                       # one bright row
image = Image(pixels, layout="HWC")

level = BackgroundLevel(percentile=30.0)
level.run(image=image)                    # {'background': 10.0}
level.background                          # 10.0 — the last computed value (None before a run)
```

The inputs are arguments, so the configured instance never holds a record's values between calls.

## Running it as an op

An algorithm is an ordinary op: `record -> record`. It sits in an `ops:` list, a `Pipeline`, a
`flow:` step or a `Stream`, like any other op.

```python
out = level({"image": image, "exposure_ms": 20})
sorted(out)                               # ['background', 'exposure_ms', 'image']
out["background"]                         # 10.0
```

The incoming record is not changed; the op returns a new one with the outputs added.

```yaml
ops:
  - !class:mypkg.BackgroundLevel
    percentile: 30
```

## How an input is found

For each input, in this order:

1. the entry `keys` names for it;
2. the entry with the input's own name, when it is of the right type;
3. the first entry of the right type that no other input takes, in the record's order.

```python
Sum()({"level": 2.0, "scale": 3.0})["sum"]         # 6.0 — scale by its name, a is the number left
Sum()({"x": 5.0, "y": 2.0, "z": 100.0})["sum"]     # 10.0 — neither name is there: the first two numbers, in order
```

Step 3 holds for a **required** input that is a number (`float`, `int`) or a registered item type (`Image`, `Mask`,
`Boxes`, a domain item). Two kinds are found by name only:

- an **optional** input: a record without the entry is its other answer, so a mask about something else is never taken;
- any other type (`str`, `list`, `np.ndarray`): nearly every record holds one that has nothing to do with the input.

An entry a cheap reading marks `ABSENT` (the full record does not hold it) is not there for either kind.

Numbers deserve care: a record often holds several, and an input that finds no entry of its name takes the first one
left. Name the entry with `keys` where that could be the wrong one.

## Naming the entry yourself: `keys`

`keys` names the entry of an input, and the entry an output is written to:

```python
BackgroundLevel(keys={"image": "photo", "background": "level"})({"photo": image}).keys()
# dict_keys(['photo', 'level'])
```

```yaml
- !class:mypkg.BackgroundLevel
  percentile: 30
  keys: {image: photo, background: level}
```

An input named in `keys` reads that entry and no other. The same class can therefore run twice in one chain on two
different entries.

## Naming what it gives

`@returns(...)` above `compute` names its outputs:

```python
class NoiseFloor(Algorithm):
    margin_db: float = 6.0

    @returns("floor", "threshold")
    def compute(self, spectrogram: Spectrogram) -> Tuple[float, float]:
        """Read the floor.

        Args:
            spectrogram: The dB spectrogram.

        Returns:
            floor: The noise floor, in dB.
            threshold: The detection threshold, margin_db above the floor.
        """
        floor = float(np.median(np.asarray(spectrogram)))
        return floor, floor + self.margin_db
```

| `compute` | The outputs |
|---|---|
| `@returns("floor", "threshold")` over `-> Tuple[float, float]` | one per name, the tuple's values in order |
| `@returns("level")` over `-> float` | one, `level`; the value may itself be a tuple or a dict |
| `-> Image` with no decorator | one, named after the item type: `image` |
| `-> None` | none: the record passes unchanged |

Any other result without `@returns` is refused, with the line to add: a `float`, a tuple, a dict or a `TypedDict` says
nothing about what the value is called, and a graph could not show it. `@returns` names exactly as many outputs as the
`Tuple[...]` holds types, and `compute` returns a tuple of that many values.

**An output named like an input replaces it.** It is written back into the entry that input was read from, whatever
that entry is called:

```python
@configurable(category="op", group="boxes")
class KeepBoxesOnMask(Algorithm):
    """Drop the boxes whose centre pixel is OFF in a mask."""

    def compute(self, mask: Mask, boxes: Boxes) -> Boxes:
        keep = [b for b in boxes.boxes if mask[(b[1] + b[3]) // 2, (b[0] + b[2]) // 2]]
        return Boxes(boxes=keep, canvas=boxes.canvas)

mask = Mask(np.zeros((10, 10), bool)); mask[:5, :5] = True
record = {"mask": mask, "detections": Boxes(boxes=[[0, 0, 4, 4], [6, 6, 9, 9]], canvas=(10, 10))}
out = KeepBoxesOnMask()(record)
sorted(out)                               # ['detections', 'mask'] — no second box entry
out["detections"].boxes                   # [[0, 0, 4, 4]]
```

To keep both, give the output a name of its own: `@returns("kept")`.

## When the record is wrong

Every message names the input, the entry and the fix:

| Case | Message |
|---|---|
| No entry can feed the input | `BackgroundLevel needs the input 'image' (Image) from the record entry 'image', which this record does not carry, nor another entry of type Image (it has: photo) — if it is stored under another name, set keys: {image: <entry>}` |
| The entry has the wrong item type | `BackgroundLevel: the input 'image' must be of type Image, but the record entry 'image' is of type ndarray, and no other entry is of that type (it has: image)` |
| A typo in `keys` | `BackgroundLevel: keys names ['imgae'], which are not inputs or outputs; those are ['background', 'image']` |
| `compute()` returns too few values | `NoiseFloor.compute() returned a tuple of 1; it must return a tuple of 2: floor, threshold` |

Only inputs declared as a registered item type (`Image`, `Mask`, `Boxes`, `Label`, a domain item) or a number
are type-checked. A `float` input accepts a numpy `float32` and a whole number as they are, never a `bool`.

## In a flow graph

An output is also readable off the step after it ran, so a later step can bind it with the existing
`bind:` grammar ([graph.md](graph.md)):

```yaml
flow:
  level: !class:mypkg.BackgroundLevel {percentile: 30}
  bright:
    op: !class:recordstream.ops.numpy.Threshold {keys: {array: image, mask: bright}}
    bind:
      low_level: level.background     # the value level computed for THIS record
```

With the image above, `bright` is a `Mask` that is on for the bright row only:
`[[1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]`.

## What tools read

Nothing below is written by the author; it is derived from the fields and the signature.

**The chain checker** (`check_chain`, [architecture.md §16](architecture.md#16-an-op-declares-its-interface-and-a-chain-is-checked-before-it-runs-check_chain))
finds each input among the entries there, by name and type as a run does (`match_entries`), so it needs their types:

```python
BackgroundLevel().consumes                                 # {'image': 'Image'}
BackgroundLevel().produces                                 # {'background': '*'}
check_chain([BackgroundLevel()], provided={"photo": "Image"}, where="pipeline.yaml")   # fine: photo is the image
check_chain([BackgroundLevel()], provided={"boxes": "Boxes"}, where="pipeline.yaml")
# ChainContractError: pipeline.yaml: BackgroundLevel needs the record entry 'image', which nothing
# before it produces — the chain has boxes at that point (...)
```

Where an entry is there whose type nothing says (`provided=["photo"]`, an op that declares names without types), the
check cannot tell and lets the chain pass: the run finds the input or refuses the record. `consumes` and `produces`
say the entries by the names the class gives them and `keys`.

Optional inputs are not in `consumes`. An output that is not an item type is `'*'`.

**The settings schema** (`confluid.to_pydantic`, what a form, a visual editor or a generated tool
schema reads) lists the settings and `keys`, with their range marks and docs:

```python
{"percentile": {"default": 25.0, "minimum": 0.0, "maximum": 100.0}, "keys": {"default": None}}
```

**The output sockets** (`confluid.output_specs`):

```python
[{'name': 'background', 'type': 'float', 'description': "The background level, in the image's own units."}]
```

**The whole interface** (`algorithm_spec`), for a tool that wants settings, inputs and outputs:

```python
from recordstream import algorithm_spec

spec = algorithm_spec(BackgroundLevel)
[(s.name, s.default, s.doc) for s in spec.params]
# [('percentile', 25.0, 'Percentile rank in [0, 100] across the per-row medians.')]
[(s.name, s.annotation.__name__, s.required, s.doc) for s in spec.inputs]
# [('image', 'Image', True, 'The image to read.')]
[(s.name, s.annotation.__name__, s.doc) for s in spec.outputs]
# [('background', 'float', "The background level, in the image's own units.")]
```

**Saving the configuration** (`confluid.dump`) writes the settings only:

```yaml
_target_: BackgroundLevel
percentile: 30.0
keys:
  image: photo
```

> confluid's `input_specs()` means something else by "input": the **constructor** arguments. For an
> algorithm it lists `percentile` and `keys`, like for any other class. The record inputs are read
> with `algorithm_spec`.

**The type checker** sees the generated constructor. mypy reports `BackgroundLevel(percentil=30.0)`
(a typo), `BackgroundLevel(percentile="high")` (a wrong type) and `BackgroundLevel(image=...)` (an input
is not a setting), and accepts `BackgroundLevel()` and `BackgroundLevel(percentile=30.0, keys={...})`.

## Rules

- **Don't write `__init__`.** It is generated from the fields, and defining one is refused.
- **Every argument of `compute` and its result have a type.** `*args` and `**kwargs` are refused.
- **Every output has a name:** `@returns(...)`, or the item type of a single item result.
- **`compute()` returns one value per output.** A tuple of another length is refused.
- **Outputs are read-only.** `self.background` after a run is the last computed value; assigning to it
  fails. That is deliberate: confluid treats a settable property as a setting.
- **A setting or output may not reuse a name the base class uses:** `run`, `compute`, `consumes`, `produces`, `keys` …;
  and a name is a setting or an input, never both.
- **A subclass inherits the settings and `compute`** and may add settings; its constructor gains them. `percentile = 5.0`
  in a subclass gives an inherited setting another default.
- **A list or dict default is copied per instance**, so two instances never share it.

## When to use something else

- An op that applies to **every value of a type** in the record ("brighten every `Image`") is a
  `Transform` with kernels ([record-model.md](record-model.md#ops--type-dispatch-with-once-per-record-parameters)).
- A **library transform** (albumentations, torchvision `transforms.v2`) runs as it is.
- An op that **drops records, expands one record into many, or composes other ops** is a plain callable
  op or a composer (`Pipeline`, `Enable`, `RandomApply`).

Everything that reads named entries and writes named entries is an algorithm.
