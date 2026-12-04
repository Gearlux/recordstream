# Compute backends

One numeric function, several implementations — numpy on the CPU, torch on a GPU, CuPy, numba's CUDA
compiler — and one place that says which runs. The code that calls the function never names a backend.

Why it is built this way: [architecture.md §50](architecture.md).

## A kernel and its implementations

A **kernel** is a named numeric function. Its first implementation is the **reference**: arrays in host
memory in, arrays in host memory out. It runs on the backend `cpu`, and every kernel has it.

```python
import numpy as np
from recordstream.compute import kernel


@kernel(sample=lambda size, rng: ((rng.standard_normal(size).astype(np.float32),), {}))
def spectrum(x):
    """|FFT| of one row — the reference."""
    return np.abs(np.fft.fft(x))


@spectrum.on("torch", min_size=1 << 14)
def _spectrum_torch(x, device):
    import torch

    return torch.fft.fft(torch.from_numpy(x).to(device)).abs().cpu().numpy()
```

`spectrum(x)` is called like the function it wraps. An implementation:

- takes the reference's arguments, plus `device=` when its backend has one;
- returns what the reference returns, **in host memory** (it moves the data in and the result back);
- imports its framework inside its body, so importing the module imports no framework.

| `@kernel(...)` | meaning |
|---|---|
| `name` | the kernel's name in tables and reports (default: module and function name) |
| `precision="double"` | a single-precision result is wrong for this kernel: a backend without double precision is skipped, never handed a narrowed input |
| `size` | the call's size from its arguments (default: the element count of the first) |
| `sample` | `(size, rng) -> (args, kwargs)`: an input of that size, for calibration and the parity check |
| `sizes` | the sizes it is measured at (default 2¹⁰ … 2²², every second power) |
| `rtol` | how far an implementation may be from the reference, relative to the reference's largest value |

`.on(family, min_size=0)`: `min_size` keeps smaller calls on the next backend of a listed track.

### A node's own implementation

A `Transform` kernel takes the same registration. The kernel without a backend is the reference:

```python
@Blur.kernel(Image)
def _blur(item, params): ...

@Blur.kernel(Image, backend="torch")
def _blur_torch(item, params, device): ...
```

Use it when the whole node is one array pipeline that should stay on the device from start to end.

## Backends

| backend | family | runs on |
|---|---|---|
| `cpu` | `cpu` | the reference: numpy, scipy, numba on the CPU |
| `torch:cpu` | `torch` | torch on the CPU |
| `torch:mps` | `torch` | torch on Apple's GPU — no double precision |
| `torch:cuda` | `torch` | torch on CUDA |
| `cupy` | `cupy` | CuPy arrays and raw CUDA kernels |
| `numba:cuda` | `numba:cuda` | numba's CUDA compiler |

One `torch` implementation serves the three torch backends; it is handed `device="cpu"`, `"mps"` or
`"cuda"`. A backend is probed the first time a track names it. Another one is one call:
`register_backend(name, probe, family=, device=, double=)`.

## Tracks: which backend runs

A **track** is an ordered list of backends, or the word `measured`. It is set in three places, and the
nearest one replaces the others whole — nothing is merged:

```yaml
# a graph: every step runs on this track …
compute: [torch:cuda, torch:mps, cpu]
flow:
  filter:
    op: !class:mypkg.Filter {}
  decode:
    op: !class:mypkg.Decode {}
    compute: [numba:cuda, cpu]      # … except a step that names its own
```

```bash
export RECORDSTREAM_COMPUTE="cupy, torch:cuda, torch:mps, cpu"   # the machine's track
```

| where | spelled | applies to |
|---|---|---|
| a flow step | the step key `compute:` | that step's op |
| a graph | the document key `compute:` (`FlowGraph(compute=…)`) | every step without its own |
| the machine | `$RECORDSTREAM_COMPUTE` | everything else; unset, it is `measured` |

In code: `with use_track(["torch:mps", "cpu"]): ...`. A track holds for the thread or task it is set
in; a thread started inside starts on the machine's track again.

A **listed** track takes the first backend that

1. has an implementation of the kernel,
2. is on this machine,
3. offers the precision the kernel needs,
4. accepts the call's size (`min_size`).

`cpu` ends every track, also one that does not list it. A backend name nobody registered is refused,
with the known names and the `file:line:col` it is written at.

## The measured track

```bash
recordstream compute calibrate
```

times every kernel on every backend this machine has, at each of the kernel's sizes, and writes a table
(`~/.cache/recordstream/compute.json`, or `$RECORDSTREAM_COMPUTE_TABLE`). Each timing is the whole
call: the input from host memory and the result back in it. A backend whose result is further from the
reference than the kernel's `rtol` gets no timing.

The track `measured` then takes, per call, the fastest backend at the nearest measured size. It leaves the
reference only for a backend at least 10 % faster: a win inside the timing's noise is no reason to load a
framework. Because
every timing includes the transfer and data sits in host memory between kernels, the fastest backend
per kernel is also the fastest path through a chain of them.

- The table holds for the machine and the library versions it was written under. After an upgrade it is
  **stale**: not used, until `calibrate` runs again.
- With no table, or none for a kernel, `measured` follows `$RECORDSTREAM_COMPUTE` when that is a list,
  else the reference. A machine that never calibrated runs exactly what it ran before.
- `recordstream compute calibrate --kernel <text>` measures only the kernels whose name holds the text.
- The kernels of installed packages are found through the entry-point group `recordstream.kernels`
  (name = anything, value = the module whose import registers them).

## What ran, and why

```bash
recordstream compute status                # every kernel at each of its sizes
recordstream compute status --size 65536   # every kernel for a call of 65536 elements
```

prints the track, the backends on this machine, the table's state, and per kernel the backend it would
run on, why, and why each backend before it was passed.

In code:

```python
from recordstream.compute import usage

with usage() as used:
    graph_step(record)
used                # {("mypkg.spectrum", "torch:mps"): 12, ("mypkg.decode", "cpu"): 3}
used.fallbacks      # {("mypkg.spectrum", "torch:mps"): "RuntimeError: out of memory"}
```

## When an implementation fails

An implementation that raises is replaced, for that call, by the next backend of the track; the error is
logged at debug level and kept in `usage().fallbacks`. With `RECORDSTREAM_COMPUTE_STRICT=1` it raises
`BackendFailed` instead — for a CI machine that must not pass on the CPU by accident.

## Holding an implementation to the reference

```python
from recordstream.compute import parity

for backend, distance in parity(spectrum, size=1 << 14).items():
    assert distance <= spectrum.rtol, backend
```

`parity` runs every implementation this machine has on one sample input and answers each one's largest
difference from the reference, relative to the reference's largest value.
