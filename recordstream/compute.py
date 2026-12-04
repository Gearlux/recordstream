"""Compute backends — one kernel, several implementations, and the track that picks one.

A KERNEL is a named numeric function whose contract is fixed by its first implementation, the
REFERENCE: arrays in host memory in, arrays in host memory out. It runs on the backend ``cpu`` and
every kernel has it. Further implementations register beside it, one per backend FAMILY::

    @kernel(sample=lambda size, rng: ((rng.standard_normal(size),), {}))
    def spectrum(x):                       # the reference: numpy
        return np.abs(np.fft.fft(x))

    @spectrum.on("torch", min_size=1 << 14)
    def _(x, device):                      # serves torch:cpu, torch:mps and torch:cuda
        import torch
        return torch.fft.fft(torch.from_numpy(x).to(device)).abs().cpu().numpy()

A caller writes ``spectrum(x)`` and never names a backend. Which implementation runs is decided by
the TRACK in force: an ordered list of backends (``["torch:mps", "cpu"]``) or the word ``measured``.
A track is set in three places and the nearest one replaces the others whole:

* a flow step's ``compute:`` key (``recordstream.flow``),
* its graph's ``compute:`` key,
* the environment variable ``RECORDSTREAM_COMPUTE`` — the machine's own; unset, it is ``measured``.

A listed track takes the first backend that is on this machine, has an implementation of the kernel,
offers the precision the kernel needs and accepts the call's size; ``cpu`` ends every track.
``measured`` reads the table :func:`calibrate` wrote for this machine and takes the fastest backend
at the call's size; with no table it follows the environment's list, else ``cpu`` — so a machine
that never calibrated runs exactly the reference.

An implementation that raises falls back to the next backend for that call (reported by
:func:`usage`); ``RECORDSTREAM_COMPUTE_STRICT=1`` raises :class:`BackendFailed` instead.

Nothing here imports a framework: a backend's probe runs the first time a track names it.
"""

import contextvars
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple, overload

import numpy as np
from loggair import get_logger

from recordstream.exceptions import RecordstreamError

logger = get_logger(__name__)

__all__ = [
    "CPU",
    "MEASURED",
    "Backend",
    "BackendFailed",
    "Choice",
    "ComputeError",
    "Kernel",
    "Measurement",
    "Status",
    "Usage",
    "as_track",
    "available",
    "backends",
    "calibrate",
    "current_track",
    "kernel",
    "kernels",
    "load_kernels",
    "machine_key",
    "parity",
    "register_backend",
    "reset",
    "status",
    "table_path",
    "table_state",
    "usage",
    "use_track",
]

#: The reference backend: every kernel has it and it ends every track.
CPU = "cpu"
#: A track is a tuple of backend names, or this one: pick by the machine's timing table.
Track = Tuple[str, ...]
MEASURED: Track = ("measured",)

#: The environment variable holding the machine's track: ``measured`` or ``torch:mps, cpu``.
TRACK_VARIABLE = "RECORDSTREAM_COMPUTE"
#: Set to ``1``: an implementation that raises is an error, never a fallback.
STRICT_VARIABLE = "RECORDSTREAM_COMPUTE_STRICT"
#: Where the timing table is read and written, when not the user's cache folder.
TABLE_VARIABLE = "RECORDSTREAM_COMPUTE_TABLE"
#: The entry-point group naming the modules whose import registers kernels (``calibrate``, ``status``).
KERNELS_GROUP = "recordstream.kernels"

#: ``measured`` leaves the reference only for a backend at most this share of its time: a win inside the timing's
#: noise is no reason to load a framework.
MEASURED_MARGIN = 0.9

#: The sizes a kernel is measured at unless it names its own: 2**10 … 2**22 elements.
DEFAULT_SIZES: Tuple[int, ...] = tuple(1 << bits for bits in range(10, 23, 2))


class ComputeError(RecordstreamError, ValueError):
    """A track naming an unknown backend, or an implementation registered where it cannot be."""


class BackendFailed(RecordstreamError, RuntimeError):
    """An implementation raised while strict mode forbids falling back."""


# -- backends ----------------------------------------------------------------------------------------------------------


class Backend(NamedTuple):
    """One place a kernel can run. ``family`` names the implementation that serves it (``torch`` for
    ``torch:mps``), ``device`` what that implementation is handed, ``double`` whether it computes in
    double precision."""

    name: str
    family: str
    device: str
    probe: Callable[[], bool]
    double: bool = True


_BACKENDS: Dict[str, Backend] = {}
_AVAILABLE: Dict[str, bool] = {}


def register_backend(
    name: str, probe: Callable[[], bool], *, family: str = "", device: str = "", double: bool = True
) -> None:
    """Register a backend under ``name``.

    Args:
        name: What a track writes (``torch:mps``).
        probe: Answers whether this machine has it; called once, the first time a track names it.
        family: The implementation family serving it (blank = the name itself).
        device: Handed to the implementation as ``device=`` (blank = nothing is handed).
        double: Whether it computes in double precision.
    """
    _BACKENDS[name] = Backend(name, family or name, device, probe, double)
    reset()


def backends() -> Tuple[str, ...]:
    """Every registered backend's name, the reference first."""
    return tuple(_BACKENDS)


def available(name: str) -> bool:
    """Whether this machine has the backend (its probe, asked once; a probe that raises says no)."""
    known = _AVAILABLE.get(name)
    if known is None:
        backend = _BACKENDS.get(name)
        try:
            known = bool(backend is not None and backend.probe())
        except Exception as exc:  # noqa: BLE001 — a broken install is a backend this machine lacks
            logger.debug(f"compute backend {name!r} is not available: {type(exc).__name__}: {exc}")
            known = False
        _AVAILABLE[name] = known
    return known


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _torch_mps() -> bool:
    import torch

    return bool(torch.backends.mps.is_available())


def _torch_cuda() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def _cupy() -> bool:
    return bool(importlib.import_module("cupy").cuda.is_available())


def _numba_cuda() -> bool:
    return bool(importlib.import_module("numba.cuda").is_available())


# -- tracks ------------------------------------------------------------------------------------------------------------


def as_track(value: Any, where: str = "") -> Track:  # value: a list of names, or one line of them
    """A track as written — ``[torch:mps, cpu]``, ``"torch:mps, cpu"`` or ``measured`` — checked.

    An unknown backend is refused naming the known ones and ``where`` (a ``file:line:col``).
    ``measured`` is a track of its own, never one entry of a list.
    """
    names = [part.strip() for part in value.split(",")] if isinstance(value, str) else [str(part) for part in value]
    names = [name for name in names if name]
    at = f" (at {where})" if where else ""
    if names == list(MEASURED):
        return MEASURED
    if not names:
        raise ComputeError(f"compute: an empty track — write backends ({', '.join(_BACKENDS)}) or 'measured'{at}")
    for name in names:
        if name == MEASURED[0]:
            raise ComputeError(f"compute: 'measured' is a track of its own, not one entry of {names!r}{at}")
        if name not in _BACKENDS:
            raise ComputeError(f"compute: unknown backend {name!r} — known: {', '.join(_BACKENDS)}{at}")
    return tuple(names)


_TRACK: "contextvars.ContextVar[Optional[Tuple[Track, str]]]" = contextvars.ContextVar("compute_track", default=None)
_GLOBAL: Dict[str, Track] = {}


def _global_track() -> Track:
    written = os.environ.get(TRACK_VARIABLE, "")
    track = _GLOBAL.get(written)
    if track is None:
        track = as_track(written, where=f"${TRACK_VARIABLE}") if written.strip() else MEASURED
        _GLOBAL[written] = track
    return track


def current_track() -> Tuple[Track, str]:
    """The track in force and who set it (``step 'pss'``, ``graph``, ``$RECORDSTREAM_COMPUTE``, ``default``)."""
    held = _TRACK.get()
    if held is not None:
        return held
    return _global_track(), (f"${TRACK_VARIABLE}" if os.environ.get(TRACK_VARIABLE, "").strip() else "default")


@contextmanager
def use_track(track: Any, origin: str = "caller") -> Iterator[None]:  # track: as :func:`as_track` reads it
    """Run the body on ``track``; it replaces the track around it whole. Per thread and per task: a
    thread started inside the body starts on the machine's track again."""
    token = _TRACK.set((as_track(track), origin))
    try:
        yield
    finally:
        _TRACK.reset(token)


# -- usage -------------------------------------------------------------------------------------------------------------


class Usage(Dict[Tuple[str, str], int]):
    """What ran inside a :func:`usage` block: calls per ``(kernel, backend)``, and under ``fallbacks`` the
    error of each ``(kernel, backend)`` that raised and was replaced by the next."""

    def __init__(self) -> None:
        super().__init__()
        self.fallbacks: Dict[Tuple[str, str], str] = {}


_USAGE: "contextvars.ContextVar[Optional[Usage]]" = contextvars.ContextVar("compute_usage", default=None)


@contextmanager
def usage() -> Iterator[Usage]:
    """Count the kernel calls of the body: ``with usage() as used: ...`` then ``used[(kernel, backend)]``."""
    used = Usage()
    token = _USAGE.set(used)
    try:
        yield used
    finally:
        _USAGE.reset(token)


# -- the timing table --------------------------------------------------------------------------------------------------

_MEASURED_PACKAGES = ("numpy", "scipy", "torch", "numba", "cupy", "cupy-cuda11x", "cupy-cuda12x", "cupy-cuda13x")
_TABLE: Dict[str, Any] = {}


def machine_key() -> Dict[str, str]:
    """What a timing table holds for: the processor and the versions of the libraries the backends run on.
    A table written under another key is stale and not used."""
    key = {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version()}
    for package in _MEASURED_PACKAGES:
        try:
            key[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return key


def table_path() -> Path:
    """The timing table's file: ``$RECORDSTREAM_COMPUTE_TABLE``, else ``compute.json`` in the user's cache folder."""
    named = os.environ.get(TABLE_VARIABLE, "").strip()
    if named:
        return Path(named).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME", "").strip() or str(Path.home() / ".cache")
    return Path(cache) / "recordstream" / "compute.json"


def _table() -> Dict[str, Any]:
    """The table read once per process: ``{"state": missing|stale|fresh, "kernels": {name: {bits: {backend: s}}}}``."""
    if not _TABLE:
        state, timings = "missing", {}
        path = table_path()
        if path.is_file():
            try:
                written = json.loads(path.read_text())
                if written.get("machine") == machine_key():
                    state, timings = "fresh", dict(written.get("kernels") or {})
                else:
                    state = "stale"
            except (OSError, ValueError, AttributeError) as exc:
                logger.debug(f"compute table {path} is not readable: {type(exc).__name__}: {exc}")
                state = "stale"
        _TABLE.update(state=state, kernels=timings)
    return _TABLE


def table_state() -> str:
    """``fresh`` (in use), ``stale`` (written for other versions or unreadable: not used) or ``missing``."""
    return str(_table()["state"])


def _measured(name: str, size: int) -> Dict[str, float]:
    """The seconds per backend measured for kernel ``name`` at the size nearest ``size`` (by power of two)."""
    by_bits = _table()["kernels"].get(name) or {}
    if not by_bits:
        return {}
    bits = max(int(size), 1).bit_length() - 1
    nearest = min(by_bits, key=lambda written: (abs(int(written) - bits), int(written)))
    return dict(by_bits[nearest])


def reset() -> None:
    """Forget every probe's answer, every kernel's choices and the table read: the next call asks again.
    Called after a registration and after :func:`calibrate`."""
    _AVAILABLE.clear()
    _GLOBAL.clear()
    _TABLE.clear()
    for held in _KERNELS.values():
        held._choices.clear()


# -- kernels -----------------------------------------------------------------------------------------------------------


class Choice(NamedTuple):
    """What a kernel runs for one size under one track: the backend, why, and why each backend before it did not."""

    backend: str
    reason: str
    skipped: Tuple[Tuple[str, str], ...]
    #: the implementations to try, in order: the chosen one, then the fallbacks, the reference last
    chain: Tuple[Tuple[str, Callable[..., Any], str], ...]


class _Implementation(NamedTuple):
    run: Callable[..., Any]
    min_size: int


def _elements(value: Any) -> int:  # an array, a tensor, or an item holding one under ``data``
    """How many elements a kernel's first argument holds — the call's size."""
    data = getattr(value, "data", value) if not hasattr(value, "shape") else value
    shape = getattr(data, "shape", None)
    if shape is None:
        return len(data) if hasattr(data, "__len__") else 1
    count = 1
    for side in shape:
        count *= int(side)
    return count


_KERNELS: Dict[str, "Kernel"] = {}


class Kernel:
    """A named numeric function and its implementations per backend family. Built by :func:`kernel`;
    called like the function it wraps."""

    def __init__(
        self,
        reference: Callable[..., Any],
        *,
        name: str = "",
        precision: str = "single",
        size: Optional[Callable[..., int]] = None,
        sample: Optional[Callable[[int, np.random.Generator], Tuple[Tuple[Any, ...], Dict[str, Any]]]] = None,
        sizes: Sequence[int] = DEFAULT_SIZES,
        rtol: float = 1e-4,
    ) -> None:
        if precision not in ("single", "double"):
            raise ComputeError(f"compute kernel {name!r}: precision is 'single' or 'double', not {precision!r}")
        self.reference = reference
        self.name = name or f"{reference.__module__}.{reference.__qualname__}"
        self.precision = precision
        self.sample = sample
        self.sizes = tuple(int(n) for n in sizes)
        self.rtol = float(rtol)
        self._size = size
        self._implementations: Dict[str, _Implementation] = {}
        self._choices: Dict[Tuple[Track, int], Choice] = {}
        self.__doc__ = reference.__doc__
        self.__name__ = getattr(reference, "__name__", self.name)
        self.__wrapped__ = reference
        _KERNELS[self.name] = self

    def on(self, family: str, *, min_size: int = 0) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register this kernel's implementation for a backend family (``torch``, ``cupy``, ``numba:cuda``).

        It takes the reference's arguments — plus ``device=`` when the backend has one — and returns what the
        reference returns, in host memory. ``min_size`` keeps calls of fewer elements on the next backend of a
        listed track (compared with the power of two at or below the call's size).
        """
        if family == CPU:
            raise ComputeError(f"compute kernel {self.name!r}: the reference is its 'cpu' implementation")
        if not any(backend.family == family for backend in _BACKENDS.values()):
            families = sorted({backend.family for backend in _BACKENDS.values()} - {CPU})
            raise ComputeError(f"compute kernel {self.name!r}: no backend of family {family!r} — known: {families}")

        def register(run: Callable[..., Any]) -> Callable[..., Any]:
            self._implementations[family] = _Implementation(run, int(min_size))
            self._choices.clear()
            return run

        return register

    @property
    def implementations(self) -> Tuple[str, ...]:
        """The families this kernel has an implementation for, the reference first."""
        return (CPU, *self._implementations)

    def size_of(self, *args: Any, **kwargs: Any) -> int:
        """The call's size: the kernel's own ``size`` function, else its first argument's element count."""
        if self._size is not None:
            return int(self._size(*args, **kwargs))
        return _elements(args[0]) if args else 1

    # -- choosing ------------------------------------------------------------------------------------------------------

    def _unfit(self, name: str, size: Optional[int]) -> str:
        """Why backend ``name`` cannot run this kernel (blank = it can); ``size`` None skips the size rule."""
        backend = _BACKENDS[name]
        if name == CPU:
            return ""
        implementation = self._implementations.get(backend.family)
        if implementation is None:
            return "no implementation"
        if not available(name):
            return "not available on this machine"
        if self.precision == "double" and not backend.double:
            return "has no double precision"
        if size is not None and size < implementation.min_size:
            return f"below its minimum size {implementation.min_size}"
        return ""

    def _runner(self, name: str) -> Tuple[str, Callable[..., Any], str]:
        backend = _BACKENDS[name]
        return (name, self.reference if name == CPU else self._implementations[backend.family].run, backend.device)

    def resolve(self, size: int, track: Optional[Any] = None) -> Choice:  # track: as :func:`as_track` reads it
        """What a call of ``size`` elements runs under ``track`` (default: the track in force)."""
        if track is None:
            followed, origin = current_track()
        else:
            followed, origin = as_track(track), "caller"
        floor = 1 << (max(int(size), 1).bit_length() - 1)
        skipped: List[Tuple[str, str]] = []
        fit: List[str] = []
        reason = ""
        if followed == MEASURED:
            timings = {name: s for name, s in _measured(self.name, size).items() if name in _BACKENDS}
            if timings:
                ranked = sorted(timings, key=lambda name: timings[name])
                if CPU in timings and timings[ranked[0]] > MEASURED_MARGIN * timings[CPU]:
                    ranked = [CPU, *(name for name in ranked if name != CPU)]  # no real win: the reference
                fit = [name for name in ranked if not self._unfit(name, None)]
                skipped = [(name, self._unfit(name, None)) for name in ranked if self._unfit(name, None)]
                if fit:
                    best = fit[0]
                    reason = f"measured ({origin}): {timings[best] * 1e3:.3g} ms at this size"
                    skipped += [
                        (name, f"no faster ({timings[name] * 1e3:.3g} ms against {timings[best] * 1e3:.3g} ms)")
                        for name in fit[1:]
                    ]
            if not fit:
                listed = _global_track()
                followed = (CPU,) if listed == MEASURED else listed
                reason = f"measured ({origin}), {table_state()} table for this kernel: " + (
                    "the reference" if listed == MEASURED else f"${TRACK_VARIABLE}"
                )
        if not fit:
            for name in followed:
                why = self._unfit(name, floor)
                if why:
                    skipped.append((name, why))
                else:
                    fit.append(name)
            reason = reason or f"listed in {origin}"
        if CPU not in fit:
            if not fit:
                reason = f"{reason}; the reference ends every track"
            fit.append(CPU)
        fit = fit[: fit.index(CPU) + 1]  # nothing runs after the reference
        return Choice(fit[0], reason, tuple(skipped), tuple(self._runner(name) for name in fit))

    # -- running -------------------------------------------------------------------------------------------------------

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        used = _USAGE.get()
        if not self._implementations:
            if used is not None:
                used[(self.name, CPU)] = used.get((self.name, CPU), 0) + 1
            return self.reference(*args, **kwargs)
        held = _TRACK.get()
        track = held[0] if held is not None else _global_track()
        size = self.size_of(*args, **kwargs)
        key = (track, max(size, 1).bit_length())
        choice = self._choices.get(key)
        if choice is None:
            choice = self._choices[key] = self.resolve(size)
        for name, run, device in choice.chain:
            if name == CPU:
                break
            try:
                result = run(*args, device=device, **kwargs) if device else run(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 — any failure of a backend is answered by the next one
                error = f"{type(exc).__name__}: {exc}"
                if os.environ.get(STRICT_VARIABLE, "").strip() not in ("", "0"):
                    raise BackendFailed(
                        f"compute kernel {self.name!r} failed on {name!r} and ${STRICT_VARIABLE} forbids "
                        f"falling back: {error}"
                    ) from exc
                logger.debug(f"compute kernel {self.name!r} failed on {name!r}, trying the next backend: {error}")
                if used is not None:
                    used.fallbacks[(self.name, name)] = error
                continue
            if used is not None:
                used[(self.name, name)] = used.get((self.name, name), 0) + 1
            return result
        if used is not None:
            used[(self.name, CPU)] = used.get((self.name, CPU), 0) + 1
        return self.reference(*args, **kwargs)

    def run_on(self, backend: str, *args: Any, **kwargs: Any) -> Any:
        """Run on exactly ``backend`` — no track, no fallback (what :func:`calibrate` and :func:`parity` time
        and compare). Refused in words when the backend cannot run this kernel."""
        if backend not in _BACKENDS:
            raise ComputeError(f"compute: unknown backend {backend!r} — known: {', '.join(_BACKENDS)}")
        why = self._unfit(backend, None)
        if why:
            raise ComputeError(f"compute kernel {self.name!r} cannot run on {backend!r}: {why}")
        _, run, device = self._runner(backend)
        return run(*args, device=device, **kwargs) if device else run(*args, **kwargs)


_Sample = Callable[[int, np.random.Generator], Tuple[Tuple[Any, ...], Dict[str, Any]]]


@overload
def kernel(reference: Callable[..., Any]) -> Kernel: ...


@overload
def kernel(
    *,
    name: str = "",
    precision: str = "single",
    size: Optional[Callable[..., int]] = None,
    sample: Optional[_Sample] = None,
    sizes: Sequence[int] = DEFAULT_SIZES,
    rtol: float = 1e-4,
) -> Callable[[Callable[..., Any]], Kernel]: ...


def kernel(
    reference: Optional[Callable[..., Any]] = None,
    *,
    name: str = "",
    precision: str = "single",
    size: Optional[Callable[..., int]] = None,
    sample: Optional[_Sample] = None,
    sizes: Sequence[int] = DEFAULT_SIZES,
    rtol: float = 1e-4,
) -> Any:  # a Kernel, or the decorator making one
    """Make the decorated function a :class:`Kernel`; the function is its reference (``cpu``) implementation.

    Args:
        reference: The function, when used as a bare ``@kernel``.
        name: The kernel's name in tables and reports (default: the function's module and name).
        precision: ``double`` when a result in single precision is wrong for this kernel: a backend without
            double precision is then skipped, never handed a narrowed input.
        size: The call's size from its arguments (default: the element count of the first).
        sample: ``(size, rng) -> (args, kwargs)``: an input of that size, for :func:`calibrate` and
            :func:`parity`. A kernel without one is never measured.
        sizes: The sizes it is measured at.
        rtol: How far an implementation may be from the reference, relative to the reference's largest value.
    """

    def build(function: Callable[..., Any]) -> Kernel:
        return Kernel(function, name=name, precision=precision, size=size, sample=sample, sizes=sizes, rtol=rtol)

    return build if reference is None else build(reference)


def kernels() -> Tuple[Kernel, ...]:
    """Every kernel registered so far, by name."""
    return tuple(_KERNELS[name] for name in sorted(_KERNELS))


def load_kernels() -> List[str]:
    """Import every module the installed packages name under the ``recordstream.kernels`` entry-point group, so
    their kernels register; answers the names loaded. A module that fails to import is skipped and logged."""
    loaded = []
    for entry in importlib.metadata.entry_points(group=KERNELS_GROUP):
        try:
            entry.load()
        except Exception as exc:  # noqa: BLE001 — one broken package must not hide the others' kernels
            logger.debug(f"compute kernels of {entry.name!r} ({entry.value}) not loaded: {type(exc).__name__}: {exc}")
            continue
        loaded.append(entry.name)
    return loaded


# -- measuring ---------------------------------------------------------------------------------------------------------


def _distance(result: Any, reference: Any) -> float:  # arrays, or tuples/lists of them
    """The largest difference between two results, relative to the reference's largest value."""
    if isinstance(reference, (tuple, list)):
        if not isinstance(result, (tuple, list)) or len(result) != len(reference):
            return float("inf")
        return max((_distance(a, b) for a, b in zip(result, reference)), default=0.0)
    got, want = np.asarray(result), np.asarray(reference)
    if got.shape != want.shape:
        return float("inf")
    if want.size == 0:
        return 0.0
    scale = float(np.max(np.abs(want))) or 1.0
    return float(np.max(np.abs(got - want))) / scale


def parity(held: Kernel, size: int = 1 << 12, seed: int = 0) -> Dict[str, float]:
    """How far each implementation this machine can run is from the reference on one sample input of ``size``
    elements: ``{backend: largest difference relative to the reference's largest value}``. A test holds each
    under the kernel's ``rtol``."""
    if held.sample is None:
        raise ComputeError(f"compute kernel {held.name!r} has no sample input: nothing to compare on")
    args, kwargs = held.sample(int(size), np.random.default_rng(seed))
    reference = held.reference(*args, **kwargs)
    return {
        name: _distance(held.run_on(name, *args, **kwargs), reference)
        for name in _BACKENDS
        if name != CPU and not held._unfit(name, None)
    }


class Measurement(NamedTuple):
    """One line of a calibration: a kernel on a backend at a size — the seconds, or why there are none."""

    kernel: str
    backend: str
    size: int
    seconds: Optional[float]
    note: str = ""


def _best_time(run: Callable[[], Any], repeats: int) -> float:
    best = float("inf")
    for _ in range(max(int(repeats), 1)):
        started = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - started)
    return best


def calibrate(
    kernels: Optional[Sequence[Kernel]] = None,  # noqa: A002 — the public word for what is measured
    sizes: Optional[Sequence[int]] = None,
    repeats: int = 3,
    seed: int = 0,
) -> List[Measurement]:
    """Time every kernel on every backend this machine has and write the table ``measured`` reads.

    Each timing is the whole call: the input from host memory, the result back in it, best of ``repeats``
    after one unmeasured call (a backend's first call compiles and allocates). A backend whose result is
    further from the reference than the kernel's ``rtol`` gets no timing, so ``measured`` never picks it.
    Only the kernels measured are replaced in the table; a stale table is started again.

    Args:
        kernels: The kernels to measure (default: every registered one).
        sizes: The sizes, in elements (default: each kernel's own).
        repeats: Timed calls per backend and size; the fastest counts.
        seed: The seed of the sample inputs.
    """
    measured: List[Measurement] = []
    timings: Dict[str, Dict[str, Dict[str, float]]] = {}
    for held in globals()["kernels"]() if kernels is None else kernels:
        if held.sample is None:
            measured.append(Measurement(held.name, "", 0, None, "no sample input: not measured"))
            continue
        for size in sizes or held.sizes:
            args, kwargs = held.sample(int(size), np.random.default_rng(seed))
            reference = held.reference(*args, **kwargs)
            elements = max(held.size_of(*args, **kwargs), 1)  # the CALL's size: what a lookup is made with
            bits = str(elements.bit_length() - 1)
            for name in _BACKENDS:
                if name != CPU and held._implementations.get(_BACKENDS[name].family) is None:
                    continue
                why = held._unfit(name, None)
                if why:
                    measured.append(Measurement(held.name, name, elements, None, why))
                    continue

                def run(name: str = name, args: Tuple[Any, ...] = args, kwargs: Dict[str, Any] = kwargs) -> Any:
                    return held.run_on(name, *args, **kwargs)

                try:
                    distance = _distance(run(), reference)  # the unmeasured first call, compared
                    if distance > held.rtol:
                        note = f"disagrees with the reference ({distance:.3g} relative, allowed {held.rtol:.3g})"
                        measured.append(Measurement(held.name, name, elements, None, note))
                        continue
                    seconds = _best_time(run, repeats)
                except Exception as exc:  # noqa: BLE001 — a backend failing at this size has no timing there
                    measured.append(Measurement(held.name, name, elements, None, f"{type(exc).__name__}: {exc}"))
                    continue
                timings.setdefault(held.name, {}).setdefault(bits, {})[name] = seconds
                measured.append(Measurement(held.name, name, elements, seconds))
    path = table_path()
    kept = dict(_table()["kernels"]) if table_state() == "fresh" else {}
    kept.update(timings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"machine": machine_key(), "kernels": kept}, indent=1, sort_keys=True))
    reset()
    return measured


class Status(NamedTuple):
    """What one kernel would run at one size under the track in force."""

    kernel: str
    size: int
    backend: str
    reason: str
    skipped: Tuple[Tuple[str, str], ...]
    implementations: Tuple[str, ...]


def status(size: Optional[int] = None) -> List[Status]:
    """For every registered kernel, what a call would run and why, under the track in force — at ``size``
    elements, else at each of the kernel's own sizes."""
    rows = []
    for held in kernels():
        measured_at = sorted(1 << int(bits) for bits in _table()["kernels"].get(held.name) or {})
        for elements in (int(size),) if size else (measured_at or held.sizes):
            choice = held.resolve(elements)
            rows.append(
                Status(held.name, elements, choice.backend, choice.reason, choice.skipped, held.implementations)
            )
    return rows


# -- the backends shipped: registered last, when everything a registration resets exists

register_backend(CPU, lambda: True)
register_backend("torch:cpu", lambda: _has("torch"), family="torch", device="cpu")
register_backend("torch:mps", lambda: _has("torch") and _torch_mps(), family="torch", device="mps", double=False)
register_backend("torch:cuda", lambda: _has("torch") and _torch_cuda(), family="torch", device="cuda")
register_backend("cupy", lambda: _has("cupy") and _cupy())
register_backend("numba:cuda", lambda: _has("numba") and _numba_cuda())
