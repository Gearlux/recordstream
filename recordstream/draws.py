"""Draw a generator's settings at random — each value only among those the generator itself accepts.

A training set needs a different, valid example per record. Drawing every setting independently and discarding what
the generator refuses keeps the WRONG mix: on a radio-cell generator 145 of 400 random settings were valid, and of 993
drawn with one frame structure 4 survived, so the set silently became the other kind. Restating the generator's
rules in a sampler would give a second copy of them that drifts.

So the generator is the judge, asked one setting at a time. A list of draws runs top to bottom; each picks from its
own distribution, but only among the values the generator accepts given every draw above it — the settings not drawn
yet keep the template's values. "Accepts" means the setting's object, and every object above it up to the generator,
rebuild through their constructors (which check their annotations) and pass their ``check()`` when they have one.
Since every step keeps the whole object valid, the last one is valid too: there is no final rejection. A class whose
constructor already runs its own ``check()`` says so with a class attribute, ``checked_on_construction = True``, and
is then checked once per value tried rather than twice — a generator checked deep down a path pays for it at every
value.

The five draws:

* :class:`Choice` — picks a value by weight and asks the generator about that one; a refused value is dropped and
  another picked among the rest, so each accepted value comes out with its weight's share of the accepted ones, at one
  check per value picked rather than one per value. Given no values it takes every value the setting's type allows: a
  closed ``Literal``, ``bool``, ``None`` for an optional setting, or an integer range of at most
  :data:`ENUMERATION_LIMIT` values.
* :class:`Uniform` — a number from ``low`` to ``high`` (default: the setting's own range), tried up to :data:`TRIES`
  times until one is accepted.
* :class:`Grid` — a number on a grid, every point a whole multiple of ``step``: every multiple in the range, ``count``
  points even on a log scale, or the powers of ``ratio`` from ``low``. Its numbers may carry their unit (``1MHz``,
  ``2 MSa/s``), read by :func:`parse_quantity`.
* :class:`Span` — for a list of bounded integers: a run of consecutive values covering a share of those the generator
  accepts one at a time (a share of the free ones, whatever the size of the space).
* :class:`Repeat` — grows a list one element at a time, each starting from its class's defaults and drawing its own
  settings with ``each``. When an element's FIRST draw finds no accepted value there is no room, and the list ends. A
  ``Repeat`` among ``each`` grows a list inside the element, as far as that element allows.

A package with values of its own to draw — measured ones, say — subclasses :class:`SampledDraw` and says how one is
made.

A ``field`` is a dotted path from the generator; a step ``name[i]`` is the i-th element (from 0) of an existing list
setting — ``exchange.transmissions[1].gap`` — which must be there: only a :class:`Repeat` adds elements.

Order matters, and it is the one thing to learn: a value can be refused because a setting drawn LATER still has its
default (a setting that inherits from its parent until set). Draw first what opens up the choices after it.

A draw no value of which is accepted raises :class:`DrawRefused`, naming the setting, the values, the draws before it
and the generator's own reason. A spec that cannot be read (a setting that does not exist, a ``Choice`` with no
values on an open setting) raises :class:`DrawSpecError`.

A record's draws ask the same question often: a third of a cellular record's 6 900 checks were about settings already
judged (measured 2026-10-08). A generator whose check is a function of its settings alone decorates it with
:func:`remembered`, and a check asked again about the same settings — field for field — is answered from memory: the
same verdict, the same refusal. The records do not change.
"""

import contextlib
import copy
import dataclasses
import functools
import inspect
import math
import random
import re
import threading
import types
import typing
from collections import OrderedDict
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Iterator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

import numpy as np
from annotated_types import Ge, Gt, Interval, Le, Lt
from confluid import configurable
from typing_extensions import Annotated

from recordstream.exceptions import RecordstreamError

#: How many values a :class:`Uniform` tries before it gives up.
TRIES = 100
#: The largest integer range a :class:`Choice` without values draws from, or a :class:`Span` tests value by value.
ENUMERATION_LIMIT = 1024
#: Element types a :class:`Repeat` cannot grow a list of: they have no settings for ``each`` to draw.
_PLAIN_VALUES = (int, float, complex, str, bytes, bool)

Weight = Annotated[float, Interval(ge=0.0)]
Share = Annotated[Tuple[float, float], Interval(ge=0.0, le=1.0)]
Count = Annotated[Tuple[int, int], Interval(ge=0)]

#: One step of a ``field``: a setting's name, or a list setting's name with an element's index (``lanes[1]``).
_STEP = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[(\d+)\])?$")


class _Element(NamedTuple):
    """A step a ``field`` writes as ``name[index]``: an element the list already has. A :class:`Repeat`'s step to the
    element it is adding is a plain ``(name, index)`` one past the end; this one never is."""

    name: str
    position: int


#: One step of a path to a setting: a setting's name, or (a list setting's name, an element's index).
Step = Union[str, Tuple[str, int]]
Path = Tuple[Step, ...]


class DrawSpecError(RecordstreamError, ValueError):
    """The list of draws cannot be read: a setting that does not exist, a draw that does not fit its setting."""


class DrawRefused(RecordstreamError, ValueError):
    """No value of a draw is accepted by the generator, given the draws before it."""


class Drawn(NamedTuple):
    """A drawn generator and what was drawn, in order: ``(setting path, value)``."""

    settings: Any
    log: List[Tuple[str, Any]]


# -- reading a setting's type ---------------------------------------------------------------------------------------


class _Shape(NamedTuple):
    """An annotation with ``Optional`` and ``Annotated`` taken off: the type, whether ``None`` is allowed, the range."""

    base: Any
    optional: bool
    low: Optional[float]
    high: Optional[float]
    low_open: bool
    high_open: bool


def _shape(annotation: Any) -> _Shape:
    optional, metadata = False, []
    while True:
        origin = typing.get_origin(annotation)
        if origin is Annotated:
            annotation, *extra = typing.get_args(annotation)
            metadata.extend(extra)
        elif origin in (Union, types.UnionType):
            members = [a for a in typing.get_args(annotation) if a is not type(None)]
            optional = optional or len(members) < len(typing.get_args(annotation))
            if len(members) != 1:
                break
            annotation = members[0]
        else:
            break
    low = high = None
    low_open = high_open = False
    for mark in metadata:
        for kind, attribute, opens in ((Ge, "ge", False), (Gt, "gt", True), (Le, "le", False), (Lt, "lt", True)):
            value = getattr(mark, attribute, None) if isinstance(mark, (Interval, kind)) else None
            if value is None:
                continue
            if attribute in ("ge", "gt"):
                low, low_open = value, opens
            else:
                high, high_open = value, opens
    return _Shape(annotation, optional, low, high, low_open, high_open)


def _integer_range(shape: _Shape) -> Optional[Tuple[int, int]]:
    """The inclusive integer range of an ``int`` setting with both bounds, else None."""
    if shape.base is not int or shape.low is None or shape.high is None:
        return None
    low = int(shape.low) + 1 if shape.low_open else math.ceil(shape.low)
    high = int(shape.high) - 1 if shape.high_open else math.floor(shape.high)
    return low, high


def _describe(annotation: Any) -> str:
    """A setting's type in words: ``float from 0 to 1``, ``Literal[4, 8, 16]``, ``optional ToyMode``."""
    shape = _shape(annotation)
    name = shape.base.__name__ if isinstance(shape.base, type) else repr(shape.base).replace("typing.", "")
    if shape.low is not None and shape.high is not None:
        name += f" from {shape.low:g} to {shape.high:g}"
    return ("optional " if shape.optional else "") + name


def _closed_values(annotation: Any) -> Optional[List[Any]]:
    """Every value a setting's type allows, when that is a short closed list; else None."""
    shape = _shape(annotation)
    values: Optional[List[Any]] = None
    if typing.get_origin(shape.base) is typing.Literal:
        values = list(typing.get_args(shape.base))
    elif shape.base is bool:
        values = [False, True]
    else:
        bounds = _integer_range(shape)
        if bounds is not None and bounds[1] - bounds[0] < ENUMERATION_LIMIT:
            values = list(range(bounds[0], bounds[1] + 1))
    if values is None:
        return None
    return values + ([None] if shape.optional else [])


def _list_item(annotation: Any) -> Optional[Any]:
    """The element annotation of a (possibly optional) list setting, else None."""
    base = _shape(annotation).base
    if typing.get_origin(base) not in (list, List):
        return None
    arguments = typing.get_args(base)
    return arguments[0] if arguments else None


# -- reading and rebuilding an object -------------------------------------------------------------------------------


#: Each class's settings, read once: a draw rebuilds objects many times and a signature is not free to compute.
_PARAMETERS: Dict[type, Dict[str, inspect.Parameter]] = {}


def _parameters(cls: type) -> Dict[str, inspect.Parameter]:
    """A class's settings: its constructor's named parameters (they stay in the signature — the workspace rule)."""
    if cls not in _PARAMETERS:
        variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        _PARAMETERS[cls] = {n: p for n, p in inspect.signature(cls).parameters.items() if p.kind not in variadic}
    return _PARAMETERS[cls]


def _annotation(cls: type, name: str) -> Any:
    annotation = _parameters(cls)[name].annotation
    if isinstance(annotation, str):
        # A module written with postponed annotations hands the signature strings; resolve them where they live.
        annotation = typing.get_type_hints(getattr(cls, "__init__"), include_extras=True).get(name, annotation)
    return annotation


def _settings(obj: Any) -> Dict[str, Any]:
    """An object's current settings, read back from the attributes its constructor stored."""
    values = {}
    for name in _parameters(type(obj)):
        if not hasattr(obj, name):
            raise DrawSpecError(
                f"{type(obj).__name__} keeps no attribute for its setting {name!r}, so a draw cannot rebuild it"
            )
        values[name] = getattr(obj, name)
    return values


def _rebuild(obj: Any, name: str, value: Any) -> Any:
    """``obj`` with one setting changed, built through its constructor and checked — a refusal raises. A class whose
    constructor already runs its ``check()`` says so (``checked_on_construction``) and is not checked a second time."""
    built = type(obj)(**{**_settings(obj), name: value})
    check = getattr(built, "check", None)
    if callable(check) and not getattr(type(built), "checked_on_construction", False):
        check()
    return built


def _name(step: Step) -> str:
    return step if isinstance(step, str) else step[0]


def _element(owner: type, name: str, where: str) -> Any:
    """A new element of the list setting ``owner.name``, from its class's defaults."""
    item = _list_item(_annotation(owner, name))
    cls = _shape(item).base if item is not None else None
    if not isinstance(cls, type) or cls in _PLAIN_VALUES:
        raise DrawSpecError(
            f"{where}: Repeat needs a list setting of objects; it is {_describe(_annotation(owner, name))} — draw "
            "a list of integers with Span"
        )
    try:
        return cls()
    except (ValueError, TypeError) as error:
        raise DrawSpecError(f"{where}: Repeat builds each new element as {cls.__name__}() — {_reason(error)}") from None


def _existing(obj: Any, step: _Element, where: str) -> Any:
    """The element a ``name[index]`` step names, None when the list is None; refused when the setting is no list or
    the index is past its end."""
    name, index = step
    if _list_item(_annotation(type(obj), name)) is None:
        raise DrawSpecError(
            f"{where}: {name} is not a list; it is {_describe(_annotation(type(obj), name))} — an index [i] names an "
            "element of a list setting"
        )
    items = getattr(obj, name)
    if items is None:
        return None
    if index >= len(items):
        count = f"{len(items)} element{'' if len(items) == 1 else 's'}"
        raise DrawSpecError(f"{where}: {name} has {count}; [{index}] is past its end — only a Repeat adds elements")
    return items[index]


def _child(obj: Any, step: Step, where: str) -> Any:
    """The object one step down; one index past a list's end is a new element (what a Repeat is adding)."""
    if isinstance(step, str):
        return getattr(obj, step)
    if isinstance(step, _Element):
        return _existing(obj, step, where)
    name, index = step
    items = list(getattr(obj, name) or [])
    return items[index] if index < len(items) else _element(type(obj), name, where)


def _with(obj: Any, path: Path, value: Any, where: str) -> Any:
    """``obj`` with the setting at ``path`` set to ``value``, every object on the way rebuilt and so re-checked."""
    step, rest = path[0], path[1:]
    if isinstance(step, str):
        inner = value if not rest else _with(getattr(obj, step), rest, value, where)
        return _rebuild(obj, step, inner)
    name, index = step
    items = list(getattr(obj, name) or [])
    if index == len(items):
        items.append(_element(type(obj), name, where))
    items[index] = value if not rest else _with(items[index], rest, value, where)
    return _rebuild(obj, name, items)


def _attempt(root: Any, path: Path, value: Any, where: str) -> Tuple[Any, Optional[BaseException]]:
    """``(the rebuilt root, None)`` when the generator accepts ``value`` at ``path``, ``(None, its refusal)`` when it
    does not. A refusal of the spec itself is no answer about the value, so it is raised."""
    try:
        return _with(root, path, value, where), None
    except DrawSpecError:
        raise
    except (ValueError, TypeError) as error:
        return None, error


def _target(root: Any, path: Path, where: str) -> Optional[Tuple[type, str]]:
    """The class holding the path's last setting and that setting's name; None when an object on the way is None."""
    obj = root
    for depth, step in enumerate(path):
        name = _name(step)
        settings = _parameters(type(obj))
        if name not in settings:
            listed = ", ".join(n for n in settings if n != "keys")
            raise DrawSpecError(f"{where}: {type(obj).__name__} has no setting {name!r}; its settings are {listed}")
        if depth == len(path) - 1:
            if isinstance(step, _Element):
                _existing(obj, step, where)  # refuses a setting that is no list, or an index past its end
                if getattr(obj, name) is None:
                    return None  # the list is unset; an element that is None is drawn like any value
            return type(obj), name
        obj = _child(obj, step, where)
        if obj is None:
            return None
    raise DrawSpecError(f"{where}: the path is empty")  # pragma: no cover — a field always has a step


def _where(path: Path) -> str:
    return ".".join(step if isinstance(step, str) else f"{step[0]}[{step[1]}]" for step in path)


def _reason(error: Optional[BaseException]) -> str:
    """The generator's refusal in one line (a pydantic error's first problem rather than its whole report)."""
    if error is None:  # pragma: no cover — every caller tested at least one value before it asks
        return "nothing was tested"
    errors = getattr(error, "errors", None)
    if callable(errors):
        try:
            first = errors()[0]
        except (TypeError, IndexError):  # pragma: no cover — not a pydantic error after all
            return str(error)
        location = ".".join(str(part) for part in first.get("loc", ()))
        return f"{location}: {first.get('msg', error)}" if location else str(first.get("msg", error))
    return str(error)


def _short(value: Any) -> str:
    if isinstance(value, list) and len(value) > 6:
        return f"[{value[0]!r} … {value[-1]!r}] ({len(value)})"
    return repr(value)


def _earlier(log: Sequence[Tuple[str, Any]]) -> str:
    return ", ".join(f"{where}={_short(value)}" for where, value in log) or "nothing drawn"


class _Draw:
    """What every draw shares: the setting it draws, as a dotted path from the generator (or a Repeat's element)."""

    field: str

    def _path(self, base: Path) -> Tuple[Path, str]:
        kind = type(self).__name__
        if not self.field:
            raise DrawSpecError(
                f"{kind}: field is empty — name the setting to draw by its path from the generator, a.b.c"
            )
        names = tuple(self.field.split("."))
        if not all(names):
            raise DrawSpecError(f"{kind}: field {self.field!r} has an empty step — write it as a.b.c")
        steps: List[Step] = []
        for name in names:
            found = _STEP.match(name)
            if found is None:
                raise DrawSpecError(
                    f"{kind}: field {self.field!r} has a step {name!r} that is neither a name nor name[index] — write "
                    "it as a.b[0].c"
                )
            setting, index = found.groups()
            steps.append(setting if index is None else _Element(setting, int(index)))
        path = base + tuple(steps)
        return path, _where(path)

    def _draw(self, root: Any, base: Path, rng: random.Random, log: List[Tuple[str, Any]]) -> Any:
        raise NotImplementedError  # pragma: no cover


# -- the draws -------------------------------------------------------------------------------------------------------


@configurable
class Choice(_Draw):
    """Draw a setting from a list of values, by weight, among those the generator accepts.

    Args:
        field: The setting to draw: its dotted path from the generator (``config.mode``), or from a Repeat's element.
        values: The values to choose from. None = all the setting's type allows (a Literal, bool, None, ≤ 1024 ints).
        weights: One weight per value (0 = never). None = all equal.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(
        self, field: str = "", values: Optional[List[Any]] = None, weights: Optional[List[Weight]] = None
    ) -> None:
        # ``Any``: a value is whatever the drawn setting holds — a number, a word, None, an object.
        self.field = field
        self.values = values
        self.weights = weights

    def _draw(self, root: Any, base: Path, rng: random.Random, log: List[Tuple[str, Any]]) -> Any:
        path, where = self._path(base)
        located = _target(root, path, where)
        if located is None:
            return root
        owner, name = located
        values = self.values
        if values is None:
            values = _closed_values(_annotation(owner, name))
            if values is None:
                raise DrawSpecError(
                    f"{where}: Choice needs values — the setting is {_describe(_annotation(owner, name))}; draw it "
                    "with Uniform, or give values"
                )
        weights = [1.0] * len(values) if self.weights is None else list(self.weights)
        if len(weights) != len(values):
            raise DrawSpecError(f"{where}: {len(values)} values and {len(weights)} weights — give one weight per value")
        # Pick, then ask: a refused value is dropped and the pick repeated among the rest. Each accepted value comes
        # out with its weight's share of the accepted ones — what asking about every value first gives — at one check
        # per pick (a carrier's draws built 74 066 carriers that way, 23 498 this way; measured 2026-10-08).
        left = [(value, weight) for value, weight in zip(values, weights) if weight > 0]
        reason: Optional[BaseException] = None
        while left:
            value, _ = left.pop(rng.choices(range(len(left)), weights=[weight for _, weight in left])[0])
            built, refusal = _attempt(root, path, copy.deepcopy(value), where)
            if refusal is None:
                log.append((where, value))
                return built
            reason = refusal
        because = "every weight is 0" if reason is None else _reason(reason)
        raise DrawRefused(f"{where}: none of {list(values)!r} is accepted after {_earlier(log)} — {because}")


@configurable
class Uniform(_Draw):
    """Draw a number setting uniformly from a range, trying values until the generator accepts one.

    Args:
        field: The setting to draw: its dotted path from the generator (``config.gain``), or from a Repeat's element.
        low: The smallest value. None = the setting's own lower bound.
        high: The largest value. None = the setting's own upper bound.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, field: str = "", low: Optional[float] = None, high: Optional[float] = None) -> None:
        self.field = field
        self.low = low
        self.high = high

    def _draw(self, root: Any, base: Path, rng: random.Random, log: List[Tuple[str, Any]]) -> Any:
        path, where = self._path(base)
        located = _target(root, path, where)
        if located is None:
            return root
        annotation = _annotation(*located)
        shape = _shape(annotation)
        if shape.base not in (int, float):
            raise DrawSpecError(
                f"{where}: Uniform needs a number setting (int or float); it is {_describe(annotation)} — draw it "
                "with Choice"
            )
        own = _integer_range(shape) if shape.base is int else (shape.low, shape.high)
        low = self.low if self.low is not None else (own[0] if own else None)
        high = self.high if self.high is not None else (own[1] if own else None)
        if low is None or high is None:
            raise DrawSpecError(f"{where}: Uniform needs low and high — the setting ({_describe(annotation)}) has none")
        if low > high:
            raise DrawSpecError(f"{where}: Uniform's low {low:g} is above its high {high:g}")
        reason: Optional[BaseException] = None
        for _ in range(TRIES):
            value: float = (
                rng.randint(math.ceil(low), math.floor(high)) if shape.base is int else rng.uniform(low, high)
            )
            built, refusal = _attempt(root, path, value, where)
            if refusal is None:
                log.append((where, value))
                return built
            reason = refusal
        raise DrawRefused(
            f"{where}: {TRIES} values from {low:g} to {high:g} refused after {_earlier(log)} — {_reason(reason)}"
        )


#: How a :class:`Grid` spreads its points: every multiple of the step, ``count`` points even on a log scale, or
#: ``low`` times each power of ``ratio`` — each on the step.
Spacing = Literal["linear", "log", "power"]
#: A number as a draw's spec writes it: a number, or one with an SI prefix and a unit (``1MHz``, ``2 MSa/s``, ``5 ms``).
Quantity = Union[float, str]

#: The SI prefixes a written number may carry, and their factors.
_PREFIXES = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
#: The units a written number may name. They change nothing: ``1MHz`` and ``1MSa/s`` are both 1e6.
Unit = Literal["Hz", "Sa/s", "S/s", "s"]
_QUANTITY = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([%s]?)(%s)?\s*$"
    % ("".join(_PREFIXES), "|".join(re.escape(u) for u in typing.get_args(Unit)))
)
#: How close a grid point must come to a bound to count as on it (2.5e6 / 1e5 is 25.000000000000004).
_ON_GRID = 1e-9


def parse_quantity(value: Quantity, units: Optional[Sequence[Unit]] = None) -> float:
    """A number a spec wrote, in its plain units: ``1MHz`` → 1e6, ``2 MSa/s`` → 2e6, ``100 k`` → 1e5, ``5 ms`` →
    0.005, ``1e6`` → 1e6 (YAML reads ``1e6`` without a dot as a string). A number passes through.

    ``units``, when given, are the units the reading accepts: a number written in another (``5 ms`` where only ``Hz``
    is) is refused naming it. A number written without a unit is always accepted — it has none to refuse."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    found = _QUANTITY.match(value) if isinstance(value, str) else None
    if found is None:
        spelled = ", ".join(typing.get_args(Unit))
        raise DrawSpecError(
            f"{value!r} cannot be read as a number — write it as 1e6, 1MHz, 2 MSa/s or 100 k (prefixes "
            f"{' '.join(_PREFIXES)}; units {spelled})"
        )
    number, prefix, unit = found.groups()
    if units is not None and unit and unit not in units:
        raise DrawSpecError(f"{value!r} is written in {unit} — only {', '.join(units)} here")
    return float(number) * _PREFIXES.get(prefix, 1.0)


def quantity_unit(value: Quantity) -> Optional[str]:
    """The unit a number was written in — ``Sa/s`` for ``2.5 MSa/s``, ``s`` for ``5 ms`` — or ``None`` for a number, a
    text with no unit, or a text that is no number (:func:`parse_quantity` says why)."""
    found = _QUANTITY.match(value) if isinstance(value, str) else None
    return found.group(3) if found is not None and found.group(3) else None


def _tidy(value: float) -> float:
    """A grid point without the float residue of ``k × step`` (3 × 0.1 is 0.30000000000000004)."""
    return float(f"{value:.12g}")


@configurable
class Grid(_Draw):
    """Draw a number setting from a grid — only whole multiples of ``step`` — among the points the generator accepts.

    A setting that must stay on a grid — a sample rate a resampler converts to quickly, a size in whole blocks —
    is drawn from points spread over the range in one of three ways, each point a multiple of ``step``.
    ``low``, ``high`` and ``step`` are numbers or numbers with their unit: ``1MHz``, ``2.5 MSa/s``, ``100kHz``.

    Args:
        field: The setting to draw: its dotted path from the generator (``receiver.sample_rate_hz``).
        low: The smallest value. None = the setting's own lower bound.
        high: The largest value. None = the setting's own upper bound.
        step: Every point is a whole multiple of it.
        spacing: linear = every multiple of ``step`` in the range; log = ``count`` points even on a log scale; power =
            ``low``, ``low × ratio``, ``low × ratio²`` … up to ``high``. A log or power point is rounded to the step.
        count: How many points a log grid spreads (fewer when two round to one multiple).
        ratio: The factor between a power grid's points (above 1).
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(
        self,
        field: str = "",
        low: Optional[Quantity] = None,
        high: Optional[Quantity] = None,
        step: Optional[Quantity] = None,
        spacing: Spacing = "linear",
        count: Optional[Annotated[int, Interval(ge=1)]] = None,
        ratio: Optional[float] = None,
    ) -> None:
        self.field = field
        self.low = low
        self.high = high
        self.step = step
        self.spacing = spacing
        self.count = count
        self.ratio = ratio

    def _multiples(self, where: str, low: float, high: float, step: float) -> Union[range, List[int]]:
        """The grid's points, as the multiples ``k`` of the step: a range for a linear grid (never listed)."""
        first, last = math.ceil(low / step - _ON_GRID), math.floor(high / step + _ON_GRID)
        if first > last:
            raise DrawSpecError(f"{where}: no multiple of {step:g} between {low:g} and {high:g}")
        if self.count is not None and self.spacing != "log":
            raise DrawSpecError(f"{where}: count is for spacing: log — this Grid's spacing is {self.spacing}")
        if self.ratio is not None and self.spacing != "power":
            raise DrawSpecError(f"{where}: ratio is for spacing: power — this Grid's spacing is {self.spacing}")
        if self.spacing == "linear":
            return range(first, last + 1)
        if low <= 0:
            raise DrawSpecError(f"{where}: a {self.spacing} Grid needs a low above 0; it is {low:g}")
        if self.spacing == "log":
            if self.count is None:
                raise DrawSpecError(f"{where}: a log Grid needs a count")
            points = (
                [low * (high / low) ** (i / (self.count - 1)) for i in range(self.count)] if self.count > 1 else [low]
            )
        else:
            if self.ratio is None:
                raise DrawSpecError(f"{where}: a power Grid needs a ratio")
            if self.ratio <= 1:
                raise DrawSpecError(f"{where}: a power Grid needs a ratio above 1; it is {self.ratio:g}")
            powers = math.floor(math.log(high / low) / math.log(self.ratio) + _ON_GRID)
            points = [low * self.ratio**n for n in range(powers + 1)]
        return list(dict.fromkeys(min(max(round(p / step), first), last) for p in points))

    def _draw(self, root: Any, base: Path, rng: random.Random, log: List[Tuple[str, Any]]) -> Any:
        path, where = self._path(base)
        located = _target(root, path, where)
        if located is None:
            return root
        annotation = _annotation(*located)
        shape = _shape(annotation)
        if shape.base not in (int, float):
            raise DrawSpecError(
                f"{where}: Grid needs a number setting (int or float); it is {_describe(annotation)} — draw it "
                "with Choice"
            )
        if self.step is None:
            raise DrawSpecError(f"{where}: Grid needs a step")
        step = parse_quantity(self.step)
        if step <= 0:
            raise DrawSpecError(f"{where}: Grid's step {step:g} is not above 0")
        if shape.base is int and not step.is_integer():
            raise DrawSpecError(f"{where}: Grid's step {step:g} on an integer setting — give a whole step")
        low = parse_quantity(self.low) if self.low is not None else shape.low
        high = parse_quantity(self.high) if self.high is not None else shape.high
        if low is None or high is None:
            raise DrawSpecError(f"{where}: Grid needs low and high — the setting ({_describe(annotation)}) has none")
        if low > high:
            raise DrawSpecError(f"{where}: Grid's low {low:g} is above its high {high:g}")
        multiples = self._multiples(where, low, high, step)
        reason: Optional[BaseException] = None
        # Without replacement, in random order: uniform over the accepted points, and every point is tried when
        # there are at most TRIES of them.
        for k in rng.sample(multiples, min(len(multiples), TRIES)):
            value: float = int(k * step) if shape.base is int else _tidy(k * step)
            built, refusal = _attempt(root, path, value, where)
            if refusal is None:
                log.append((where, value))
                return built
            reason = refusal
        tried = f"the {len(multiples)} points" if len(multiples) <= TRIES else f"{TRIES} of the {len(multiples)} points"
        raise DrawRefused(
            f"{where}: none of {tried} from {low:g} to {high:g} on a {step:g} step is accepted after {_earlier(log)} — "
            f"{_reason(reason)}"
        )


@configurable
class Span(_Draw):
    """Draw a run of consecutive integers for a list setting, covering a share of the values the generator accepts.

    Args:
        field: The list setting to draw: its dotted path from the generator, or from a Repeat's element.
        share: The run's length, drawn from this range, as a share of the values accepted one at a time (at least 1).
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, field: str = "", share: Share = (0.0, 1.0)) -> None:
        self.field = field
        self.share = share

    def _draw(self, root: Any, base: Path, rng: random.Random, log: List[Tuple[str, Any]]) -> Any:
        path, where = self._path(base)
        located = _target(root, path, where)
        if located is None:
            return root
        annotation = _annotation(*located)
        item = _list_item(annotation)
        bounds = _integer_range(_shape(item)) if item is not None else None
        if bounds is None or bounds[1] - bounds[0] >= ENUMERATION_LIMIT:
            raise DrawSpecError(
                f"{where}: Span needs a list of integers with a range of at most {ENUMERATION_LIMIT}; it is "
                f"{_describe(annotation)}"
            )
        smallest, largest = self.share
        if smallest > largest:
            raise DrawSpecError(f"{where}: Span's share {self.share} runs backwards — write it smallest first")
        singles: List[int] = []
        reason: Optional[BaseException] = None
        for value in range(bounds[0], bounds[1] + 1):
            _, refusal = _attempt(root, path, [value], where)
            if refusal is None:
                singles.append(value)
            else:
                reason = refusal
        if not singles:
            raise DrawRefused(
                f"{where}: no value from {bounds[0]} to {bounds[1]} is accepted after {_earlier(log)} — "
                f"{_reason(reason)}"
            )
        size = max(1, round(rng.uniform(smallest, largest) * len(singles)))
        free = set(singles)
        starts = [v for v in singles if all(v + k in free for k in range(size))]
        rng.shuffle(starts)
        for start in starts:
            run = list(range(start, start + size))
            built, refusal = _attempt(root, path, run, where)
            if refusal is None:
                log.append((where, run))
                return built
            reason = refusal
        because = _reason(reason) if reason is not None else f"no {size} consecutive ones among them"
        raise DrawRefused(
            f"{where}: no run of {size} of the {len(singles)} accepted values is accepted after {_earlier(log)} — "
            f"{because}"
        )


class SampledDraw(_Draw):
    """A draw whose values a package makes itself: subclass it, give it a ``field`` and write :meth:`sample`. Like a
    :class:`Uniform` it samples up to :data:`TRIES` values until the generator accepts one, so what comes out is the
    subclass's own distribution among the accepted values."""

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, field: str = "") -> None:
        self.field = field

    def sample(self, root: Any, current: Any, rng: random.Random) -> Any:
        """One value for the setting. ``root`` is what the draws run over (never changed), ``current`` the setting's
        value now. Every random choice comes from ``rng``. A ``ValueError`` it raises counts as a refused value."""
        raise NotImplementedError(f"{type(self).__name__} says no value to draw: write its sample()")

    def _draw(self, root: Any, base: Path, rng: random.Random, log: List[Tuple[str, Any]]) -> Any:
        path, where = self._path(base)
        if _target(root, path, where) is None:
            return root
        current = root
        for step in path:
            current = _child(current, step, where)
        reason: Optional[BaseException] = None
        for _ in range(TRIES):
            try:
                value = self.sample(root, current, rng)
            except DrawSpecError:
                raise
            except (ValueError, TypeError) as error:  # an object of settings its own class refuses
                reason = error
                continue
            built, refusal = _attempt(root, path, value, where)
            if refusal is None:
                log.append((where, value))
                return built
            reason = refusal
        raise DrawRefused(
            f"{where}: {TRIES} values of {type(self).__name__} refused after {_earlier(log)} — {_reason(reason)}"
        )


@configurable
class Repeat(_Draw):
    """Grow a list setting one element at a time, each element drawing its own settings, while there is room.

    Args:
        field: The list setting to grow: its dotted path from the generator (``config.items``).
        count: How many elements to add, drawn from this range (ends included); fewer when the next one has no room.
        each: The draws of each new element, paths from it — a Repeat among them grows a list inside the element.
            None = defaults while they fit.
    """

    #: The node a graph's drawing makes of it.
    node_kind: ClassVar[str] = "value"

    def __init__(self, field: str = "", count: Count = (0, 1), each: Optional[List["Draw"]] = None) -> None:
        self.field = field
        self.count = count
        self.each = each

    def _draw(self, root: Any, base: Path, rng: random.Random, log: List[Tuple[str, Any]]) -> Any:
        path, where = self._path(base)
        located = _target(root, path, where)
        if located is None:
            return root
        owner, name = located
        if _list_item(_annotation(owner, name)) is None:
            raise DrawSpecError(f"{where}: Repeat needs a list setting; it is {_describe(_annotation(owner, name))}")
        smallest, largest = self.count
        if smallest > largest:
            raise DrawSpecError(f"{where}: Repeat's count {self.count} runs backwards — write it smallest first")
        wanted = rng.randint(smallest, largest)
        parent: Path = path[:-1]
        made = 0
        for _ in range(wanted):
            holder = root
            for step in parent:
                holder = _child(holder, step, where)
            index = len(getattr(holder, name) or [])
            element: Path = parent + ((name, index),)
            if not self.each:
                grown, refusal = _attempt(root, element, _element(owner, name, where), where)
                if refusal is not None:
                    break  # the default element does not fit
                root = grown
            else:
                first, *others = self.each
                try:
                    grown = first._draw(root, element, rng, log)
                except DrawRefused:
                    break  # no room for another element
                if grown is root:
                    break  # the first draw was skipped: nothing placed the element
                for later in others:
                    grown = later._draw(grown, element, rng, log)
                root = grown
            made += 1
        log.append((where, f"{made} of {wanted}"))
        return root


# -- remembered answers ---------------------------------------------------------------------------------------------

#: How many answers a remembered method keeps, per method and process; the one asked about longest ago goes first.
REMEMBERED = 1024
#: Whether remembered methods answer from memory (``remembering(False)`` asks every time).
_REMEMBERING = [True]

_Method = TypeVar("_Method", bound=Callable[..., Any])


class _NoFingerprint(Exception):
    """A value no fingerprint describes exactly: the question is asked, never answered from memory."""


def _fingerprint(value: Any) -> Any:
    """``value`` as a hashable key that is equal for two values exactly when every setting in them is: a dataclass by
    its type and its fields, a list, tuple or dict by its items in order, an array by its type, shape and bytes, a
    number with its type (``True`` is not ``1``, ``-0.0`` is not ``0.0``). Anything else has no fingerprint."""
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return (type(value), value)
    if isinstance(value, float):
        return (type(value), float(value).hex())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (type(value), tuple(_fingerprint(getattr(value, f.name)) for f in dataclasses.fields(value)))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_fingerprint(item) for item in value))
    if isinstance(value, dict):
        return (dict, tuple((_fingerprint(k), _fingerprint(v)) for k, v in value.items()))
    if isinstance(value, np.ndarray):
        return (np.ndarray, value.dtype.str, value.shape, value.tobytes())
    raise _NoFingerprint(type(value).__name__)


def _own_fingerprint(obj: Any, ignore: Sequence[str]) -> Any:
    """``obj``'s fingerprint without the settings named in ``ignore`` (refused unless each is a dataclass field)."""
    if not ignore:
        return _fingerprint(obj)
    names = {f.name for f in dataclasses.fields(obj)} if dataclasses.is_dataclass(obj) else set()
    for name in ignore:
        if name not in names:
            raise TypeError(
                f"remembered: ignore names {name!r}, which is not a setting of {type(obj).__name__} — name a "
                "dataclass field"
            )
    kept = tuple(_fingerprint(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.name not in ignore)
    return (type(obj), kept)


def remembered(method: Optional[_Method] = None, *, ignore: Sequence[str] = ()) -> Any:
    """Decorate a method of a settings object so that it answers a question it has answered before from memory.

    The question is the object's settings — every dataclass field, exactly (see :func:`_fingerprint`) — and the
    method's arguments; the answer is what the method returned or the refusal it raised (a ``ValueError`` or
    ``TypeError``, raised again as a fresh copy with the same message). So the method must be a function of those
    alone: no clock, no file, no random state, no attribute outside the fields. Any other error is raised each time
    and never remembered; a setting no fingerprint describes asks every time. A returned value is shared by everyone
    who asks — return values nobody changes (tuples, read-only arrays).

    Args:
        method: The method (when used as a bare decorator).
        ignore: Settings the answer does not depend on, left out of the question — the method must never read them
            (a part of a check that does not look at a list the draws keep changing).

    At most :data:`REMEMBERED` answers are kept per method and process, the one asked about longest ago forgotten
    first. ``method.forget()`` forgets them all; :func:`remembering` switches remembering off.
    """

    def decorate(fn: _Method) -> _Method:
        answers: "OrderedDict[Any, Tuple[bool, Any]]" = OrderedDict()
        lock = threading.Lock()

        @functools.wraps(fn)
        def asked(self: Any, *args: Any, **kwargs: Any) -> Any:
            if not _REMEMBERING[0]:
                return fn(self, *args, **kwargs)
            try:
                question = (_own_fingerprint(self, ignore), _fingerprint(args), _fingerprint(sorted(kwargs.items())))
            except _NoFingerprint:
                return fn(self, *args, **kwargs)
            with lock:
                known = answers.get(question)
                if known is not None:
                    answers.move_to_end(question)
            if known is not None:
                refused, answer = known
                if refused:
                    raise copy.copy(answer)  # a fresh copy: no traceback of an earlier answer is kept or grown
                return answer
            try:
                answer = fn(self, *args, **kwargs)
            except (ValueError, TypeError) as error:
                try:
                    kept = copy.copy(error)  # without the traceback, which would keep the frames' arrays alive
                except Exception:  # noqa: BLE001 - an error that cannot be copied is simply not remembered
                    raise error from None
                _remember(answers, lock, question, (True, kept))
                raise
            _remember(answers, lock, question, (False, answer))
            return answer

        asked.forget = answers.clear  # type: ignore[attr-defined]
        return typing.cast(_Method, asked)

    return decorate if method is None else decorate(method)


def _remember(answers: "OrderedDict[Any, Tuple[bool, Any]]", lock: threading.Lock, question: Any, answer: Any) -> None:
    with lock:
        answers[question] = answer
        answers.move_to_end(question)
        while len(answers) > REMEMBERED:
            answers.popitem(last=False)


@contextlib.contextmanager
def remembering(enabled: bool) -> Iterator[None]:
    """Within the block, remembered methods answer from memory (``True``, the default) or ask every time (``False``:
    to measure, or to compare the answers both ways)."""
    before = _REMEMBERING[0]
    _REMEMBERING[0] = bool(enabled)
    try:
        yield
    finally:
        _REMEMBERING[0] = before


#: Any one draw — at the top of a list of draws or among a Repeat's ``each``.
Draw = Union[Choice, Uniform, Grid, Span, SampledDraw, Repeat]


def draw_settings(template: Any, draws: Optional[Sequence[Draw]], rng: random.Random) -> Drawn:
    """Run ``draws`` top to bottom over ``template`` (never changed) and return the drawn object with its log."""
    if template is None:
        raise DrawSpecError("draw_settings: there is no template to draw from — give the generator")
    log: List[Tuple[str, Any]] = []
    settings = template
    for index, draw in enumerate(draws or ()):
        if not isinstance(draw, _Draw):
            raise DrawSpecError(
                f"draws[{index}] is a {type(draw).__name__} — a draw is a Choice, Uniform, Grid, Span or Repeat "
                "(or a package's own SampledDraw)"
            )
        settings = draw._draw(settings, (), rng, log)
    return Drawn(settings, log)


__all__ = [
    "Choice",
    "Draw",
    "DrawRefused",
    "DrawSpecError",
    "Drawn",
    "ENUMERATION_LIMIT",
    "Grid",
    "Quantity",
    "Repeat",
    "SampledDraw",
    "Spacing",
    "Span",
    "TRIES",
    "Uniform",
    "draw_settings",
    "parse_quantity",
    "remembered",
    "remembering",
]
