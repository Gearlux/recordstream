"""Describing a record — what each entry holds, and what a viewer needs to draw it.

A record is a plain dict of typed values, and a value's type is its class. That says an entry is an ``Image`` or a
``Boxes``; it does not say how large the picture is, which way its planes run, which classes a label names, or
which picture a set of boxes is stated on. Every viewer needs those answers, and each one written on its own
answers a little differently. :func:`describe_record` gives them once, per entry, as a :class:`Field`:

* **the raster** — the ``(H, W)`` of the picture drawn of the value, when it has one: an array of numbers with two
  dimensions, or three holding its planes (:func:`raster_size`, :func:`raster_of`);
* **the classes** the value carries (a ``Label``'s, a ``Boxes``', a ``Mask``'s);
* **the frame** of a set of boxes — the picture it lies on — and the canvas its boxes are stated in.

Three rules live here and nowhere else:

1. **Planes first or last.** An ``Image`` that declares ``CHW`` is read planes first. Every other array of three
   dimensions is read as the one renderer reads it (``recordstream.ops.image.value_to_image``): planes first when
   it leads with 1, 3 or 4 and does not end with them, else planes last.
2. **The record's pictures.** Its default picture — the entry named (``image``), else its first ``Image`` — then
   every other ``Image``, in the record's order.
3. **Where a set of boxes lies.** A set stating a ``canvas`` lies on the first picture of that size; one stating
   the size of no picture lies on the default picture, stretched over it; one stating none lies on the default
   picture, pixel for pixel. A mask of class ids lies the same way, its own size its canvas.

Describing reads no pixel: every answer comes from a shape, a type or an attribute.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from recordstream._compat import is_torch_tensor
from recordstream.exceptions import RecordstreamError
from recordstream.items import Boxes, Image, Mask, Record, is_item, item_type_names
from recordstream.ops.image import normalize_to_uint8
from recordstream.projection import class_names
from recordstream.uri import MAX_WRAPPER_DEPTH, dataset_uri

#: The entry holding a record's default picture, unless a caller names another.
DEFAULT_PICTURE = "image"

#: The plane counts an array read by its shape alone leads with to be read planes first — the one renderer's rule
#: (``recordstream.ops.image._render_rgb``), stated here for the shape and held to the renderer's pixels by
#: ``tests/test_describe.py`` and ``tests/test_views.py``.
_PLANES = (1, 3, 4)


@dataclass(frozen=True)
class Field:
    """One entry of a record, described.

    Attributes:
        type: The value's class name — an item type's (``Image``, ``Boxes``, ``Label``), else the Python type's
            (``ndarray``, ``str``). A class that is no item but is named like one is given with its module.
        shape: An array's shape as stored.
        dtype: An array's element type (``uint8``, ``float32``).
        layout: ``HWC`` or ``CHW`` for an ``Image`` of three dimensions.
        raster: The ``(H, W)`` of the picture drawn of the value; ``None`` for a value that has none.
        classes: The class names the value carries.
        frame: For a set of boxes and a mask of class ids: the entry of the picture it lies on.
        canvas: For a set of boxes: the ``(H, W)`` its boxes are stated in; for such a mask: its own size.
    """

    type: str
    shape: Optional[Tuple[int, ...]] = None
    dtype: Optional[str] = None
    layout: Optional[str] = None
    raster: Optional[Tuple[int, int]] = None
    classes: Optional[List[Any]] = None  # class names are text for most sets, any hashable for some
    frame: Optional[str] = None
    canvas: Optional[Tuple[int, int]] = None


def _planes_lead(sides: Tuple[int, ...]) -> bool:
    """Whether an array of these three sides, read by its shape alone, holds its planes first (rule 1)."""
    return sides[0] in _PLANES and sides[2] not in _PLANES


def raster_size(shape: Tuple[int, ...], *, planes_first: bool = False) -> Optional[Tuple[int, int]]:
    """The ``(H, W)`` of the picture drawn of an array of ``shape`` — ``None`` for a shape that is no raster.

    Args:
        shape: The array's shape as stored.
        planes_first: The array DECLARES its planes first (an ``Image`` saying ``CHW``); otherwise its shape decides.
    """
    if 0 in shape:
        return None
    declared = planes_first and len(shape) == 3
    if declared:
        shape = (shape[1], shape[2], shape[0])
    sides = tuple(int(side) for side in shape if side != 1)
    if len(sides) == 2:
        return sides[0], sides[1]
    if len(sides) == 3:
        return (sides[1], sides[2]) if not declared and _planes_lead(sides) else (sides[0], sides[1])
    return None


def _numbers(dtype: np.dtype) -> bool:
    """Whether an array of ``dtype`` can be drawn: yes/no cells or real numbers."""
    return bool(dtype == np.bool_ or (np.issubdtype(dtype, np.number) and not np.issubdtype(dtype, np.complexfloating)))


def _array_form(value: Any) -> Optional[Tuple[Tuple[int, ...], Optional[np.dtype]]]:  # any record value
    """The shape and element type of an array-like value, without reading it; ``None`` for anything else. The
    element type is ``None`` for one numpy has no name for."""
    if isinstance(value, np.ndarray):
        return tuple(value.shape), value.dtype
    if is_torch_tensor(value):
        try:
            dtype: Optional[np.dtype] = np.dtype(str(value.dtype).rpartition(".")[2])
        except TypeError:
            dtype = None
        return tuple(int(side) for side in value.shape), dtype
    if hasattr(value, "convert") and hasattr(value, "size"):  # a PIL picture, drawn as RGB; its size is (W, H)
        width, height = value.size
        return (int(height), int(width), 3), np.dtype(np.uint8)
    return None


def _declares_planes_first(value: Any, shape: Tuple[int, ...]) -> bool:  # any record value
    return isinstance(value, Image) and len(shape) == 3 and getattr(value, "layout", "HWC") == "CHW"


def raster_of(value: Any) -> Optional[np.ndarray]:  # any record value
    """The array a picture of ``value`` is drawn from: one ``(H, W)`` plane, or ``(H, W, 3)`` uint8 colour —
    ``None`` for a value that has no raster.

    The steps are the one renderer's, in its order, up to the colouring: a PIL picture as RGB, a tensor as its
    array, sides of one cell dropped, yes/no cells as 0 and 255, the planes put last (rule 1) and brought to three
    (four and more: the first three; two: the first, three times), and colour that is not uint8 stretched over its
    own range. A plane is left as it is — colouring it is the caller's second step.
    """
    form = _array_form(value)
    if form is None or form[1] is None or not _numbers(form[1]) or 0 in form[0]:
        return None
    declared = _declares_planes_first(value, form[0])
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
    elif is_torch_tensor(value):
        array = value.detach().cpu().numpy()
    else:
        array = np.array(value.convert("RGB"))
    if declared:
        array = np.transpose(array, (1, 2, 0))
    array = np.squeeze(array)
    if array.dtype == np.bool_:
        array = array.astype(np.uint8) * 255
    if array.ndim == 2:
        return array
    if array.ndim != 3:
        return None
    if not declared and _planes_lead(array.shape):
        array = np.transpose(array, (1, 2, 0))
    planes = array.shape[2]
    if planes >= 4:
        array = array[..., :3]
    elif planes != 3:
        array = np.repeat(array[..., :1], 3, axis=2)
    return array if array.dtype == np.uint8 else normalize_to_uint8(array)


def _type_name(value: Any) -> str:  # any record value
    """The value's class name; with its module for a class that is no item but is named like one (PIL's ``Image``)."""
    cls = type(value)
    if not is_item(value) and cls.__name__ in item_type_names():
        return f"{cls.__module__}.{cls.__name__}"
    return cls.__name__


def _canvas(boxes: Boxes) -> Optional[Tuple[int, int]]:
    """The ``(H, W)`` a set of boxes states — ``None`` for one stating none, or none of two positive sizes."""
    try:
        height, width = (int(side) for side in boxes.canvas)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None
    return (height, width) if height > 0 and width > 0 else None


def _own(value: Any) -> Field:  # any record value
    """``value`` described by itself: everything but a set of boxes' frame, which the record's pictures decide."""
    classes = getattr(value, "classes", None) if is_item(value) else None
    named = None if classes is None else list(classes)
    if isinstance(value, Boxes):
        return Field(type=_type_name(value), classes=named, canvas=_canvas(value))
    form = _array_form(value)
    if form is None:
        return Field(type=_type_name(value), classes=named)
    shape, dtype = form
    declared = _declares_planes_first(value, shape)
    drawable = dtype is not None and _numbers(dtype)
    return Field(
        type=_type_name(value),
        shape=shape,
        dtype=None if dtype is None else dtype.name,
        layout=getattr(value, "layout", None) if isinstance(value, Image) and len(shape) == 3 else None,
        raster=raster_size(shape, planes_first=declared) if drawable else None,
        classes=named,
    )


def _pictures(record: Record, fields: Dict[str, Field], picture: str) -> List[str]:
    """The record's pictures (rule 2): the default one first, then every other ``Image``, in the record's order."""
    images = [key for key, value in record.items() if isinstance(value, Image) and fields[key].raster is not None]
    if picture in fields and fields[picture].raster is not None:
        return [picture] + [key for key in images if key != picture]
    return images


def default_picture(record: Record, picture: str = DEFAULT_PICTURE) -> Optional[str]:
    """The entry holding the record's default picture: ``picture`` when the record holds it and it has a raster,
    else the record's first ``Image`` — ``None`` for a record without a picture.

    Args:
        record: The record.
        picture: The entry a record's default picture is expected under.
    """
    pictures = _pictures(record, {key: _own(value) for key, value in record.items()}, picture)
    return pictures[0] if pictures else None


def describe_record(record: Record, *, picture: str = DEFAULT_PICTURE) -> Dict[str, Field]:
    """Every entry of ``record`` described, in the record's order.

    Args:
        record: The record.
        picture: The entry holding the record's default picture — where a set of boxes stating no picture's size
            lies. A record without it takes its first ``Image``.

    Example::

        fields = describe_record(record)
        fields["image"].raster                             # (480, 640)
        fields["boxes"].frame, fields["boxes"].canvas      # ("image", (480, 640))
    """
    fields = {key: _own(value) for key, value in record.items()}
    pictures = _pictures(record, fields, picture)
    for key, value in record.items():
        if not isinstance(value, Boxes) or not pictures:
            continue
        stated = fields[key].canvas
        if stated is None:  # rule 3: no canvas — the default picture, pixel for pixel
            fields[key] = replace(fields[key], frame=pictures[0], canvas=fields[pictures[0]].raster)
            continue
        lying_on = next((name for name in pictures if fields[name].raster == stated), pictures[0])
        fields[key] = replace(fields[key], frame=lying_on)
    for key, value in record.items():
        if not pictures or key in pictures or not _class_ids(value, fields[key]):
            continue
        own = fields[key].raster  # a mask states its cells in its own grid
        lying_on = next((name for name in pictures if fields[name].raster == own), pictures[0])
        fields[key] = replace(fields[key], frame=lying_on, canvas=own)
    return fields


def _class_ids(value: Any, described: Field) -> bool:  # any record value
    """Whether ``value`` is a mask laid over a picture: ONE plane of class ids — whole numbers or yes/no cells."""
    return (
        isinstance(value, Mask)
        and described.shape is not None
        and len(described.shape) == 2
        and described.raster is not None
        and np.dtype(described.dtype or "O").kind in "iub"
    )


class DescribeError(RecordstreamError, TypeError):
    """What was handed to :func:`describe` is no dataset it can describe; the message says what to hand it."""


@dataclass(frozen=True)
class DatasetSpec:
    """What a dataset holds.

    Attributes:
        identity: The dataset's canonical URI (:func:`recordstream.dataset_uri`); ``None`` for one that names none.
        length: How many records it gives; ``None`` for one that can only be walked.
        fields: Its entries, described from its FIRST record (:func:`describe_record`). An entry the contract of
            its graph declares with a type, and that record lacks, follows as its type alone. A dataset without
            records answers what its source declares (``produces``), as types alone.
        class_names: The class names it carries — the stream's own, else those of the source it reads.
    """

    identity: Optional[str]
    length: Optional[int]
    fields: Dict[str, Field]
    class_names: Optional[List[str]]


def _length(source: Any) -> Optional[int]:  # any source
    """How many records ``source`` gives; ``None`` for one that has no length (it can only be walked)."""
    try:
        return len(source)
    except TypeError:
        return None


def _first_record(source: Any, length: Optional[int]) -> Any:  # any source; a record, or what the source gives
    """The first record ``source`` gives, read once — by its index where it has one, else by walking to it;
    ``None`` for a source without records."""
    if length == 0:
        return None
    if length is not None and callable(getattr(source, "__getitem__", None)):
        try:
            record = source[0]
        except (TypeError, NotImplementedError):  # a pipeline that can only be walked says so here
            record = None
        if record is not None:
            return record
    return next(iter(source), None)


def _declared(source: Any) -> Dict[str, Field]:  # any source
    """What ``source`` says its records carry (``produces``), as types alone; nothing for one that declares none."""
    declared = getattr(source, "produces", None)
    if isinstance(declared, Mapping):
        return {str(key): Field(type=str(kind)) for key, kind in declared.items()}
    if isinstance(declared, (tuple, list)):
        return {str(key): Field(type="*") for key in declared}
    return {}


def _contract_entries(source: Any) -> Dict[str, Field]:  # any source
    """The record entries the contract of the graph that delivered ``source`` declares with a type, as types
    alone — read off the step :meth:`~recordstream.ops.contract.GraphContract.stream` hands them to; nothing for a
    source no contract delivered. The contract speaks of the records as they leave the graph, after every op."""
    from recordstream.ops.contract import ANY_TYPE, WiredEntries  # ops.contract imports the engine; keep it lazy

    declared: Dict[str, Field] = {}
    for op in getattr(source, "ops", None) or ():
        if isinstance(op, WiredEntries):
            declared.update({entry: Field(type=kind) for entry, kind in op.fields.items() if kind != ANY_TYPE})
    return declared


def _chain(source: Any) -> List[Any]:  # a source and every source it wraps
    """``source`` and what it reads through ``.source``, outermost first."""
    chain: List[Any] = []
    current = source
    while current is not None and len(chain) < MAX_WRAPPER_DEPTH and not any(current is seen for seen in chain):
        chain.append(current)
        current = getattr(current, "source", None)
    return chain


def describe(source: Any, *, picture: str = DEFAULT_PICTURE) -> DatasetSpec:  # any source, view, stream or marker
    """What the dataset ``source`` gives: which dataset it is, how many records, and what each holds.

    ONE record is read — the first — and described (:func:`describe_record`); the rest comes from what the source
    already says of itself. A stream is described as its ops leave its records. A source still deferred in a config
    is built first, as the other free functions build it.

    The first record may lack an entry the others carry (a picture not labelled yet). A graph says so in its
    contract (``optional_records: {target: Boxes}``), and the stream that contract delivers is described with it: an
    entry declared with a type and absent from the first record is listed as that type alone.

    Args:
        source: A source, a view of one, a stream or a list of records. An iterator is refused: reading it would
            lose the record read.
        picture: The entry holding a record's default picture (:func:`describe_record`).

    Example::

        spec = describe(stream)
        spec.identity, spec.length                  # ('hf://datasets/ylecun/mnist?split=test', 10000)
        spec.fields["image"].raster                 # (28, 28)
    """
    from confluid import Fluid, flow

    if isinstance(source, Fluid):
        source = flow(source)
    if isinstance(source, Iterator):
        raise DescribeError(
            "describe reads a dataset's first record, and an iterator would lose the record read — hand it the "
            "source (a stream, a view, a list of records), not iter(source)"
        )
    length = _length(source)
    record = _first_record(source, length)
    if record is None:
        fields = _declared(source)
    elif isinstance(record, Mapping):
        fields = describe_record(dict(record), picture=picture)
        for entry, declared in _contract_entries(source).items():
            fields.setdefault(entry, declared)
    else:
        raise DescribeError(
            f"the first record is a {type(record).__name__}, not a record (a dict of entries) — describe reads "
            "what a source or a stream of records gives"
        )
    return DatasetSpec(
        identity=dataset_uri(source), length=length, fields=fields, class_names=class_names(*_chain(source))
    )


def offered(
    category: str, asked: str, fields: Mapping[str, Field], refused: Callable[[str], Exception]
) -> Dict[str, List[type]]:
    """The classes each entry allows, of those registered under ``category`` so far: ``{entry: [class, …]}``, each
    class asked its classmethod ``asked`` (``draws``, ``reads``) of the entry's field, in the order of the classes'
    names; entries no class allows are left out.

    Args:
        category: The confluid category the classes are registered under (``view``, ``summary``).
        asked: The classmethod each class answers of a :class:`Field`.
        fields: A record's or a dataset's fields.
        refused: The error for a class registered under ``category`` that has no ``asked``, given its name.
    """
    from confluid.registry import get_registry

    registry = get_registry()
    classes: List[type] = []
    for name in sorted(registry.list_classes(category=category)):
        found = registry.get_class(name)
        if not isinstance(found, type) or not callable(getattr(found, asked, None)):
            raise refused(getattr(found, "__name__", name))
        classes.append(found)
    allowed: Dict[str, List[type]] = {}
    for entry, field in fields.items():
        allowing = [one for one in classes if getattr(one, asked)(field)]
        if allowing:
            allowed[entry] = allowing
    return allowed


__all__ = [
    "DEFAULT_PICTURE",
    "DatasetSpec",
    "DescribeError",
    "Field",
    "default_picture",
    "describe",
    "describe_record",
    "offered",
    "raster_of",
    "raster_size",
]
