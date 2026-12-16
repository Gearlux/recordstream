"""Algorithms: write what is computed as one typed method — the recordstream op is derived.

An algorithm is a class with its settings as fields and one method::

    class BackgroundLevel(Algorithm):
        '''Estimate an image's background level.

        Args:
            percentile: Percentile rank across the per-row medians.
        '''

        percentile: float = 25.0

        @returns("background")
        def compute(self, image: Image) -> float:
            per_row = np.median(np.asarray(image), axis=1)
            return float(np.percentile(per_row, self.percentile))

* a **setting** is an annotated field of the class — a keyword constructor argument, so config, a visual
  editor and a generated tool schema see it exactly as they see any other ``@configurable`` parameter (a
  ``ClassVar`` and a name starting with ``_`` are none);
* an **input** is an argument of ``compute``, read from the record when the algorithm runs as an op: the entry
  of the argument's name, else — for an item type or a number — the first entry of its type that no other
  argument takes (:func:`recordstream.matching.match_inputs`). An argument with a default is optional and
  taken by its name only;
* an **output** is what ``compute`` returns, named by :func:`returns`: ``@returns("background")`` over ``-> float``
  names one value, ``@returns("floor", "level")`` over ``-> Tuple[float, float]`` the values of a tuple, in order.
  Without the decorator a single value of an item type is named after its type (``-> Image`` writes ``image``); any
  other result must be named. An output named like an input is written back into the entry that input was read
  from; where that input is optional and the record has none, a ``None`` is written nowhere.

An input may take more than an item: ``image: Union[Image, np.ndarray, Any]`` is drawn as an ``Image``, found by its
type among the items and arrays of the record, and takes whatever is there under its own name (or the one ``keys``
gives).

The algorithm never sees a record. Reading the inputs out of one, checking their item type, running ``compute``
and writing the outputs back is done ONCE, here, for every algorithm. Everything a tool needs is DERIVED from the
class instead of written a second time: the constructor (and so ``to_pydantic``), its ``Args:`` block, the confluid
``@output`` sockets, the chain checker's ``consumes`` / ``produces`` and :func:`algorithm_spec`. What each slot IS
in words is read from the docstring of where it is declared: a setting's line in the class's ``Args:`` block, an
input's in ``compute``'s ``Args:``, an output's in ``compute``'s ``Returns:`` (a ``name: line`` entry per output, or
the block's text for a single one).

The class is marked :func:`typing.dataclass_transform`, so a type checker synthesises the constructor from the
fields and checks ``compute`` as the plain method it is. Rationale and the rejected alternatives:
``docs/architecture.md`` (the Algorithm record); usage: ``docs/algorithm.md``.
"""

import copy
import inspect
import numbers
import re
import types
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
    TypeVar,
    Union,
    dataclass_transform,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from confluid import output as confluid_output
from confluid import parse_param_docs

from recordstream.formats import Absent
from recordstream.items import NDArrayItem, Record, item_types
from recordstream.matching import ANY_TYPE, NUMBER, EntryMatch, Wanted, fits_type, match_inputs

#: The three kinds of slot — a closed set, so a tool can enumerate it.
SlotRole = Literal["param", "input", "output"]


@dataclass(frozen=True)
class AlgorithmSlot:
    """One slot of an :class:`Algorithm` — what :func:`algorithm_spec` reports.

    Args:
        name: The slot's name — the setting, the argument of ``compute`` or the result's key.
        role: Which kind of slot it is: ``param`` (a setting), ``input`` or ``output``.
        annotation: The declared type, as written (an ``Annotated`` range mark on a setting is kept).
        doc: Its line in the docstrings.
        required: A setting or input that has no default must be given.
        default: The default of a setting or an optional input (``None`` when there is none).
    """

    name: str
    role: SlotRole
    # ``Any``: the declared type is whatever the author wrote — an item class, a builtin, an
    # ``Annotated``/``Optional`` form — and is only read back, never type-checked against.
    annotation: Any = Any
    doc: str = ""
    required: bool = False
    default: Any = None


class AlgorithmSpec(NamedTuple):
    """An algorithm's interface, in declaration order (a base class's settings first)."""

    params: Tuple[AlgorithmSlot, ...]
    inputs: Tuple[AlgorithmSlot, ...]
    outputs: Tuple[AlgorithmSlot, ...]


_NOTHING = AlgorithmSpec((), (), ())


@dataclass_transform(kw_only_default=True)
class _DeclaresFields:
    """The type checker's anchor: its SUBCLASSES get a constructor synthesised from their fields.

    A separate class because a type checker collects fields only from classes DERIVED from the
    decorated one — the ``keys`` argument declared on :class:`Algorithm` below would otherwise be
    invisible to it, and every correct ``SomeAlgorithm(keys={...})`` would be reported as an error.
    """


class Algorithm(_DeclaresFields):
    """Base class: annotate the settings as fields, then write ``compute`` with its inputs and result typed.

    The rest is provided: the keyword constructor (one argument per setting, plus ``keys``), ``run(**inputs)`` for a
    standalone call that answers every output by name, ``__call__(record)`` for use as a recordstream op, one
    read-only ``@output`` property per output holding the last computed value, and the chain checker's ``consumes`` /
    ``produces``. Do not write ``__init__``; it is generated.
    """

    #: The node a graph's drawing makes of an algorithm (its category, ``op``, would say an op).
    node_kind: ClassVar[str] = "algorithm"
    #: A configuration naming a setting the class does not have is refused (confluid's ``strict_attrs``), never set
    #: aside with a warning: the step would go on, its inputs found by their type, and read another entry than meant.
    __confluid_strict_attrs__: ClassVar[bool] = True

    #: The settings, inherited ones included, and what ``compute`` takes and gives — set per subclass.
    __algorithm_spec__: ClassVar[AlgorithmSpec] = _NOTHING
    #: Whether ``compute`` answers its outputs as a tuple, one value per output, rather than as its one output.
    __algorithm_tuple__: ClassVar[bool] = False

    if TYPE_CHECKING:
        # What the generated constructor accepts on top of the settings, told to the type checker only: at runtime
        # ``keys`` is the generated constructor's own argument, so it never appears in :func:`algorithm_spec`.
        keys: Optional[Dict[str, str]] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "__init__" in vars(cls):
            raise TypeError(
                f"{cls.__name__}: an Algorithm's constructor is generated from its fields — write each setting as "
                "`name: type = default` in the class instead of writing __init__"
            )
        params, own = _settings(cls)
        inputs, outputs, several = _signature(cls)
        _refuse_clashes(cls.__name__, own, [slot.name for slot in params], inputs, outputs)
        cls.__algorithm_spec__ = AlgorithmSpec(params, inputs, outputs)
        cls.__algorithm_tuple__ = several
        for slot in outputs:
            setattr(cls, slot.name, _output_property(cls, slot))
        # Generate the constructor for the first algorithm class, and again only when a setting of its own
        # changes it: regenerating it otherwise would replace a parent's constructor that confluid's
        # ``@configurable`` has already wrapped with validation and capture (``functools.wraps`` copies
        # the marker onto that wrapper, so the check sees through it). A parent that is not ``@configurable`` has no
        # such wrapper, and confluid wraps only a class's own constructor: each child gets one of its own, or its
        # settings would go unvalidated (YAML reads ``1.0e6`` as text, and validation makes it the number).
        wrapped = hasattr(cls.__init__, "__wrapped__")
        if own or not wrapped or not getattr(cls.__init__, "__algorithm_generated__", False):
            setattr(cls, "__init__", _generated_init(cls, params))

    # -- standalone ----------------------------------------------------------------------------

    def run(self, **inputs: Any) -> Dict[str, Any]:
        """Compute from the given inputs and return every output by name — no record involved.

        The result is kept for the ``@output`` properties; the inputs are not.
        """
        name = type(self).__name__
        spec = algorithm_spec(self)
        declared = {slot.name: slot for slot in spec.inputs}
        unknown = sorted(set(inputs) - set(declared))
        if unknown:
            raise TypeError(f"{name}.run(): unknown input(s) {unknown}; inputs are {sorted(declared)}")
        missing = [slot.name for slot in spec.inputs if slot.required and slot.name not in inputs]
        if missing:
            raise TypeError(f"{name}.run(): missing input {missing[0]!r}")
        result = self.compute(**inputs)
        wanted = [slot.name for slot in spec.outputs]
        if not wanted:
            outputs: Dict[str, Any] = {}
        elif not type(self).__algorithm_tuple__:
            outputs = {wanted[0]: result}
        elif not isinstance(result, tuple) or len(result) != len(wanted):
            got = f"a tuple of {len(result)}" if isinstance(result, tuple) else f"a {type(result).__name__}"
            raise TypeError(
                f"{name}.compute() returned {got}; it must return a tuple of {len(wanted)}: {', '.join(wanted)}"
            )
        else:
            outputs = dict(zip(wanted, result))
        self._last_outputs = outputs
        return outputs

    # ``Any`` on both sides: an algorithm narrows this to its own inputs and its own result type.
    def compute(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the result from the inputs, reading the settings as ``self.<name>``."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement compute() — take each input as an argument, read the settings as "
            "self.<name> and return the result"
        )

    # -- as a recordstream op ------------------------------------------------------------------

    def __call__(self, record: Record) -> Record:
        """Read the inputs from ``record``, compute, and return the record with the outputs added."""
        spec = algorithm_spec(self)
        keys = self._keys(spec)

        def fits(slot: Wanted, entry: str, named: bool) -> bool:
            value = record[entry]
            if named and (value is None or slot.kind == NUMBER):
                # Under its own name a None is handed on (the algorithm knows what it means), and so is whatever
                # serves as a number (a 0-d array, a framework's scalar).
                return not isinstance(value, (str, *item_types()))
            return _is_of(annotations[slot.name], value, named)

        annotations = {slot.name: slot.annotation for slot in spec.inputs}
        # what a cheap reading marks ABSENT is an entry the full record does not hold: no input reads it
        there = [entry for entry, value in record.items() if not isinstance(value, Absent)]
        reads = match_inputs(_wanted(spec, keys), there, fits).reads
        for slot in spec.inputs:
            if slot.required and slot.name not in reads:
                held = {entry: record[entry] for entry in there}
                raise ValueError(_not_found(type(self).__name__, slot, keys, held))
            if slot.name in reads:
                _check_item(type(self).__name__, slot, reads[slot.name], record[reads[slot.name]])
        outputs = self.run(**{name: record[entry] for name, entry in reads.items()})
        entries = _written(spec, keys, reads)
        absent = {slot.name for slot in spec.inputs if slot.name not in reads}
        return {
            **record,
            **{entries[key]: value for key, value in outputs.items() if value is not None or key not in absent},
        }

    def _keys(self, spec: AlgorithmSpec) -> Dict[str, str]:
        """``keys`` as given, refused when it is no mapping or names no input or output."""
        name = type(self).__name__
        given = self.keys if self.keys is not None else {}
        if not isinstance(given, Mapping):
            raise ValueError(
                f"{name}: keys must map an input or output name to a record entry; got a value of type "
                f"{type(given).__name__}"
            )
        slots = sorted({slot.name for slot in spec.inputs + spec.outputs})
        unknown = sorted(set(given) - set(slots))
        if unknown:
            raise ValueError(f"{name}: keys names {unknown}, which are not inputs or outputs; those are {slots}")
        return {str(slot): str(entry) for slot, entry in given.items()}

    def match_entries(self, available: Mapping[str, str]) -> EntryMatch:
        """Which of the ``available`` entries (``{entry: type name}``, in record order) each input would read, and
        what is written — the same choice a record makes, from the types alone (what :func:`check_chain` and an
        editor drawing the wires ask)."""
        spec = algorithm_spec(self)
        keys = self._keys(spec)
        found = match_inputs(
            _wanted(spec, keys), list(available), lambda slot, entry, named: fits_type(available[entry], slot.kind)
        )
        entries = _written(spec, keys, found.reads)
        # an optional input that is not there has nothing to write back under its name
        absent = {slot.name for slot in spec.inputs if not slot.required and slot.name not in found.reads}
        return found._replace(
            writes={
                entries[slot.name]: _matched_kind(slot) or ANY_TYPE for slot in spec.outputs if slot.name not in absent
            }
        )

    @property
    def consumes(self) -> Dict[str, str]:
        """``{record entry: item type name}`` of the REQUIRED inputs, each under its own name or the one ``keys``
        gives it (:meth:`match_entries` says what an input reads where that entry is absent)."""
        spec = algorithm_spec(self)
        keys = self._keys(spec)
        return {keys.get(slot.name, slot.name): contract_type(slot.annotation) for slot in spec.inputs if slot.required}

    @property
    def produces(self) -> Dict[str, str]:
        """``{record entry: item type name}`` of the outputs — what a later op may rely on finding."""
        spec = algorithm_spec(self)
        entries = _written(spec, self._keys(spec), {})
        return {entries[slot.name]: contract_type(slot.annotation) for slot in spec.outputs}


#: Names a setting or an output may not take: everything public on the base class, plus the generated ``keys``.
_RESERVED = frozenset(key for key in dir(Algorithm) if not key.startswith("_")) | {"keys"}

#: The ``keys`` constructor argument every algorithm gets — its annotation and ``Args:`` line.
_KEYS_ANNOTATION = Optional[Dict[str, str]]
_KEYS_DOC = (
    "Record entry per input/output name. An input left out reads the entry of its own name, else the first of its "
    "type; an output left out writes the entry of its own name."
)


def algorithm_spec(algorithm: Union[type, Algorithm]) -> AlgorithmSpec:
    """The settings, inputs and outputs of an algorithm class (or instance), in declaration order."""
    cls = algorithm if isinstance(algorithm, type) else type(algorithm)
    spec: AlgorithmSpec = getattr(cls, "__algorithm_spec__", _NOTHING)
    return spec


_Compute = TypeVar("_Compute", bound=Callable[..., Any])


def returns(*names: str) -> Callable[[_Compute], _Compute]:
    """Name what ``compute`` gives: one name for one value, several for the values of a tuple, in order.

    Example::

        @returns("floor", "level")
        def compute(self, spectrogram: Spectrogram) -> Tuple[float, float]:
            ...
            return floor, floor + self.margin_db

    Each output's line is its ``name: line`` entry in ``compute``'s ``Returns:`` block (for one output, the block's
    text will do).
    """
    for name in names:
        if not isinstance(name, str) or not name.isidentifier():
            raise TypeError(f"@returns: each output name must be an identifier, not {name!r}")
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise TypeError(f"@returns: the output name(s) {twice} are given twice")
    if not names:
        raise TypeError("@returns: name at least one output")

    def mark(compute: _Compute) -> _Compute:
        setattr(compute, "__returns__", tuple(names))
        return compute

    return mark


# ------------------------------------------------------------------------------------------------
# reading a class
# ------------------------------------------------------------------------------------------------


def _settings(cls: type) -> Tuple[Tuple[AlgorithmSlot, ...], List[str]]:
    """Every setting of ``cls`` (a base class's first) and the names ``cls`` itself declares or gives a new default."""
    slots: Dict[str, AlgorithmSlot] = {}
    for base in reversed(cls.__mro__[1:]):
        for slot in vars(base).get("__algorithm_spec__", _NOTHING).params:
            slots[slot.name] = slot
    hints = _class_hints(cls)
    docs = _entries(vars(cls).get("__doc__"), "Args")
    own: List[str] = []
    for name in inspect.get_annotations(cls):
        annotation = hints.get(name, Any)
        if name.startswith("_") or _is_classvar(annotation):
            continue
        given = name in vars(cls)
        slots[name] = AlgorithmSlot(
            name, "param", annotation, docs.get(name, ""), not given, vars(cls)[name] if given else None
        )
        own.append(name)
    for name, slot in slots.items():
        # ``percentile = 30.0`` in a subclass, without the annotation: the inherited setting's new default.
        if name not in own and name in vars(cls) and not hasattr(type(vars(cls)[name]), "__get__"):
            slots[name] = AlgorithmSlot(
                name, "param", slot.annotation, docs.get(name, slot.doc), False, vars(cls)[name]
            )
            own.append(name)
    return tuple(slots.values()), own


def _signature(cls: type) -> Tuple[Tuple[AlgorithmSlot, ...], Tuple[AlgorithmSlot, ...], bool]:
    """What ``cls.compute`` takes and gives, and whether it answers its outputs as a tuple (one value per output)."""
    compute: Callable[..., Any] = getattr(cls, "compute")
    if compute is Algorithm.compute:
        return (), (), False
    owner = cls.__name__
    try:
        hints = get_type_hints(compute, include_extras=True)
    except NameError:  # a forward reference to a name local to a function: the annotations as written
        hints = dict(compute.__annotations__)
    takes: Dict[str, str] = {}
    result = ""
    for base in reversed(cls.__mro__):  # an overriding compute documents only what it adds
        text = getattr(vars(base).get("compute"), "__doc__", None)
        if base is not Algorithm and text:
            takes.update(_entries(text, "Args"))
            result = _section(text, "Returns") if _section(text, "Returns").strip() else result
    inputs: List[AlgorithmSlot] = []
    for parameter in list(inspect.signature(compute).parameters.values())[1:]:
        name = parameter.name
        if parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            raise TypeError(f"{owner}.compute(): write each input as an argument of its own, not {parameter}")
        if name not in hints:
            raise TypeError(f"{owner}.compute(): say the type of the input {name!r} ({name}: Image)")
        required = parameter.default is inspect.Parameter.empty
        default = None if required else parameter.default
        inputs.append(AlgorithmSlot(name, "input", hints[name], takes.get(name, ""), required, default))
    names: Tuple[str, ...] = getattr(compute, "__returns__", ())
    if "return" not in hints:
        raise TypeError(f'{owner}.compute(): say what it returns (-> Image, or name it: @returns("level") -> float)')
    returned = hints["return"]
    if returned is None or returned is type(None):
        if names:
            raise TypeError(f"{owner}.compute(): @returns names {', '.join(names)}, but compute returns None")
        return tuple(inputs), (), False
    if not names and ((get_origin(returned) or returned) in _MAPPINGS or is_typeddict(returned)):
        raise TypeError(
            f"{owner}.compute(): the result type {_type_label(returned)} names no outputs — name each output with "
            "@returns(...) and return their values as a tuple"
        )
    docs = _parsed(result) if len(names) > 1 else {}
    if len(names) > 1:
        members = get_args(returned) if get_origin(returned) in (tuple, Tuple) else ()
        if not members or members[-1] is Ellipsis or len(members) != len(names):
            raise TypeError(
                f"{owner}.compute(): @returns names {len(names)} outputs ({', '.join(names)}), so it returns "
                f"Tuple[...] of {len(names)} types, one per name, not {_type_label(returned)}"
            )
        outputs = tuple(
            AlgorithmSlot(name, "output", annotation, docs.get(name, "")) for name, annotation in zip(names, members)
        )
        return tuple(inputs), outputs, True
    if get_origin(returned) in (tuple, Tuple) and not names:
        raise TypeError(
            f'{owner}.compute(): a tuple result names no outputs — name each value: @returns("first", "second")'
        )
    if names:
        name = names[0]
    else:
        item = item_class(returned)
        if item is None:
            raise TypeError(
                f"{owner}.compute(): a result of type {_type_label(returned)} needs a name — write "
                f'@returns("<name>") above compute'
            )
        name = _snake(item)
    doc = _parsed(result).get(name) or " ".join(result.split())
    return tuple(inputs), (AlgorithmSlot(name, "output", returned, doc),), False


#: A result of one of these types is a mapping whose keys nothing declares.
_MAPPINGS = (dict, Dict, Mapping, get_origin(Mapping[str, Any]))


def _refuse_clashes(
    owner: str,
    own: List[str],
    params: List[str],
    inputs: Tuple[AlgorithmSlot, ...],
    outputs: Tuple[AlgorithmSlot, ...],
) -> None:
    """Refuse a name that would mean two things on one algorithm."""
    taken = sorted({*own, *(slot.name for slot in outputs)} & _RESERVED)
    if taken:
        raise TypeError(f"{owner}: the name(s) {taken} are taken by Algorithm itself; rename the setting or output")
    twice = sorted(set(params) & {slot.name for slot in inputs + outputs})
    if twice:
        raise TypeError(f"{owner}: {twice} name both a setting and an input or output of compute(); rename one")


def _class_hints(cls: type) -> Dict[str, Any]:
    """The class's annotations, resolved (``Annotated`` range marks kept)."""
    try:
        return get_type_hints(cls, include_extras=True)
    except NameError:
        # A forward reference that cannot be resolved (a class local to a function under postponed
        # evaluation): fall back to the annotations as written rather than refusing the class.
        merged: Dict[str, Any] = {}
        for klass in reversed(cls.__mro__):
            merged.update(inspect.get_annotations(klass))
        return merged


def _is_classvar(annotation: Any) -> bool:
    if isinstance(annotation, str):  # as written: what it names could not be resolved
        return annotation.startswith(("ClassVar", "typing.ClassVar"))
    return annotation is ClassVar or get_origin(annotation) is ClassVar


def _section(text: Optional[str], title: str) -> str:
    """The body of a docstring's ``Args:`` / ``Returns:`` block — the last block of that title, up to the next."""
    blocks = re.split(
        r"^[ \t]*(Args|Attributes|Returns|Raises|Yields|Examples?|Notes?):{1,2}[ \t]*$", text or "", flags=re.M
    )
    found = [body for name, body in zip(blocks[1::2], blocks[2::2]) if name == title]
    return found[-1] if found else ""


def _entries(text: Optional[str], title: str) -> Dict[str, str]:
    """``{name: its line}`` of a docstring's block, read by the parser every ``Args:`` block is read by."""
    return _parsed(_section(text, title))


def _parsed(body: str) -> Dict[str, str]:
    """``{name: its line}`` of a block's body."""

    def documented() -> None: ...

    documented.__doc__ = f"Args:\n{body}"
    return parse_param_docs(documented) if body.strip() else {}


def _snake(cls: type) -> str:
    """``BigImage`` -> ``big_image``."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", cls.__name__).lower()


# ------------------------------------------------------------------------------------------------
# which entry an input reads
# ------------------------------------------------------------------------------------------------


def _wanted(spec: AlgorithmSpec, keys: Mapping[str, str]) -> List[Wanted]:
    return [
        Wanted(slot.name, _matched_kind(slot), slot.required, keys.get(slot.name, ""), contract_type(slot.annotation))
        for slot in spec.inputs
    ]


def _written(spec: AlgorithmSpec, keys: Mapping[str, str], reads: Mapping[str, str]) -> Dict[str, str]:
    """``{output: record entry}``: the entry ``keys`` names, else the one the input of that name was read from, else
    the output's own name."""
    return {slot.name: keys.get(slot.name, reads.get(slot.name, slot.name)) for slot in spec.outputs}


def _matched_kind(slot: AlgorithmSlot) -> str:
    """What a slot's type lets an entry be found by: the item type's name, ``NUMBER``, or blank for any other type (a
    text or a list says nothing about which one is meant)."""
    item = item_class(slot.annotation)
    if item is not None:
        return contract_type(slot.annotation)
    return NUMBER if _number_class(slot.annotation) is not None else ""


def _number_class(annotation: Any) -> Optional[type]:
    """The numbers an annotation admits (``float`` admits whole ones), or ``None`` when it is no number."""
    candidate = _unwrapped(annotation)
    if candidate is int:
        return numbers.Integral
    if candidate is float:
        return numbers.Real
    known = isinstance(candidate, type) and candidate is not bool and candidate is not object
    return candidate if known and candidate in (numbers.Number, numbers.Real, numbers.Integral) else None


def _is_of(annotation: Any, value: Any, named: bool = False) -> bool:
    """Whether a record's value is of an input's type, as far as an input is found by it — ``named``: as far as the
    entry of its own name may hold it (``Any`` beside an item type takes anything there)."""
    if item_class(annotation) is not None:
        members = _members(annotation)
        return (named and Any in members) or isinstance(
            value, tuple(one for one in members if isinstance(one, type) and one is not Any)
        )
    number = _number_class(annotation)
    return number is None or (isinstance(value, number) and not isinstance(value, bool))


def _check_item(owner: str, slot: AlgorithmSlot, entry: str, value: Any) -> None:
    """Refuse an entry taken by its name whose value is another type than the input's item type."""
    wanted = item_class(slot.annotation)
    if wanted is not None and value is not None and not _is_of(slot.annotation, value, named=True):
        raise ValueError(
            f"{owner}: the input {slot.name!r} must be of type {wanted.__name__}, but the record entry "
            f"{entry!r} is of type {type(value).__name__}"
        )


def _not_found(owner: str, slot: AlgorithmSlot, keys: Mapping[str, str], record: Record) -> str:
    """Why a record cannot feed an input, in words."""
    label = _type_label(slot.annotation)
    has = f"(it has: {', '.join(map(str, record)) or 'nothing'})"
    if slot.name in keys:
        return (
            f"{owner} needs the input {slot.name!r} ({label}) from the record entry {keys[slot.name]!r}, which this "
            f"record does not carry {has}"
        )
    hint = f" — if it is stored under another name, set keys: {{{slot.name}: <entry>}}"
    if slot.name in record:
        return (
            f"{owner}: the input {slot.name!r} must be of type {label}, but the record entry {slot.name!r} is of type "
            f"{type(record[slot.name]).__name__}, and no other entry is of that type {has}"
        )
    other = f", nor another entry of type {label}" if _matched_kind(slot) else ""
    return (
        f"{owner} needs the input {slot.name!r} ({label}) from the record entry {slot.name!r}, which this record does "
        f"not carry{other} {has}{hint}"
    )


# ------------------------------------------------------------------------------------------------
# what is generated
# ------------------------------------------------------------------------------------------------


def _generated_init(cls: type, params: Tuple[AlgorithmSlot, ...]) -> Any:
    """The keyword-only constructor: one argument per setting, plus ``keys``.

    It carries a real ``__signature__``, ``__annotations__`` and an ``Args:`` docstring, because that
    is what ``inspect.signature`` / ``to_pydantic`` / ``parse_param_docs`` read — so confluid, a
    visual editor and a generated tool schema see an ordinary constructor.
    """
    allowed = {slot.name for slot in params} | {"keys"}

    def __init__(self: Algorithm, **kwargs: Any) -> None:
        owner = type(self).__name__
        unknown = sorted(set(kwargs) - allowed)
        if unknown:
            raise TypeError(f"{owner}() got unknown parameter(s) {unknown}")
        for slot in params:
            if slot.name in kwargs:
                value = kwargs[slot.name]
            elif slot.required:
                raise TypeError(f"{owner}() missing parameter {slot.name!r}")
            else:
                value = copy.deepcopy(slot.default)  # a list default is never shared between instances
            setattr(self, slot.name, value)
        self.keys = kwargs.get("keys")
        self._last_outputs = {}

    kw = inspect.Parameter.KEYWORD_ONLY
    signature = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    annotations: Dict[str, Any] = {}
    for slot in params:
        default = inspect.Parameter.empty if slot.required else slot.default
        signature.append(inspect.Parameter(slot.name, kw, default=default, annotation=slot.annotation))
        annotations[slot.name] = slot.annotation
    signature.append(inspect.Parameter("keys", kw, default=None, annotation=_KEYS_ANNOTATION))
    annotations["keys"] = _KEYS_ANNOTATION
    annotations["return"] = None
    documented = [slot for slot in params if slot.doc]  # an empty entry would swallow the next one
    setattr(__init__, "__signature__", inspect.Signature(signature))
    __init__.__annotations__ = annotations
    __init__.__doc__ = (
        "Args:\n" + "".join(f"    {slot.name}: {slot.doc}\n" for slot in documented) + (f"    keys: {_KEYS_DOC}\n")
    )
    __init__.__qualname__ = f"{cls.__qualname__}.__init__"
    __init__.__module__ = cls.__module__
    setattr(__init__, "__algorithm_generated__", True)
    return __init__


def _output_property(cls: type, slot: AlgorithmSlot) -> property:
    """A read-only confluid ``@output`` property: the value the last run computed (``None`` before).

    Read-only on purpose: confluid treats a SETTABLE property as a configuration knob, and an output
    is never configured — which is also why ``compute`` returns its outputs instead of assigning them.
    """
    key = slot.name

    def getter(self: Algorithm) -> Any:
        return vars(self).get("_last_outputs", {}).get(key)

    getter.__name__ = key
    getter.__qualname__ = f"{cls.__qualname__}.{key}"
    getter.__doc__ = slot.doc or f"The last computed {key!r}."
    getter.__annotations__ = {"return": _unwrapped(slot.annotation)}  # a socket is named after the type alone
    return property(confluid_output(getter))


def _unwrapped(annotation: Any) -> Any:
    """``Annotated[X, ...]`` -> ``X``; ``Optional[X]`` -> ``X``; anything else unchanged."""
    if hasattr(annotation, "__metadata__"):
        annotation = annotation.__origin__
    if get_origin(annotation) in (Union, types.UnionType):
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(members) == 1:
            return _unwrapped(members[0])
    return annotation


def item_class(annotation: Any) -> Optional[type]:
    """The registered item class an input is declared as (the first of a ``Union``), or ``None`` for any other type.

    Only item types are checked on the way in: a ``float`` input legitimately receives a numpy
    ``float32`` from a record, and refusing it would make every numeric input brittle.
    """
    items = [
        one
        for one in _members(annotation)
        if isinstance(one, type) and one is not Any and issubclass(one, (NDArrayItem, *item_types()))
    ]
    return items[0] if items else None


def _members(annotation: Any) -> Tuple[Any, ...]:
    """The types an annotation admits: those of a ``Union`` without its ``None``, else the one it is."""
    candidate = _unwrapped(annotation)
    if get_origin(candidate) in (Union, types.UnionType):
        return tuple(_unwrapped(arg) for arg in get_args(candidate) if arg is not type(None))
    return (candidate,)


def contract_type(annotation: Any) -> str:
    """The chain checker's vocabulary: the registered item type name, else ``ANY_TYPE``."""
    candidate = item_class(annotation)
    if candidate is None:
        return ANY_TYPE
    registered = (*item_types(), NDArrayItem)  # the base every array item shares, registered or not
    return next(klass.__name__ for klass in candidate.__mro__ if klass in registered)


def takes_anything(annotation: Any) -> bool:
    """Whether an input so declared takes whatever the entry of its own name (or of the one ``keys`` gives it) holds:
    ``Union[NDArrayItem, Any]`` is found by the item type, and reads a ``Label`` around a picture where it is named."""
    return Any in _members(annotation)


def _type_label(annotation: Any) -> str:
    """A type in a message; ``Any`` beside another type is left out, the other is what is meant."""
    members = _members(annotation)
    told = [one for one in members if one is not Any] or list(members)
    return " or ".join(one.__name__ if isinstance(one, type) else str(one) for one in told)
