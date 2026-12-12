"""The parts of a record — its boxes, its regions, the bursts of a region — each a record of its own, made by the graph
the type of their set names.

A record may hold a set of parts: a picture its boxes, a capture its regions, a region its bursts. Which records a
set's parts become is the business of the package that owns the set's TYPE, never of whoever shows them: the type
names a graph (``part_graph``) and the setting of that graph that takes the set's name (``part_graph_reads``), and
:func:`part_records` hands that graph ONE record and keeps the record it makes of each part. So a viewer, an MCP tool
and an app show a part without a rule of their own for what a box, a region or a burst is.

* **The graph belongs to the type.** ``part_graph`` is a path — beside the module that defines the attribute, or
  absolute — to a graph whose ``GraphContract`` delivers a ``Stream`` with no source of its own; it is loaded with
  ``{<part_graph_reads>: <the set's entry>}`` laid over it, so one graph serves every set of its type, whatever entry
  the set is under. recordstream's own ``Boxes`` names ``graphs/box.yaml``: each box's picture cut out
  (:class:`~recordstream.ops.image.CutBoxes`).
* **A part is found by its id.** The graph names each record it makes ``<record id>@<set>.<place>``
  (:func:`~recordstream.record_id.derive` with :func:`~recordstream.record_id.box_region`), and a part is kept under
  the place its id names — never by the order the graph made it in, which may leave parts out.
* **A part that fails, fails alone.** The graph runs in two steps: its ops up to and including the first that makes
  several records of one (an ``ExpandTransform``) make the parts' records, then the remaining ops run once per part.
  A part whose run fails there keeps its reason (:attr:`Parts.failed`); a failure before the parts have records is
  the graph's, on the record.
* **Any depth.** A part's record may hold a set of its own; its parts are made the same way, by the graph of THAT
  set's type. :func:`~recordstream.record_id.read_record` reads ``<id>@regions.2@bursts.0`` so, one level at a time.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from recordstream.exceptions import RecordstreamError
from recordstream.items import Record
from recordstream.record_id import RECORD_ID, split_box_region

#: The class attribute naming a set's part graph: a path beside the module defining it, or an absolute one.
PART_GRAPH = "part_graph"
#: The class attribute naming the setting of that graph that takes the set's entry.
PART_GRAPH_READS = "part_graph_reads"


class PartError(RecordstreamError, ValueError):
    """A set whose parts cannot be made: an entry the record does not hold, a type naming no graph, a graph that is
    no part graph, a record without its id."""


class Parts(NamedTuple):
    """The records a part graph made of one set: by the place each names, and the reason of each that failed."""

    records: Dict[int, Record]
    failed: Dict[int, str]


def _defining(kind: type, attribute: str) -> Optional[type]:
    """The class of ``kind``'s MRO whose own body sets ``attribute`` — ``kind`` itself or the nearest parent that
    does; ``None`` where none does."""
    return next((cls for cls in kind.__mro__ if attribute in vars(cls)), None)


def _beside(owner: type, named: str) -> Optional[Path]:
    """The file ``named`` names: as it is when absolute, else beside the module of ``owner`` (the class that sets the
    attribute naming it, :func:`_defining`) — ``None`` for a relative path of a module that has no file."""
    path = Path(named)
    if path.is_absolute():
        return path
    where = getattr(sys.modules.get(owner.__module__), "__file__", None)
    return Path(where).parent / path if where else None


def part_graph(value: Any) -> Optional[Path]:
    """The graph that makes the parts of the set ``value`` — read off its type's ``part_graph`` — or ``None`` for a
    type that names none.

    A relative path is read beside the module of the class that sets the attribute, so a package's graph ships with
    the package that owns the type.

    Args:
        value: A set of parts (a ``Boxes``, a domain's own set), as a record holds it: its own type is asked.
    """
    owner = _defining(type(value), PART_GRAPH)
    named = vars(owner)[PART_GRAPH] if owner is not None else ""
    if owner is None or not named:
        return None
    return _beside(owner, str(named))


def _chain(document: Any, graph: str, record: Record) -> List[Any]:
    """The ops of the stream a part graph's contract delivers, fed ``record`` and checked as the contract says —
    refused in words when it is no part graph."""
    from recordstream.core.stream import Stream
    from recordstream.ops.contract import ContractError, GraphContract

    roots = [document] if isinstance(document, GraphContract) else []
    if isinstance(document, dict):
        roots = [value for value in document.values() if isinstance(value, GraphContract)]
    if len(roots) != 1:
        found = "no GraphContract root" if not roots else f"{len(roots)} GraphContract roots"
        raise PartError(f"{graph}: the graph has {found} — a part graph says what it delivers through one contract")
    contract = roots[0]
    slot = next((name for name, kind in contract.outputs.items() if kind == "Stream"), "")
    delivered = contract.delivered.get(slot) if slot else None
    if not isinstance(delivered, Stream):
        raise PartError(
            f"{graph}: the graph delivers no Stream (it delivers: {', '.join(contract.outputs) or 'nothing'})"
        )
    if delivered.source is not None:
        raise PartError(
            f"{graph}: its Stream has a source of its own — a part graph is handed the one record it takes apart"
        )
    fed = GraphContract(
        name=contract.name,
        inputs=contract.inputs,
        outputs=contract.outputs,
        records=contract.records,
        optional=contract.optional,
        delivered={**contract.delivered, slot: Stream(source=[record], ops=list(delivered.ops or []))},
    )
    try:
        return list(fed.stream().ops or [])
    except ContractError as exc:
        raise PartError(f"{graph}: {exc}") from exc


def _loaded(record: Record, entry: str) -> Tuple[List[Any], str]:
    """The ops of the part graph of the set ``record`` holds under ``entry``, loaded for that entry, and its name."""
    import confluid

    value = record[entry]
    path = part_graph(value)
    kind = type(value).__name__
    if path is None:
        raise PartError(
            f"{entry!r} holds a {kind}, which names no part graph ({PART_GRAPH}) — its parts cannot be made"
        )
    reads = getattr(type(value), PART_GRAPH_READS, "")
    if not reads:
        raise PartError(
            f"{kind} names a part graph but not the setting that takes the set's entry ({PART_GRAPH_READS})"
        )
    document = confluid.load({"include": [str(path)], str(reads): entry})
    return _chain(document, str(path), record), str(path)


def _two_steps(ops: List[Any]) -> Tuple[List[Any], List[Any]]:
    """The ops that make the parts' records — up to and including the first that makes several of one — and the rest."""
    from recordstream.core.families import _op_expands

    cut = next((place + 1 for place, op in enumerate(ops) if _op_expands(op)), len(ops))
    return ops[:cut], ops[cut:]


def _named(record: Record) -> str:
    """The id of ``record`` — refused in words for one without, whose parts could not be named."""
    parent = record.get(RECORD_ID)
    if not isinstance(parent, str) or not parent:
        raise PartError(
            f"the record carries no {RECORD_ID!r}, so its parts cannot be named — read the dataset through "
            "IdentifiedSource"
        )
    return parent


def _run(ops: List[Any], record: Record, name: str, sets: List[str]) -> Dict[str, Parts]:
    """The parts the graph's ``ops`` make of ``record``, by the entry of the set each names — each named
    ``<record id>@<set>.<place>`` for a set among ``sets``; one naming any other is refused."""
    from recordstream.core.stream import Stream

    parent = _named(record)
    first, rest = _two_steps(ops)
    try:
        made = [dict(child) for child in Stream(source=[dict(record)], ops=first)]
    except PartError:
        raise
    except Exception as exc:  # noqa: BLE001 - the graph's own failure, on the record: named by graph and record
        raise PartError(f"{name}: {parent}: {exc}") from exc
    parts: Dict[str, Parts] = {}
    prefix = f"{parent}@"
    for child in made:
        named = child.get(RECORD_ID)
        region = split_box_region(named[len(prefix) :]) if isinstance(named, str) and named.startswith(prefix) else None
        if region is None or region[0] not in sets:
            which = repr(sets[0]) if len(sets) == 1 else "a set"
            raise PartError(
                f"{name}: a record the graph made names no part of {which} {parent} holds — its {RECORD_ID} is "
                f"{named!r}; a step making one record per part names each with derive(record, box_region(...))"
            )
        entry, place = region
        held = parts.setdefault(entry, Parts(records={}, failed={}))
        try:
            drawn = list(Stream(source=[child], ops=rest)) if rest else [child]
        except Exception as exc:  # noqa: BLE001 - one part the graph cannot finish: it alone has no record
            held.failed[place] = str(exc) or type(exc).__name__
            continue
        if drawn:
            held.records[place] = dict(drawn[0])
    return parts


def part_records(record: Record, entry: str, graph: Any = None) -> Parts:
    """The record of each part of the set ``record`` holds under ``entry``, made by the graph the set's type names.

    The graph is handed ``record`` alone; each record it makes is kept under the place its id names
    (``<record id>@<entry>.<place>``). A part whose run fails after the parts have records keeps its reason in
    :attr:`Parts.failed`; a part a step dropped is in neither.

    Args:
        record: The record, carrying its id (``record_id``).
        entry: The entry holding the set.
        graph: A part graph already loaded — a graph document, or its ``GraphContract`` — run as it is, in place of
            the one the set's type names (a host's own copy of it, its settings applied).

    Raises:
        PartError: The record carries no id, holds no ``entry``, or its set's type names no graph; the graph is no
            part graph; a record it makes names no part of ``entry``; or it fails before the parts have records.
    """
    _named(record)
    if entry not in record:
        raise PartError(f"the record holds no {entry!r} (it holds: {', '.join(sorted(map(str, record)))})")
    if graph is None:
        ops, name = _loaded(record, entry)
    else:
        name = getattr(graph, "name", "") or "the part graph"
        ops = _chain(graph, name, record)
    return _run(ops, record, name, [entry]).get(entry, Parts(records={}, failed={}))


def parts_of(record: Record, graph: Any) -> Dict[str, Parts]:
    """Every part a GIVEN graph makes of ``record``, by the entry of the set each is a part of — one run over the
    record, for a host whose own graph takes several sets at once (a workspace's copy of a type's graph).

    Each record the graph makes must name a part of a set the record holds (``<record id>@<entry>.<place>``); a set
    it made no part of is absent. :func:`part_records` asks the graph the set's TYPE names, for one set.

    Args:
        record: The record, carrying its id (``record_id``).
        graph: The part graph, loaded — a graph document, or its ``GraphContract``.

    Raises:
        PartError: The record carries no id; the graph is no part graph; a record it makes names no part of a set
            the record holds; or it fails before the parts have records.
    """
    _named(record)
    name = getattr(graph, "name", "") or "the part graph"
    return _run(_chain(graph, name, record), record, name, [str(key) for key in record])


__all__ = ["PART_GRAPH", "PART_GRAPH_READS", "PartError", "Parts", "part_graph", "part_records", "parts_of"]
