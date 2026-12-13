"""Shared internals for the view sources (``split`` / ``range`` / ``concat``, and the sources that keep records by a
condition: ``filter`` / ``where``)."""

from typing import Any, Collection, Iterator, List, Optional, Union

from confluid.fluid import Fluid as _ConfluidFluid

from recordstream.core import _fluid_source_guidance
from recordstream.items import Boxes, MultiLabel, Record, item_value


def _guard_live_source(source: Any, slot: str) -> None:
    """Raise Stream's actionable deferred-marker error when ``source`` is still a Fluid.

    A still-deferred marker in a ``source:`` slot is a CONFIG error — the slot needs a live
    object — and the view sources answer it exactly as ``Stream._guard_live_source`` does,
    naming the slot, the deferred target and the fix (drop ``_partial_: true``), instead of
    the cryptic ``got Partial`` a bare ``hasattr`` check produces. Deliberately
    message-only: the slot is never flowed here (the raise-with-guidance convention for
    ``source:`` slots, distinct from the free functions ``project`` / ``dataset_uri``,
    which do materialize a marker first).
    """
    if isinstance(source, _ConfluidFluid):
        raise TypeError(_fluid_source_guidance(source, slot=slot))


def _pass_through(item: Any) -> Any:
    """Pass a wrapped source's item through verbatim.

    Every carrier is a plain dict; the view sources
    (:class:`~recordstream.sources.DatasetSplit` / :class:`~recordstream.sources.RangeSource` /
    :class:`~recordstream.sources.ConcatSource`) only slice/index, they never inspect payloads,
    so a source's records flow through them unchanged.
    """
    return item


def entry_values(record: Record, entry: str, index: Union[int, str], owner: str) -> Optional[List[Any]]:
    """What ``record``'s ``entry`` holds, as a condition on it compares it: the classes of a set of boxes, of a
    multi-label or of an item that says its own (:class:`~recordstream.summaries.HoldsClasses`), else the one value —
    ``None`` for a record without the entry. ``owner`` names the source in a refusal, ``index`` the record: its place,
    or its id.

    Raises:
        ValueError: a set of boxes whose boxes carry no labels.
    """
    from recordstream.summaries import HoldsClasses, classes_held

    if entry not in record:
        return None
    value = record[entry]
    if isinstance(value, (Boxes, MultiLabel, HoldsClasses)):
        classes = classes_held(value)
        if classes is None:
            raise ValueError(
                f"{owner}: record {index}'s {entry!r} carry no labels — a set of boxes is kept by the classes of its "
                "boxes"
            )
        return list(classes)
    return [item_value(value)]


class KeptSource:
    """The records of ``source`` at :attr:`indices`, read on demand in that order — the body of a source that keeps
    records by a condition, or lists them in another order. A subclass decides :attr:`indices`. Not a node."""

    source: Any

    @property
    def indices(self) -> List[int]:
        raise NotImplementedError(f"{type(self).__name__} decides no indices")

    def _source(self) -> Any:
        source = self.source
        name = type(self).__name__
        _guard_live_source(source, f"{name}.source")
        if source is None or not hasattr(source, "__len__") or not hasattr(source, "__getitem__"):
            raise TypeError(
                f"{name}.source must be an indexable source (__len__ and __getitem__); got {type(source).__name__}"
            )
        return source

    @property
    def produces(self) -> Any:
        """The entries of ``source``'s records, in its own spelling: keeping records never changes one."""
        return getattr(self.source, "produces", ())

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """The kept records carrying only ``keys``, through ``source``'s own projection."""
        from recordstream.projection import project_indices

        yield from project_indices(self.source, keys, self.indices)

    def for_projection(self) -> "_Kept":
        """The source's cheap twin, holding the kept records — what a stream with ops walks in this source's place."""
        from recordstream.projection import cheap_twin

        return _Kept(cheap_twin(self._source()), self.indices)

    def __iter__(self) -> Iterator[Record]:
        for index in self.indices:
            yield _pass_through(self.source[index])

    def __getitem__(self, index: int) -> Any:
        return _pass_through(self.source[self.indices[index]])

    def __len__(self) -> int:
        return len(self.indices)


class ReorderedSource(KeptSource):
    """EVERY record of ``source``, in the order :attr:`indices` gives: its class names are the source's. Not a node."""

    @property
    def class_names(self) -> List[str]:
        """The source's class names, reading no record; empty when it carries none."""
        from recordstream.projection import class_names

        return class_names(self.source) or []


class _Kept:
    """The records of ``source`` at ``indices``, in that order — a :class:`KeptSource`'s twin. Not a node."""

    def __init__(self, source: Any, indices: List[int]) -> None:
        self.source = source
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Any:
        return self.source[self.indices[index]]

    def __iter__(self) -> Iterator[Record]:
        for index in self.indices:
            yield self.source[index]


def listed(values: Any) -> List[Any]:
    """The values a setting names: none, the ones a list holds, or the one written alone."""
    if values is None:
        return []
    return list(values) if isinstance(values, (list, tuple, set, frozenset)) else [values]
