"""``DatasetSplit`` — reproducible train/val/test views over an indexable source."""

import hashlib
import random
from typing import Any, Collection, Dict, Hashable, Iterable, Iterator, List, Literal, Mapping, Optional, get_args

from confluid import configurable

from recordstream.items import Record
from recordstream.sources.base import KeptSource, _guard_live_source, _pass_through

# Closed set of split names for DatasetSplit's fraction mode (workspace mandate: prefer
# closed Literals over bare strings — self-documenting + machine-introspectable by UIs /
# navigaitor form-spec / MCP schemas via ``typing.get_args``). The runtime-validation tuple
# is derived from the Literal so there is ONE source of truth — never restate the values.
SplitName = Literal["train", "val", "test"]
_SPLIT_NAMES = get_args(SplitName)

# What decides the part a record lands in: its place in the source, shuffled, or the name of the record it was cut from.
SplitBy = Literal["place", "name"]
_SPLIT_BY = get_args(SplitBy)


class _Unit:
    """What a split never divides: the source indices of one group (or of one record), and the classes they hold."""

    def __init__(self, name: str = "", grouped: bool = False) -> None:
        self.name = name  # what a split by name places it by
        self.grouped = grouped  # named by a group, not by the record its records were cut from
        self.indices: List[int] = []
        self.classes: List[Hashable] = []
        self._part_of: Optional["_Unit"] = None

    def whole(self) -> "_Unit":
        """The unit this one became part of (:meth:`joined`), else itself."""
        unit = self
        while unit._part_of is not None:
            unit = unit._part_of
        return unit

    def joined(self, other: "_Unit") -> "_Unit":
        """This unit and ``other`` as one, whichever named its records: by a group's name before a record's, of two
        groups by the one sorting first, so the order of the records does not matter."""
        mine, other = self.whole(), other.whole()
        if mine is other:
            return mine
        kept, gone = sorted((mine, other), key=lambda one: (not one.grouped, one.name))
        gone._part_of = kept
        kept.indices.extend(gone.indices)
        return kept


@configurable(category="source")
class DatasetSplit(KeptSource):
    """
    Splits an indexable source into reproducible ``train`` / ``val`` / ``test`` views.

    A ``source`` (it yields records and is wired into a trainer's ``source:`` slot),
    not an engine — it applies no ops, it just exposes a reproducible partition of another
    source. (For a contiguous index slice use :class:`~recordstream.sources.RangeSource`; to
    concatenate several sources use :class:`~recordstream.sources.ConcatSource`.)

    **Property API (preferred).** Configure ONE ``DatasetSplit`` with ``seed`` and the
    held-out fraction(s) (``val_fraction`` and/or ``test_fraction``) and read the three
    cached view sources off it::

        split = DatasetSplit(source=src, val_fraction=0.1, test_fraction=0.1, seed=42)
        split.train   # ≈80% — the remainder
        split.val     # ≈10%
        split.test    # ≈10%

    The views are disjoint and complementary, computed once (cached) over a single
    deterministic shuffle. In a config each view is a ``DatasetSplit`` of its own with the
    ``split`` selector set — the recipe is written once (a YAML anchor) and merged (``<<:``)
    into the other views. Every view references the SAME ``source`` (``!ref:`` shares the
    instance), so the upstream source is loaded exactly once; a ``DatasetSplit``'s own
    partition is one seeded shuffle over ``len(source)``, cheap to repeat::

        train_set: !class:recordstream.core.stream.Stream()
          source: &split_recipe !class:recordstream.sources.split.DatasetSplit()
            source: !ref:hf_train
            val_fraction: 0.1
            test_fraction: 0.1
            seed: 42
            split: train
        val_set: !class:recordstream.core.stream.Stream()
          source: !class:recordstream.sources.split.DatasetSplit()
            <<: *split_recipe
            split: val

    (Reading a view by attribute reference — ``!ref:my_split.train`` — is no longer a
    config spelling; the config engine refuses it and names this rewrite.)

    **Select-one API.** Passing ``split`` makes the ``DatasetSplit`` itself iterate that one
    view (``split=None`` ⇒ ``train``), so it is directly usable as a single ``source:``.

    **Balanced.** ``balance`` names the record entry that holds a record's classes (a set of boxes, a label). Every
    part then gets its share of every class: the records are cut class by class, the rarest class first, a record
    of several classes counted for the rarest one it holds, and the records without a class (no boxes, or no such
    entry) as a group of their own. A class too small for its share stays in ``train`` — it never leaves it — and
    what such classes are owed is taken from the next ones, so the parts together still hold the shares asked::

        split = DatasetSplit(source=src, val_fraction=0.2, test_fraction=0.1, seed=42, balance="target")
        # 100 records of class a, 10 of class b  ->  train 70 + 7, val 20 + 2, test 10 + 1

    It reads that entry of EVERY record once, before the first record is given — through the source's own
    key-restricted walk, so a source that can read its labels alone never decodes a picture for it.

    **Grouped.** ``group`` names the record entry — or a field of one, ``provenance.pack_id`` — that says what a
    record belongs to: the windows cut from one recording, the frames of one film. The records of one group stay in
    ONE part, so a model is never validated on a piece of what it trained on. The shares are counted in records: a
    group goes to a held-out part while that brings the part nearer its share, and a part left empty (every group
    larger than its share) is given the smallest group ``train`` can spare. A record without the entry is a group
    of its own. With ``balance`` too, a group counts for the rarest class its records hold, and every part gets
    its share of every class in whole groups; one group of every class stays in ``train``::

        split = DatasetSplit(source=src, val_fraction=0.2, seed=42, group="provenance.pack_id")
        # 10 packs of 100 windows  ->  train: 8 whole packs, val: 2 whole packs

    Fewer groups than parts, or with ``balance`` one group per class, cannot be shared out and is refused.

    **By name.** A split goes by the records' PLACES in the source, so a source of fewer records, or of another order,
    is split anew. With ``by: name`` the part a record lands in is worked out from ``seed`` and the name of the record
    it was cut from (:func:`~recordstream.record_id.whole_ids`) alone — else from its ``group``'s value — so nothing
    done to the source moves one: an order, a filter, records added, its folder renamed or moved (the name is the
    record's path INSIDE its dataset, where the source lists its records by one). The records cut from one stay
    together — those of a ``group`` with every record cut from the same ones, named by the group or not —, a larger
    ``val_fraction`` keeps the records the smaller one held, and each part is listed in the source's order::

        split = DatasetSplit(source=src, val_fraction=0.2, seed=42, by="name")

    The share is then the share of the NAMES that land there: near the one asked over many, rough over few (20 % of
    40 recordings may be 13 % or 30 %). ``exact_share`` holds on to the share instead: the names are ranked by the same
    numbers and cut at the share, so an order still moves no record, while records added or taken away may move a few.
    ``balance`` counts records class by class, so it always holds on to the share.

    Omit ``test_fraction`` for a plain two-way train/val split; omit both fractions for a
    degenerate split where ``train`` is the whole source and ``val`` / ``test`` are empty.

    The wrapped source must implement ``__len__`` and ``__getitem__``. Partial: only index
    arithmetic happens up front; records are produced on demand.

    Args:
        source: The underlying indexable source (defaults to ``None``; validated lazily on first use).
        split: View this iterates as a source — ``train`` / ``val`` / ``test`` (``None`` ⇒ ``train``).
        val_fraction: Fraction of records assigned to the ``val`` view. Must be in ``(0, 1)``.
        test_fraction: Fraction of records assigned to the ``test`` view. Must be in ``(0, 1)``.
        seed: Seed for the deterministic shuffle. Required when any fraction is set.
        balance: Record entry holding a record's classes; set, every part gets its share of every class
            (``None`` ⇒ one plain shuffle).
        group: Record entry — or a field of one, ``entry.field`` — naming what a record belongs to; set, the
            records of one group stay in one part (``None`` ⇒ each record on its own).
        by: What decides a record's part — ``place``, its place in the source shuffled, or ``name``, the name of the
            record it was cut from, which no change of the source below moves.
        exact_share: With ``by: name``, hold on to the share asked where records are added or taken away, rather than
            to each record's part (by place the share is exact already).
    """

    def __init__(
        self,
        source: Any = None,
        split: Optional[SplitName] = None,
        val_fraction: Optional[float] = None,
        test_fraction: Optional[float] = None,
        seed: Optional[int] = None,
        balance: Optional[str] = None,
        group: Optional[str] = None,
        by: SplitBy = "place",
        exact_share: bool = False,
    ) -> None:
        # Partial / zero-arg: store config only. All validation is deferred to first materialization
        # (``_validate``, invoked from ``_view``) so the source can be configured post-construction.
        self.source = source
        self.split = split
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.seed = seed
        self.balance = balance
        self.group = group
        self.by = by
        self.exact_share = exact_share
        # Cache of materialized split views. Underscore-prefixed so confluid's
        # vars(obj)-based discovery / dump ignores it (the `train`/`val`/`test`
        # @property descriptors live on the class, not in vars(obj), so they never
        # surface as configurable attributes either).
        self._views: Dict[str, "_SplitView"] = {}

    def _validate(self) -> None:
        """Validate the (post-construction) configuration. Called lazily before the first partition."""
        source = self.source
        _guard_live_source(source, "DatasetSplit.source")
        if source is None or not hasattr(source, "__len__") or not hasattr(source, "__getitem__"):
            raise TypeError(
                "DatasetSplit requires a source supporting __len__ and __getitem__; " f"got {type(source).__name__}"
            )
        if self.split is not None and self.split not in _SPLIT_NAMES:
            raise ValueError(f"split must be one of {_SPLIT_NAMES}; got {self.split!r}")
        if self.by not in _SPLIT_BY:
            raise ValueError(f"by must be one of {_SPLIT_BY}; got {self.by!r}")
        if (self.val_fraction is not None or self.test_fraction is not None) and self.seed is None:
            raise ValueError("DatasetSplit requires `seed` when a fraction is set, so the partition is reproducible.")
        if self.val_fraction is not None and not (0.0 < self.val_fraction < 1.0):
            raise ValueError(f"val_fraction must be in (0, 1); got {self.val_fraction}")
        if self.test_fraction is not None and not (0.0 < self.test_fraction < 1.0):
            raise ValueError(f"test_fraction must be in (0, 1); got {self.test_fraction}")
        if (self.val_fraction or 0.0) + (self.test_fraction or 0.0) >= 1.0:
            raise ValueError(
                "val_fraction + test_fraction must be < 1 (to leave a non-empty train split); "
                f"got val_fraction={self.val_fraction}, test_fraction={self.test_fraction}"
            )

    def _partition(self) -> Dict[str, List[int]]:
        """Deterministically partition the source indices into ``train`` / ``val`` / ``test``.

        One shuffle seeded by ``seed`` (skipped when no fraction is set, so the degenerate
        "all train" case keeps source order); layout is ``[train | val | test]``. ``max(1, …)``
        guarantees a held-out split gets at least one record on tiny sources. By name, with a ``group`` or balanced,
        what is shared out is a set of units (:meth:`_by_name`, :meth:`_cut`).
        """
        n = len(self.source)
        val_fraction = self.val_fraction or 0.0
        test_fraction = self.test_fraction or 0.0
        if self.by == "name" and (val_fraction or test_fraction):
            if not n:
                return {"train": [], "val": [], "test": []}
            exact = self.exact_share or self.balance
            return self._cut(val_fraction, test_fraction) if exact else self._by_name(val_fraction, test_fraction)
        if (self.balance or self.group) and (val_fraction or test_fraction):
            return self._cut(val_fraction, test_fraction)
        shuffled = list(range(n))
        if val_fraction or test_fraction:
            random.Random(self.seed).shuffle(shuffled)
        val_count = max(1, int(round(n * val_fraction))) if val_fraction else 0
        test_count = max(1, int(round(n * test_fraction))) if test_fraction else 0
        train_count = max(0, n - val_count - test_count)
        return {
            "train": shuffled[:train_count],
            "val": shuffled[train_count : train_count + val_count],
            "test": shuffled[train_count + val_count :],
        }

    def _units(self) -> List[List["_Unit"]]:
        """What the split shares out, class by class: the source's indices as UNITS — the records of one group
        (``group``), else each record alone, or by name the records cut from one, with every other record of the
        groups they name — the units of the rarest class first
        (``balance``), else all in one list. A unit counts for the rarest class its records hold
        (:func:`~recordstream.summaries.classes_held` of their ``balance`` entry), one without a class for the list of
        those. One walk reads both entries. Refused where no record holds an entry asked for, or where one holds what
        names no class or no group."""
        from recordstream.projection import project
        from recordstream.record_id import whole_ids
        from recordstream.summaries import classes_held

        balance = str(self.balance or "")
        entry, _, field = str(self.group or "").partition(".")
        cut_from = whole_ids(self.source) if self.by == "name" else None
        whole_of: Dict[str, _Unit] = {}  # by name: the unit of the records cut from each
        held: List[List[Hashable]] = []  # each record's classes
        units: Dict[Hashable, _Unit] = {}
        seen = {balance: 0, entry: 0}
        asked_for = {key for key in (balance, entry) if key}
        records: Iterable[Record] = (
            project(self.source, asked_for) if asked_for else ({} for _ in range(len(self.source)))
        )
        for place, record in enumerate(records):
            classes: List[Hashable] = []
            if balance and balance in record:
                seen[balance] += 1
                named = classes_held(record[balance])
                if named is None:
                    raise ValueError(
                        f"DatasetSplit balance={balance!r}: record {place} holds a {type(record[balance]).__name__} "
                        "there — a balanced split reads a set of boxes or a label"
                    )
                classes = [name.item() if hasattr(name, "item") else name for name in named]
            held.append(classes)
            group = None
            if entry and entry in record:
                seen[entry] += 1
                group = ("group", self._group_of(record[entry], field, place))
            if cut_from is None:  # a record of no group is one of its own
                units.setdefault(group or ("alone", place), _Unit("")).indices.append(place)
                continue
            whole = cut_from[place]
            unit = whole_of.setdefault(whole, _Unit(getattr(whole, "key", whole)))
            if group is not None:
                unit = unit.joined(units.setdefault(group, _Unit(str(group[1]), grouped=True)))
            unit.whole().indices.append(place)
        for asked, what in ((balance, "balance"), (entry, "group")):
            if asked and held and not seen[asked]:
                has = ", ".join(sorted(str(key) for key in self.source[0]))
                said = self.balance if what == "balance" else self.group
                raise ValueError(
                    f"DatasetSplit {what}={said!r}: no record has an entry {asked!r} — record 0 has: {has}"
                    if what == "group"
                    else f"DatasetSplit {what}={said!r}: no record has that entry — record 0 has: {has}"
                )
        found = [one for one in [*whole_of.values(), *units.values()] if one.whole() is one]
        for unit in found:
            unit.indices.sort()
        found.sort(key=lambda unit: unit.indices[0])
        if not balance:
            return [found]
        for unit in found:
            unit.classes = list(dict.fromkeys(name for index in unit.indices for name in held[index]))
        holding: Dict[Hashable, int] = {}
        for unit in found:
            for name in unit.classes:
                holding[name] = holding.get(name, 0) + 1
        rarest_first = sorted(holding, key=lambda name: (holding[name], type(name).__name__, str(name)))
        rank = {name: place for place, name in enumerate(rarest_first)}
        lists: List[List[_Unit]] = [[] for _ in range(len(rarest_first) + 1)]  # the last: units without a class
        for unit in found:
            lists[min((rank[name] for name in unit.classes), default=len(rarest_first))].append(unit)
        return [one for one in lists if one]

    def _group_of(self, value: Any, field: str, place: int) -> Hashable:  # value: whatever the record holds there
        """The group a record's ``group`` entry names: the entry's own value, or its ``field`` — a plain value
        (text, a number). Refused, naming the record, for a field the entry does not have and for a value that is
        no plain one."""
        said = f"DatasetSplit group={self.group!r}: record {place}"
        if field:
            kind = type(value).__name__
            if isinstance(value, Mapping):
                if field not in value:
                    raise ValueError(f"{said} holds a {kind} with no {field!r}")
                value = value[field]
            elif hasattr(value, field):
                value = getattr(value, field)
            else:
                raise ValueError(f"{said} holds a {kind} with no {field!r}")
        elif type(value).__name__ in ("Label",):
            value = value.value
        if hasattr(value, "item") and not isinstance(value, (str, bytes)):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass
        if value is not None and not isinstance(value, (str, bytes, int, float, bool)):
            raise ValueError(
                f"{said} holds a {type(value).__name__} there — a group is named by a plain value; name a field of "
                "it (group: entry.field)"
            )
        return value

    def _number(self, unit: "_Unit") -> float:
        """The number in ``[0, 1)`` a split by name places ``unit`` by: of the seed and its name alone — a record's key
        in its dataset, which holds no folder of the machine's —, the same one in every process and on every machine."""
        digest = hashlib.sha256(f"{self.seed}:{unit.name}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    def _by_name(self, val_fraction: float, test_fraction: float) -> Dict[str, List[int]]:
        """The partition by each unit's own number: ``val`` holds the numbers below its fraction, ``test`` the ones
        from there on, ``train`` the rest, so no unit's part depends on another unit. A part asked for and left empty
        is given the unit whose number lies nearest to it, of a part that holds another; fewer units than parts are
        refused."""
        units = self._units()[0]
        ends = {"val": (0.0, val_fraction), "test": (val_fraction, val_fraction + test_fraction)}
        ends = {part: span for part, span in ends.items() if span[1] > span[0]}
        ends["train"] = (val_fraction + test_fraction, 1.0)
        if len(units) < len(ends):
            raise self._none_left(len(units), list(ends)[max(0, len(units) - 1)])
        number = {id(unit): self._number(unit) for unit in units}

        def away(unit: "_Unit", part: str) -> float:
            low, high = ends[part]
            return max(low - number[id(unit)], number[id(unit)] - high, 0.0)

        placed: Dict[str, List[_Unit]] = {"train": [], "val": [], "test": []}
        for unit in units:
            placed[next((part for part, (_, high) in ends.items() if number[id(unit)] < high), "train")].append(unit)
        for part in ends:
            if placed[part]:
                continue
            _, _, other, place = min(
                (away(unit, part), unit.name, other, place)
                for other in ends
                if len(placed[other]) > 1
                for place, unit in enumerate(placed[other])
            )
            placed[part].append(placed[other].pop(place))
        return {part: sorted(index for unit in units for index in unit.indices) for part, units in placed.items()}

    def _none_left(self, units: int, part: str) -> ValueError:
        """The refusal of a split whose ``units`` leave none for ``part``."""
        asked = {"group": self.group, "balance": self.balance}
        what = next((f"{name}={value!r}" for name, value in asked.items() if value), f"by={self.by!r}")
        why = "train keeps one group of every class" if self.balance else "train keeps one"
        smaller = "group by something smaller" if self.group or self.balance else "split by place"
        groups = "groups" if self.group or self.balance else "whole records"
        return ValueError(
            f"DatasetSplit {what}: its {units} {groups} leave none for {part} — {why}; hold out fewer parts, "
            f"or {smaller}"
        )

    def _cut(self, val_fraction: float, test_fraction: float) -> Dict[str, List[int]]:
        """The partition of the units of :meth:`_units`: each of its lists is shuffled — by name, ranked by each
        unit's number (:meth:`_number`) — and cut by the fractions, counted in RECORDS: a unit goes to a held-out part
        while that brings the part nearer its share. What a part is left short of (or over) is carried into the next
        list, so the parts together hold the shares asked; one unit of every list always stays in ``train``. Within a
        list the part furthest behind its share is served first, so where few units can be held out ``val`` and
        ``test`` share them by the shares asked. A held-out part asked for and left empty (every unit larger than its
        share) is given the smallest unit ``train`` can spare; with none to spare the split is refused."""
        rng = random.Random(self.seed)
        lists = self._units()
        placed: Dict[str, List[_Unit]] = {"train": [], "val": [], "test": []}
        asked = [(part, fraction) for part, fraction in (("val", val_fraction), ("test", test_fraction)) if fraction]
        owed = {part: 0.0 for part, _ in asked}
        spare: List[List[_Unit]] = []  # per list, the units train holds beyond its one
        for units in lists:
            if self.by == "name":
                units.sort(key=lambda unit: (self._number(unit), unit.name))
            else:
                rng.shuffle(units)
            records = sum(len(unit.indices) for unit in units)
            left = list(units)
            free = len(units) - 1  # what may leave train
            # the part furthest behind its share is served first, so scarce units are shared by the shares asked
            behind = sorted(asked, key=lambda one: -(records * one[1] + owed[one[0]]) / one[1])
            for part, fraction in behind:
                want = records * fraction + owed[part]
                got, kept = 0, []
                for unit in left:
                    size = len(unit.indices)
                    # nearer its share with the unit than without; a tie stays in train, but for a single record,
                    # which goes (a count rounds half up)
                    nearer = got + size / 2 < want or (size == 1 and got + 0.5 == want)
                    if free and nearer:
                        placed[part].append(unit)
                        got += size
                        free -= 1
                    else:
                        kept.append(unit)
                owed[part] = want - got
                left = kept
            placed["train"].extend(left)
            spare.append(left[1:] if len(left) > 1 else [])
        for part, _ in asked:
            if placed[part]:
                continue
            spared = [unit for units in spare for unit in units]
            if not spared:
                raise self._none_left(sum(len(units) for units in lists), part)
            smallest = min(spared, key=lambda unit: len(unit.indices))
            for units in spare:
                if smallest in units:
                    units.remove(smallest)
            placed["train"].remove(smallest)
            placed[part].append(smallest)
        parts = {part: [index for unit in units for index in unit.indices] for part, units in placed.items()}
        if self.by == "name":  # the source's own order
            return {part: sorted(indices) for part, indices in parts.items()}
        for mixed in parts.values():  # the classes mixed again: a walk never reads one class after the other
            rng.shuffle(mixed)
        return parts

    def _view(self, split: SplitName) -> "_SplitView":
        if split not in self._views:
            self._validate()
            self._views[split] = _SplitView(self.source, self._partition()[split])
        return self._views[split]

    @property
    def train(self) -> "_SplitView":
        """Cached training-split view (the remainder after ``val`` / ``test`` are held out)."""
        return self._view("train")

    @property
    def val(self) -> "_SplitView":
        """Cached validation-split view (≈ ``val_fraction`` of the source)."""
        return self._view("val")

    @property
    def test(self) -> "_SplitView":
        """Cached test-split view (≈ ``test_fraction`` of the source)."""
        return self._view("test")

    @property
    def indices(self) -> List[int]:
        """The SELECTED view's source indices, in its order — what a walk over ``source`` needs to follow it."""
        return self._view(self.split or "train").indices

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """Yield the SELECTED view's records carrying only ``keys`` (see :meth:`_SplitView.project`)."""
        yield from self._view(self.split or "train").project(keys)

    def __iter__(self) -> Iterator[Record]:
        return iter(self._view(self.split or "train"))

    def __getitem__(self, index: int) -> Any:
        return self._view(self.split or "train")[index]

    def __len__(self) -> int:
        return len(self._view(self.split or "train"))


class _SplitView:
    """An indexable view of ``source`` restricted (and reordered) to ``indices``.

    Internal to :class:`DatasetSplit` — produced by its ``train`` / ``val`` / ``test``
    properties (in a config, select a view with the ``split`` parameter). Deliberately
    NOT a ``@configurable``: it is never constructed directly in a config, only read off a
    live ``DatasetSplit`` instance, so it carries no discovery surface of its own. It stays
    in this module for the same reason — it is DatasetSplit's own return type, not a
    separately-exported source.
    """

    def __init__(self, source: Any, indices: List[int]) -> None:
        self.source = source
        self.indices = indices

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """Yield this view's records carrying only ``keys`` — through the SOURCE's own walk.

        Implements :class:`recordstream.projection.SupportsProjection`. A split reorders and
        restricts; it never looks inside a record, so it has no reason to make a
        key-restricted walk more expensive than the one it wraps — and without this it did,
        because :func:`~recordstream.projection.project` takes a source's cheap path only
        when the object handed to it has one. This is the walk behind
        :func:`~recordstream.projection.num_classes` over a split view, which is exactly the
        question that should not decode an image.

        The shuffled order is the part that costs something: an out-of-order index is held
        until its turn, so a shuffled view holds projected records — the entries asked for,
        never the payloads — between its own extremes. An unshuffled view (the degenerate
        no-fraction split) streams straight through. Partial: a generator.
        """
        from recordstream.projection import project_indices

        yield from project_indices(self.source, keys, self.indices)

    def __iter__(self) -> Iterator[Record]:
        for idx in self.indices:
            yield _pass_through(self.source[idx])

    def __getitem__(self, index: int) -> Any:
        return _pass_through(self.source[self.indices[index]])

    def __len__(self) -> int:
        return len(self.indices)
