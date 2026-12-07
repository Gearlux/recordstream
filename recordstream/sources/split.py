"""``DatasetSplit`` — reproducible train/val/test views over an indexable source."""

import random
from typing import Any, Collection, Dict, Hashable, Iterator, List, Literal, Optional, get_args

from confluid import configurable

from recordstream.items import Record
from recordstream.sources.base import _guard_live_source, _pass_through

# Closed set of split names for DatasetSplit's fraction mode (workspace mandate: prefer
# closed Literals over bare strings — self-documenting + machine-introspectable by UIs /
# navigaitor form-spec / MCP schemas via ``typing.get_args``). The runtime-validation tuple
# is derived from the Literal so there is ONE source of truth — never restate the values.
SplitName = Literal["train", "val", "test"]
_SPLIT_NAMES = get_args(SplitName)


@configurable(category="source")
class DatasetSplit:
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
    """

    def __init__(
        self,
        source: Any = None,
        split: Optional[SplitName] = None,
        val_fraction: Optional[float] = None,
        test_fraction: Optional[float] = None,
        seed: Optional[int] = None,
        balance: Optional[str] = None,
    ) -> None:
        # Partial / zero-arg: store config only. All validation is deferred to first materialization
        # (``_validate``, invoked from ``_view``) so the source can be configured post-construction.
        self.source = source
        self.split = split
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.seed = seed
        self.balance = balance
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
        guarantees a held-out split gets at least one record on tiny sources.
        """
        n = len(self.source)
        val_fraction = self.val_fraction or 0.0
        test_fraction = self.test_fraction or 0.0
        if self.balance and (val_fraction or test_fraction):
            return self._balanced(val_fraction, test_fraction)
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

    def _groups(self) -> List[List[int]]:
        """The source's indices grouped by class, the rarest class first: a record counts for the rarest class it
        holds (:func:`~recordstream.summaries.classes_held` of its ``balance`` entry), one without a class for the
        group of those. Refused where no record holds the entry, or where it holds something that names no class."""
        from recordstream.projection import project
        from recordstream.summaries import classes_held

        entry = str(self.balance)
        held: List[List[Hashable]] = []
        holding = 0
        for place, record in enumerate(project(self.source, {entry})):
            classes: List[Hashable] = []
            if entry in record:
                holding += 1
                named = classes_held(record[entry])
                if named is None:
                    raise ValueError(
                        f"DatasetSplit balance={entry!r}: record {place} holds a {type(record[entry]).__name__} "
                        "there — a balanced split reads a set of boxes or a label"
                    )
                classes = [name.item() if hasattr(name, "item") else name for name in named]
            held.append(classes)
        if held and not holding:
            has = ", ".join(sorted(str(key) for key in self.source[0]))
            raise ValueError(f"DatasetSplit balance={entry!r}: no record has that entry — record 0 has: {has}")
        records: Dict[Hashable, int] = {}
        for classes in held:
            for name in dict.fromkeys(classes):
                records[name] = records.get(name, 0) + 1
        rarest_first = sorted(records, key=lambda name: (records[name], type(name).__name__, str(name)))
        rank = {name: place for place, name in enumerate(rarest_first)}
        groups: List[List[int]] = [[] for _ in range(len(rarest_first) + 1)]  # the last: records without a class
        for index, classes in enumerate(held):
            groups[min((rank[name] for name in classes), default=len(rarest_first))].append(index)
        return [group for group in groups if group]

    def _balanced(self, val_fraction: float, test_fraction: float) -> Dict[str, List[int]]:
        """The partition with every class shared out: each group of :meth:`_groups` is shuffled and cut by the
        fractions. What rounding leaves a part short of (or over) is carried into the next group, so the parts
        together hold the shares asked; one record of a group always stays in ``train``."""
        rng = random.Random(self.seed)
        parts: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
        owed = {"val": 0.0, "test": 0.0}
        for group in self._groups():
            rng.shuffle(group)
            free = len(group) - 1  # what may leave train
            taken = 0
            for part, fraction in (("val", val_fraction), ("test", test_fraction)):
                want = len(group) * fraction + owed[part]
                take = min(max(0, int(want + 0.5)), free)
                owed[part] = want - take
                free -= take
                parts[part].extend(group[taken : taken + take])
                taken += take
            parts["train"].extend(group[taken:])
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
