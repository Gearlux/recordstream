"""``RandomOrderSource`` — every record of a source, in a random order one seed always gives again."""

from typing import Any, List, Optional

import numpy as np
from confluid import configurable

from recordstream.sources.base import ReorderedSource


@configurable(category="source", role="order")
class RandomOrderSource(ReorderedSource):
    """Every record of ``source`` once, in a random order: the same order for the same ``seed``.

    What a dataset listed by file name, one class after the other, is mixed with — alone, or before
    :class:`~recordstream.sources.interleaved.InterleavedSource`, whose turns then take random records of each class.
    Only the number of records is asked to decide, no record is read. A record keeps its source's id, so whatever is
    kept by record id — an annotation, a tag — is the source record's own. A dataset that grows gets another order.

    YAML::

        mixed: !class:recordstream.sources.random_order.RandomOrderSource
          source: !ref:animals
          seed: 42

    Args:
        source: The indexable source to list the records of (``__len__`` and ``__getitem__``).
        seed: The order's seed, a whole number of at least 0: another seed is another order.
    """

    def __init__(self, source: Any = None, seed: int = 42) -> None:
        # Lazy / zero-arg: store config only; the source is asked its length on first use (`indices`).
        self.source = source
        self.seed = seed
        self._indices: Optional[List[int]] = None

    @property
    def indices(self) -> List[int]:
        """The source's places in the random order — decided on first access and kept."""
        if self._indices is None:
            seed = self.seed
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError(f"RandomOrderSource: seed must be a whole number of at least 0, got {seed!r}")
            self._indices = np.random.default_rng(seed).permutation(len(self._source())).tolist()
        return self._indices


__all__ = ["RandomOrderSource"]
