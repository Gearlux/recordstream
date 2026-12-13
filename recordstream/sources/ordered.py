"""``OrderedSource`` — every record of a source, the ones a file of ids names first and in the file's order."""

import json
from pathlib import Path
from typing import Any, List, Literal, Optional

from confluid import configurable
from loggair import get_logger

from recordstream.sources.base import ReorderedSource

logger = get_logger(__name__)

#: What becomes of the records the file does not name: listed after the ones it names, or not at all.
Rest = Literal["last", "left_out"]


@configurable(category="source")
class OrderedSource(ReorderedSource):
    """Every record of ``source``, in an order kept in a file: the records ``file`` names come first, in its order,
    then the others in the source's.

    What an order that must not move is read back through — one a person made, a ranking a run computed, an order
    decided from entries that change while the dataset is worked on. The file is a JSON list of record ids. It only
    orders: an id the source holds no record of (a file deleted since, the dataset read from a copy elsewhere) is
    passed over, and a record the file does not name is still listed — unless ``rest`` leaves it out: the list of a
    selection, where a record added to the source since is none of it. Where an id the source no longer holds is an
    error, :class:`~recordstream.sources.picked.PickedSource` keeps some records by their ids and refuses it.

    The ids are read from the file as they are written: one naming its root by a variable (``$DATA_ROOT#a.txt``) keeps
    the variable, which a graph's own text would fill in. The file is read once, on first use.

    YAML::

        ranked: !class:recordstream.sources.ordered.OrderedSource
          source: !ref:files
          file: ranking.json            # ["file:///data#c.txt", "file:///data#a.txt"]

    Args:
        source: The indexable source to list the records of (``__len__`` and ``__getitem__``).
        file: The JSON file naming the records that come first, a list of their ids.
        rest: What becomes of the records the file does not name: ``last``, listed after the others in the source's
            order, or ``left_out``.
    """

    def __init__(self, source: Any = None, file: str = "", rest: Rest = "last") -> None:
        # Lazy / zero-arg: store config only; the file is read on first use (`indices`).
        self.source = source
        self.file = file
        self.rest = rest
        self._indices: Optional[List[int]] = None

    @property
    def indices(self) -> List[int]:
        """The source's places in the file's order, then the rest — worked out on first access and kept."""
        if self._indices is None:
            from recordstream.record_id import record_ids

            source = self._source()
            places = {record_id: place for place, record_id in enumerate(record_ids(source))}
            named = self._named()
            first = dict.fromkeys(places[record_id] for record_id in named if record_id in places)
            others = (place for place in range(len(source)) if place not in first) if self.rest == "last" else ()
            self._indices = [*first, *others]
            logger.debug(f"OrderedSource: {len(first)} of {len(self._indices)} record(s) ordered by {self.file}")
        return self._indices

    def _named(self) -> List[str]:
        """The ids the file names, as written.

        Raises:
            ValueError: no file is named, or it holds no list of ids."""
        if not self.file:
            raise ValueError("OrderedSource: `file` is empty — name the JSON file listing the record ids")
        try:
            held = json.loads(Path(self.file).expanduser().read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"OrderedSource: {self.file} is no JSON list of record ids — {exc}") from exc
        if not isinstance(held, list) or not all(isinstance(one, str) for one in held):
            raise ValueError(f"OrderedSource: {self.file} is no JSON list of record ids")
        return held


__all__ = ["OrderedSource"]
