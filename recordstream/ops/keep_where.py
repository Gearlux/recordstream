"""``KeepWhere`` — keep the records of a pipeline that meet conditions on their entries."""

from typing import Any, Mapping, Optional

from confluid import configurable

from recordstream.formats import Absent, StandIn
from recordstream.items import Record
from recordstream.sources.where import checked, entries_asked, meets
from recordstream.transform import FilterTransform


@configurable(category="op", group="structure", role="preprocess")
class KeepWhere(FilterTransform):
    """Keep the records that meet the conditions ``where`` sets on their entries; a record kept is handed on as it is.

    The conditions are :class:`~recordstream.sources.where.WhereSource`'s, asked of each record as it passes — so of
    what the steps before this one wrote too: a score, a level, the boxes a step left. Choose by what a dataset's
    records already carry with that source, which decides without reading them whole and refuses a value no record
    holds; a step sees one record at a time, so it keeps none instead.

    YAML::

        - !class:recordstream.ops.keep_where.KeepWhere
          where: {all: [{entry: target, present: true}, {not: {entry: class, is: unsure}}]}

    Args:
        where: The conditions a record must meet: ``{entry, is|matches|present}``, or ``all`` / ``any`` / ``not`` of
            conditions. ``None`` or empty keeps every record.
    """

    def __init__(self, where: Optional[Mapping[str, Any]] = None) -> None:
        # Partial / zero-arg: store config only; the conditions are checked as the first record passes (`check`).
        self.where = where

    def keep(self, record: Record) -> bool:
        """Whether ``record`` meets the conditions. In a walk for some entries alone an entry a source knows is not
        there (:data:`~recordstream.formats.ABSENT`) is not there, and one it marks as not read is refused: the walk
        then reads the record in full."""
        if not self.where:
            return True
        condition = checked(self.where, "KeepWhere")
        unread = [entry for entry in entries_asked(condition) if isinstance(record.get(entry), StandIn)]
        if unread:
            raise ValueError(f"KeepWhere: {', '.join(map(repr, unread))} was not read: the condition has no answer")
        return meets({key: one for key, one in record.items() if not isinstance(one, Absent)}, condition, "KeepWhere")

    def for_projection(self) -> "KeepWhere":
        """The step as a walk for some entries alone runs it
        (:class:`~recordstream.projection.SupportsCheapProjection`): an entry the cheap record does not mention is
        refused too, since the whole record may hold it."""
        return _OnCheapRecords(where=self.where)

    def check(self) -> None:
        """Refuse ``where`` where it is written wrong, in the words the first record would — no record read.

        Raises:
            ValueError: a condition written wrong, named by where it is (``where.all[1].not: …``)."""
        if self.where:
            checked(self.where, "KeepWhere")


class _OnCheapRecords(KeepWhere):
    """``KeepWhere`` over records that may leave out what a full read holds."""

    def keep(self, record: Record) -> bool:
        asked = entries_asked(checked(self.where, "KeepWhere")) if self.where else []
        unsaid = [entry for entry in asked if entry not in record]
        if unsaid:
            raise ValueError(f"KeepWhere: nothing says whether the record holds {', '.join(map(repr, unsaid))}")
        return super().keep(record)


__all__ = ["KeepWhere"]
