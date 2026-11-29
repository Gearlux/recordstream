"""``Derive`` — run ops once per record, and read what they wrote from a store ever after.

A compose-group op (alongside ``Enable`` / ``Parallel``): it wraps an inner op-list whose outputs are worth
keeping — a model's predictions, an embedding — and keeps them in a
:class:`~recordstream.storage.derived.DerivedStore` by record id. Modality-neutral, so it lives in core
recordstream.
"""

from typing import Any, Dict, List, Optional, Tuple

from confluid import configurable
from loggair import get_logger

from recordstream.items import Record
from recordstream.record_id import MADE_FROM, RECORD_ID, MadeFrom

logger = get_logger(__name__)


def _refuse_expanding(op: Any) -> None:
    """Refuse a built op that makes several records of one: a ``Derive`` keeps ONE record's values under its id."""
    from confluid.fluid import Fluid

    from recordstream.core.families import _op_expands

    if op is None or isinstance(op, Fluid) or not _op_expands(op):
        return
    name = type(op).__name__
    raise ValueError(
        f"Derive: its op {name} makes several records of one, and a Derive keeps ONE record's values under that "
        f"record's id. Put {name} after this Derive: a Derive after it keeps each new record's values, named "
        "after what this one kept."
    )


@configurable(category="op", group="compose")
class Derive:
    """Wrap ops whose ``outputs`` are kept by record id: computed for a record once, read from then on.

    For each record the wrapper looks its id up in ``store``. When every output is kept, the inner ops do not
    run and the kept values are written onto the record. Otherwise the inner ops run and their outputs are
    kept. What they are kept under is a hash of the inner ops with their settings and of ``files``: change an
    op, a setting or a weights file and the values are computed anew, beside the old ones.

    The ops are asked what they are before EVERY record, so a setting changed on a built op — between two records
    of one run — is noticed at the next record: its values go under the new settings' name, and the values of the
    earlier settings stay where they are. That holds for an op whose class is ``@configurable``. An op of a plain
    class built from a config is written as the arguments it was built with, whatever its attributes are now: a
    setting changed on it afterwards is NOT noticed, so leave its settings as they were built.

    A kept value is on disk when its record leaves this op; nothing has to be flushed or closed when a run ends.

    A row kept from another kept row follows it. Every record this op hands on carries the name its values are
    kept under (the entry ``made_from``, a :class:`~recordstream.record_id.MadeFrom`), a record made from another
    carries its parent's (``derive``, so every box of ``BoxesToRecords``), and a ``Derive`` adds the name the
    arriving record carries to its own. So a ``Derive`` AFTER another — a step later in the list, or a step on the
    boxes made of a record — computes its rows again when the earlier one's ops, settings or files change, and reads
    the earlier rows again when they are put back. A record that carries no such name is named by the ops and
    ``files`` alone. What is not seen: a step BEFORE this op that is in no ``Derive``, and a step that builds a new
    record without ``derive`` (the name is not on it). A step that makes several records of one cannot be among
    ``ops``: put it after this op.

    The record must carry its id (read the dataset through
    :class:`~recordstream.sources.identified.IdentifiedSource`). A record the inner ops drop is dropped, and
    nothing is kept for it.

    YAML::

        - !class:recordstream.ops.derive.Derive
          store: !class:recordstream.storage.derived.DerivedStore {root: $RUN_DIR/derived}
          outputs: [embedding]
          files: [weights/encoder.pt]
          ops:
            - !class:mypackage.Embed {weights: weights/encoder.pt}

    Args:
        ops: Non-empty list of ops whose outputs are kept.
        outputs: The record entries the ops write that are kept.
        store: The DerivedStore the outputs are kept in.
        files: Files whose content decides the outputs (a model's weights); each is part of the hash.
        key: The record entry holding the record's id.
    """

    def __init__(
        self,
        ops: Optional[List] = None,
        outputs: Optional[List[str]] = None,
        store: Any = None,
        files: Optional[List[str]] = None,
        key: str = RECORD_ID,
    ) -> None:
        # Lazy / zero-arg: store config only; the hash is made and the store read on the first record.
        self.ops: List = list(ops) if ops else []
        self.outputs: List[str] = list(outputs) if outputs else []
        self.store = store
        self.files: List[str] = list(files) if files else []
        self.key = key
        self._producer: Optional[str] = None
        self._text: Optional[str] = None
        self._key: Any = None  # the document's key the text was last written for
        # Per name the arriving record carries ("" for none): the name this op keeps under, and its tables.
        self._tables: Optional[Dict[str, Tuple[MadeFrom, Dict[str, Any]]]] = None

    def _named(self) -> str:
        """What the ops are NOW, as text. They are asked through the key of their document (``confluid.dump_key``:
        what the text is written from, so equal keys mean the same text); the text is written and compared only
        when that key changed. The producer's name is made again — and the tables of the earlier settings let go —
        only when the text changed."""
        from confluid import dump_key

        from recordstream.storage.derived import producer_hash, producer_text

        if not self.ops:
            raise ValueError("Derive requires a non-empty 'ops' list.")
        if self._text is not None and dump_key(self.ops, qualified=True) == self._key:
            return self._text
        text = producer_text(self.ops)  # first: it refuses an op that cannot be written as a document
        if self._producer is None or text != self._text:
            self._producer, self._text, self._tables = producer_hash(self.ops, self.files), text, None
        self._key = dump_key(self.ops, qualified=True)
        return text

    @property
    def producer(self) -> str:
        """What the outputs are kept under for a record that carries no kept values of an earlier step: the hash
        of the inner ops as they are set now, and of ``files``. A record that does carry some is kept under a name
        made of this one and theirs, which the record handed on states (its ``made_from`` entry)."""
        self._named()
        assert self._producer is not None
        return self._producer

    def _ready(self, carried: str = "") -> Tuple[MadeFrom, Dict[str, Any]]:
        """The name this op keeps under, and its tables, for a record whose kept values are named ``carried``."""
        text = self._named()
        if self._tables is None:
            self._tables = {}
        found = self._tables.get(carried)
        if found is None:
            from confluid import flow
            from confluid.fluid import Fluid

            from recordstream.storage.derived import producer_hash

            if not self.outputs:
                raise ValueError("Derive requires `outputs`: the entries of its ops that are kept.")
            if self.store is None:
                raise ValueError("Derive requires a `store` (a DerivedStore).")
            for op in self.ops:
                _refuse_expanding(op)
            if isinstance(self.store, Fluid):
                self.store = flow(self.store)
            producer = self.producer
            if carried:
                # Named by text, so the files are not read again for every name a record arrives with.
                producer = producer_hash(f"{producer} made from {carried}")
                text = f"{text}# made from {carried}\n"
            self.store.describe(producer, text)
            tables = {name: self.store.table(producer, name) for name in self.outputs}
            found = self._tables[carried] = (MadeFrom(producer), tables)
        return found

    def __call__(self, record: Record) -> Optional[Record]:
        carried = record.get(MADE_FROM)
        if carried is not None and not isinstance(carried, MadeFrom):
            raise ValueError(
                f"Derive: the record's own {MADE_FROM!r} entry (a {type(carried).__name__}) is in the way — a "
                "keeping step writes what the kept values were made from under that name. Rename the record's "
                "entry before this step."
            )
        made, tables = self._ready(carried.name if carried is not None else "")
        record_id = record.get(self.key)
        if not isinstance(record_id, str) or not record_id:
            raise KeyError(
                f"Derive: the record carries no {self.key!r} entry, so nothing can be kept for it. "
                "Read the dataset through IdentifiedSource."
            )
        if all(record_id in table for table in tables.values()):
            return {**record, **{name: table.get(record_id) for name, table in tables.items()}, MADE_FROM: made}

        from confluid import flow
        from confluid.fluid import Fluid

        from recordstream.core import _apply_op

        current: Optional[Record] = record
        for i, op in enumerate(self.ops):
            if current is None:
                return None
            if isinstance(op, Fluid):
                op = flow(op)
                self.ops[i] = op
                _refuse_expanding(op)
            if op is None:
                continue
            current = _apply_op(current, op)
        if current is None:
            return None
        absent = [name for name in tables if name not in current]
        if absent:
            raise KeyError(f"Derive: its ops wrote no {absent} entry; `outputs` names what they write.")
        for name, table in tables.items():
            table.put(record_id, current[name])
        return {**current, MADE_FROM: made}

    def close(self) -> None:
        """Pack the pending values into a shard, and propagate close to the inner ops. Nothing is lost without
        it: a kept value is on disk when it is put."""
        if self._tables is not None:
            for _, tables in self._tables.values():
                for table in tables.values():
                    table.flush()
        for op in self.ops:
            close_fn = getattr(op, "close", None)
            if callable(close_fn):
                close_fn()


__all__ = ["Derive"]
