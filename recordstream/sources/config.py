"""``ConfigStreamSource`` — the records of a stream another config holds (a training config's ``train_set``)."""

from typing import Any, Dict, Iterator, List, Optional

from confluid import configurable
from loggair import get_logger

from recordstream.items import Record
from recordstream.record_id import has_record_keys, record_ids, whole_ids

logger = get_logger(__name__)


@configurable(category="source")
class ConfigStreamSource:
    """The records of the stream config ``config`` holds under ``key`` — a dataset defined ONCE, read anywhere.

    A training config already says what its data is: ``train_set: !class:recordstream.Stream`` with a source and its
    ops. This source reads that stream from the config file, so another graph (an analysis, a comparison) walks the
    same records without copying the dataset's definition. The config is loaded on first use, never at construction,
    and only the stream under ``key`` is built: in a config whose top is a class (a training run's
    ``config/final.yaml``), ``key`` is one of that class's settings.

    A training stream usually ends in preprocessing a model needs — resizing, normalising, ``ToTensor`` — which a
    reader of the pictures does not want: by default only the stream's source is read (the records as stored);
    ``apply_ops: true`` reads the stream as the config defines it, every op applied.

    A dotted ``key`` goes on inside the stream: where ``val_set`` reads the pieces of pictures (``PieceSource``),
    ``val_set.source`` is the source that cuts them, and its source, the whole pictures, is read.

    Args:
        config: The config file: a path, or ``pkg://<distribution>/<path>`` for a config a package ships.
        key: The key the stream sits under in the config (``train_set``, ``val_set``, ``test_set``, ``stream``),
            dotted for one inside it (``val_set.source``).
        scopes: Scopes to activate while the config is loaded (``framework=lightning``) — as on its command line.
        apply_ops: Read the stream with its ops applied; ``False`` reads its source alone.
    """

    def __init__(
        self,
        config: str = "",
        key: str = "train_set",
        scopes: Optional[List[str]] = None,
        apply_ops: bool = False,
    ) -> None:
        self.config = config
        self.key = key
        self.scopes = list(scopes) if scopes else []
        self.apply_ops = bool(apply_ops)
        self._records: Any = None

    @property
    def records(self) -> Any:
        """What the config holds under :attr:`key` — its source, or the whole stream (``apply_ops``). Loaded once.

        Raises:
            ValueError: no config named, a key the config does not hold, or a key holding no stream.
        """
        if self._records is None:
            import confluid

            if not self.config:
                raise ValueError("ConfigStreamSource: name the config file the stream is read from (config)")
            # Settled, not built: only the stream is built — never a class at the config's top (a training run's
            # config/final.yaml is its trainer), whose settings are then what the config holds.
            document = confluid.load(self.config, until="settled", scopes=self.scopes or None)
            stream = confluid.load(self._held(document))
            if not self.apply_ops:
                source = getattr(stream, "source", None)
                if source is None:
                    raise ValueError(
                        f"ConfigStreamSource: {self.config}'s {self.key!r} is not a stream with a source "
                        f"({type(stream).__name__})"
                    )
                self._records = source
            else:
                if not hasattr(stream, "__iter__"):
                    raise ValueError(f"ConfigStreamSource: {self.config}'s {self.key!r} yields no records")
                self._records = stream
            read = "with its ops" if self.apply_ops else "its source"
            logger.info(f"ConfigStreamSource: {self.config} → {self.key}, {read}")
        return self._records

    def _held(self, document: Any) -> Any:
        """What ``document`` holds at :attr:`key`, a part of the key at a time — refused naming what is there."""
        value, behind = document, "it"
        for part in self.key.split("."):
            held = value if isinstance(value, dict) else getattr(value, "kwargs", None)
            if not isinstance(held, dict) or part not in held:
                names = ", ".join(str(k) for k in held) if isinstance(held, dict) else "nothing"
                raise ValueError(f"ConfigStreamSource: {self.config} holds no {self.key!r} — {behind} holds: {names}")
            value, behind = held[part], f"its {part}"
        return value

    @property
    def source(self) -> Any:
        """What the records come from — :attr:`records`, so the free functions that follow ``.source``
        (``dataset_uri``) name the config's dataset."""
        return self.records

    def _named(self) -> Any:
        """What names the records: :attr:`records`; with ``apply_ops``, the source under the stream's ops — record
        ``i`` of a stream read by place is made from record ``i`` of its source — unless an op makes several records
        of one (:func:`~recordstream.record_id.named_by`)."""
        from recordstream.record_id import named_by

        return named_by(self.records, through_ops=self.apply_ops)

    def record_ids(self) -> List[str]:
        """Every record's id: the one the dataset the config reads gives it (``file:///data/train#a.png``,
        ``$DATA_ROOT#train/a.png``), so two datasets of one config share no id. Its ops change no record's id."""
        return record_ids(self._named())

    def whole_ids(self) -> List[str]:
        """For every record, the id of the record it was cut from, as the dataset the config reads answers it."""
        return whole_ids(self._named())

    @property
    def record_ids_are_keys(self) -> bool:
        """Whether the ids are the dataset's own names for its records, not their places."""
        return has_record_keys(self._named())

    @property
    def produces(self) -> Dict[str, str]:
        """The entries the config's stream declares (its own ``produces``), ``{}`` when it declares none or the config
        cannot be read — loading the config builds the stream's classes and reads no record."""
        try:
            declared = getattr(self.records, "produces", None)
        except Exception:  # noqa: BLE001 - a config that cannot be read declares nothing; iterating says why
            return {}
        return dict(declared) if isinstance(declared, dict) else {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Record:
        record: Record = self.records[index]
        return record

    def __iter__(self) -> Iterator[Record]:
        return iter(self.records)


__all__ = ["ConfigStreamSource"]
