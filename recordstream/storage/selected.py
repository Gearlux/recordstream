"""``SelectedRecordsSink`` — which records of a source a run kept, by id, beside the source they name: none copied."""

import copy
from pathlib import Path
from typing import Any, ClassVar, List, Tuple, Union

import confluid
import yaml
from loggair import get_logger

from recordstream.items import Record, item_value
from recordstream.record_id import RECORD_ID
from recordstream.storage.base import DatasetStorage, DataSink, size_text

logger = get_logger(__name__)

#: The file a :class:`SelectedRecordsSink` writes in its folder, and
#: :class:`~recordstream.sources.selected.SelectedRecordsSource` reads.
SELECTED_FILE = "selected.yaml"

_HEADER = (
    "# The records a run kept, by id, of the source below — written by recordstream's SelectedRecordsSink, read\n"
    "# back by recordstream.sources.selected.SelectedRecordsSource. Run the graph that wrote it again to write it\n"
    "# anew.\n"
)


def _unfiltered(source: Any) -> Any:
    """``source`` without the sources in its chain that only leave records out (a range, a filter, a split): the ids
    name the records kept, and such a source changes no id — while read anew it may keep others, and a cut over it then
    holds no record of an id written. An order stays. ``source`` itself is left as it is."""
    from recordstream.sources.base import KeptSource, ReorderedSource

    below = getattr(source, "source", None)
    if below is None:
        return source
    if isinstance(source, KeptSource) and not isinstance(source, ReorderedSource):
        return _unfiltered(below)
    found = _unfiltered(below)
    if found is below:
        return source
    made = copy.copy(source)
    made.source = found
    return made


# category="sink": surfaced by visual editors as a sink node docking into a DatasetProcessor's sink slot.
@confluid.configurable(category="sink")
class SelectedRecordsSink(DatasetStorage, DataSink):
    """Write WHICH records a run kept — their ids — and the source they are records of, never the records.

    A part of a dataset chosen by a filter, a range or a split is the dataset's own records: writing them again
    copies data that is already there. This sink writes one small file, ``<path>/selected.yaml`` —
    ``<path>/<split>/selected.yaml`` for a part of a split — holding ``source`` (the source the ids name records of,
    as confluid writes it, by importable class names, without the filters in it: they change no id) and ``ids``
    (each kept record's id, in the order written).
    :class:`~recordstream.sources.selected.SelectedRecordsSource` reads the folder back as those records of that source.

    A record's id is its :data:`~recordstream.record_id.RECORD_ID` entry. A run whose stream holds no op, or
    filter steps alone, hands the sink each record's id itself, read off the source
    (:func:`~recordstream.record_id.record_ids`); under any other op, read the stream through
    :class:`~recordstream.sources.IdentifiedSource`. A view (a filter, a range, a split) keeps the
    ids of the source it reads. The records are read back in the source's order, whatever order the run wrote them in
    (a split shuffles its parts); a run whose order is its result says ``ordered``, which the file then holds, and they
    are read back as written. The sink reads nothing else of a record (:attr:`reads`), so a run walks the stream
    for the ids alone and no record is built in full where the stream can answer that cheaply.

    Args:
        path: The folder the file is written into (created at flush); the file that is there is replaced.
        source: The source the ids name records of — the one the kept records were read from.
        split: The part of a split this sink writes (``train``, ``val``, …), in a folder of that name under ``path``;
            ``""`` for none, the file right in ``path``.
        ordered: The order the records are written in is kept: the folder is read back in it.
    """

    #: What reads a folder this sink wrote back (``DatasetStorage.read_by``).
    read_by = "recordstream.sources.selected.SelectedRecordsSource"
    #: The one entry this sink reads of a record (``DatasetStorage.reads``).
    reads: ClassVar[Tuple[str, ...]] = (RECORD_ID,)

    def __init__(self, path: Union[str, Path] = "", source: Any = None, split: str = "", ordered: bool = False) -> None:
        # Partial / zero-arg: store config only; nothing is written before flush().
        self.path = str(path)
        self.source = source
        self.split = split
        self.ordered = ordered
        self._ids: List[str] = []

    @property
    def file(self) -> Path:
        """The file this sink writes: in its split's folder under ``path`` when it writes one."""
        folder = Path(self.path).expanduser()
        return (folder / self.split if self.split else folder) / SELECTED_FILE

    def write(self, record: Record) -> None:
        """Note the record's id.

        Raises:
            ValueError: the record carries no id."""
        if RECORD_ID not in record:
            raise ValueError(
                f"SelectedRecordsSink: a record carries no {RECORD_ID!r} entry — read the run's stream through "
                f"recordstream.sources.IdentifiedSource, so each record carries its id"
            )
        self._ids.append(str(item_value(record[RECORD_ID])))

    def planned_changes(self) -> List[str]:
        """What a run changes on disk: the file that is there is replaced — one ``delete <file> (<size>)`` line;
        nothing when there is none. Asking changes nothing."""
        if not self.path or not self.file.is_file():
            return []
        return [f"delete {self.file} ({size_text(self.file.stat().st_size)})"]

    def flush(self) -> None:
        """Write the file: the source and the ids noted.

        Raises:
            ValueError: no folder, or no source, is named."""
        if not self.path:
            raise ValueError("SelectedRecordsSink: `path` is empty — name the folder the ids are written into")
        if self.source is None:
            raise ValueError("SelectedRecordsSink: `source` is empty — name the source the ids are records of")
        described = yaml.safe_load(confluid.dump(_unfiltered(self.source), qualified=True))
        target = self.file
        target.parent.mkdir(parents=True, exist_ok=True)
        held = {"source": described, **({"ordered": True} if self.ordered else {}), "ids": self._ids}
        text = yaml.safe_dump(held, sort_keys=False, allow_unicode=True)
        target.write_text(_HEADER + text)
        logger.debug(f"SelectedRecordsSink: {len(self._ids)} id(s) written to {target}")
