"""``SelectedRecordsSource`` — the records a ``SelectedRecordsSink`` kept, read back by id from their source."""

import os
from pathlib import Path
from typing import Any, Collection, Iterator, List, Optional
from urllib.parse import quote

import confluid
from confluid import configurable

from recordstream.items import Record
from recordstream.projection import project
from recordstream.record_id import record_ids, whole_ids
from recordstream.sources.picked import PickedSource
from recordstream.storage.base import DataSource
from recordstream.storage.selected import SELECTED_FILE


@configurable(category="source")
class SelectedRecordsSource:
    """The records a :class:`~recordstream.storage.selected.SelectedRecordsSink` kept, read back from its folder.

    The folder holds ``selected.yaml``: the source the records are of, as confluid wrote it, and their ids — or, for a
    run written in the parts of a split, a folder per part holding one. This source builds that source and reads the
    records named through a :class:`~recordstream.sources.picked.PickedSource` over it — so nothing was copied, a
    record keeps its id, and the records are read where the source reads them. With no ``split`` named, a folder of
    parts reads every part, end to end, the parts by name. An id that source no longer holds is refused when the
    records are first asked for, as ``PickedSource`` refuses it. The records come in the source's order; a folder whose
    run kept its order (the sink's ``ordered``) is read in that order.

    The file is read and the source built on first use, never at construction.

    Args:
        folder: The folder a ``SelectedRecordsSink`` wrote (``~`` and ``$VAR`` expanded).
        split: The part of a split to read, a folder of that name in ``folder``; ``""`` for the folder's own file,
            else every part's.
        otherwise: What is read where the folder holds no ids but records of its own — the source that reads those.
    """

    def __init__(self, folder: str = "", split: str = "", otherwise: Optional[DataSource] = None) -> None:
        # Lazy / zero-arg: store config only; the file is read on first use.
        self.folder = folder
        self.split = split
        self.otherwise = otherwise
        self._selected: Any = None

    @property
    def dataset_uri(self) -> Optional[str]:
        """What this source reads, as a ``file://`` URI of its folder — ``?split=<part>`` for one part of a split;
        ``None`` with no folder. The folder of ids IS the dataset a run trained on (a version written as the records it
        kept), so it is named, never the source those ids are of. Pure string work: the folder's file is not read, so
        a source not yet used answers too (a run's manifest asks it as the run starts)."""
        if not self.folder:
            return None
        uri = Path(os.path.expandvars(os.path.expanduser(self.folder))).resolve().as_uri()
        return f"{uri}?split={quote(self.split)}" if self.split else uri

    @property
    def selected(self) -> Any:  # a PickedSource, a ConcatSource of one per part, or ``otherwise``
        """The records named, of the source named — read from the folder's file once: a :class:`PickedSource`, or,
        for every part of a split, a ``ConcatSource`` of one per part; for a folder without ids, ``otherwise``.

        Raises:
            ValueError: no folder is named.
            FileNotFoundError: the folder holds no file of ids, and no ``otherwise`` is named."""
        if self._selected is None:
            if not self.folder:
                raise ValueError(
                    "SelectedRecordsSource: `folder` is empty — name the folder a SelectedRecordsSink wrote"
                )
            folder = Path(os.path.expandvars(os.path.expanduser(self.folder)))
            folder = folder / self.split if self.split else folder
            own = folder / SELECTED_FILE
            parts = [] if self.split or own.is_file() else sorted(folder.glob(f"*/{SELECTED_FILE}"))
            if parts:
                from recordstream.sources.concat import ConcatSource

                self._selected = ConcatSource(sources=[_selected_in(file) for file in parts])
            elif own.is_file():
                self._selected = _selected_in(own)
            elif self.otherwise is not None:
                self._selected = confluid.flow(self.otherwise)
            else:
                raise FileNotFoundError(f"SelectedRecordsSource: {own} is not there — the folder holds no ids written")
        return self._selected

    @property
    def class_names(self) -> List[str]:
        """The class names of the records named, as the source they are of carries them
        (:func:`~recordstream.class_names`); empty when it carries none, or while there is no folder to read — reading
        a record is what refuses that."""
        from recordstream.projection import class_names

        try:
            return class_names(self.selected) or []
        except (FileNotFoundError, ValueError):
            return []

    def record_ids(self) -> List[str]:
        """The records' ids: the ones the folder names, in the source's order — in the run's, where the file says
        ``ordered``."""
        return record_ids(self.selected)

    def whole_ids(self) -> List[str]:
        """For every record, the id of the record it was cut from, as the source named in the folder answers it."""
        return whole_ids(self.selected)

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """Yield the records carrying only ``keys``, through the source's own walk."""
        yield from project(self.selected, keys)

    def __iter__(self) -> Iterator[Record]:
        yield from self.selected  # a ConcatSource is walked by index, to its IndexError

    def __getitem__(self, index: int) -> Any:
        return self.selected[index]

    def __len__(self) -> int:
        return len(self.selected)


def _selected_in(file: Path) -> PickedSource:
    """The records a ``selected.yaml`` names, of the source it names. The ids are read as written: an id naming its
    root by a variable (``$DATA_ROOT#a.txt``) keeps the variable — confluid would fill it in, so only the source is
    built through confluid. A place either names from the file's own folder (``${here:../shop}``) is that folder."""
    written = confluid.load(file, until="raw") or {}
    ids = [str(one) for one in written.get("ids") or []]
    source = confluid.load({"source": written["source"]})["source"]
    return PickedSource(source=source, ids=ids, as_listed=bool(written.get("ordered")))


__all__ = ["SelectedRecordsSource"]
