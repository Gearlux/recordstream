"""
RecordStream sources — the classes that yield (or derive a view of) record dicts.

One class per module, re-exported here so ``from recordstream.sources import X`` keeps
working; the canonical dotted path a config / form-spec / MCP schema spells out is the
SUBMODULE one (``!class:recordstream.sources.huggingface.HuggingFaceSource``), exactly as
for :mod:`recordstream.ops`. Both spellings resolve — ``confluid.resolve_class`` falls back
to a module-path import, and this package re-exports every name — but generated configs and
the enrichment table key on the submodule path, because that is what ``cls.__module__`` says.

Submodules:
    - recordstream.sources.files: FilesSource (a plain list of file paths)
    - recordstream.sources.grouped: GroupedFilesSource (a folder of files, a group folder ONE record), GroupedSource
      (any indexable source, the groups a groups file names ONE record each)
    - recordstream.sources.huggingface: HuggingFaceSource (+ the METADATA_ALL_FEATURES sentinel)
    - recordstream.sources.identified: IdentifiedSource (a source's records, each carrying its record id)
    - recordstream.sources.split: DatasetSplit (+ the SplitName Literal)
    - recordstream.sources.range: RangeSource (a contiguous ``[start:stop)`` slice)
    - recordstream.sources.repeat: RepeatSource (a source read several times over, each copy under its own id)
    - recordstream.sources.picked: PickedSource (the records of a source named by their ids)
    - recordstream.sources.selected: SelectedRecordsSource (the records a SelectedRecordsSink kept, read back from its
      folder)
    - recordstream.sources.tagged: TaggedSource (a source's records, each carrying its tags from a tag store)
    - recordstream.sources.concat: ConcatSource (several indexable sources end to end)
    - recordstream.sources.difference: DifferenceSource (one source less the records another carries)
    - recordstream.sources.distinct: DistinctSource (the first record of every value of some entries)
    - recordstream.sources.filter: FilterSource (the records whose entry holds some values, or that carry the entry)
    - recordstream.sources.where: WhereSource (the records that meet conditions on their entries: all, any, not)
    - recordstream.sources.interleaved: InterleavedSource (every record, its classes taking turns a few at a time)
    - recordstream.sources.random_order: RandomOrderSource (every record, in a random order of one seed)
    - recordstream.sources.ordered: OrderedSource (every record, the ones a file of ids names first, in its order)
    - recordstream.sources.draw: DrawSource (a generator's settings drawn anew per record)
    - recordstream.sources.piece: PieceSource (every piece of every picture of a source, side by side, with its boxes)
    - recordstream.sources.example: ExamplePicture (an example record a host shows a step on)
    - recordstream.sources.selection: FileSelection (the files of several folders, limited the same way everywhere)

``__all__`` below is load-bearing, not decoration: a visual editor's node bridge scans this
module in two passes, and the first (``recordstream.discovery.scan_module``) filters on
``member.__module__``, so it sees NOTHING here now that the classes live in submodules. The
second pass — the one that surfaces these nodes — walks exactly this ``__all__``.
"""

from recordstream.sources.concat import ConcatSource
from recordstream.sources.config import ConfigStreamSource
from recordstream.sources.difference import CompareBy, DifferenceSource
from recordstream.sources.distinct import DistinctSource
from recordstream.sources.draw import DrawSource
from recordstream.sources.example import ExamplePicture
from recordstream.sources.files import FilesSource
from recordstream.sources.filter import FilterSource
from recordstream.sources.grouped import GroupedFilesSource, GroupedSource
from recordstream.sources.huggingface import METADATA_ALL_FEATURES, HuggingFaceSource
from recordstream.sources.identified import IdentifiedSource
from recordstream.sources.interleaved import InterleavedSource
from recordstream.sources.ordered import OrderedSource
from recordstream.sources.picked import PickedSource
from recordstream.sources.piece import PieceSource
from recordstream.sources.random_order import RandomOrderSource
from recordstream.sources.range import RangeSource
from recordstream.sources.repeat import RepeatSource
from recordstream.sources.selected import SelectedRecordsSource
from recordstream.sources.selection import FileSelection
from recordstream.sources.split import DatasetSplit, SplitName
from recordstream.sources.tagged import TaggedSource
from recordstream.sources.where import WhereSource

__all__ = [
    "CompareBy",
    "ConcatSource",
    "ConfigStreamSource",
    "DatasetSplit",
    "DifferenceSource",
    "DistinctSource",
    "DrawSource",
    "ExamplePicture",
    "FileSelection",
    "FilterSource",
    "GroupedFilesSource",
    "GroupedSource",
    "HuggingFaceSource",
    "IdentifiedSource",
    "InterleavedSource",
    "FilesSource",
    "METADATA_ALL_FEATURES",
    "OrderedSource",
    "PickedSource",
    "PieceSource",
    "RandomOrderSource",
    "RangeSource",
    "RepeatSource",
    "SelectedRecordsSource",
    "SplitName",
    "TaggedSource",
    "WhereSource",
]
