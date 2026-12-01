"""``TaggedSource`` — a source's records, each carrying its own tags from a tag store."""

from typing import Any, Collection, Dict, Iterator, List, Optional, Tuple, Union

from confluid import configurable

from recordstream.items import Record
from recordstream.sources.base import _guard_live_source


@configurable(category="source")
class TaggedSource:
    """The records of ``source``, each with its own tags (a :class:`~recordstream.storage.tags.TagStore`'s) under
    ``key`` — and, when ``having`` or ``without`` names tags, only the records they keep.

    A record's tags are the ones kept for its record id (:func:`~recordstream.record_id.record_ids`), a list of words,
    empty when it has none. A dataset's tags and a part's (a box's) are kept under their own ids and are not a
    record's. Nothing else in a record changes.

    The records are picked by id, so ``having`` / ``without`` read no record, and the ids, the dataset and a walk of
    some entries (:func:`~recordstream.projection.project`) come through the source, as for every view; a walk of the
    tags alone reads no record at all. The ids and the tags are read once, on first use: the records do not change
    while the source is read, and :meth:`reset` reads them again.

    A source whose ids are the records' PLACES (``has_record_keys`` is false) is refused on first use: a tag kept for
    a place would be another record's once the dataset's records or their order change.

    YAML::

        source: !class:recordstream.sources.tagged.TaggedSource
          store: $DATA_ROOT/tags
          without: [junk]
          source: !class:recordstream.sources.files.FilesSource
            root: $DATA_ROOT/captures

    Args:
        source: The indexable source whose records are tagged (validated lazily on first use).
        store: The folder of the tag store; ``~`` and ``$VAR`` are expanded.
        key: The entry each record's tags are written under.
        having: Keep only the records that have ANY of these tags; empty keeps every record.
        without: Drop the records that have any of these tags.
    """

    def __init__(
        self,
        source: Any = None,
        store: str = "",
        key: str = "tags",
        having: Optional[List[str]] = None,
        without: Optional[List[str]] = None,
    ) -> None:
        # Lazy / zero-arg: store config only; the ids and the tags are read on first use.
        self.source = source
        self.store = store
        self.key = key
        self.having = having
        self.without = without
        self._listed: Optional[Tuple[List[str], Dict[str, List[str]]]] = None
        self._indices: Optional[List[int]] = None

    def reset(self) -> None:
        """Forget the ids and the tags read, so the next use reads them again."""
        self._listed = None
        self._indices = None

    def _read(self) -> Tuple[List[str], Dict[str, List[str]]]:
        """The source's record ids and the store's ``{id: tags}``, read once."""
        if self._listed is None:
            from recordstream.record_id import has_record_keys, record_ids
            from recordstream.storage.tags import TagError, TagStore

            source = self.source
            _guard_live_source(source, "TaggedSource.source")
            if source is None or not hasattr(source, "__len__") or not hasattr(source, "__getitem__"):
                raise TypeError(
                    f"TaggedSource requires a source supporting __len__ and __getitem__; got {type(source).__name__}"
                )
            ids = record_ids(source)
            if ids and not has_record_keys(source):
                raise TagError(
                    f"TaggedSource: the source names its records by their place ({ids[0]!r}, …): a tag kept for a "
                    "place would be another record's once the dataset changes. Read the dataset through a source that "
                    "names its records (a folder of files), or pin a Hugging Face dataset to a commit "
                    "(`revision: <its 40-character hash>`)."
                )
            self._listed = (ids, TagStore(folder=self.store).tagged())
        return self._listed

    @property
    def indices(self) -> List[int]:
        """The source's places of the records kept, ascending — worked out on first use and kept."""
        if self._indices is None:
            from recordstream.storage.tags import checked_tags

            having = checked_tags(self.having or [], "TaggedSource.having")
            without = checked_tags(self.without or [], "TaggedSource.without")
            ids, tags = self._read()
            kept = []
            for place, record_id in enumerate(ids):
                own = tags.get(record_id, [])
                if having and not any(word in own for word in having):
                    continue
                if any(word in own for word in without):
                    continue
                kept.append(place)
            self._indices = kept
        return self._indices

    def _tags_at(self, place: int) -> List[str]:
        ids, tags = self._read()
        return list(tags.get(ids[place], []))

    @property
    def produces(self) -> Union[Dict[str, str], tuple]:
        """The source's entries plus the tags', in the source's own spelling (a mapping or a tuple of keys)."""
        declared = getattr(self.source, "produces", None)
        if isinstance(declared, dict):
            return {**declared, self.key: "list"}
        return tuple(declared or ()) + (self.key,)

    def project(self, keys: Collection[str]) -> Iterator[Record]:
        """Yield each record kept carrying only ``keys`` — the tags from the store, the rest through the source's
        own walk (:func:`~recordstream.projection.project_indices`); the tags alone read no record."""
        from recordstream.projection import project_indices

        places = self.indices
        others = [key for key in keys if key != self.key]
        wanted = self.key in keys
        if not others:
            for place in places:
                yield {self.key: self._tags_at(place)} if wanted else {}
            return
        for place, record in zip(places, project_indices(self.source, others, places)):
            yield {**record, self.key: self._tags_at(place)} if wanted else record

    def __iter__(self) -> Iterator[Record]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int) -> Record:
        place = self.indices[index]
        return {**self.source[place], self.key: self._tags_at(place)}

    def __len__(self) -> int:
        return len(self.indices)
