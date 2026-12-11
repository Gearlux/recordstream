"""``TagStore`` — words said about a dataset, a record or a part of a record, kept beside the data by its id.

A tag (``hard``, ``ambiguous``, ``suspect``) is something a person or a step says ABOUT a thing; it is no part of
the thing. So it is never written into the data — a Hugging Face dataset cannot be written to, a file is the
original — but kept in a folder of its own under the id the thing already has (:mod:`recordstream.record_id`):

* a dataset: its :func:`~recordstream.uri.dataset_uri` — ``hf://datasets/ylecun/mnist?split=train``;
* a record: ``<dataset>#<key>`` — ``$DATA_ROOT#captures/a/1.png``;
* a part of a record: ``<record id>@<entry>.<place>`` — ``$DATA_ROOT#captures/a/1.png@target.2``.

The store knows no level: an id is a text, and the three never meet.

On disk the folder holds one file per machine, ``<machine>.jsonl``, and each change of one id is one line::

    {"at": "2026-12-01T10:12:03.000000Z", "by": "curaitor", "id": "$DATA_ROOT#captures/a/1.png", "add": ["suspect"]}
    {"at": "2026-12-01T10:40:11.000000Z", "by": "annotaide", "id": "$DATA_ROOT#captures/a/1.png", "remove": ["suspect"]}

The tags an id has are every file's lines replayed in time order.

Design notes
------------
* **A change is a line ADDED, never a file rewritten.** Two programs open on the same data (a curation app and an
  annotation app) both write tags; a writer that rewrote the whole file would lose the tag the other wrote since it
  read. A line added under a lock on the file is never lost.
* **One file per machine.** A data folder synced between machines by size (rsync) would copy one machine's file
  over the other's when both added to one file. Each file grows on its own machine only, so both survive a sync.
* **A store sees what another wrote.** Every read compares the files' sizes and times with the ones it last read
  and reads them again when one changed — never a cache that outlives another writer's change.
* **A line without its end is unfinished.** A reader skips it (a writer is writing it, or died while it did); the
  next change on that machine drops it before it adds its own. A WHOLE line that is no change is refused, naming its
  file and line: a person edited the file, and guessing what they meant would be worse.
* **A tag is one word**, :data:`TAG_WORD`: a filter reads ``tags has hard, ambiguous`` as two words, so a comma or a
  space inside a tag cannot be searched for. Matching is case-insensitive there, so one spelling is kept here.
"""

import fcntl
import json
import os
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from loggair import get_logger

from recordstream.exceptions import RecordstreamError

logger = get_logger(__name__)

#: What a tag is: one word of lowercase letters, digits, ``-``, ``_`` and ``:``, starting with a letter or a digit.
TAG_WORD = re.compile(r"[a-z0-9][a-z0-9_:-]*")

#: The ending of a tag file; a file with another one in the folder is not read.
SUFFIX = ".jsonl"

#: The folder programs that share their tags keep them in: one store beside the data, read on every machine that
#: sets ``DATA_ROOT``. The one place it is written — every program that shares tags names it, never a copy.
SHARED_FOLDER = "$DATA_ROOT/tags"

_VARIABLE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")

_KINDS = ("add", "remove")
_BLOCK = 1 << 16

#: One change as read: when, the file, its line, the id, the words added, the words removed.
_Change = Tuple[str, str, int, str, List[str], List[str]]


class TagError(RecordstreamError, ValueError):
    """A tag store was given something that is no tag, no id or no folder, or holds a line that is no change."""


def _machine() -> str:
    """This machine's name, as its tag file is named: its host name, a character outside ``[A-Za-z0-9._-]`` a ``-``."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", socket.gethostname() or "machine")


def _now() -> str:
    """The time of a change, in UTC to the microsecond — texts that sort as the times they name."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def checked_tags(tags: Union[str, Iterable[str]], where: str = "TagStore") -> List[str]:
    """``tags`` as a list of words, each said once — a :class:`TagError` naming ``where`` and the first that is no tag.

    The one check of what a tag is: a program that takes tags from a person (a filter's words, a tag typed in) asks
    it before it stores or searches them.

    Args:
        tags: One tag or several.
        where: Who asks, named in the refusal.
    """
    words = [tags] if isinstance(tags, str) else list(tags)
    for word in words:
        if not isinstance(word, str) or not TAG_WORD.fullmatch(word):
            raise TagError(
                f"{where}: {word!r} is no tag — a tag is one word of lowercase letters, digits, '-', '_' and ':', "
                "starting with a letter or a digit."
            )
    return list(dict.fromkeys(words))


def _checked_ids(ids: Union[str, Iterable[str]]) -> List[str]:
    named = [ids] if isinstance(ids, str) else list(ids)
    for one in named:
        if not isinstance(one, str) or not one:
            raise TagError(f"TagStore: an id is a non-empty text, not {one!r}.")
    return list(dict.fromkeys(named))


def _changes(file: Path) -> List[_Change]:
    """The changes ``file`` holds, in its order. What follows its last line end is unfinished and skipped."""
    text = file.read_bytes().decode("utf-8", errors="replace")
    whole, _, unfinished = text.rpartition("\n")
    if unfinished:
        logger.debug(f"TagStore: {file} ends in a line without its end; it is skipped")
    found: List[_Change] = []
    for number, line in enumerate(whole.split("\n") if whole else [], start=1):
        if not line.strip():
            continue
        where = f"TagStore: {file}:{number}"
        try:
            change = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TagError(
                f"{where} is no tag change ({exc.msg}) — each line of a tag file is one JSON change."
            ) from exc
        if not isinstance(change, dict):
            raise TagError(f"{where} is no tag change — a change is a JSON object.")
        record_id, at = change.get("id"), change.get("at")
        if not isinstance(record_id, str) or not record_id:
            raise TagError(f"{where} names no id.")
        if not isinstance(at, str) or not at:
            raise TagError(f"{where} says no time (`at`).")
        kinds = [kind for kind in _KINDS if kind in change]
        if len(kinds) != 1:
            raise TagError(f"{where} must either `add` or `remove` tags, and not both.")
        words = change[kinds[0]]
        if not isinstance(words, list):
            raise TagError(f"{where}: `{kinds[0]}` is a list of tags.")
        words = checked_tags(words, where)
        added, removed = (words, []) if kinds[0] == "add" else ([], words)
        found.append((at, file.name, number, record_id, added, removed))
    return found


def _whole_length(fd: int, size: int) -> int:
    """How many bytes of the open file end at its last line end (0 when it holds none)."""
    end = size
    while end > 0:
        start = max(0, end - _BLOCK)
        at = os.pread(fd, end - start, start).rfind(b"\n")
        if at >= 0:
            return start + at + 1
        end = start
    return 0


class TagStore:
    """The tags of datasets, records and parts of records, kept in ``folder`` under their ids.

    A plain object a program makes for the folder it was told about: the apps that show records make one each, and
    every one of them sees what the others wrote. Nothing is read when it is made.

    Example::

        store = TagStore(folder="$DATA_ROOT/tags", by="curaitor")
        store.add(["$DATA_ROOT#captures/a/1.png", "$DATA_ROOT#captures/a/2.png"], "suspect")
        store.tags("$DATA_ROOT#captures/a/1.png")       # ['suspect']
        store.ids("suspect")                            # ['$DATA_ROOT#captures/a/1.png', '$DATA_ROOT#captures/a/2.png']

    Args:
        folder: The folder the tag files are in. ``~`` and ``$VAR`` are expanded; made by the first change.
        by: Who makes this store's changes (a program's name), written with each change.
    """

    def __init__(self, folder: str = "", by: str = "") -> None:
        # Lazy / zero-arg: store config only; the folder is read on first use and made by the first change.
        self.folder = str(folder)
        self.by = str(by)
        self._seen: Optional[Dict[str, Tuple[int, int]]] = None
        self._held: Dict[str, Dict[str, None]] = {}

    @property
    def path(self) -> Path:
        """``folder`` as a path, ``~`` and ``$VAR`` expanded; refused when empty or naming a variable that is not set
        — never a folder named after the variable, made where the program happens to run."""
        if not self.folder:
            raise TagError("TagStore: `folder` is empty — name the folder the tags are kept in.")
        unset = [name for name in _VARIABLE.findall(self.folder) if not os.environ.get(name)]
        if unset:
            raise TagError(
                f"TagStore: the folder {self.folder!r} names ${unset[0]}, which is not set — set it, or name another "
                "folder for the tags."
            )
        return Path(os.path.expanduser(os.path.expandvars(self.folder)))

    def _read(self) -> Dict[str, Dict[str, None]]:
        """``{id: {tag: None}}`` of every id that has a tag — the files read again when one changed."""
        folder = self.path
        files = sorted(folder.glob(f"*{SUFFIX}")) if folder.is_dir() else []
        seen = {}
        for file in files:
            status = file.stat()
            seen[file.name] = (status.st_size, status.st_mtime_ns)
        if seen != self._seen:
            changes: List[_Change] = []
            for file in files:
                changes.extend(_changes(file))
            changes.sort(key=lambda change: change[:3])  # by time; one time, by file then line
            held: Dict[str, Dict[str, None]] = {}
            for _at, _file, _line, record_id, added, removed in changes:
                words = held.setdefault(record_id, {})
                for word in added:
                    words[word] = None
                for word in removed:
                    words.pop(word, None)
            self._held = {record_id: words for record_id, words in held.items() if words}
            self._seen = seen
        return self._held

    def tags(self, record_id: str) -> List[str]:
        """The tags of ``record_id`` (a dataset's, a record's or a part's id), in the order they were added."""
        return list(self._read().get(record_id, {}))

    def ids(self, tag: str) -> List[str]:
        """Every id that has ``tag``, in the order each was first tagged."""
        (word,) = checked_tags(tag)
        return [record_id for record_id, words in self._read().items() if word in words]

    def tagged(self) -> Dict[str, List[str]]:
        """``{id: its tags}`` of every id that has a tag."""
        return {record_id: list(words) for record_id, words in self._read().items()}

    def add(self, ids: Union[str, Iterable[str]], tags: Union[str, Iterable[str]]) -> None:
        """Give each of ``ids`` each of ``tags``; a tag an id already has is left as it is.

        Args:
            ids: One id or several.
            tags: One tag or several.
        """
        self._change(ids, tags, "add")

    def remove(self, ids: Union[str, Iterable[str]], tags: Union[str, Iterable[str]]) -> None:
        """Take each of ``tags`` from each of ``ids``; a tag an id does not have is left as it is.

        Args:
            ids: One id or several.
            tags: One tag or several.
        """
        self._change(ids, tags, "remove")

    def _change(self, ids: Union[str, Iterable[str]], tags: Union[str, Iterable[str]], kind: str) -> None:
        named, words = _checked_ids(ids), checked_tags(tags)
        held = self._read()
        at = _now()
        lines: List[str] = []
        for record_id in named:
            has = held.get(record_id, {})
            changing = [word for word in words if (word in has) == (kind == "remove")]
            if changing:
                change: Dict[str, Any] = {"at": at, "by": self.by, "id": record_id, kind: changing}
                lines.append(json.dumps(change, ensure_ascii=False) + "\n")
        if lines:
            self._append("".join(lines).encode("utf-8"))

    def _append(self, data: bytes) -> None:
        """Add ``data`` to this machine's file under a lock, after dropping a line left without its end."""
        folder = self.path
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / f"{_machine()}{SUFFIX}"
        fd = os.open(file, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                size = os.fstat(fd).st_size
                if size and os.pread(fd, 1, size - 1) != b"\n":
                    whole = _whole_length(fd, size)
                    logger.debug(f"TagStore: {file} ended in a line without its end; it is dropped")
                    os.ftruncate(fd, whole)
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view) :]
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


#: The shared stores this process holds, by expanded folder and writer: one kept per process reads the files again only
#: when another writer changed them.
_SHARED: Dict[Tuple[str, str], TagStore] = {}


def shared_store(by: str) -> TagStore:
    """The one store every program keeps its tags in (:data:`SHARED_FOLDER`), its changes written as ``by`` — the
    same object for the same ``DATA_ROOT`` and writer for the life of the process. A ``DATA_ROOT`` that is not set is
    refused when the store is first read or changed, naming the variable."""
    key = (os.path.expandvars(SHARED_FOLDER), str(by))
    if key not in _SHARED:
        _SHARED[key] = TagStore(folder=SHARED_FOLDER, by=by)
    return _SHARED[key]


__all__ = ["SHARED_FOLDER", "SUFFIX", "TAG_WORD", "TagError", "TagStore", "checked_tags", "shared_store"]
