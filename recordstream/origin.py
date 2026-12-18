"""What a written dataset was made from: its origin file.

A run that writes a dataset (:class:`~recordstream.processing.DatasetProcessor` with a dataset sink) keeps one plain
YAML file with it — ``origin.yaml`` inside a folder it writes, ``<file>.origin.yaml`` beside a file it writes (the
sink says where: :meth:`~recordstream.storage.base.DatasetStorage.origin_path`) — and the run's complete config beside
that, ``origin.config.yaml`` (``<file>.origin.config.yaml``), as confluid dumps it, which ``recordstream run`` runs
again::

    from: $DATA_ROOT#captures          # the source dataset (record_id.dataset_id); null where it names none
    ids: keys                          # keys: its records are named by their files; places: by their place
    config: origin.config.yaml
    made: 2026-12-17T16:02:11+0100
    status: done                       # running, done, stopped or failed
    records: 1234
    code: {recordstream: 5ac343e, confluid: 44e25af (changed)}

Each record written names the record of the source it was made of (``source_id``,
:func:`recordstream.record_id.sourced`): the dataset says WHICH dataset, the record which of its records. A dataset
made from another written one is followed back one dataset at a time. A dataset made outside recordstream may say its
origin the same way: a hand-written ``origin.yaml``.

Design notes
------------
* **The folder is the sink's**: the processor asks it where the file goes and knows no folder itself.
* **Written at the start and again at the end**, so a run that never ended still says what it was making.
* **A rerun into the same dataset writes the file again**: the file says how the dataset was last made.
* **A path under a named root is written ``$NAME/…``** (:func:`contracted`), what ``os.path.expandvars`` reads back.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import yaml
from loggair import get_logger

logger = get_logger(__name__)

#: The origin file inside a folder dataset.
ORIGIN = "origin.yaml"
#: What the origin file's name adds to the name of a one-file dataset it lies beside.
ORIGIN_SUFFIX = ".origin.yaml"
#: What the config file's name is, in place of the origin file's ``.yaml``.
CONFIG_SUFFIX = ".config.yaml"
#: How long one ``git`` question may take before the commit is left out.
GIT_TIMEOUT_SECONDS = 10.0


class Origin:
    """What one run writes into a dataset's origin file — asked once, written at the start and at the end.

    Args:
        path: Where the sink keeps the origin file (``DatasetStorage.origin_path``).
        runs: The object the run runs (a processor), whose complete config is kept; ``None`` keeps none.
        source: The source the run reads (its WHOLE source): what names the dataset it was made from.
    """

    def __init__(self, path: str | Path, runs: Any = None, source: Any = None) -> None:
        self.path = Path(path)
        self.made = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.source = _dataset_of(source)
        self.ids = _ids_of(source)
        self.config = _dumped(runs)
        self.code = code()

    def fields(self, config: str | None, status: str, records: int) -> dict[str, Any]:
        """The origin file's fields: the config file's name, how the run stands (``status``) and ``records`` written."""
        return {
            "from": self.source,
            "ids": self.ids,
            "config": config,
            "made": self.made,
            "status": status,
            "records": records,
            "code": self.code,
        }

    def keep(self, status: str, records: int) -> Path:
        """Write the origin file and the config beside it, each whole or not at all.

        Args:
            status: ``running``, ``done``, ``stopped`` or ``failed``.
            records: How many records the run wrote so far.
        """
        path = self.path
        config = None
        if self.config is not None:
            config_path = config_path_of(path)
            _write_whole(config_path, self.config)
            config = config_path.name
        _write_whole(path, yaml.safe_dump(self.fields(config, status, records), sort_keys=False))
        return path


def config_path_of(origin: str | Path) -> Path:
    """Where the config of the origin file ``origin`` lies: beside it, ``origin.config.yaml``."""
    origin = Path(origin)
    stem = origin.name.removesuffix(".yaml")
    return origin.with_name(stem + CONFIG_SUFFIX)


def is_origin_file(path: str | Path) -> bool:
    """Whether the file at ``path`` is an origin file or its config — inside a folder (``origin.yaml``,
    ``origin.config.yaml``) or beside a file (``<file>.origin.yaml``, ``<file>.origin.config.yaml``): what a write keeps
    of where its dataset came from, never one of its records. Its name alone decides."""
    name = Path(path).name
    config = config_path_of(ORIGIN).name
    return name in (ORIGIN, config) or name.endswith((ORIGIN_SUFFIX, "." + config))


def origin_path_of(dataset: str | Path) -> Path:
    """Where the origin file of the dataset at ``dataset`` lies: inside a folder, beside a file."""
    dataset = Path(dataset)
    return dataset / ORIGIN if dataset.is_dir() else dataset.with_name(dataset.name + ORIGIN_SUFFIX)


def read_origin(path: str | Path) -> dict[str, Any] | None:
    """The origin file at ``path`` (or of the dataset at ``path``), ``None`` where there is none."""
    path = Path(path)
    if not path.name.endswith(".yaml") or path.is_dir():
        path = origin_path_of(path)
    if not path.is_file():
        return None
    found = yaml.safe_load(path.read_text())
    return found if isinstance(found, dict) else None


def origin_near(file: str | Path) -> Path | None:
    """The origin file of the dataset the file at ``file`` belongs to, ``None`` where none is found. Three places are
    asked, one stat each: beside the file (a one-file dataset, ``<file>.origin.yaml``), in its folder (a folder of
    files) and in the folder above (a folder of record folders, as ``DirectorySink`` writes)."""
    file = Path(file)
    for candidate in (file.with_name(file.name + ORIGIN_SUFFIX), file.parent / ORIGIN, file.parent.parent / ORIGIN):
        if candidate.is_file():
            return candidate
    return None


def contracted(text: str) -> str:
    """``text`` with each named root's folder written ``$NAME`` (``/data/set/x`` → ``$DATA_ROOT/x``), where the folder
    ends at a ``/`` or the text's end — what ``os.path.expandvars`` reads back. A root is matched as it is set and as it
    resolves (a link in its path), the longest first, so a root inside another names a path by the nearer.
    """
    from recordstream.record_id import ROOT_VARS

    roots = []
    for name in ROOT_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            for spelling in {os.path.abspath(os.path.expanduser(value)), str(Path(value).expanduser().resolve())}:
                roots.append((name, spelling.rstrip("/") or "/"))
    for name, root in sorted(roots, key=lambda pair: len(pair[1]), reverse=True):
        at = text.find(root)
        while at != -1:
            after = at + len(root)
            if after == len(text) or text[after] in "/'\"\n":
                text = text[:at] + f"${name}" + text[after:]
                at = text.find(root, at + len(name) + 1)
            else:
                at = text.find(root, after)
    return text


def code() -> dict[str, str]:
    """The git checkouts this process runs code from: every distribution installed editable (PEP 610) that a loaded
    module lies in, by name, as its short commit — ``(changed)`` added where the checkout holds changes to tracked
    files; a checkout git cannot read is left out."""
    from importlib import metadata

    files = [str(Path(found).resolve()) for found in map(_file_of, list(sys.modules.values())) if found]
    found: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        folder = _editable_folder(dist)
        if not name or name in found or folder is None:
            continue
        prefix = str(folder.resolve()) + os.sep
        if any(path.startswith(prefix) for path in files):
            commit = _commit(folder)
            if commit is not None:
                found[name] = commit
    return dict(sorted(found.items()))


def _dataset_of(source: Any) -> str | None:
    """The name the source dataset is kept under (``dataset_id``), ``None`` where it names none."""
    from recordstream.record_id import dataset_id

    if source is None:
        return None
    try:
        return dataset_id(source)
    except Exception as unnamed:  # noqa: BLE001 - a dataset is written whatever its source can say of itself
        logger.debug(f"the origin names no source dataset: {unnamed}")
        return None


def _ids_of(source: Any) -> str | None:
    """``keys`` where the source names its records by their own names (files), ``places`` where by their place."""
    from recordstream.record_id import has_record_keys

    if source is None:
        return None
    try:
        return "keys" if has_record_keys(source) else "places"
    except Exception:  # noqa: BLE001 - a source that names no record says nothing
        return None


def _dumped(runs: Any) -> str | None:
    """The complete config of ``runs`` as confluid dumps it, roots ``$NAME``; ``None`` for none or one that does not
    dump (said in the log: the run goes on)."""
    if runs is None:
        return None
    try:
        from confluid import dump

        return contracted(dump(runs, qualified=True))
    except Exception as exc:  # noqa: BLE001 - a run never fails for the config it keeps
        logger.info(f"the origin keeps no config: {type(runs).__name__} does not dump ({exc})")
        return None


def _write_whole(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(text)
    os.replace(partial, path)


def _file_of(module: Any) -> str | None:
    """The file a module was loaded from; ``None`` for one loaded from none (a namespace package, a built-in)."""
    found = getattr(module, "__file__", None)
    return found if isinstance(found, str) else None


def _editable_folder(dist: Any) -> Path | None:
    """The folder an editable install points at (PEP 610 ``direct_url.json``), else ``None``."""
    text = dist.read_text("direct_url.json")
    if not text:
        return None
    try:
        found = json.loads(text)
    except ValueError:
        return None
    url = found.get("url", "")
    if not (found.get("dir_info") or {}).get("editable") or not url.startswith("file:"):
        return None
    return Path(unquote(urlparse(url).path))


def _commit(folder: Path) -> str | None:
    """The short commit a git checkout is at, ``(changed)`` added where it holds changes; ``None`` where git cannot
    say."""
    try:
        commit = _git(folder, "rev-parse", "--short", "HEAD")
        changed = bool(_git(folder, "status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{commit} (changed)" if changed else commit


def _git(folder: Path, *words: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(folder), *words], capture_output=True, text=True, check=True, timeout=GIT_TIMEOUT_SECONDS
    )
    return done.stdout.strip()


__all__: list[str] = [
    "CONFIG_SUFFIX",
    "ORIGIN",
    "ORIGIN_SUFFIX",
    "Origin",
    "code",
    "config_path_of",
    "contracted",
    "is_origin_file",
    "origin_near",
    "origin_path_of",
    "read_origin",
]
