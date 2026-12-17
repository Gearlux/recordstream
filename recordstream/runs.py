"""A run names itself — and what it made says so.

A run of a dataset (``recordstream run``, or a :class:`~recordstream.processing.DatasetProcessor` run from a program)
has an id. While it lasts it is :func:`current_run` where it was started — its thread, or the task of a host that
runs several at once — and ``$RECORDSTREAM_RUN`` in the processes it starts (its workers, the runs a workflow step
starts: each is handed the id), so every step of a record's trail made in it names it
(:func:`recordstream.record_id.derive`). A sink that writes a dataset keeps the run's MANIFEST beside what it wrote,
``<the folder it lies in>/.recordstream/runs/<run>.yaml``: the config, the keys typed on the command line, the run
it ran within, when it started, how it ended, how many records it wrote and the packages it ran on — each loaded
distribution's version, and for one installed from a git checkout (editable) the commit and whether the checkout
held changes. Beside it, ``<run>/config.yaml`` keeps the COMPLETE config of what the run ran — every setting of every
object, defaults included, as confluid dumps it — which the manifest names with its digest (``config_dump``); run it
again with ``recordstream run``. The records carry only the id, so a manifest is written once per run and folder, not
once per record.

Design notes
------------
* **The folder is the sink's.** A run knows no folder: the processor asks its sink to keep the run
  (:meth:`~recordstream.storage.base.DatasetStorage.keep_run`), and a sink keeping none says so by naming no folder.
* **The manifest is written at the start and again at the end**, so a run that never ended still leaves its
  config beside the records that name it, with ``status: running``.
* **A run started inside another names it** (``within``): in the same process the run around it, in a process a run
  started the variable it was handed.
* **The complete config is its own file**, confluid's format (``_target_`` names) beside the manifest, which stays
  plain YAML. A path under a named root is written ``$NAME/…`` (:func:`contracted`), what ``os.path.expandvars`` reads
  back. A run whose object confluid cannot dump keeps no config file and says so in the log.
* **The running process's environment is never changed.** A host (a web app) runs several jobs at once, each in a
  thread: a run is a context variable there, and the id reaches a process only through what starts it — a pool's
  initializer, a step's environment (:func:`run_environment`).
"""

import contextvars
import hashlib
import json
import os
import platform
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
from urllib.parse import unquote, urlparse

import yaml
from loggair import get_logger

logger = get_logger(__name__)

#: The variable a run is named by in the processes it starts.
RUN_VARIABLE = "RECORDSTREAM_RUN"
#: Where a folder keeps the manifests of the runs that wrote it, under the folder.
MANIFESTS = Path(".recordstream") / "runs"
#: The complete config of a run, beside its manifest: ``<MANIFESTS>/<run>/<CONFIG_DUMP>``.
CONFIG_DUMP = "config.yaml"
#: How long one ``git`` question may take before the commit is left out.
GIT_TIMEOUT_SECONDS = 10.0
#: How many folders above a file :func:`manifest_near` asks for a run's manifest.
MANIFEST_LEVELS = 4

_RUNNING: "contextvars.ContextVar[Optional[Run]]" = contextvars.ContextVar("recordstream_run", default=None)
_PACKAGES: Dict[str, Dict[str, Dict[str, Any]]] = {}  # what each run ran on, looked up once per run
_DUMPS: Dict[str, Optional[str]] = {}  # each run's complete config, dumped once per run


@dataclass(frozen=True)
class Run:
    """One run: its id and what started it.

    Args:
        id: The run's name: when it started and a random part (``2026-12-17T114403-3f9a2c``).
        config: The config file the run was started from; ``None`` for a run a program started.
        settings: The keys typed on the command line, ``key=value``.
        within: The run this one was started in, ``None`` for none.
        started: When it started, local time, ISO 8601.
        runs: The object it runs — a runnable, a processor — whose complete config it keeps; ``None`` keeps none.
    """

    id: str
    config: Optional[str] = None
    settings: Tuple[str, ...] = ()
    within: Optional[str] = None
    started: str = ""
    runs: Any = field(default=None, compare=False, repr=False)

    def config_dump(self) -> Optional[str]:
        """The complete config of what the run runs, as confluid dumps it, paths under a named root as ``$NAME/…``
        (:func:`contracted`) — ``None`` for a run of no object, or of one confluid cannot dump. Dumped once a run."""
        if self.id not in _DUMPS:
            _DUMPS[self.id] = _dumped(self.runs)
        return _DUMPS[self.id]

    def manifest(self, status: str, records: int) -> Dict[str, Any]:
        """What a folder keeps of the run: everything above, how it ended (``status``) and ``records`` written."""
        if self.id not in _PACKAGES:
            _PACKAGES[self.id] = packages()
        return {
            "run": self.id,
            "config": self.config,
            "settings": list(self.settings),
            "within": self.within,
            "started": self.started,
            "status": status,
            "records": records,
            "python": platform.python_version(),
            "packages": _PACKAGES[self.id],
        }

    def keep(self, folder: Union[str, Path], status: str, records: int) -> Path:
        """Write the run's manifest into ``folder`` (``<folder>/.recordstream/runs/<id>.yaml``), whole or not at all,
        and its complete config beside it (``<id>/config.yaml``), named in the manifest with its digest.

        Args:
            folder: The folder the records were written in (or beside).
            status: ``running``, ``done``, ``stopped`` or ``failed``.
            records: How many records the run wrote there so far.
        """
        path = Path(folder) / MANIFESTS / f"{self.id}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest = self.manifest(status, records)
        dump = self.config_dump()
        if dump is not None:
            relative = Path(self.id) / CONFIG_DUMP
            _write_whole(path.parent / relative, dump)
            manifest["config_dump"] = {"path": relative.as_posix(), "sha256": hashlib.sha256(dump.encode()).hexdigest()}
        _write_whole(path, yaml.safe_dump(manifest, sort_keys=False))
        return path


def _write_whole(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(text)
    os.replace(partial, path)


def _dumped(runs: Any) -> Optional[str]:
    """The complete config of ``runs`` (:meth:`Run.config_dump`), ``None`` for none or one that does not dump."""
    if runs is None:
        return None
    try:
        from confluid import dump

        return contracted(dump(runs, qualified=True))
    except Exception as exc:  # noqa: BLE001 - a run never fails for the config it keeps
        logger.info(f"the run keeps no config: {type(runs).__name__} does not dump ({exc})")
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


def current_run() -> Optional[Run]:
    """The run the caller is in — its thread's, its task's — ``None`` outside one (a process a run STARTED knows only
    its id)."""
    return _RUNNING.get()


def current_run_id() -> Optional[str]:
    """The id of the run the caller is in, else of the run that started this process; ``None`` when neither."""
    running = current_run()
    return running.id if running is not None else (os.environ.get(RUN_VARIABLE) or None)


def run_environment() -> Dict[str, str]:
    """What a process started now is handed so its steps name the current run: ``{RECORDSTREAM_RUN: id}``, or
    ``{}`` outside a run."""
    name = current_run_id()
    return {RUN_VARIABLE: name} if name else {}


def enter_run(name: Optional[str]) -> None:
    """In a process a run started (a worker, from its pool's initializer): name ``name`` as the run that started it.

    Args:
        name: The run's id, as :func:`current_run_id` gave it where the process was started; ``None`` names none.
    """
    if name:
        os.environ[RUN_VARIABLE] = name


@contextmanager
def started(config: Optional[Union[str, Path]] = None, settings: Sequence[str] = (), runs: Any = None) -> Iterator[Run]:
    """A new run, the current one while the block lasts, named to the processes started in it.

    Args:
        config: The config file it runs.
        settings: The keys typed on the command line, ``key=value``.
        runs: The object it runs, whose complete config a sink keeps beside the manifest; ``None`` keeps none.
    """
    run = Run(
        id=f"{time.strftime('%Y-%m-%dT%H%M%S')}-{secrets.token_hex(3)}",
        config=None if config is None else str(config),
        settings=tuple(str(setting) for setting in settings),
        within=current_run_id(),
        started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        runs=runs,
    )
    token = _RUNNING.set(run)
    try:
        yield run
    finally:
        _RUNNING.reset(token)
        _PACKAGES.pop(run.id, None)
        _DUMPS.pop(run.id, None)


def manifests_in(folder: Union[str, Path]) -> List[Dict[str, Any]]:
    """The manifests kept in ``folder``: of the runs that wrote what lies in it, oldest first."""
    kept = Path(folder) / MANIFESTS
    found = sorted(kept.glob("*.yaml")) if kept.is_dir() else []
    return [yaml.safe_load(path.read_text()) for path in found]


def manifest_near(run: str, near: Union[str, Path], levels: int = MANIFEST_LEVELS) -> Optional[Dict[str, Any]]:
    """The manifest of run ``run`` kept beside a file it wrote: looked for in each folder above ``near``, nearest
    first, at most ``levels`` of them — one file asked for per folder, none listed. ``None`` when none holds it.

    A sink keeps it in the folder its output lies in (:meth:`~recordstream.storage.base.DatasetStorage.run_folder`):
    one folder above a file a ``DirectorySink`` or a ``HDF5Sink`` wrote, two above a record's folder, more where a
    sink keeps sub-folders.

    Args:
        run: The run's id, as a trail's step names it.
        near: A file the run wrote, or one beside it.
        levels: How many folders above ``near`` are asked.
    """
    if not run or "/" in run or run.startswith("."):
        return None
    folder = Path(near).parent
    for _ in range(levels):
        kept = folder / MANIFESTS / f"{run}.yaml"
        if kept.is_file():
            found = yaml.safe_load(kept.read_text())
            return found if isinstance(found, dict) else None
        if folder.parent == folder:
            return None
        folder = folder.parent
    return None


def packages() -> Dict[str, Dict[str, Any]]:
    """Every distribution this process has loaded a module of, by name: its version, and where it is installed from a
    git checkout (editable), its ``commit`` and whether the checkout held changes (``changed``).

    A distribution is loaded when a module of it is imported: an editable one by where its modules' files lie, any
    other by its top-level names.
    """
    from importlib import metadata

    files = [str(Path(found).resolve()) for found in map(_file_of, list(sys.modules.values())) if found]
    tops = {name.partition(".")[0] for name in list(sys.modules)}
    by_top: Dict[str, List[str]] = {}
    for top, names in metadata.packages_distributions().items():
        for name in names:
            by_top.setdefault(name, []).append(top)
    found: Dict[str, Dict[str, Any]] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name or name in found:
            continue
        folder = _editable_folder(dist)
        if folder is not None:
            prefix = str(folder.resolve()) + os.sep
            if any(path.startswith(prefix) for path in files):
                found[name] = {"version": dist.version, **_checkout(folder)}
        elif set(by_top.get(name, ())) & tops:
            found[name] = {"version": dist.version}
    return dict(sorted(found.items()))


def _file_of(module: Any) -> Optional[str]:
    """The file a module was loaded from; ``None`` for one loaded from none (a namespace package, a built-in)."""
    found = getattr(module, "__file__", None)
    return found if isinstance(found, str) else None


def _editable_folder(dist: Any) -> Optional[Path]:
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


def _checkout(folder: Path) -> Dict[str, Any]:
    """The commit a git checkout is at and whether it holds changes to tracked files; ``{}`` where git cannot say."""
    try:
        commit = _git(folder, "rev-parse", "--short", "HEAD")
        changed = bool(_git(folder, "status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return {}
    return {"commit": commit, "changed": changed}


def _git(folder: Path, *words: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(folder), *words],
        capture_output=True,
        text=True,
        check=True,
        timeout=GIT_TIMEOUT_SECONDS,
    )
    return done.stdout.strip()
