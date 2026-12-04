"""The class a ``!class:`` marker's target names — looked up without importing every package.

A marker names its class by a dotted path (``mypkg.ops.Threshold``) or by its short registered name (``Threshold``). A
short name resolves only once the module defining it has been imported, and :func:`resolve_target` imports the
installed ``confluid.configurables`` entry points ONE AT A TIME until it does (:func:`_import_until` says why, with its
measurements). The list of entry points still to import is kept once per process, here: every reader of a graph's
classes — a graph's settings (:mod:`recordstream.flow.settings`), a visual editor's model — asks this module, so no
entry point is imported twice.
"""

import importlib.metadata
import re
import sys
import threading
from typing import Any, List, Optional

from confluid.registry import resolve_class
from loggair import get_logger

logger = get_logger(__name__)

#: The entry-point group ``confluid.load_configurables`` reads (its default): every package's
#: ``@configurable``-bearing modules.
_CONFIGURABLES = "confluid.configurables"

#: The ``_CONFIGURABLES`` entry points no short-name lookup has imported yet, in their listed order;
#: ``None`` until the first miss reads the list (once per process). A lookup takes each one off the
#: list as it imports it, so no entry point is imported twice and a later miss starts where the
#: last one stopped.
_pending_entry_points: Optional[List[importlib.metadata.EntryPoint]] = None
_entry_points_lock = threading.Lock()


def resolve_target(target: Any) -> Optional[type]:  # a class object, a registry key or a dotted path
    """The class a marker's target names, or ``None``.

    A registry key (``Stream``) resolves only once the module defining it has been imported; on a
    miss :func:`_import_until` imports the installed entry points one at a time until it does. A
    dotted path is imported by ``resolve_class`` itself and walks no entry point.
    """
    if isinstance(target, type):
        return target
    if not isinstance(target, str):
        return None
    found = _registered(target)
    if found is None and "." not in target:
        found = _import_until(target)
    return found if isinstance(found, type) else None


def _import_until(name: str) -> Any:
    """Import the ``confluid.configurables`` entry points ONE AT A TIME until ``name`` resolves.

    Measured 2026-10-02: importing all of them on the first miss (``confluid.load_configurables``)
    made the first graph list of an editor mounted in a fresh host app take 13.9 s (6.0 s on a warm
    disk cache) — for one key, ``AnnotationUpdateSink``, whose module (a domain package's ``sinks``) was not
    imported yet; the other entry points brought torch, transformers and the detection backends with
    them. This walk finds it after 15 of the 127 and the list takes 1.1 s. So:

    * the entry points of a package that is imported already go first (its dependencies are loaded,
      so they are cheap — and the key usually lives there), then the rest; within each, the entry points whose
      module's own name shares a word with the name go first, the most words first (``ExportMask`` →
      ``….export_mask``, words compared by their stem), then the listed order (:func:`_shared_words`).
      Measured 2026-11-10: the 48 graphs of a host's workspace type named ``ExportMask``,
      ``MeasureRecordLevels`` and ``GeneratedSignals``, and in listed order the walk imported eight other
      packages of the same imported top-level package first — 15.2 s and 8 600 modules to derive them all,
      1.5 s and 140 modules with the ranking;
    * each is loaded with ``EntryPoint.load()``, also when its module is in ``sys.modules`` already:
      that costs nothing for a module that is imported, and it WAITS for one another thread is still
      importing — Python lists a module in ``sys.modules`` before its body runs, and a visual editor's
      catalogue imports every entry point in its own request thread. Skipping such a module
      answered "cannot resolve" for a class half a second from being registered;
    * the walk stops at the first entry point after which ``name`` resolves;
    * a failing entry point is skipped with the warning line ``confluid.load_configurables`` writes
      for it, and is not tried again.

    A name no entry point defines ends with every entry point imported, once per process; a later
    miss then costs nothing. The walk holds a lock, and a request that waited for it looks the name
    up again before walking on: the walk it waited for may have registered it (and taken the defining
    entry point off the list), so walking on would answer "cannot resolve", or import an entry point
    nobody needs.

    Known limit: a name two entry points define (``FourierOp``: a package's ``fourier`` and
    ``fourier_torch`` modules) resolves to the first one the walk imports, because the second is
    not imported yet; once the catalogue has imported everything the name is ambiguous and resolves
    to nothing, which is what a run (``strict``) refuses.

    Returns:
        Whatever ``resolve_class`` answers for ``name`` once found (a class, or a function a key
        names), else ``None``.
    """
    global _pending_entry_points
    with _entry_points_lock:
        found = _registered(name)
        if found is not None:
            return found
        if _pending_entry_points is None:
            _pending_entry_points = list(importlib.metadata.entry_points(group=_CONFIGURABLES))
        pending = _pending_entry_points
        imported = [ep for ep in pending if ep.module.split(".")[0] in sys.modules]
        others = [ep for ep in pending if ep.module.split(".")[0] not in sys.modules]
        order = [ep for tier in (imported, others) for ep in sorted(tier, key=lambda ep: -_shared_words(name, ep))]
        for ep in order:
            pending.remove(ep)
            try:
                ep.load()
            except Exception as exc:  # broad on purpose, as confluid.load_configurables: one broken package
                logger.warning(f"load_configurables: entry point '{ep.name}' ({ep.value}) failed to import: {exc}")
                continue
            found = _registered(name)
            if found is not None:
                return found
    return None


def _shared_words(name: str, entry_point: importlib.metadata.EntryPoint) -> int:
    """How many words of the class name ``name`` (``MeasureRecordLevels`` → measure, record, levels) the entry point's
    module's own name holds (``package.record_levels`` → record, levels: 2), each compared by its stem
    (``GeneratedSignals`` shares ``generat`` with ``package.generate``) — the walk's hint where a name lives, never a
    rule: a module named otherwise is still reached in its turn."""
    words = {_stem(word) for word in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+", name)}
    return len(words & {_stem(word) for word in entry_point.module.rpartition(".")[2].split("_")})


def _stem(word: str) -> str:
    """``word`` in lower case without one ending ``-ing``, ``-ed``, ``-es``, ``-s`` or ``-e`` (files, file → fil)."""
    word = word.lower()
    for ending in ("ing", "ed", "es", "s", "e"):
        if word.endswith(ending) and len(word) > len(ending) + 2:
            return word[: -len(ending)]
    return word


def _registered(name: str) -> Any:
    """``resolve_class(name)``, with a lookup that raises (a malformed selector, an ambiguous name) as ``None``."""
    try:
        return resolve_class(name)
    except Exception:
        return None
