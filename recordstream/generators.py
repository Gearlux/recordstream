"""Generators — sources that MAKE their records, and the complete graphs packages ship around them.

A dataset is mostly read from somewhere: a folder, a hub, another dataset. A GENERATOR makes its records instead — a
signal simulator, a synthetic scene — and a package ships one in two shapes, which every app finds the same way:

- a GENERATOR SOURCE: a source class that subclasses :class:`GeneratorSource` — ``count`` records, record ``i`` made
  from ``seed`` and ``i`` alone. Subclassing is the mark: it tells a generator from a source that reads.
- a GENERATOR GRAPH: a complete recordstream graph around such a source — its impairments, its settings (``app:
  inputs``), the ops that label its records, the view it is drawn by — rooted in a ``GraphContract`` that delivers
  ``stream`` (and optionally ``view``). Its first line says what it is::

      # generator graph: one tone, clean — a tone over white noise, its level set by the SNR

A package declares its generators under the ``recordstream.generators`` entry-point group, naming a module::

    [project.entry-points."recordstream.generators"]
    mypkg = "mypkg.generators"

The module's folder holds its generator graphs (``*.yaml`` with that first line), and importing it imports its
generator sources (their classes subclass :class:`GeneratorSource`). A failing entry is a warning and a skip, never
fatal — one half-installed package must not hide every other package's generators.
"""

import inspect
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple

from loggair import get_logger

from recordstream.items import Record

logger = get_logger(__name__)

#: The entry-point group a package declares its generators module under.
GENERATOR_GROUP = "recordstream.generators"
#: What a generator graph's first line starts with: ``# generator graph: <title> — <description>``.
GRAPH_LINE = "# generator graph:"


class GeneratorSource:
    """The base of a source that MAKES its records: ``count`` of them, record ``i`` made from ``seed`` and ``i``.

    A subclass makes one record in :meth:`__getitem__` — the same record for the same ``seed`` and index, in any
    process, so a worker that receives a pickled copy makes what the parent would. Being a subclass is what marks
    a source as a generator (:func:`generator_sources`).

    Args:
        count: How many records.
        seed: The seed every record is made from, with its index.
    """

    def __init__(self, count: int = 10, seed: int = 0) -> None:
        self.count = count
        self.seed = seed

    def __len__(self) -> int:
        return int(self.count)

    def __getitem__(self, index: int) -> Record:
        raise NotImplementedError(f"{type(self).__name__} makes no record: a generator source makes one here")

    def __iter__(self) -> Iterator[Record]:
        for index in range(len(self)):
            yield self[index]


@dataclass(frozen=True)
class GeneratorGraph:
    """A generator graph a package ships.

    Attributes:
        name: Its name among every package's: ``<package>/<file stem>`` (``mypkg/tone_clean``).
        title: What its first line calls it.
        description: What its first line says it makes, after the dash.
        package: The distribution that ships it.
        file: The graph file.
    """

    name: str
    title: str
    description: str
    package: str
    file: Path


def _iter_entries() -> Iterable[metadata.EntryPoint]:
    """The ``recordstream.generators`` entry points — a seam tests stand fake entries into."""
    return metadata.entry_points(group=GENERATOR_GROUP)


def _package(entry: metadata.EntryPoint) -> str:
    dist = getattr(entry, "dist", None)
    return str(dist.name) if dist is not None else entry.name


def _modules() -> List[Tuple[str, Any]]:
    """``(package, module)`` of every entry that imports — a failing one a warning and a skip."""
    found = []
    for entry in _iter_entries():
        try:
            found.append((_package(entry), entry.load()))
        except Exception as exc:  # one broken package must not hide every other's generators
            logger.warning("Generator entry point {!r} failed to load: {}", entry.name, exc)
    return found


def graph_line(file: Path) -> str:
    """The generator-graph line a file starts with — ``""`` for a file that is no generator graph."""
    try:
        with Path(file).open() as handle:
            first = handle.readline().strip()
    except OSError:
        return ""
    return first if first.startswith(GRAPH_LINE) else ""


def generator_graphs() -> List[GeneratorGraph]:
    """Every generator graph the installed packages ship, in entry-point order, then by file name."""
    graphs = []
    for package, module in _modules():
        folder = Path(getattr(module, "__file__", "") or "").parent
        for file in sorted(folder.glob("*.yaml")) if getattr(module, "__file__", None) else []:
            line = graph_line(file)
            if not line:
                continue
            title, _, description = line[len(GRAPH_LINE) :].partition("—")
            graphs.append(GeneratorGraph(f"{package}/{file.stem}", title.strip(), description.strip(), package, file))
    return graphs


def _subclasses(base: type) -> Iterator[type]:
    for one in base.__subclasses__():
        yield one
        yield from _subclasses(one)


def generator_sources() -> List[Tuple[str, type]]:
    """Every generator source the installed packages ship, ``(package, class)`` — the subclasses of
    :class:`GeneratorSource` once every entry's module is imported, abstract ones left out, by dotted name. A class
    is the package's whose module shares the longest dotted start with its own."""
    modules = [(package, str(getattr(module, "__name__", ""))) for package, module in _modules()]

    def owner(cls: type) -> str:
        parts = cls.__module__.split(".")
        shared = [
            (sum(1 for _ in _common(parts, name.split("."))), package) for package, name in modules if name
        ]
        best = max(shared, default=(0, ""))
        return best[1] if best[0] else ""

    seen: Dict[str, Tuple[str, type]] = {}
    for cls in _subclasses(GeneratorSource):
        if inspect.isabstract(cls):
            continue
        seen.setdefault(f"{cls.__module__}.{cls.__qualname__}", (owner(cls), cls))
    return [seen[name] for name in sorted(seen)]


def _common(a: List[str], b: List[str]) -> Iterator[str]:
    for left, right in zip(a, b):
        if left != right:
            return
        yield left


__all__ = [
    "GENERATOR_GROUP",
    "GRAPH_LINE",
    "GeneratorGraph",
    "GeneratorSource",
    "generator_graphs",
    "generator_sources",
    "graph_line",
]
