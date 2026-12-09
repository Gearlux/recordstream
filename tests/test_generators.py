"""Generators: a source that makes its records, and the graphs a package ships around one (recordstream.generators)."""

import sys
import types
from pathlib import Path
from typing import Any, List

import pytest

from recordstream import generators
from recordstream.generators import GeneratorSource, generator_graphs, generator_sources


class _Entry:
    """A stand-in for an entry point: its name, its distribution and the module it loads."""

    def __init__(self, name: str, module: Any, package: str = "") -> None:
        self.name = name
        self.dist = types.SimpleNamespace(name=package or name)
        self._module = module

    def load(self) -> Any:
        if isinstance(self._module, Exception):
            raise self._module
        return self._module


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A package ``tonepkg.generators`` shipping one generator graph and one generator source."""
    folder = tmp_path / "tonepkg" / "generators"
    folder.mkdir(parents=True)
    (folder / "tone_clean.yaml").write_text("# generator graph: one tone, clean — a tone over white noise\nx: 1\n")
    (folder / "notes.yaml").write_text("# a file of the package that is no generator graph\n")
    module = types.ModuleType("tonepkg.generators")
    module.__file__ = str(folder / "__init__.py")

    class ToneSource(GeneratorSource):
        def __getitem__(self, index: int) -> dict:
            return {"value": self.seed + index}

    ToneSource.__module__ = "tonepkg.tone"
    module.ToneSource = ToneSource  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tonepkg.generators", module)
    entries: List[_Entry] = [_Entry("tonepkg", module), _Entry("broken", ImportError("not installed"))]
    monkeypatch.setattr(generators, "_iter_entries", lambda: entries)
    return folder


def test_a_package_ships_its_generator_graphs_by_their_first_line(package: Path) -> None:
    graphs = generator_graphs()
    assert [(one.name, one.title, one.description, one.package) for one in graphs] == [
        ("tonepkg/tone_clean", "one tone, clean", "a tone over white noise", "tonepkg")
    ]
    assert graphs[0].file == package / "tone_clean.yaml"


def test_a_generator_source_is_a_subclass_and_the_package_its_module_lies_in(package: Path) -> None:
    found = [(owner, cls.__name__) for owner, cls in generator_sources() if cls.__module__.startswith("tonepkg")]
    assert found == [("tonepkg", "ToneSource")]


def test_a_generator_source_makes_count_records_from_its_seed(package: Path) -> None:
    cls = sys.modules["tonepkg.generators"].ToneSource  # type: ignore[attr-defined]
    source = cls(count=3, seed=10)
    assert len(source) == 3 and [record["value"] for record in source] == [10, 11, 12]


def test_the_base_makes_no_record() -> None:
    with pytest.raises(NotImplementedError):
        GeneratorSource(count=1)[0]
