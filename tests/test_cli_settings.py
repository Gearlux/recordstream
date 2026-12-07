"""``recordstream run <graph>`` runs the graph WITH its settings: the lines of ``<graph>.settings.yaml`` beside it win
over what the graph spells, as they do for every host that loads the two (``flow.settings.load_graph``). A line that
is none of the graph's settings is refused at its ``file:line:col`` and nothing runs."""

import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

GRAPH = """files: !class:recordstream.sources.files.FilesSource
  root: "{root}"
  pattern: "*.md"
stream: !class:recordstream.core.stream.Stream
  source: !ref:files
sink: !class:recordstream.storage.directory.DirectorySink
  path: "{out}"
runnable: !class:recordstream.processing.DatasetProcessor
  stream: !ref:stream
  sink: !ref:sink
app:
  inputs:
    - [FilesSource, pattern]
"""


def run(folder: Path, *words: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [sys.executable, "-P", "-m", "recordstream.cli", "run", "count.yaml", *words],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )


def written(folder: Path) -> List[str]:
    return sorted(one.name for one in (folder / "out").iterdir() if one.is_dir())


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    read = tmp_path / "read"
    read.mkdir()
    for name in ("a.md", "b.txt", "c.txt", "d.txt"):
        (read / name).write_text(name)
    (tmp_path / "count.yaml").write_text(GRAPH.format(root=read, out=tmp_path / "out"))
    return tmp_path


def test_a_graph_with_no_settings_file_runs_as_it_is(folder: Path) -> None:
    assert run(folder).returncode == 0
    assert len(written(folder)) == 1


@pytest.mark.parametrize("line", ['files.pattern: "*.txt"', 'pattern: "*.txt"', 'files:\n  pattern: "*.txt"'])
def test_the_settings_beside_the_graph_win_over_what_it_spells(folder: Path, line: str) -> None:
    (folder / "count.settings.yaml").write_text(line + "\n")
    ended = run(folder)
    assert ended.returncode == 0, ended.stderr
    assert len(written(folder)) == 3


def test_a_key_typed_on_the_command_line_is_not_what_the_settings_file_replaces(folder: Path) -> None:
    """The settings file is the graph's; it is laid over the document the command line left."""
    (folder / "count.settings.yaml").write_text('files.pattern: "*.txt"\n')
    assert run(folder, "--runnable.show_progress", "true").returncode == 0
    assert len(written(folder)) == 3


def test_a_line_that_is_no_setting_of_the_graph_is_refused_and_nothing_runs(folder: Path) -> None:
    (folder / "count.settings.yaml").write_text('files.patern: "*.txt"\n')
    ended = run(folder)
    assert ended.returncode == 1
    assert "count.settings.yaml:1:1: files.patern is not a setting of count" in ended.stderr
    assert not (folder / "out").exists()
