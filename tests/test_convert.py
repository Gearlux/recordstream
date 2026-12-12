"""ConvertFiles — every readable file under one or more folders, written in another format.

The converter is format-blind on BOTH sides: a file is read by whichever format claims it and
written by the format named ``to`` (a ``WritesFiles``). What it owns is the LAYOUT: each input
folder becomes a folder of the same name under ``output``, every file at the same depth under its
own name. These tests pin that layout, the paired-format case (one data file shared by two
sidecars), what is skipped, and every refusal; that a re-run reads only the files whose source is
newer than their conversion, and the progress it shows. recordstream ships no format, so the ones
here are small and made up: ``txt`` and ``side`` only read, ``pack`` also writes.
"""

import io
import json
import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

import confluid
import numpy as np
import pytest
from loguru import logger
from rich.console import Console

import recordstream.formats as formats_module
from recordstream.convert import ConversionBar, ConvertFiles
from recordstream.items import Record


class TextFormat:
    """One ``.txt`` file is one record; it cannot be written."""

    name = "txt"

    def matches(self, path: Path) -> bool:
        return path.suffix == ".txt"

    def consumes(self, path: Path) -> bool:
        return False

    def read(self, path: Path, *, mmap: bool = True) -> Record:
        return {"values": np.array([float(word) for word in path.read_text().split()]), "unit": "degC"}


class SidecarFormat:
    """A PAIRED format: ``<name>.side`` (JSON) names a ``.bin`` data file and the range of it it describes.
    The sidecar is the primary; the ``.bin`` a sidecar names is a companion, so the listing never offers
    it — and two sidecars may describe two stretches of ONE ``.bin``. It notes the name of every file it is
    asked to READ: what a re-run costs is exactly the files it reads."""

    name = "side"

    def __init__(self) -> None:
        self.reads: List[str] = []

    def matches(self, path: Path) -> bool:
        return path.suffix == ".side"

    def consumes(self, path: Path) -> bool:
        if path.suffix != ".bin":
            return False
        return any(json.loads(side.read_text())["data"] == path.name for side in path.parent.glob("*.side"))

    def read(self, path: Path, *, mmap: bool = True) -> Record:
        self.reads.append(path.name)
        doc = json.loads(path.read_text())
        data = path.parent / doc["data"]
        if not data.is_file():
            raise ValueError(f"{path.name} describes {doc['data']}, which is not beside it")
        return {"values": np.fromfile(data, dtype=np.float64)[doc["start"] : doc["stop"]]}


class PackFormat:
    """The format written: ``<stem>.pack-data`` (the array), then ``<stem>.pack-meta`` (the rest, as JSON)."""

    name = "pack"

    def matches(self, path: Path) -> bool:
        return path.suffix == ".pack-meta"

    def consumes(self, path: Path) -> bool:
        return path.suffix == ".pack-data"

    def read(self, path: Path, *, mmap: bool = True) -> Record:
        values = np.fromfile(path.with_suffix(".pack-data"), dtype=np.float64)
        return {**json.loads(path.read_text()), "values": values}

    def write(self, record: Record, stem: Path) -> List[Path]:
        data, meta = Path(f"{stem}.pack-data"), self.written_last(stem)
        np.asarray(record["values"], dtype=np.float64).tofile(data)
        meta.write_text(json.dumps({key: value for key, value in record.items() if key != "values"}))
        return [meta, data]

    def written_last(self, stem: Path) -> Path:
        return Path(f"{stem}.pack-meta")


class PlainWriter:
    """A format with ``write`` that does NOT say which file ends its write (no ``written_last``)."""

    name = "plain"

    def matches(self, path: Path) -> bool:
        return False

    def consumes(self, path: Path) -> bool:
        return False

    def read(self, path: Path, *, mmap: bool = True) -> Record:
        raise AssertionError("the writer is never asked to read")

    def write(self, record: Record, stem: Path) -> List[Path]:
        raise AssertionError("a format that names no last file is never asked to write")


def _text(path: Path, words: str = "1 2 3") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(words)


def _sidecar(path: Path, data: str, start: int, stop: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"data": data, "start": start, "stop": stop}))


def _two_parts(folder: Path) -> Tuple[Path, Path]:
    """Two sidecars on one data file — the shape of a segmented export; returns the sidecars."""
    folder.mkdir(parents=True, exist_ok=True)
    np.arange(10, dtype=np.float64).tofile(folder / "run.bin")
    _sidecar(folder / "run_part00.side", "run.bin", 0, 4)
    _sidecar(folder / "run_part01.side", "run.bin", 4, 10)
    return folder / "run_part00.side", folder / "run_part01.side"


def _converter(tmp_path: Path, *inputs: str, side: Optional[SidecarFormat] = None, **settings: Any) -> ConvertFiles:
    """The folders ``inputs`` (default ``in``) of ``tmp_path`` into ``out``, as ``pack``."""
    return ConvertFiles(
        inputs=[str(tmp_path / name) for name in inputs or ("in",)],
        formats=[TextFormat(), side or SidecarFormat(), PackFormat()],
        **{"output": str(tmp_path / "out"), "to": "pack", **settings},
    )


def _set_time(path: Path, mtime_ns: int) -> None:
    os.utime(path, ns=(mtime_ns, mtime_ns))


def _times(root: Path) -> dict:
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in sorted(root.rglob("*")) if p.is_file()}


def _files(root: Path) -> List[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


class TestTheLayoutIsMirrored:
    def test_each_file_lands_under_the_inputs_folder_name_at_the_same_depth(self, tmp_path: Path) -> None:
        _text(tmp_path / "logs" / "a" / "x.txt")
        _text(tmp_path / "logs" / "b" / "c" / "y.txt")

        _converter(tmp_path, "logs").run()

        assert _files(tmp_path / "out") == [
            "logs/a/x.pack-data",
            "logs/a/x.pack-meta",
            "logs/b/c/y.pack-data",
            "logs/b/c/y.pack-meta",
        ]

    def test_several_inputs_each_keep_their_own_folder(self, tmp_path: Path) -> None:
        _text(tmp_path / "one" / "x.txt")
        _text(tmp_path / "two" / "deep" / "y.txt")

        _converter(tmp_path, "one", "two").run()

        assert _files(tmp_path / "out") == [
            "one/x.pack-data",
            "one/x.pack-meta",
            "two/deep/y.pack-data",
            "two/deep/y.pack-meta",
        ]

    def test_the_record_read_is_the_record_written(self, tmp_path: Path) -> None:
        _text(tmp_path / "in" / "x.txt", "4 5.5 6")

        _converter(tmp_path).run()

        back = PackFormat().read(tmp_path / "out" / "in" / "x.pack-meta")
        assert sorted(back) == ["unit", "values"]  # the listing's own `file` entry, the INPUT path, is not written
        np.testing.assert_array_equal(back["values"], [4.0, 5.5, 6.0])
        assert back["unit"] == "degC"

    def test_only_the_files_the_pattern_names_are_converted(self, tmp_path: Path) -> None:
        _text(tmp_path / "in" / "x.txt")
        _text(tmp_path / "in" / "deep" / "y.txt")

        _converter(tmp_path, pattern="*").run()

        assert _files(tmp_path / "out") == ["in/x.pack-data", "in/x.pack-meta"]

    def test_the_run_reports_what_it_read_and_what_it_wrote(self, tmp_path: Path) -> None:
        _text(tmp_path / "in" / "x.txt")
        out = (tmp_path / "out").resolve()

        report = _converter(tmp_path).run()

        assert report == {
            "output": str(out),
            "to": "pack",
            "converted": [str((tmp_path / "in" / "x.txt").resolve())],
            "written": [str(out / "in" / "x.pack-meta"), str(out / "in" / "x.pack-data")],
            "up_to_date": [],
            "skipped": [],
        }
        json.dumps(report)  # the run's answer is JSON — an MCP tool can hand it back as is


class TestTheFormats:
    def test_the_installed_formats_are_asked_when_the_run_starts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _text(tmp_path / "in" / "x.txt")
        converter = ConvertFiles(inputs=[str(tmp_path / "in")], output=str(tmp_path / "out"), to="pack")
        monkeypatch.setattr(formats_module, "_FORMATS", (TextFormat(), PackFormat()))

        converter.run()

        assert _files(tmp_path / "out") == ["in/x.pack-data", "in/x.pack-meta"]

    def test_a_config_s_top_level_keys_reach_it(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(formats_module, "_FORMATS", (TextFormat(), PackFormat()))
        _text(tmp_path / "in" / "x.txt")
        config = tmp_path / "convert.yaml"
        config.write_text(
            f"inputs: ['{tmp_path / 'in'}']\noutput: '{tmp_path / 'out'}'\nto: pack\n"
            "runnable: !class:recordstream.convert.ConvertFiles {}\n"
        )

        confluid.load(str(config))["runnable"].run()

        assert _files(tmp_path / "out") == ["in/x.pack-data", "in/x.pack-meta"]


class TestAPairedFormat:
    def test_two_sidecars_on_one_data_file_become_two_files_each_holding_its_own_values(self, tmp_path: Path) -> None:
        _two_parts(tmp_path / "in" / "set")

        _converter(tmp_path).run()

        assert _files(tmp_path / "out") == [
            "in/set/run_part00.pack-data",
            "in/set/run_part00.pack-meta",
            "in/set/run_part01.pack-data",
            "in/set/run_part01.pack-meta",
        ]
        first = PackFormat().read(tmp_path / "out" / "in" / "set" / "run_part00.pack-meta")
        second = PackFormat().read(tmp_path / "out" / "in" / "set" / "run_part01.pack-meta")
        np.testing.assert_array_equal(first["values"], np.arange(4))
        np.testing.assert_array_equal(second["values"], np.arange(4, 10))

    def test_a_file_that_cannot_be_read_stops_the_run_naming_it(self, tmp_path: Path) -> None:
        _sidecar(tmp_path / "in" / "lonely.side", "gone.bin", 0, 4)

        with pytest.raises(ValueError, match=r"lonely\.side.*gone\.bin, which is not beside it"):
            _converter(tmp_path).run()


class TestWhatIsLeftOut:
    def test_a_file_no_format_reads_is_skipped_and_reported(self, tmp_path: Path) -> None:
        _text(tmp_path / "in" / "x.txt")
        (tmp_path / "in" / "notes.md").write_text("not a record")

        report = _converter(tmp_path).run()

        assert report["skipped"] == [str((tmp_path / "in" / "notes.md").resolve())]
        assert _files(tmp_path / "out") == ["in/x.pack-data", "in/x.pack-meta"]


class TestARerunConvertsOnlyWhatChanged:
    """A file whose conversion is at least as new as it is not read again; the file the format
    writes LAST is the one compared, so a conversion stopped halfway counts as not done."""

    def test_a_second_run_reads_nothing_when_no_source_changed(self, tmp_path: Path) -> None:
        part00, part01 = _two_parts(tmp_path / "in" / "set")
        _converter(tmp_path).run()
        before = _times(tmp_path / "out")
        side = SidecarFormat()

        report = _converter(tmp_path, side=side).run()

        assert side.reads == []
        assert report["converted"] == [] and report["written"] == []
        assert report["up_to_date"] == [str(part00.resolve()), str(part01.resolve())]
        assert _times(tmp_path / "out") == before  # nothing rewritten

    def test_a_source_changed_after_its_conversion_is_converted_again_and_only_it(self, tmp_path: Path) -> None:
        part00, part01 = _two_parts(tmp_path / "in" / "set")
        _converter(tmp_path).run()
        meta = tmp_path / "out" / "in" / "set" / "run_part01.pack-meta"
        _set_time(meta, part01.stat().st_mtime_ns - 5_000_000_000)  # the sidecar edited 5 s after it was converted
        side = SidecarFormat()

        report = _converter(tmp_path, side=side).run()

        assert side.reads == ["run_part01.side"]
        assert report["converted"] == [str(part01.resolve())]
        assert report["up_to_date"] == [str(part00.resolve())]
        assert meta.stat().st_mtime_ns >= part01.stat().st_mtime_ns

    def test_a_source_exactly_as_old_as_its_conversion_counts_as_converted(self, tmp_path: Path) -> None:
        parts = _two_parts(tmp_path / "in" / "set")
        _converter(tmp_path).run()
        for part in parts:
            _set_time(tmp_path / "out" / "in" / "set" / f"{part.stem}.pack-meta", part.stat().st_mtime_ns)
        side = SidecarFormat()

        _converter(tmp_path, side=side).run()

        assert side.reads == []

    def test_a_conversion_stopped_before_its_last_file_was_written_is_done_again(self, tmp_path: Path) -> None:
        part00, _ = _two_parts(tmp_path / "in" / "set")
        _converter(tmp_path).run()
        (tmp_path / "out" / "in" / "set" / "run_part00.pack-meta").unlink()  # its data file was written already
        side = SidecarFormat()

        report = _converter(tmp_path, side=side).run()

        assert side.reads == ["run_part00.side"]
        assert report["converted"] == [str(part00.resolve())]
        assert "in/set/run_part00.pack-meta" in _files(tmp_path / "out")

    def test_overwrite_reads_and_writes_every_file_again(self, tmp_path: Path) -> None:
        part00, part01 = _two_parts(tmp_path / "in" / "set")
        _converter(tmp_path).run()
        side = SidecarFormat()

        report = _converter(tmp_path, side=side, overwrite=True).run()

        assert side.reads == ["run_part00.side", "run_part01.side"]
        assert report["converted"] == [str(part00.resolve()), str(part01.resolve())]
        assert len(report["written"]) == 4
        assert report["up_to_date"] == []


class TestTheProgress:
    def test_the_terminal_bar_shows_the_count_and_the_file_being_read(self) -> None:
        screen = io.StringIO()
        console = Console(file=screen, force_terminal=True, width=160, color_system=None)

        with ConversionBar(total=2, console=console) as bar:
            bar.start("logs/x.txt")
            bar.advance()
            bar.start("logs/y.txt")
            bar.advance()

        shown = screen.getvalue()
        assert "0/2" in shown and "logs/x.txt" in shown
        assert "1/2" in shown and "logs/y.txt" in shown

    def test_a_listener_hears_each_file_as_its_read_starts_and_then_the_end(self, tmp_path: Path) -> None:
        _two_parts(tmp_path / "in" / "set")
        converter = _converter(tmp_path)
        heard: List[Tuple[float, float, str]] = []
        converter.set_progress_callback(lambda value, total, file: heard.append((value, total, file)))

        converter.run()

        assert heard == [(0, 2, "in/set/run_part00.side"), (1, 2, "in/set/run_part01.side"), (2, 2, "")]

    def test_files_already_converted_are_not_counted(self, tmp_path: Path) -> None:
        _, part01 = _two_parts(tmp_path / "in" / "set")
        converter = _converter(tmp_path)
        converter.run()
        meta = tmp_path / "out" / "in" / "set" / "run_part01.pack-meta"
        _set_time(meta, part01.stat().st_mtime_ns - 5_000_000_000)
        heard: List[Tuple[float, float, str]] = []
        converter.set_progress_callback(lambda value, total, file: heard.append((value, total, file)))

        converter.run()

        assert heard == [(0, 1, "in/set/run_part01.side"), (1, 1, "")]

    def test_the_log_counts_both_and_names_each_file(self, tmp_path: Path) -> None:
        _, part01 = _two_parts(tmp_path / "in" / "set")
        out = tmp_path / "out"
        converter = _converter(tmp_path)
        converter.run()
        _set_time(out / "in" / "set" / "run_part01.pack-meta", part01.stat().st_mtime_ns - 5_000_000_000)
        seen: List[str] = []
        sink = logger.add(lambda message: seen.append(message.record["message"]), level="DEBUG")
        try:
            converter.run()
        finally:
            logger.complete()
            logger.remove(sink)

        assert "ConvertFiles: 1 file(s) to convert, 1 already up to date" in seen
        assert "ConvertFiles: up to date, not read: in/set/run_part00.side" in seen
        assert any(line.startswith("ConvertFiles: 1/1 converted in/set/run_part01.side in ") for line in seen)
        assert f"ConvertFiles: converted 1 file(s), 1 already up to date, from 1 folder(s) into {out.resolve()}" in seen


class TestRefusals:
    """Every refusal comes before the first file is written."""

    @pytest.fixture(autouse=True)
    def _nothing_is_written(self, tmp_path: Path) -> Any:
        yield
        assert [name for name in _files(tmp_path) if ".pack-" in name] == []

    def test_no_format_to_write_names_those_that_can(self, tmp_path: Path) -> None:
        _text(tmp_path / "in" / "x.txt")
        with pytest.raises(ValueError, match=r"no format to write — pass to=<name>.*formats that can: pack"):
            _converter(tmp_path, to="").run()

    def test_a_format_that_cannot_write_names_those_that_can(self, tmp_path: Path) -> None:
        _text(tmp_path / "in" / "x.txt")
        with pytest.raises(ValueError, match=r"no installed format named 'txt' can write — formats that can: pack"):
            _converter(tmp_path, to="txt").run()

    def test_a_format_that_does_not_name_the_file_it_writes_last_cannot_write(self, tmp_path: Path) -> None:
        """``write`` without ``written_last`` is no ``WritesFiles``: refused as a format that only reads."""
        _text(tmp_path / "in" / "x.txt")
        converter = _converter(tmp_path, to="plain")
        converter.formats = [TextFormat(), PlainWriter()]
        with pytest.raises(ValueError, match=r"no installed format named 'plain' can write — formats that can: none"):
            converter.run()

    def test_no_inputs(self, tmp_path: Path) -> None:
        converter = _converter(tmp_path)
        converter.inputs = []
        with pytest.raises(ValueError, match="no input folders"):
            converter.run()

    def test_an_input_that_is_not_a_folder(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"missing.*is not a folder"):
            _converter(tmp_path, "missing").run()

    def test_no_output(self, tmp_path: Path) -> None:
        _text(tmp_path / "in" / "x.txt")
        with pytest.raises(ValueError, match="no output folder"):
            _converter(tmp_path, output="").run()

    def test_an_output_inside_an_input(self, tmp_path: Path) -> None:
        _text(tmp_path / "in" / "x.txt")
        with pytest.raises(ValueError, match="inside the input folder"):
            _converter(tmp_path, output=str(tmp_path / "in" / "out")).run()

    def test_an_input_inside_the_output(self, tmp_path: Path) -> None:
        _text(tmp_path / "out" / "in" / "x.txt")
        with pytest.raises(ValueError, match="inside the output folder"):
            _converter(tmp_path, "out/in").run()

    def test_two_inputs_with_the_same_folder_name(self, tmp_path: Path) -> None:
        _text(tmp_path / "a" / "data" / "x.txt")
        _text(tmp_path / "b" / "data" / "y.txt")
        with pytest.raises(ValueError, match=r"share the folder name 'data'"):
            _converter(tmp_path, "a/data", "b/data").run()

    def test_two_files_that_would_write_the_same_name(self, tmp_path: Path) -> None:
        _text(tmp_path / "in" / "run.txt")
        np.arange(4, dtype=np.float64).tofile(tmp_path / "in" / "run.bin")
        _sidecar(tmp_path / "in" / "run.side", "run.bin", 0, 4)
        with pytest.raises(ValueError, match=r"run\.side and run\.txt would both be written as"):
            _converter(tmp_path).run()
