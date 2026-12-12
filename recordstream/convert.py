"""ConvertFiles — every readable file under one or more folders, written in another format.

Format-blind on both sides, which is the point: a file is READ by whichever installed format
claims it (the registry, :mod:`recordstream.formats` — a package adds a format by registering
it, and this converter reads it without changing), and WRITTEN by the format named ``to``, one
that writes files (:class:`~recordstream.formats.WritesFiles`). The listing and the decode are
the registry's own pieces (:class:`~recordstream.sources.files.FilesSource`,
:class:`~recordstream.ops.formats.ReadFile`), so a paired format's companion half is never
converted on its own and a converted file is decoded exactly as a viewer decodes it.

What this class owns is the LAYOUT: each input folder becomes a folder of the SAME NAME under
``output``, and every file lands at the same depth under its own name with the written
format's extension — and which files a re-run still has to convert: a file whose conversion
is at least as new as it is not read again. What is written is the record as it was read: an
entry a format's ``read`` adds for a viewer and its file should not hold is that format's
``write``'s to leave out, never a case here. The rationale (why a runnable rather than a
processor config, why the time of the file the written format writes LAST decides) is
``docs/architecture.md`` → "A converter that mirrors folders".

Run it from a config (``docs/runnable.md`` → "Converting files"), or construct it and call
:meth:`ConvertFiles.run`.
"""

import time
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Type

from confluid import configurable
from loggair import get_logger
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from recordstream.formats import FileFormat, WritesFiles, file_formats
from recordstream.ops.formats import ReadFile
from recordstream.runnable import ProgressReporting
from recordstream.sources.files import FilesSource

logger = get_logger(__name__)


class ConversionBar:
    """The terminal's progress bar for a conversion: the count, the time left, the file being read.

    A file is shown when its read STARTS — on a network share one file can take most of a
    minute, and a bar that names a file only once it is done shows nothing while it waits.
    Where the output is not a terminal (a log file, an MCP subprocess) rich draws nothing, and
    the bar disappears when the run ends, leaving the run's own summary line.
    """

    def __init__(self, total: int, console: Optional[Console] = None) -> None:
        self._progress = Progress(
            TextColumn("Converting"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            TextColumn("• {task.fields[file]}"),
            console=console,
            transient=True,
        )
        self._task = self._progress.add_task("convert", total=total, file="")

    def __enter__(self) -> "ConversionBar":
        self._progress.start()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self._progress.stop()

    def start(self, file: str) -> None:
        """Name the file being read now; drawn at once rather than at the next periodic refresh."""
        self._progress.update(self._task, file=file)
        self._progress.refresh()

    def advance(self) -> None:
        """Count one file as converted."""
        self._progress.advance(self._task)
        self._progress.refresh()


@configurable
class ConvertFiles(ProgressReporting):
    """Convert every readable file under one or more folders into another format.

    Each input folder becomes a folder of the same name under ``output``; below it every
    file keeps its sub-folder and its name, with the written format's extension
    (``<input>/a/b/x.csv`` → ``<output>/<input name>/a/b/x.npz``).
    A file no installed format reads is skipped and reported; a file a format claims but
    cannot decode stops the run, naming it. A re-run reads only the files changed since their
    conversion: a file counts as converted when the file its conversion writes last
    (``WritesFiles.written_last``) exists and is at least as new as it. Only the time of the
    file the listing names counts (of a pair, the half that names the other) — a data file it
    reads that was replaced under its old name does not, and neither does a change in a
    reader: ``overwrite`` converts every file again. A terminal shows
    a progress bar; a front end that injects a progress callback hears each file as it starts.

    Args:
        inputs: The folders to convert. Each becomes a folder of the same name under
            ``output``, so two inputs may not share a folder name.
        output: The folder the converted files are written into. It may not lie inside an
            input, nor an input inside it.
        to: The name of the format to write — an installed format that writes files
            (``WritesFiles``). It has no default: which formats exist is the installed packages'.
        pattern: Which files under each input to convert, as a glob relative to the input
            folder. Default ``**/*``: every file at every depth.
        formats: The formats to read and write with, in dispatch order. ``None`` (default) =
            every installed format from the registry, resolved when the run starts.
        overwrite: Convert every file again, also those whose conversion is at least as new as
            they are — after a reader changed, or a data file was replaced under its old name.
            Default ``False``: a re-run reads only the files changed since their conversion.
    """

    #: The kind a graph's node has: run on its own, never called with a record.
    node_kind: ClassVar[str] = "runnable"

    def __init__(
        self,
        inputs: Optional[List[str]] = None,
        output: str = "",
        to: str = "",
        pattern: str = "**/*",
        formats: Optional[Sequence[FileFormat]] = None,
        overwrite: bool = False,
    ) -> None:
        self.inputs = list(inputs or [])
        self.output = str(output)
        self.to = str(to)
        self.pattern = str(pattern)
        self.formats = formats
        self.overwrite = bool(overwrite)

    def run(self) -> Dict[str, Any]:
        """Convert every file not yet converted, and answer what was read, written and skipped.

        Returns ``{"output", "to", "converted", "written", "up_to_date", "skipped"}`` — absolute
        paths, as plain JSON, so a caller (an MCP tool among them) can hand the answer back as
        is; ``up_to_date`` lists the files left unread because their conversion is at least as
        new as they are. Every refusal is raised BEFORE the first file is written.
        """
        formats = list(file_formats() if self.formats is None else self.formats)
        writer = self._writer(formats)
        output = self._output()
        roots = self._roots(output)
        plan, skipped = self._plan(roots, output, formats)
        todo, up_to_date = self._outdated(plan, writer, output)
        logger.info(f"ConvertFiles: {len(todo)} file(s) to convert, {len(up_to_date)} already up to date")

        reader = ReadFile(formats=formats)
        converted: List[str] = []
        written: List[str] = []
        with ConversionBar(total=len(todo)) as bar:
            for index, (source, stem) in enumerate(todo):
                label = self._label(source, stem, output)
                bar.start(label)
                self._report_progress(index, len(todo), label)
                began = time.perf_counter()
                try:
                    record = reader({"file": str(source)})
                except Exception as exc:
                    raise ValueError(f"ConvertFiles: could not read {source}: {exc}") from exc
                if record is not None:  # None: a companion half — the listing already leaves these out
                    # The listing's own key is the INPUT path: it describes where the file came
                    # from, not what it holds, so it never reaches the written file.
                    record.pop("file", None)
                    stem.parent.mkdir(parents=True, exist_ok=True)
                    written.extend(str(path) for path in writer.write(record, stem))
                    converted.append(str(source))
                    seconds = time.perf_counter() - began
                    logger.debug(f"ConvertFiles: {index + 1}/{len(todo)} converted {label} in {seconds:.1f} s")
                bar.advance()
        self._report_progress(len(todo), len(todo))
        if skipped:
            logger.warning(
                f"ConvertFiles: {len(skipped)} file(s) no installed format reads were not converted: "
                + ", ".join(Path(path).name for path in skipped[:10])
                + (f" … and {len(skipped) - 10} more" if len(skipped) > 10 else "")
            )
        logger.info(
            f"ConvertFiles: converted {len(converted)} file(s), {len(up_to_date)} already up to date, "
            f"from {len(roots)} folder(s) into {output}"
        )
        return {
            "output": str(output),
            "to": self.to,
            "converted": converted,
            "written": written,
            "up_to_date": up_to_date,
            "skipped": skipped,
        }

    def _outdated(
        self, plan: List[Tuple[Path, Path]], writer: WritesFiles, output: Path
    ) -> Tuple[List[Tuple[Path, Path]], List[str]]:
        """Split the plan into the files to convert and the files already converted.

        A file is converted when the file its conversion writes LAST exists and is at least as
        new as it: the writer names that file (``written_last(stem)``), and because it is
        written last, a run stopped halfway leaves the file counted as not converted.
        """
        if self.overwrite:
            return list(plan), []
        todo: List[Tuple[Path, Path]] = []
        up_to_date: List[str] = []
        for source, stem in plan:
            last = Path(writer.written_last(stem))
            if last.is_file() and last.stat().st_mtime_ns >= source.stat().st_mtime_ns:
                up_to_date.append(str(source))
                logger.debug(f"ConvertFiles: up to date, not read: {self._label(source, stem, output)}")
            else:
                todo.append((source, stem))
        return todo, up_to_date

    @staticmethod
    def _label(source: Path, stem: Path, output: Path) -> str:
        """The file as the progress shows it: its input folder's name, its sub-folders, its name."""
        return str(stem.relative_to(output).parent / source.name)

    def _writer(self, formats: Sequence[FileFormat]) -> WritesFiles:
        can = ", ".join(fmt.name for fmt in formats if isinstance(fmt, WritesFiles)) or "none"
        if not self.to.strip():
            raise ValueError(
                "ConvertFiles: no format to write — pass to=<name> (on the command line: --to) — "
                f"formats that can: {can}"
            )
        for fmt in formats:
            if fmt.name == self.to and isinstance(fmt, WritesFiles):
                return fmt
        raise ValueError(f"ConvertFiles: no installed format named {self.to!r} can write — formats that can: {can}")

    def _output(self) -> Path:
        if not self.output.strip():
            raise ValueError("ConvertFiles: no output folder — pass output=<folder> (on the command line: --output)")
        return Path(self.output).expanduser().resolve()

    def _roots(self, output: Path) -> List[Path]:
        if not self.inputs:
            raise ValueError(
                "ConvertFiles: no input folders — pass inputs=[<folder>, …] "
                '(on the command line: --inputs "[<folder>]")'
            )
        roots: List[Path] = []
        for text in self.inputs:
            root = Path(text).expanduser().resolve()
            if not root.is_dir():
                raise ValueError(f"ConvertFiles: input {text!r} is not a folder")
            if output == root or output.is_relative_to(root):
                raise ValueError(f"ConvertFiles: the output folder {output} lies inside the input folder {root}")
            if root.is_relative_to(output):
                raise ValueError(f"ConvertFiles: the input folder {root} lies inside the output folder {output}")
            roots.append(root)
        by_name: Dict[str, Path] = {}
        for root in roots:
            if root.name in by_name:
                raise ValueError(
                    f"ConvertFiles: the inputs {by_name[root.name]} and {root} share the folder name "
                    f"{root.name!r} — both would be written into {output / root.name}"
                )
            by_name[root.name] = root
        return roots

    def _plan(
        self, roots: Sequence[Path], output: Path, formats: Sequence[FileFormat]
    ) -> Tuple[List[Tuple[Path, Path]], List[str]]:
        """Every file to convert with the stem it is written at, and the files no format reads.

        Listing first, writing after, so a name collision is refused before anything exists.
        """
        plan: List[Tuple[Path, Path]] = []
        skipped: List[str] = []
        claimed: Dict[Path, Path] = {}
        for root in roots:
            for entry in FilesSource(root=str(root), pattern=self.pattern, formats=formats):
                source = Path(entry["file"])
                if not any(fmt.matches(source) for fmt in formats):
                    skipped.append(str(source))
                    continue
                relative = source.relative_to(root)
                stem = output / root.name / relative.parent / relative.stem
                if stem in claimed:
                    raise ValueError(
                        f"ConvertFiles: {claimed[stem].name} and {source.name} would both be written as "
                        f"{stem.relative_to(output)} — rename one of them"
                    )
                claimed[stem] = source
                plan.append((source, stem))
        return plan, skipped


__all__ = ["ConversionBar", "ConvertFiles"]
