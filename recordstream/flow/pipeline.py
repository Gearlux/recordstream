"""``PipelineFile`` — a flow document on disk used as ONE op, its settings adjusted where it is used.

A PIPELINE FILE is a flow document a graph editor draws: the steps under ``flow:`` (the flow grammar, as a
:class:`~recordstream.flow.subgraph.Subgraph` holds them), ``outputs:`` naming the step whose record it returns
(blank: the last), and above them its SETTINGS — the plain top-level values its steps read by ``!ref:``:

.. code-block:: yaml

    # pipeline: threshold a picture — grey, scaled, the cells over a level
    level: 0.5                      # a setting: what a use may adjust
    flow:
      grey: !class:recordstream.ops.image.ConvertMode {mode: L}
      mask: !class:recordstream.ops.numpy.Threshold
        low_level: !ref:level

A use names the file and the settings it adjusts — plain values, so a host that writes a step as a class and its
values (a training dashboard's steps page) writes a pipeline the same way:

.. code-block:: yaml

    ops:
      - !class:recordstream.flow.pipeline.PipelineFile {file: threshold.yaml, settings: {level: 0.2}}

A setting reaches a step ONLY where the step reads it by ``!ref:``. A document's top-level values are otherwise
handed to every object below that has a parameter of that name; a pipeline's settings are not — so a setting is
named for what it is (``threshold_db``), never prefixed to keep it away from another step's parameter of that name.

A pipeline file may hold another as a step. Named by a relative path, the inner file is the one BESIDE the file that
names it (``file: threshold.yaml``: the same folder), so a folder of pipelines moves as one; an absolute path and
a ``pkg://`` reference name their file wherever they are read.

The file is read on first use, so each use builds its own steps. It is a subgraph to the engine and to an editor
(``FLOW_SUBGRAPH``): what a subgraph may hold, it may hold — a step that splits a record into several included,
which makes the pipeline split it (``expands``).
"""

import copy
import json
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

from confluid import configurable
from confluid.fluid import Fluid as _ConfluidFluid
from confluid.fluid import Reference as _ConfluidReference
from confluid.fluid import Target as _ConfluidTarget

from recordstream.flow.steps import FlowStep
from recordstream.flow.subgraph import Subgraph

#: The top-level keys of a pipeline file that are not settings: its steps and the step it returns.
FLOW_KEY = "flow"
OUTPUTS_KEY = "outputs"
#: What a pipeline file's first line starts with: ``# pipeline: <title> — <what it does>``.
PIPELINE_LINE = "# pipeline:"


def _plain(value: Any) -> bool:  # a settled document value
    """Whether a document value is a plain one — text, a number, a truth value, nothing, or lists and mappings of
    them — and so a setting; a marker (a step, a built object) is not."""
    if isinstance(value, _ConfluidFluid):
        return False
    if isinstance(value, (list, tuple)):
        return all(_plain(one) for one in value)
    if isinstance(value, Mapping):
        return all(_plain(one) for one in value.values())
    return value is None or isinstance(value, (str, int, float, bool))


def _path(file: str) -> Path:
    """Where the pipeline file ``file`` is: the path itself, or the file a ``pkg://`` reference names."""
    from confluid.packages import is_package_reference, resolve_package_reference

    return Path(resolve_package_reference(file)) if is_package_reference(file) else Path(file)


def _is_pipeline(marker: _ConfluidFluid) -> bool:
    """Whether a document marker builds a :class:`PipelineFile`."""
    target = marker.target
    name = (
        target if isinstance(target, str) else f"{getattr(target, '__module__', '')}.{getattr(target, '__name__', '')}"
    )
    return isinstance(marker, _ConfluidTarget) and name == f"{__name__}.PipelineFile"


def _with_settings(node: Any, values: Mapping[str, Any], folder: Path) -> Any:  # a document node: marker, list, mapping
    """The document node ``node`` with every ``!ref:`` to a setting replaced by that setting's value (``!ref:a.b``
    reads the entry ``b`` of the mapping setting ``a``); a reference to anything else is left as it is. A pipeline
    file named INSIDE it by a relative path is the one beside the file that names it (``folder``)."""
    if isinstance(node, _ConfluidReference):
        name, *inner = str(node.target).split(".")
        if name not in values:
            return node
        value = values[name]
        for key in inner:
            value = value[key] if isinstance(value, Mapping) else value[int(key)]
        return copy.deepcopy(value)
    if isinstance(node, _ConfluidFluid):
        node.kwargs = {key: _with_settings(value, values, folder) for key, value in node.kwargs.items()}
        named = node.kwargs.get("file")
        if _is_pipeline(node) and isinstance(named, str) and named and "://" not in named:
            node.kwargs["file"] = str(folder / named)  # an absolute path stays itself
        return node
    if isinstance(node, Mapping):
        return {key: _with_settings(value, values, folder) for key, value in node.items()}
    if isinstance(node, list):
        return [_with_settings(value, values, folder) for value in node]
    return node


def pipeline_settings(
    file: str,
) -> Dict[str, Any]:  # each setting's default: a plain value of any YAML type
    """The settings of the pipeline file ``file`` with their defaults, in the file's order: its plain top-level
    values. Nothing is built.

    Raises:
        ValueError: the file holds no ``flow:`` — it is no pipeline.
    """
    import confluid

    document = confluid.load(str(file), until="document")
    if not isinstance(document, Mapping) or not isinstance(document.get(FLOW_KEY), Mapping):
        raise ValueError(f"{file} is no pipeline: it holds no {FLOW_KEY}: mapping of steps")
    return {str(key): value for key, value in document.items() if key not in (FLOW_KEY, OUTPUTS_KEY) and _plain(value)}


def pipeline_said(file: str) -> Tuple[str, str]:
    """What the pipeline file ``file`` says it is — ``(title, description)`` off its first line (``# pipeline:
    <title> — <description>``); its file's name and nothing where it has no such line."""
    path = _path(str(file))
    try:
        with path.open(encoding="utf-8") as handle:
            first = handle.readline().strip()
    except OSError:
        first = ""
    if not first.startswith(PIPELINE_LINE):
        return path.name.partition(".")[0], ""
    title, _, description = first[len(PIPELINE_LINE) :].partition("—")
    return title.strip() or path.name.partition(".")[0], description.strip()


@configurable(category="op", group="compose")
class PipelineFile(Subgraph):
    """A pipeline file used as ONE op: the steps under its ``flow:`` run on the record, with ``settings`` laid over
    the file's own.

    Args:
        file: The pipeline file: a path, or ``pkg://<distribution>/<path>`` for one a package ships. Inside another
            pipeline file, a relative path is read from that file's folder.
        settings: The file's settings this use adjusts, ``{setting: value}`` (plain values); the others keep the
            file's. A name the file does not have is refused, listing the ones it has.
    """

    #: The node a graph's drawing makes of it: a subgraph, its steps inside.
    node_kind: ClassVar[str] = "subgraph"

    def __init__(self, file: str = "", settings: Optional[Dict[str, Any]] = None) -> None:
        # Stores only: the file is read on first use.
        super().__init__(steps=None, result="")
        self.file = file
        self.settings = settings
        self._read: Optional[str] = None  # what the steps were read from: the file and the settings, as text

    def _load(self) -> None:
        """Read the file with the settings over it, once per (file, settings): its ``flow:`` becomes the steps."""
        import confluid

        asked = json.dumps([str(self.file), self.settings or {}], sort_keys=True, default=str)
        if self._read == asked:
            return
        if not self.file:
            raise ValueError("PipelineFile: name the pipeline file (file)")
        has = pipeline_settings(str(self.file))
        unknown = sorted(set(self.settings or {}) - set(has))
        if unknown:
            raise ValueError(
                f"PipelineFile: {self.file} has no setting {', '.join(unknown)} — its settings are: "
                f"{', '.join(has) or 'none'}"
            )
        # The settings are put where the steps read them, and the steps are then built ALONE: a document's
        # top-level values are handed to every object below with a parameter of that name, and a pipeline's
        # settings reach a step only where it reads them by !ref:.
        document = confluid.load(str(self.file), until="document")
        values = {**has, **dict(self.settings or {})}
        built = confluid.load({FLOW_KEY: _with_settings(document[FLOW_KEY], values, _path(str(self.file)).parent)})
        self.steps = dict(built[FLOW_KEY])
        self.result = str(document.get(OUTPUTS_KEY) or "")
        self._read = asked

    def _ensure(self) -> Tuple[List[FlowStep], str]:
        self._load()
        return super()._ensure()


__all__ = [
    "FLOW_KEY",
    "OUTPUTS_KEY",
    "PIPELINE_LINE",
    "PipelineFile",
    "pipeline_said",
    "pipeline_settings",
]
