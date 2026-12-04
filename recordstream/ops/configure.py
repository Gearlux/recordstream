"""``ConfigureOp`` — per-record parameter injection; ``ConfigOps`` — the ops another config holds.

Some op parameters are only known per record (a threshold derived from the record's own
max, a crop length derived from its duration). ``ConfigureOp`` runs a ``compute`` op-chain
that derives the value FROM the record, injects it as a constructor attribute of the
``target`` op (post-construction configuration — the confluid paradigm), then applies
``target`` to the ORIGINAL record.

Modality-neutral — it threads any record through any ops — so it lives in core
recordstream (compose group, alongside ``Pipeline`` / ``Enable`` / ``RandomApply``).
"""

from typing import Any, Dict, List, Optional, Tuple, Union, cast

from confluid import configurable, flow
from confluid.fluid import Fluid
from loggair import get_logger

from recordstream.items import Record, item_data

logger = get_logger(__name__)


@configurable(category="op", group="compose")
class ConfigureOp:
    """Compute a value from the record and inject it as a parameter of a target op.

    The ``ops`` chain runs on the incoming record as a SIDE branch — its transformations
    are discarded (the original record continues). The ``source``-keyed entry of the
    chain's final record becomes the VALUE (payload-unwrapped via ``item_data``): it is
    set as the ``param`` attribute of ``target``, then ``target`` is applied to the
    original record.

    Several parameters are set in one step when ``param`` and ``source`` are lists of one
    length — the i-th source's value set as the i-th parameter, then ``target`` applied once
    (a step applies its target, so two steps could never set two parameters of one op).

    Confluid ``!class:`` / ``!lazy:`` markers in ``ops`` / ``target`` are flowed lazily at
    first call (like ``Pipeline``), so a ``ConfigureOp()`` built from YAML costs nothing.

    YAML — a per-record threshold derived from the record's own statistics:

    .. code-block:: yaml

        - !class:recordstream.ops.configure.ConfigureOp
          ops:
            - !class:recordstream.ops.formula.FormulaOp {field: image, formula: "amax(a) * 0.5"}
          source: image
          target: !class:recordstream.ops.numpy.Threshold
            low_op: ">="
          param: low_level

    Args:
        ops: Value-computing op-chain run on a side-branch copy of the record. Empty = the incoming record.
        target: The op to configure and apply; required at call time, validated lazily.
        param: Target attribute name to set with the computed value (``low_level``), or a list, one per ``source``.
        source: Record key of the side-branch result holding the value, or a list: the i-th set as the i-th ``param``.
    """

    def __init__(
        self,
        ops: Optional[List[Any]] = None,
        target: Optional[object] = None,
        param: Union[str, List[str]] = "",
        source: Union[str, List[str]] = "",
    ) -> None:
        # Partial / zero-arg: store config only; target/param/source are validated at first call.
        self.ops = list(ops) if ops else []
        self.target = target
        self.param: Union[str, List[str]] = param if isinstance(param, str) else [str(name) for name in param]
        self.source: Union[str, List[str]] = source if isinstance(source, str) else [str(key) for key in source]

    def _pairs(self) -> List[Tuple[str, str]]:
        """Each parameter with the entry its value is read from: one name each, or two lists of one length."""
        if isinstance(self.param, str) != isinstance(self.source, str) or (
            not isinstance(self.param, str) and len(self.param) != len(self.source)
        ):
            raise ValueError(
                f"ConfigureOp: param {self.param!r} and source {self.source!r} do not pair — one name each, or two "
                "lists of one length"
            )
        params = [self.param] if isinstance(self.param, str) else list(self.param)
        sources = [self.source] if isinstance(self.source, str) else list(self.source)
        if not params or not all(params):
            raise ValueError("ConfigureOp: 'param' (the target attribute to set) is required")
        if not all(sources):
            raise ValueError("ConfigureOp: 'source' (the record key holding the computed value) is required")
        return list(zip(params, sources))

    def __call__(self, record: Record) -> Optional[Record]:
        if self.target is None:
            raise ValueError("ConfigureOp: a 'target' op is required")
        pairs = self._pairs()
        if isinstance(self.target, Fluid):
            self.target = flow(self.target)
        # _apply_op = the engine's op-family dispatch, so bare library transforms
        # work in the compute chain and as target exactly as in a bare ops list.
        from recordstream.core import _apply_op

        current: Record = record
        for i, op in enumerate(self.ops):
            if isinstance(op, Fluid):
                op = flow(op)
                self.ops[i] = op
            if op is None:
                continue
            result = _apply_op(current, op)
            if result is None:
                return None  # the compute chain filtered the record (FilterOp semantics)
            current = result
        target = cast(Any, self.target)
        for param, source in pairs:
            if source not in current:
                raise KeyError(f"ConfigureOp: side-branch result has no key {source!r} (keys: {list(current)})")
            setattr(target, param, item_data(current[source]))
        return _apply_op(record, target)

    def close(self) -> None:
        """Propagate close() to inner ops that own resources."""
        for op in [*self.ops, self.target]:
            close_fn = getattr(op, "close", None)
            if callable(close_fn):
                close_fn()


@configurable(category="op", group="compose")
class ConfigOps:
    """The ops another config holds under a key, applied in order — a chain defined ONCE, run anywhere.

    A training run keeps the config it ran with, and that config says how a record becomes what its model reads (its
    validation stream's ops: the picture, the crop, the boxes). An evaluation that runs THESE ops, read from the run's
    own config, prepares its records exactly as the run's model saw them — nothing copied, so nothing drifts.

    The config is read up to its settled markers and only the subtree under ``key`` is built (the rest — a trainer, a
    model — never is), on first use, never at construction. ``settings`` are laid over that subtree first, each at a
    dotted path through its mappings, list items (by number) and markers' arguments: the chain with a setting changed
    (the box step's vocabulary, ``0.steps.boxes.op.label_to_index``).

    YAML — a run's validation chain over an evaluation's records, run in the run's folder:

    .. code-block:: yaml

        - !class:recordstream.ops.configure.ConfigOps
          config: ./config/final.yaml
          key: val_set.ops

    Args:
        config: The config file: a path (relative to the working folder), or ``pkg://<distribution>/<path>``.
        key: The dotted path to the ops in the config (``val_set.ops``); a single op there is a chain of one.
        scopes: Scopes to activate while the config is loaded (``framework=lightning``) — as on its command line.
        settings: Values laid over the subtree before it is built, each under its dotted path relative to ``key``.
    """

    def __init__(
        self,
        config: str = "",
        key: str = "val_set.ops",
        scopes: Optional[List[str]] = None,
        settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = config
        self.key = key
        self.scopes = list(scopes) if scopes else []
        self.settings = dict(settings) if settings else {}
        self._ops: Optional[List[Any]] = None

    @property
    def ops(self) -> List[Any]:
        """The ops under :attr:`key`, built with :attr:`settings` laid over them. Loaded once.

        Raises:
            ValueError: no config named, or a path (of ``key`` or a setting) the config does not hold.
        """
        if self._ops is None:
            from confluid import load

            if not self.config:
                raise ValueError("ConfigOps: name the config file the ops are read from (config)")
            document = load(self.config, until="settled", scopes=self.scopes or None)
            chain = _at(document, self.key, f"ConfigOps: {self.config}")
            for path, value in self.settings.items():
                _set(chain, str(path), value, f"ConfigOps: {self.config}'s {self.key}")
            # A list, never a mapping: a mapping's keys would broadcast into every node with a parameter of their name.
            self._ops = list(load(chain if isinstance(chain, list) else [chain]))
            logger.info(f"ConfigOps: {self.config} → {self.key}, {len(self._ops)} ops")
        return self._ops

    def __call__(self, record: Record) -> Optional[Record]:
        from recordstream.core import _apply_op

        current: Optional[Record] = record
        for op in self.ops:
            if current is None:
                return None  # an op filtered the record
            current = _apply_op(current, op)
        return current

    def close(self) -> None:
        """Propagate close() to the ops built, if any were."""
        for op in self._ops or []:
            close_fn = getattr(op, "close", None)
            if callable(close_fn):
                close_fn()


def _children(node: Any) -> Any:
    """What a dotted path steps into at ``node``: a mapping, a list, or a marker's arguments."""
    kwargs = getattr(node, "kwargs", None)
    return kwargs if isinstance(kwargs, dict) and not isinstance(node, dict) else node


def _step(node: Any, part: str, where: str, path: str) -> Any:
    held = _children(node)
    if isinstance(held, dict) and part in held:
        return held[part]
    if isinstance(held, list) and part.isdigit() and int(part) < len(held):
        return held[int(part)]
    if isinstance(held, dict):
        names = ", ".join(map(str, held))
    else:
        names = f"{len(held)} items" if isinstance(held, list) else type(held).__name__
    raise ValueError(f"{where} holds no {path!r} — at {part!r} it holds: {names}")


def _at(node: Any, path: str, where: str) -> Any:
    """The node at the dotted ``path`` under ``node``."""
    for part in path.split("."):
        node = _step(node, part, where, path)
    return node


def _set(node: Any, path: str, value: Any, where: str) -> None:
    """Set the value at the dotted ``path`` under ``node``: the place it names must exist but for its last name."""
    *parents, last = path.split(".")
    for part in parents:
        node = _step(node, part, where, path)
    held = _children(node)
    if isinstance(held, list) and last.isdigit() and int(last) < len(held):
        held[int(last)] = value
    elif isinstance(held, dict):
        held[last] = value
    else:
        raise ValueError(f"{where} cannot set {path!r}: {type(held).__name__} holds no {last!r}")
