"""``ConfigureOp`` — per-record parameter injection.

Some op parameters are only known per record (a threshold derived from the record's own
max, a crop length derived from its duration). ``ConfigureOp`` runs a ``compute`` op-chain
that derives the value FROM the record, injects it as a constructor attribute of the
``target`` op (post-construction configuration — the confluid paradigm), then applies
``target`` to the ORIGINAL record.

Modality-neutral — it threads any record through any ops — so it lives in core
recordstream (compose group, alongside ``Pipeline`` / ``Enable`` / ``RandomApply``).
"""

from typing import Any, List, Optional, Tuple, Union, cast

from confluid import configurable, flow
from confluid.fluid import Fluid

from recordstream.items import Record, item_data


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
