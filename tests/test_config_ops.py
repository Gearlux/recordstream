"""``ConfigOps``: the ops another config holds under a key, applied in order — a run's own chain, read where the run
keeps it, with the rest of that config never built."""

from pathlib import Path
from typing import Any, Dict, List

import pytest

from recordstream.ops.configure import ConfigOps

#: A config whose root builds a class that must never be built here, holding a stream with two ops.
RUN = """
_target_: {never}
val_set:
  _target_: recordstream.core.stream.Stream
  source:
    _target_: recordstream.sources.range.RangeSource
    stop: 2
  ops:
    - _target_: recordstream.flow.subgraph.Subgraph
      steps:
        copied:
          op:
            _target_: recordstream.ops.structure.CopyField
            src: a
            dst: b
        renamed:
          op:
            _target_: recordstream.ops.structure.RenameField
            src: b
            dst: c
    - _target_: recordstream.ops.structure.DropField
      key: a
      missing_ok: true
"""

BUILT: List[str] = []


class Never:
    """The class the config's root names: building it fails the test."""

    def __init__(self, **_: Any) -> None:
        BUILT.append("root")


@pytest.fixture
def config(tmp_path: Path) -> Path:
    file = tmp_path / "final.yaml"
    file.write_text(RUN.format(never=f"{__name__}.Never"))
    return file


def _record() -> Dict[str, Any]:
    return {"a": 1}


class TestTheChain:
    def test_the_ops_under_the_key_run_in_order_and_nothing_else_is_built(self, config: Path) -> None:
        BUILT.clear()
        assert ConfigOps(config=str(config), key="val_set.ops")(_record()) == {"c": 1}
        assert BUILT == []

    def test_a_setting_is_laid_over_the_chain_before_it_is_built(self, config: Path) -> None:
        op = ConfigOps(config=str(config), settings={"0.steps.renamed.op.dst": "d", "1.key": "x"})
        assert op(_record()) == {"a": 1, "d": 1}

    def test_a_single_op_under_the_key_is_a_chain_of_one(self, config: Path) -> None:
        assert ConfigOps(config=str(config), key="val_set.ops.1")(_record()) == {}

    def test_the_config_is_read_once_on_first_use(self, config: Path) -> None:
        op = ConfigOps(config=str(config))
        first = op.ops
        config.write_text("gone: true\n")
        assert op(_record()) == {"c": 1} and op.ops is first


class TestRefusals:
    def test_no_config_is_refused(self) -> None:
        with pytest.raises(ValueError, match="name the config file"):
            ConfigOps()(_record())

    def test_a_key_the_config_lacks_is_refused_naming_what_it_holds(self, config: Path) -> None:
        with pytest.raises(ValueError, match=r"holds no 'train_set.ops'.*val_set"):
            ConfigOps(config=str(config), key="train_set.ops")(_record())

    def test_a_setting_whose_place_is_missing_is_refused(self, config: Path) -> None:
        with pytest.raises(ValueError, match="holds no '0.steps.drawn.op.dst'"):
            ConfigOps(config=str(config), settings={"0.steps.drawn.op.dst": "d"})(_record())

    def test_it_builds_with_no_argument(self) -> None:
        assert ConfigOps().key == "val_set.ops"
