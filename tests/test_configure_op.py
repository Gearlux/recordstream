"""``ConfigureOp``: values computed from each record, set as parameters of the op it then applies. One step may set
SEVERAL parameters (user approval 2026-11-30): ``param`` and ``source`` as lists of one length, the value under the
i-th source set as the i-th parameter — what a graph needs when one op takes two values from each record (a box's rate
and its noise floor). Before: one parameter a step, and a step applies its op, so an op taking two per-record values
could not be configured in a graph at all."""

from typing import Any, Dict

import numpy as np
import pytest

from recordstream.ops.configure import ConfigureOp
from recordstream.ops.formula import FormulaOp
from recordstream.ops.numpy import Threshold

#: A plane of the values -60 … 0, eight by eight.
RAMP = np.linspace(-60.0, 0.0, 64).reshape(8, 8)


def _record(low: float, high: float) -> Dict[str, Any]:
    return {"spec": RAMP.copy(), "low": low, "high": high}


class TestOneStepSetsSeveralParameters:
    def test_each_source_is_set_as_its_parameter_and_the_op_then_applied(self) -> None:
        op = ConfigureOp(
            ops=[FormulaOp(field="low", formula="a - 5")],
            source=["low", "high"],
            target=Threshold(keys={"array": "spec"}),
            param=["low_level", "high_level"],
        )
        out = op(_record(-35.0, -10.0))
        assert out is not None
        assert np.array_equal(np.asarray(out["mask"]), (RAMP > -40.0) & (RAMP < -10.0))

    def test_every_record_gets_its_own_values(self) -> None:
        op = ConfigureOp(
            source=["low", "high"], target=Threshold(keys={"array": "spec"}), param=["low_level", "high_level"]
        )
        first, second = op(_record(-40.0, -10.0)), op(_record(-30.0, -20.0))
        assert first is not None and second is not None
        assert np.array_equal(np.asarray(first["mask"]), (RAMP > -40.0) & (RAMP < -10.0))
        assert np.array_equal(np.asarray(second["mask"]), (RAMP > -30.0) & (RAMP < -20.0))

    def test_one_parameter_is_set_as_before(self) -> None:
        op = ConfigureOp(source="low", target=Threshold(keys={"array": "spec"}), param="low_level")
        out = op(_record(-40.0, -10.0))
        assert out is not None
        assert np.array_equal(np.asarray(out["mask"]), RAMP > -40.0)

    @pytest.mark.parametrize(
        "param, source",
        [(["low_level", "high_level"], ["low"]), (["low_level", "high_level"], "low"), ("low_level", ["low", "high"])],
    )
    def test_parameters_and_sources_that_do_not_pair_are_refused_naming_both(self, param: Any, source: Any) -> None:
        op = ConfigureOp(source=source, target=Threshold(keys={"array": "spec"}), param=param)
        with pytest.raises(ValueError, match="param.*source|source.*param"):
            op(_record(-40.0, -10.0))
