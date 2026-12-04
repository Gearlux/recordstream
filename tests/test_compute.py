"""Compute backends: a kernel's implementations, the track that picks one, and the measured table.

Every test runs on backends registered here, so none needs a GPU: ``fast`` is available, ``absent`` is not,
``single`` is available without double precision, ``fam:dev`` hands its implementation a device.
"""

import json
import subprocess
import sys
from typing import Any, Dict, Iterator

import numpy as np
import pytest

from recordstream import compute
from recordstream.flow import FlowGraph, run_steps
from recordstream.items import NDArrayItem
from recordstream.transform import Transform


@pytest.fixture(autouse=True)
def registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Iterator[None]:
    """A copy of the registries with the test backends added, no environment setting and an empty table."""
    monkeypatch.setattr(compute, "_BACKENDS", dict(compute._BACKENDS))
    monkeypatch.setattr(compute, "_KERNELS", dict(compute._KERNELS))
    monkeypatch.setenv("RECORDSTREAM_COMPUTE_TABLE", str(tmp_path / "table.json"))
    monkeypatch.delenv("RECORDSTREAM_COMPUTE", raising=False)
    monkeypatch.delenv("RECORDSTREAM_COMPUTE_STRICT", raising=False)
    compute.register_backend("fast", lambda: True)
    compute.register_backend("other", lambda: True)
    compute.register_backend("absent", lambda: False)
    compute.register_backend("single", lambda: True, double=False)
    compute.register_backend("fam:dev", lambda: True, family="fam", device="dev")
    compute.reset()
    yield
    compute.reset()


def _double() -> compute.Kernel:
    """A kernel that doubles its input; each implementation says who ran by the value it adds."""

    @compute.kernel(name="test.double", sample=lambda size, rng: ((rng.standard_normal(size),), {}))
    def double(x: np.ndarray) -> np.ndarray:
        return x * 2.0

    return double


def _ran(kernel: compute.Kernel, size: int = 16) -> str:
    """The backend one call of ``kernel`` ran on."""
    with compute.usage() as used:
        kernel(np.ones(size))
    ((name, backend),) = used
    assert name == kernel.name
    return backend


def test_a_kernel_with_only_the_reference_runs_it() -> None:
    double = _double()
    assert np.array_equal(double(np.ones(4)), np.full(4, 2.0))
    assert _ran(double) == "cpu"


def test_a_listed_track_takes_the_first_backend_that_can_run_the_kernel() -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    double.on("absent")(lambda x: x * 2.0)
    with compute.use_track(["absent", "other", "fast", "cpu"]):  # absent: not here; other: no implementation
        assert _ran(double) == "fast"
        choice = double.resolve(16)
    assert choice.backend == "fast"
    assert dict(choice.skipped) == {"absent": "not available on this machine", "other": "no implementation"}


def test_the_reference_ends_every_track() -> None:
    double = _double()
    with compute.use_track(["absent"]):
        assert _ran(double) == "cpu"


def test_an_unknown_backend_is_refused_with_the_known_ones_and_the_place() -> None:
    with pytest.raises(compute.ComputeError) as refused:
        compute.as_track(["fats", "cpu"], where="graph.yaml:3:5")
    assert "'fats'" in str(refused.value) and "fast" in str(refused.value) and "graph.yaml:3:5" in str(refused.value)


def test_measured_is_a_track_of_its_own_never_one_entry_of_a_list() -> None:
    assert compute.as_track("measured") == compute.MEASURED
    with pytest.raises(compute.ComputeError):
        compute.as_track(["measured", "cpu"])


def test_a_track_is_written_as_a_list_or_as_one_line() -> None:
    assert compute.as_track("fast, cpu") == compute.as_track(["fast", "cpu"]) == ("fast", "cpu")


def test_a_kernel_needing_double_precision_skips_a_backend_without_it() -> None:
    @compute.kernel(name="test.exact", precision="double")
    def exact(x: np.ndarray) -> np.ndarray:
        return x

    exact.on("single")(lambda x: x)
    with compute.use_track(["single"]):
        assert _ran(exact) == "cpu"
        assert dict(exact.resolve(16).skipped) == {"single": "has no double precision"}


def test_a_call_below_an_implementations_minimum_size_stays_on_the_next_backend() -> None:
    double = _double()
    double.on("fast", min_size=1024)(lambda x: x * 2.0)
    with compute.use_track(["fast"]):
        assert _ran(double, size=64) == "cpu"
        assert _ran(double, size=4096) == "fast"


def test_the_nearest_track_replaces_the_one_around_it() -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    with compute.use_track(["fast"]):
        with compute.use_track(["cpu"]):
            assert _ran(double) == "cpu"
        assert _ran(double) == "fast"


def test_the_environment_variable_is_the_global_track(monkeypatch: pytest.MonkeyPatch) -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    assert _ran(double) == "cpu"  # nothing set: measured, and no table yet
    monkeypatch.setenv("RECORDSTREAM_COMPUTE", "fast, cpu")
    assert _ran(double) == "fast"
    with compute.use_track(["cpu"]):
        assert _ran(double) == "cpu"


def test_a_backend_with_a_device_hands_it_to_the_implementation() -> None:
    double = _double()
    seen = []

    @double.on("fam")
    def _on_family(x: np.ndarray, device: str) -> np.ndarray:
        seen.append(device)
        return x * 2.0

    with compute.use_track(["fam:dev"]):
        assert _ran(double) == "fam:dev"
    assert seen == ["dev"]


def test_a_failing_implementation_falls_back_once_and_says_so() -> None:
    double = _double()

    @double.on("fast")
    def _broken(x: np.ndarray) -> np.ndarray:
        raise RuntimeError("out of memory")

    with compute.use_track(["fast"]), compute.usage() as used:
        assert np.array_equal(double(np.ones(4)), np.full(4, 2.0))
    assert used == {("test.double", "cpu"): 1}
    assert used.fallbacks == {("test.double", "fast"): "RuntimeError: out of memory"}


def test_strict_mode_refuses_to_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    double = _double()

    @double.on("fast")
    def _broken(x: np.ndarray) -> np.ndarray:
        raise RuntimeError("out of memory")

    monkeypatch.setenv("RECORDSTREAM_COMPUTE_STRICT", "1")
    with compute.use_track(["fast"]), pytest.raises(compute.BackendFailed) as refused:
        double(np.ones(4))
    assert "test.double" in str(refused.value) and "fast" in str(refused.value)


def test_usage_counts_each_kernel_and_backend() -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    with compute.usage() as used:
        double(np.ones(4))
        with compute.use_track(["fast"]):
            double(np.ones(4))
            double(np.ones(4))
    assert used == {("test.double", "cpu"): 1, ("test.double", "fast"): 2}


# -- the measured track ----------------------------------------------------------------------------------------------


def _write_table(timings: Dict[str, Dict[str, float]], key: Any = None) -> None:
    table = {"machine": compute.machine_key() if key is None else key, "kernels": {"test.double": timings}}
    compute.table_path().write_text(json.dumps(table))
    compute.reset()


def test_measured_takes_the_fastest_backend_at_the_calls_size() -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    # sizes are stored by their power of two: 2**10 is faster on cpu, 2**20 on the backend
    _write_table({"10": {"cpu": 1e-5, "fast": 1e-4}, "20": {"cpu": 3e-2, "fast": 2e-3}})
    assert _ran(double, size=1 << 10) == "cpu"
    assert _ran(double, size=1 << 20) == "fast"
    assert _ran(double, size=1 << 12) == "cpu"  # the nearest measured size decides
    choice = double.resolve(1 << 20)
    assert "measured" in choice.reason and dict(choice.skipped)["cpu"].startswith("no faster")


def test_measured_keeps_the_reference_when_a_backend_wins_by_less_than_the_margin() -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    _write_table({"20": {"cpu": 1.00e-3, "fast": 0.99e-3}})
    assert _ran(double, size=1 << 20) == "cpu"


def test_measured_never_picks_a_backend_this_machine_lacks() -> None:
    double = _double()
    double.on("absent")(lambda x: x * 2.0)
    _write_table({"20": {"cpu": 3e-2, "absent": 1e-3}})
    assert _ran(double, size=1 << 20) == "cpu"


def test_a_table_measured_on_other_versions_is_not_used() -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    _write_table({"20": {"cpu": 3e-2, "fast": 2e-3}}, key={"numpy": "0.0"})
    assert _ran(double, size=1 << 20) == "cpu"
    assert compute.table_state() == "stale"


def test_measured_without_a_table_follows_the_global_list(monkeypatch: pytest.MonkeyPatch) -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    monkeypatch.setenv("RECORDSTREAM_COMPUTE", "fast")
    with compute.use_track("measured"):
        assert _ran(double) == "fast"
    assert compute.table_state() == "missing"


def test_calibrate_writes_a_timing_for_every_backend_that_agrees_with_the_reference() -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    double.on("other")(lambda x: x * 2.0 + 1.0)  # wrong: never stored, so never picked
    double.on("absent")(lambda x: x * 2.0)
    rows = compute.calibrate(kernels=[double], sizes=(1 << 8, 1 << 10), repeats=1)
    table = json.loads(compute.table_path().read_text())
    assert table["machine"] == compute.machine_key()
    assert set(table["kernels"]["test.double"]) == {"8", "10"}
    assert set(table["kernels"]["test.double"]["8"]) == {"cpu", "fast"}
    assert {row.size for row in rows} == {1 << 8, 1 << 10}  # the size of the call, as a lookup counts it
    refused = {(row.backend, row.size): row.note for row in rows if row.seconds is None}
    assert "disagrees with the reference" in refused[("other", 1 << 8)]
    assert compute.table_state() == "fresh"


def test_calibrate_passes_a_kernel_that_has_no_sample_input() -> None:
    @compute.kernel(name="test.unsampled")
    def unsampled(x: np.ndarray) -> np.ndarray:
        return x

    unsampled.on("fast")(lambda x: x)
    rows = compute.calibrate(kernels=[unsampled], repeats=1)
    assert [row.note for row in rows] == ["no sample input: not measured"]


def test_parity_reports_each_implementations_distance_from_the_reference() -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    double.on("other")(lambda x: x * 2.0 + 1.0)
    errors = compute.parity(double, size=256)
    assert errors["fast"] == 0.0 and errors["other"] > 0.1 and "absent" not in errors


def test_status_names_what_each_kernel_would_run_and_why() -> None:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    double.on("absent")(lambda x: x * 2.0)
    with compute.use_track(["absent", "fast"]):
        rows = [row for row in compute.status(size=1 << 12) if row.kernel == "test.double"]
    assert [(row.backend, row.implementations) for row in rows] == [("fast", ("cpu", "fast", "absent"))]
    assert dict(rows[0].skipped) == {"absent": "not available on this machine"}


# -- a node's own implementation -------------------------------------------------------------------------------------


def test_a_transform_registers_an_implementation_per_backend() -> None:
    class Twice(Transform):
        handles = (NDArrayItem,)

    @Twice.kernel(NDArrayItem)
    def _reference(item: NDArrayItem, params: Dict[str, Any]) -> NDArrayItem:
        return NDArrayItem(np.asarray(item) * 2)

    @Twice.kernel(NDArrayItem, backend="fast")
    def _on_fast(item: NDArrayItem, params: Dict[str, Any]) -> NDArrayItem:
        return NDArrayItem(np.asarray(item) * 2 + 100)

    def first(record: Any) -> float:
        return float(np.asarray(record["x"])[0])

    record = {"x": NDArrayItem(np.ones(4))}
    assert first(Twice()(record)) == 2
    with compute.use_track(["fast"]), compute.usage() as used:
        assert first(Twice()(record)) == 102
    assert list(used) == [(f"{Twice.__module__}.{Twice.__qualname__}[NDArrayItem]", "fast")]


def test_a_backend_implementation_needs_the_reference_first() -> None:
    class Lonely(Transform):
        handles = (NDArrayItem,)

    with pytest.raises(compute.ComputeError):
        Lonely.kernel(NDArrayItem, backend="fast")(lambda item, params: item)


# -- a graph's and a step's track ------------------------------------------------------------------------------------


class _Which:
    """Writes the backend a kernel ran on into the record, under ``key``."""

    def __init__(self, key: str = "ran") -> None:
        self.key = key

    def __call__(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return {**record, self.key: _ran(_GRAPH_KERNEL[0])}


_GRAPH_KERNEL: list = []


@pytest.fixture
def graph_kernel() -> Iterator[None]:
    double = _double()
    double.on("fast")(lambda x: x * 2.0)
    _GRAPH_KERNEL[:] = [double]
    yield
    _GRAPH_KERNEL.clear()


def test_a_step_names_its_track_and_a_graph_names_one_for_the_rest(graph_kernel: None) -> None:
    graph = FlowGraph(
        flow={
            "a": {"op": _Which("a")},
            "b": {"op": _Which("b"), "compute": ["cpu"]},
            "c": {"op": _Which("c"), "from": "b"},  # a branching graph takes the other route through the executor
        },
        compute=["fast", "cpu"],
    )
    out = run_steps({}, graph.steps, graph.output_step)
    assert out == {"a": "fast", "b": "cpu", "c": "fast"}


def test_a_straight_chain_follows_the_tracks_too(graph_kernel: None) -> None:
    graph = FlowGraph(flow={"a": {"op": _Which("a"), "compute": "fast"}, "b": {"op": _Which("b")}})
    assert run_steps({}, graph.steps, graph.output_step) == {"a": "fast", "b": "cpu"}


def test_a_graph_document_carries_its_track(graph_kernel: None, tmp_path: Any) -> None:
    path = tmp_path / "graph.yaml"
    path.write_text(
        "compute: [fast, cpu]\n"
        "flow:\n"
        "  a:\n"
        "    op: !class:tests.test_compute._Which {key: a}\n"
        "  b:\n"
        "    op: !class:tests.test_compute._Which {key: b}\n"
        "    compute: [cpu]\n"
    )
    graph = FlowGraph.from_yaml(str(path))
    assert run_steps({}, graph.steps, graph.output_step) == {"a": "fast", "b": "cpu"}


def test_a_steps_unknown_backend_is_refused_naming_the_step() -> None:
    graph = FlowGraph(flow={"a": {"op": _Which(), "compute": ["fats"]}})
    with pytest.raises(ValueError) as refused:
        graph.steps
    assert "flow step 'a'" in str(refused.value) and "'fats'" in str(refused.value)


# -- the package stays free of frameworks ----------------------------------------------------------------------------


def test_importing_and_resolving_on_the_reference_imports_no_framework() -> None:
    code = (
        "import sys, numpy as np\n"
        "from recordstream import compute\n"
        "@compute.kernel(name='t')\n"
        "def t(x): return x\n"
        "t(np.ones(4))\n"
        "print(sorted(m for m in ('torch', 'cupy', 'numba') if m in sys.modules))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


# -- the commands ----------------------------------------------------------------------------------------------------


def _recordstream(tmp_path: Any, *args: str) -> "subprocess.CompletedProcess[str]":
    import os

    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    environment["RECORDSTREAM_COMPUTE_TABLE"] = str(tmp_path / "table.json")
    environment.pop("RECORDSTREAM_COMPUTE", None)
    return subprocess.run(
        [sys.executable, "-P", "-m", "recordstream.cli", "compute", *args],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_status_command_names_the_track_the_backends_and_the_table(tmp_path: Any) -> None:
    finished = _recordstream(tmp_path, "status")
    assert finished.returncode == 0, finished.stderr
    assert "track: measured (default)" in finished.stdout
    assert "backends on this machine: cpu" in finished.stdout
    assert "timing table: missing" in finished.stdout


def test_the_calibrate_command_refuses_a_name_no_kernel_holds(tmp_path: Any) -> None:
    finished = _recordstream(tmp_path, "calibrate", "--kernel", "no-such-kernel")
    assert finished.returncode == 1
    assert "no-such-kernel" in finished.stderr
    assert not (tmp_path / "table.json").exists()
