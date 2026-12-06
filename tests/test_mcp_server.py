"""``recordstream-mcp``: the graph session (``recordstream.flow.session``) as MCP tools.

Eleven tools, one per function. Each calls its function and answers its JSON; a refusal comes back in-band as
``{"error": ...}`` in the function's own words, never as a raised error. A run is kept by an id, because a tool call
cannot hand a run object back.

NOTE: no ``from __future__ import annotations`` — the SDK reads live annotations.
"""

import asyncio
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, Iterator

import pytest
from confluid import configurable

pytest.importorskip("mcp")

from liquifai.mcp import LLMSafeMCPServer  # noqa: E402
from mcp.types import CallToolResult  # noqa: E402

from recordstream import Record  # noqa: E402
from recordstream import mcp_server  # noqa: E402

MOD = __name__
#: What a strict function-calling client refuses in a schema.
FORBIDDEN = ('"$ref"', '"$defs"', '"definitions"', '"const"', '"additionalProperties"', '"anyOf"')
TOOLS = [
    "add_node",
    "add_step",
    "add_wire",
    "describe_graph",
    "move_member",
    "remove_step",
    "remove_wire",
    "rename_node",
    "rerun_node",
    "run_graph",
    "set_param",
    "set_setting",
]


@configurable(category="op", group="mcp-server-test")
class Times:
    """Multiply the number.

    Args:
        factor: The multiplier.
    """

    consumes = {"number": "Any"}
    produces = {"number": "Any"}

    def __init__(self, factor: float = 2.0) -> None:
        self.factor = factor

    def __call__(self, record: Record) -> Record:
        return {**record, "number": record["number"] * self.factor}


@configurable(category="op", group="mcp-server-test")
class Plus:
    """Add to the number.

    Args:
        amount: What is added.
    """

    consumes = {"number": "Any"}
    produces = {"number": "Any"}

    def __init__(self, amount: float = 1.0) -> None:
        self.amount = amount

    def __call__(self, record: Record) -> Record:
        return {**record, "number": record["number"] + self.amount}


FLOW_TEXT = f"""\
# a comment every edit keeps
flow:
  first:
    op: !class:{MOD}.Times {{}}
  then:
    op: !class:{MOD}.Plus {{}}
    from: first
outputs: then
app:
  inputs:
    - [Times, factor]
"""
CHAIN_TEXT = f"""\
stream: !class:recordstream.core.stream.Stream
  ops:
    - !class:{MOD}.Times {{}}
    - !class:{MOD}.Plus {{}}
"""


@pytest.fixture(autouse=True)
def no_runs_kept() -> Iterator[None]:
    mcp_server.RUNS.clear()
    yield
    mcp_server.RUNS.clear()


@pytest.fixture
def graph(tmp_path: Path) -> str:
    path = tmp_path / "numbers.yaml"
    path.write_text(FLOW_TEXT)
    return str(path)


def call(tool: str, **arguments: Any) -> Dict[str, Any]:
    """Call ``tool`` as a client does and answer its JSON."""
    answer = asyncio.run(mcp_server.server.call_tool(tool, arguments))
    assert isinstance(answer, CallToolResult) and answer.is_error is False, answer
    assert answer.structured_content is not None
    result = answer.structured_content["result"]
    assert json.loads(json.dumps(result)) == result
    return dict(result)


def number(run: Dict[str, Any]) -> Any:  # the number a run's one result record holds
    (record,) = run["result"]
    return record["number"]["value"]  # a trace summarises every value: {"type": "float", "value": 7.0}


# ------------------------------------------------------------------------------------------------
# what the server offers
# ------------------------------------------------------------------------------------------------


class TestTheServer:
    def test_it_is_the_safe_server_named_recordstream(self) -> None:
        assert type(mcp_server.server) is LLMSafeMCPServer
        assert mcp_server.server.name == "recordstream"

    def test_it_offers_the_eleven_tools_of_the_session(self) -> None:
        assert sorted(tool.name for tool in asyncio.run(mcp_server.server.list_tools())) == TOOLS

    def test_every_tool_says_what_it_does_and_names_its_arguments(self) -> None:
        for tool in asyncio.run(mcp_server.server.list_tools()):
            assert tool.description and len(tool.description) > 40, tool.name
            for name, schema in tool.input_schema["properties"].items():
                assert schema.get("description"), f"{tool.name}.{name} has no description"

    def test_every_advertised_schema_is_one_a_strict_client_accepts(self) -> None:
        for tool in asyncio.run(mcp_server.server.list_tools()):
            blob = json.dumps(tool.input_schema)
            assert not [word for word in FORBIDDEN if word in blob], tool.name

    def test_the_instructions_tell_a_model_where_to_start(self) -> None:
        instructions = mcp_server.server.instructions or ""
        assert "describe_graph" in instructions and "run_graph" in instructions


# ------------------------------------------------------------------------------------------------
# describe, run, rerun
# ------------------------------------------------------------------------------------------------


class TestDescribingAndRunning:
    def test_a_graph_is_described_by_its_nodes_and_settings(self, graph: str) -> None:
        described = call("describe_graph", graph=graph)
        assert [node["node"] for node in described["nodes"]] == ["first", "then"]
        assert [setting["key"] for setting in described["settings"]] == ["flow.first.op.factor"]

    def test_a_record_runs_through_the_graph_and_the_run_gets_an_id(self, graph: str) -> None:
        run = call("run_graph", graph=graph, record={"number": 3.0})
        assert run["run"] == "run-1"
        assert number(run) == 7.0  # 3 × 2 + 1
        assert [node["node"] for node in run["nodes"]] == ["first", "then"]

    def test_a_value_for_this_run_is_not_written(self, graph: str) -> None:
        run = call("run_graph", graph=graph, record={"number": 3.0}, params={"flow.first.op.factor": 10.0})
        assert number(run) == 31.0
        assert not (Path(graph).parent / "numbers.settings.yaml").exists()

    def test_a_file_is_read_as_the_record(self, graph: str, tmp_path: Path) -> None:
        refused = call("run_graph", graph=graph, file=str(tmp_path / "three.unknown"))
        assert "three.unknown" in refused["error"]  # recordstream ships no format: the refusal names the file

    def test_a_run_needs_a_record_or_a_file_and_not_both(self, graph: str) -> None:
        assert "record or a file" in call("run_graph", graph=graph)["error"]
        assert "record or a file" in call("run_graph", graph=graph, record={"number": 1.0}, file="x.npy")["error"]

    def test_one_node_runs_again_by_the_runs_id(self, graph: str) -> None:
        run = call("run_graph", graph=graph, record={"number": 3.0})
        again = call("rerun_node", run=run["run"], node="then", params={"amount": 4.0})
        assert again["run"] == run["run"]
        assert number(again) == 10.0  # 3 × 2 + 4 — `first` did not run again
        assert Path(graph).read_text() == FLOW_TEXT

    def test_a_run_that_is_not_kept_is_refused_naming_the_runs_that_are(self, graph: str) -> None:
        call("run_graph", graph=graph, record={"number": 3.0})
        refused = call("rerun_node", run="run-9", node="then")
        assert refused == {"error": "no run 'run-9' — the runs kept are: run-1 (run_graph makes one)"}

    def test_only_the_last_runs_are_kept(self, graph: str) -> None:
        for _ in range(mcp_server.RUNS_KEPT + 1):
            call("run_graph", graph=graph, record={"number": 3.0})
        assert len(mcp_server.RUNS) == mcp_server.RUNS_KEPT
        assert "run-1" not in mcp_server.RUNS
        assert f"run-{mcp_server.RUNS_KEPT + 1}" in mcp_server.RUNS


# ------------------------------------------------------------------------------------------------
# the edits
# ------------------------------------------------------------------------------------------------


class TestChangingAGraph:
    def test_a_setting_is_written_to_the_settings_file(self, graph: str) -> None:
        settings = Path(graph).parent / "numbers.settings.yaml"
        assert call("set_setting", graph=graph, key="flow.first.op.factor", value=10.0) == {"file": str(settings)}
        assert settings.read_text() == "flow.first.op.factor: 10.0\n"

    def test_a_parameter_is_set_by_its_node(self, graph: str) -> None:
        assert call("set_param", graph=graph, node="then", param="amount", value=5.0) == {
            "node": "then",
            "files": [graph],
        }
        assert number(call("run_graph", graph=graph, record={"number": 1.0})) == 7.0

    def test_a_step_is_added_renamed_and_removed_and_the_file_ends_as_it_began(self, graph: str) -> None:
        added = call(
            "add_step", graph=graph, name="again", after="first", class_path=f"{MOD}.Plus", params={"amount": 3}
        )
        assert added == {"node": "again", "files": [graph]}
        assert number(call("run_graph", graph=graph, record={"number": 1.0})) == 6.0  # (1 × 2 + 3) + 1
        assert call("rename_node", graph=graph, old="again", new="more")["node"] == "more"
        assert call("remove_step", graph=graph, name="more") == {"node": "more", "files": [graph]}
        assert Path(graph).read_text() == FLOW_TEXT

    def test_a_card_is_added_wired_and_unwired(self, tmp_path: Path) -> None:
        path = tmp_path / "chain.yaml"
        path.write_text(CHAIN_TEXT)
        chain = str(path)
        added = call("add_node", graph=chain, class_path="recordstream.sources.RangeSource", params={"stop": 3})
        assert added == {"node": "range_source", "files": [chain]}
        wire = {"source": "range_source", "source_socket": "stream", "target": "stream", "target_socket": "source"}
        assert call("add_wire", graph=chain, **wire) == {"node": "range_source", "files": [chain]}
        assert "  source: !ref:range_source\n" in path.read_text()
        assert call("remove_wire", graph=chain, **wire) == {"files": [chain]}
        assert "!ref:range_source" not in path.read_text()

    def test_a_member_of_an_op_list_is_moved(self, tmp_path: Path) -> None:
        path = tmp_path / "chain.yaml"
        path.write_text(CHAIN_TEXT)
        chain = str(path)
        assert call("move_member", graph=chain, node="stream.ops[0]", index=0) == {
            "node": "stream.ops[0]",
            "files": [],
        }
        assert "is no place in it" in call("move_member", graph=chain, node="stream.ops[0]", index=9)["error"]


# ------------------------------------------------------------------------------------------------
# a refusal is an answer
# ------------------------------------------------------------------------------------------------


class TestARefusalIsInBand:
    def test_an_edit_the_graph_refuses_answers_its_words_and_writes_nothing(self, graph: str) -> None:
        refused = call("add_step", graph=graph, name="then", after="first", class_path=f"{MOD}.Plus")
        assert list(refused) == ["error"]
        assert "'then' is already a node" in refused["error"]
        assert Path(graph).read_text() == FLOW_TEXT

    def test_a_node_that_is_not_there_names_the_nodes(self, graph: str) -> None:
        refused = call("set_param", graph=graph, node="thn", param="amount", value=5.0)
        assert "no node 'thn'" in refused["error"] and "first" in refused["error"]

    def test_a_setting_that_is_none_names_the_settings(self, graph: str) -> None:
        refused = call("set_setting", graph=graph, key="flow.then.op.amout", value=1.0)
        assert "flow.first.op.factor" in refused["error"]

    def test_a_graph_that_is_not_there_names_the_file(self, tmp_path: Path) -> None:
        refused = call("describe_graph", graph=str(tmp_path / "absent.yaml"))
        assert "absent.yaml" in refused["error"]

    def test_a_value_a_class_refuses_on_a_rerun_keeps_the_run(self, graph: str) -> None:
        run = call("run_graph", graph=graph, record={"number": 3.0})
        refused = call("rerun_node", run=run["run"], node="then", params={"amout": 4.0})
        assert "amout" in refused["error"]
        assert number(call("rerun_node", run=run["run"], node="then", params={"amount": 4.0})) == 10.0


# ------------------------------------------------------------------------------------------------
# packaging
# ------------------------------------------------------------------------------------------------


class TestPackaging:
    def test_the_sdk_comes_with_the_mcp_extra_only(self) -> None:
        project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
        assert project["project"]["optional-dependencies"]["mcp"] == ["liquifai[mcp]>=0.5.0"]
        assert not [line for line in project["project"]["dependencies"] if line.startswith("mcp")]
        assert project["project"]["scripts"]["recordstream-mcp"] == "recordstream.mcp_server:main"
        assert project["tool"]["aisland"]["mcp-servers"] == ["recordstream-mcp"]

    def test_importing_recordstream_does_not_import_the_sdk(self) -> None:
        code = "import sys, recordstream; assert not [m for m in sys.modules if m == 'mcp' or m.startswith('mcp.')]"
        subprocess.run([sys.executable, "-c", code], check=True)
