"""The answers the Rust MCP server (``rust/recordstream``) is held to: ``recordstream-mcp``'s own, written to a file.

A Rust test cannot call Python, so what the Python server answers is kept beside the Rust tests, in
``rust/recordstream/tests/references/mcp_answers.json``: the tools it offers (those the Rust server has) and, for each
case, the graph files written into an empty folder, the tool calls made there one after the other, the answer of
each, and the files the folder holds afterwards. Its ``models`` are the model ``flow/document.py`` derives of each of
a few documents — every node with its kind, parameters and sockets, every wire — and the problems ``Graph.check``
finds there. ``build()`` computes them; ``python tests/mcp_rust_references.py``
writes them; ``tests/test_mcp_rust_references.py`` fails when the file on disk is no longer what ``build()``
answers. A change of the server here therefore fails there first, and is carried over by writing the file again and
making the Rust server agree.

The ops and the source are the classes of the module ``twins``, registered as recordstream's own ops are (no name of
their own, so a settings line reaches one by its class, ``Times.factor``): the Rust tests register theirs under
``twins.<Class>``, declaring the same entries (``Label`` produces ``label``, ``Needs`` consumes it; the others declare
none). Every path is written ``{folder}/<name>``, every time is ``None``, and an object's repr has no address. The
axes a selection may name are recordstream's own (``y``, ``x``): a domain package imported earlier in the process
registers words of its own (``sides.register_axis``), which the Rust server has not.
"""

import asyncio
import json
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from confluid import Mandatory, configurable
from mcp.types import CallToolResult

from recordstream import Record, mcp_server, sides
from recordstream.flow.document import Graph, Model

DATA = Path(__file__).resolve().parent.parent / "rust" / "recordstream" / "tests" / "references"
FILE = DATA / "mcp_answers.json"
#: The tools the Rust server has.
RUST_TOOLS = (
    "describe_graph",
    "run_graph",
    "rerun_node",
    "set_setting",
    "set_param",
    "add_step",
    "remove_step",
    "add_node",
    "add_wire",
    "remove_wire",
    "move_member",
    "rename_node",
)
#: The edits of several things at once: a program's (``recordstream::session`` in Rust), no tool of the server's.
GRAPH_EDITS = ("move_members", "remove_steps", "set_settings")
FOLDER = "{folder}"
#: The address in an object's default ``repr``.
ADDRESS = re.compile(r" object at 0x[0-9a-f]+>")


@configurable(category="op")
class Times:
    """Multiply the number.

    Args:
        factor: The multiplier.
    """

    __module__ = "twins"  # the dotted name the Rust twin is registered under

    def __init__(self, factor: float = 2.0) -> None:
        self.factor = factor

    def __call__(self, record: Record) -> Record:
        return {**record, "number": record["number"] * self.factor}


@configurable(category="op")
class Plus:
    """Add to the number.

    Args:
        amount: What is added.
    """

    __module__ = "twins"

    def __init__(self, amount: float = 1.0) -> None:
        self.amount = amount

    def __call__(self, record: Record) -> Record:
        return {**record, "number": record["number"] + self.amount}


@configurable(category="op")
class Keep:
    """Keep a record whose number is at least ``at_least``; drop the others.

    Args:
        at_least: The smallest number kept.
    """

    __module__ = "twins"

    def __init__(self, at_least: float = 0.0) -> None:
        self.at_least = at_least

    def __call__(self, record: Record) -> Optional[Record]:
        return record if record["number"] >= self.at_least else None


@configurable(category="op")
class Between:
    """Keep a record whose number lies between ``low`` and ``high``; drop the others.

    Args:
        low: The smallest number kept.
        high: The largest number kept.
    """

    __module__ = "twins"

    def __init__(self, low: float = 0.0, high: float = 9.0) -> None:
        self.low = low
        self.high = high

    def __call__(self, record: Record) -> Optional[Record]:
        return record if self.low <= record["number"] <= self.high else None


@configurable(category="op")
class Label:
    """Write the entry ``label``.

    Args:
        text: What it writes.
    """

    __module__ = "twins"
    produces = {"label": "Any"}

    def __init__(self, text: str = "x") -> None:
        self.text = text

    def __call__(self, record: Record) -> Record:
        return {**record, "label": self.text}


@configurable(category="op")
class Needs:
    """Read the entry ``label``; hand the record on.

    Args:
        note: Free text.
    """

    __module__ = "twins"
    consumes = {"label": "Any"}

    def __init__(self, note: str = "") -> None:
        self.note = note

    def __call__(self, record: Record) -> Record:
        return {**record, "seen": record["label"]}


@configurable(category="source")
class Count:
    """Count from zero: a record ``{number: i}`` for each ``i`` below ``stop``.

    Args:
        stop: Where the count stops.
    """

    __module__ = "twins"

    def __init__(self, stop: int = 3) -> None:
        self.stop = stop

    def __iter__(self) -> Iterator[Record]:
        return iter([{"number": float(i)} for i in range(self.stop)])


@configurable(category="value")
class Total:
    """Count a source's records.

    Args:
        source: The records counted.
        start: Where the count starts.
    """

    __module__ = "twins"

    def __init__(self, source: Mandatory[Any] = None, start: int = 0) -> None:
        self.source = source
        self.start = start


@configurable(category="op")
class Grade:
    """Say whether the number is high or low.

    Args:
        limit: The least high number.
    """

    __module__ = "twins"
    flags = ("high", "low")

    def __init__(self, limit: float = 5.0) -> None:
        self.limit = limit

    def __call__(self, record: Record) -> Record:
        high = record["number"] >= self.limit
        return {**record, "high": high, "low": not high}


@configurable(category="op")
class When:
    """Add to the number where an outcome fired.

    Args:
        requires: The outcome; blank adds always.
        amount: What is added.
    """

    __module__ = "twins"

    def __init__(self, requires: str = "", amount: float = 1.0) -> None:
        self.requires = requires
        self.amount = amount

    def __call__(self, record: Record) -> Record:
        if self.requires and not record.get(self.requires):
            return record
        return {**record, "number": record["number"] + self.amount}


NUMBERS = """\
flow:
  first:
    op: !class:twins.Times {}
  then:
    op: !class:twins.Plus {}
    from: first
outputs: then
app:
  inputs:
    - [Times, factor]
"""
DESCRIBED = """\
flow:
  first:
    op: !class:twins.Times {}
  then:
    op: !class:twins.Plus {}
app:
  graph: frozen
  inputs:
    - [Times, factor]
    - [Plus, amount]
    - [Nowhere, x]
    - [Plus, amout]
    - [Plus, requires]
    - just-a-word
"""
#: Three Plus steps, one of them named like the class of a fourth step: an ``app:`` entry naming a step gives that
#: step alone the field; a word that is a step and a class, and one that is neither, are problems.
NAMED = """\
flow:
  first:
    op: !class:twins.Plus {}
  then:
    op: !class:twins.Plus {}
    from: first
  Times:
    op: !class:twins.Plus {}
    from: then
  last:
    op: !class:twins.Times {}
    from: Times
outputs: last
app:
  inputs:
    - [then, amount]
    - [Times, amount]
    - [frist, amount]
    - [first, factor]
    - just-a-word
"""
BRANCHES = """\
flow:
  first:
    op: !class:twins.Times {}
  side:
    op: !class:twins.Plus {}
    from: first
    bind:
      amount: first[number]
  join:
    from: first
    merge_from: [side]
  keep:
    op: !class:twins.Keep {at_least: 100.0}
"""
SHAPES = """\
# a comment every edit keeps
flow:
  first:
    op: !class:twins.Times
  then:
    op: !class:twins.Plus
      amount: 2.0  # kept
    from: first
  keep:
    op: !class:twins.Keep {at_least: 100.0}
    from: then
outputs: keep
"""
LOCKED = """\
flow:
  first:
    op: !class:twins.Times {}
  then:
    op: !class:twins.Plus {}
    from: first
outputs: then
app:
  graph: settings-only
  inputs:
    - [Times, factor]
"""
CHAIN = """\
# a comment every edit keeps
flow:
  first:
    op: !class:twins.Times {}
  mid:
    op: !class:twins.Plus {amount: 10.0}  # the middle
    from: first
  then:
    op: !class:twins.Plus {}
    from: mid
outputs: then
"""
LABELLED = """\
flow:
  label:
    op: !class:twins.Label {}
  need:
    op: !class:twins.Needs {}
    from: label
outputs: need
"""
ROOTED = (
    LABELLED
    + """\
contract: !class:recordstream.ops.contract.GraphContract
  name: labelled
  takes:
    record: {number: Any}
"""
)
CONTRACTED = (
    "extra: !class:twins.Times {}\n"
    + LABELLED
    + """\
contract: !class:recordstream.ops.contract.GraphContract
  name: labelled
  takes:
    values: {number: float}
"""
)
STREAMED = """\
counting: !class:twins.Count {stop: 2}
stream: !class:recordstream.core.stream.Stream
  source: !ref:counting
  ops:
    - !class:twins.Times {}
    - !class:twins.Plus {amount: 0.5}
"""
WHOLE = """\
!class:recordstream.core.stream.Stream
ops:
  - !class:twins.Times {}
"""
#: A block op list whose members move: one written over two lines, a comment above another.
MOVED = """\
counting: !class:twins.Count {stop: 2}
stream: !class:recordstream.core.stream.Stream
  source: !ref:counting
  ops:
    - !class:twins.Times {}
    # add a half
    - !class:twins.Plus
      amount: 0.5
    - !class:twins.Times {factor: 3.0}
"""
TWO_STREAMS = """\
stream: !class:recordstream.core.stream.Stream
  ops: [!class:twins.Times {}]
other: !class:recordstream.core.stream.Stream
  ops: [!class:twins.Plus {}]
"""
#: Two sources, a value reading one, and a stream reading it: what the wire tools rewire.
WIRING = """\
counting: !class:twins.Count {stop: 2}
other: !class:twins.Count {stop: 4}
total: !class:twins.Total
  source: !ref:counting
stream: !class:recordstream.core.stream.Stream
  source: !ref:counting
  ops:
    - !class:twins.Label {}
    - !class:twins.Needs {}
"""
#: A stream with a contract that gives a dataset, read from nothing yet.
DELIVERING = """\
counting: !class:twins.Count {}
stream: !class:recordstream.core.stream.Stream
  source: !ref:counting
  ops: [!class:twins.Times {}]
contract: !class:recordstream.ops.contract.GraphContract
  name: counted
  gives:
    dataset: {}
"""
#: Cards written inside a slot: a wire from one moves it out to a top-level key named after its class.
NESTED = """\
# the file's own comment
counting: !class:twins.Count {}
total: !class:twins.Total
  source: !class:twins.Count {stop: 4}
other: !class:twins.Total {}
third: !class:twins.Total {}
# about the block total
block: !class:twins.Total
  source: !class:twins.Count
    # how far it counts
    stop: 3
"""
#: A stream whose records carry ``label``, given by a contract that declares the record entry ``label``.
RECORDS = """\
counting: !class:twins.Count {}
stream: !class:recordstream.core.stream.Stream
  source: !ref:counting
  ops:
    - !class:twins.Label {}
    - !class:twins.Times {}
    - !class:twins.Label {text: y}
other: !class:recordstream.core.stream.Stream
  source: !ref:counting
  ops: [!class:twins.Label {}]
contract: !class:recordstream.ops.contract.GraphContract
  name: labelled
  gives:
    dataset:
      from: stream
      record: {label: Any}
"""
#: A pane of one record: it takes a drawn box and the entry ``number``, and gives an entry, a plot and a label.
PANED = """\
flow:
  within:
    op: !class:twins.Between {}
  label:
    op: !class:twins.Label {}
outputs: label
contract: !class:recordstream.ops.contract.GraphContract
  name: paned
  takes:
    record: {number: Any}
    selection:
      y: [low, high]
      grow: {step: 0.05, max: 0.25, stop: refused}
  gives:
    record: {label: Any}
    plot: number
    label: label.text
"""
#: A dataset put in a key of the graph, the settings a person picks, and class names and a stream given.
TRAINED = """folder: here
limit: 2
noted: !class:twins.Needs
  note: !ref:folder
counting: !class:twins.Count
  stop: !ref:limit
total: !class:twins.Total
  source: !ref:counting
stream: !class:recordstream.core.stream.Stream
  source: !ref:counting
  ops: [!class:twins.Times {}, !class:twins.Label {}]
contract: !class:recordstream.ops.contract.GraphContract
  name: trained
  takes:
    dataset: {to: folder, parts: [train, val], record: {number: Any}}
    methods:
      scaling: {pick: Times.factor, parameters: [Label.text]}
    parameters: [limit]
  gives:
    dataset:
      from: stream
      record: {name: {type: Any, from: label}, number: 'Optional[Any]'}
    classes: [cat, dog]
    view:
"""
#: A flow with a subgraph after its first step, a subgraph nested inside it, and an app input inside.
SUBGRAPHED = """\
flow:
  head:
    op: !class:twins.Plus {amount: 1.0}
  prep:
    op: !class:recordstream.flow.subgraph.Subgraph
      steps:
        double:
          op: !class:twins.Times {factor: 2.0}
        inner:
          op: !class:recordstream.flow.subgraph.Subgraph
            steps:
              label: !class:twins.Label {text: in}
        seen:
          op: !class:twins.Needs {}
          from: inner
      result: seen
    from: head
outputs: prep
app:
  inputs:
    - [Times, factor]
"""
#: A stream whose second op is a subgraph.
STREAMED_SUBGRAPH = """\
stream: !class:recordstream.core.stream.Stream
  ops:
    - !class:twins.Plus {}
    - !class:recordstream.flow.subgraph.Subgraph
      steps:
        double: !class:twins.Times {}
      result: double
"""
#: A list of steps at the top of the document, read by two streams: the steps are drawn once.
SHARED = """\
prepare:
  - !class:twins.Label {}
  # reads what the one before writes
  - !class:twins.Needs {}
train: !class:recordstream.core.stream.Stream
  source: !class:twins.Count {stop: 2}
  ops: !ref:prepare
val: !class:recordstream.core.stream.Stream
  source: !class:twins.Count {stop: 1}
  ops: !ref:prepare
"""
#: A step that raises two outcomes, and one hanging off each.
GATED = """\
flow:
  grade:
    op: !class:twins.Grade {}
  up:
    op: !class:twins.When {requires: high, amount: 10.0}
  down:
    op: !class:twins.When {requires: low, amount: -10.0}
    from: grade
  join:
    from: up
    merge_from: [down]
"""
#: A subgraph whose own step is gated on an outcome raised inside it, and a step outside gated on the other.
GATED_SUBGRAPH = """\
flow:
  rule:
    op: !class:recordstream.flow.subgraph.Subgraph
      steps:
        grade: !class:twins.Grade {}
        up: !class:twins.When {requires: high}
  down:
    op: !class:twins.When {requires: low}
"""
#: The documents whose model is kept, by name: the cases' graphs, and one for each problem a model finds.
MODELS = {
    "numbers": NUMBERS,
    "branches": BRANCHES,
    "labelled": LABELLED,
    "contracted": CONTRACTED,
    "streamed": STREAMED,
    "whole": WHOLE,
    "mismatch": "extra: !class:twins.Times {}\nstream: !class:recordstream.core.stream.Stream\n"
    "  source: !ref:extra\n  ops: [!class:twins.Plus {}]\n",
    "unwired": "total: !class:twins.Total {}\n",
    "wired": "counting: !class:twins.Count {}\ntotal: !class:twins.Total\n  source: !ref:counting\n",
    "nested": "total: !class:twins.Total\n  source: !class:twins.Count {stop: 4}\n",
    "entry_by_key": RECORDS.replace("{label: Any}", "{class: {type: Any, from: label}}"),
    "paned": PANED,
    "trained": TRAINED,
    "view_given": TRAINED.replace("view:", "view: {from: total}"),
    "sink_absent": TRAINED.replace("view:", "sink:"),
    "taken_whole": DELIVERING.replace("  source: !ref:counting\n", "").replace(
        "  gives:\n    dataset: {}\n",
        "  takes:\n    dataset: {record: {number: Any}}\n  gives:\n    dataset: {from: stream}\n",
    ),
    "value_taken": DELIVERING.replace(
        "  gives:\n    dataset: {}\n", "  takes:\n    values: {stop: int}\n  gives:\n    dataset: {from: stream}\n"
    ),
    "unknown_name": DELIVERING.replace("dataset: {}", "dataset: {from: nowhere}"),
    "value_given": "kept: 3\n" + DELIVERING.replace("dataset: {}", "sink: kept"),
    "unread_block": DELIVERING.replace("dataset: {}", "stream: kept"),
    "old_form": DELIVERING.replace("  gives:\n    dataset: {}\n", "  outputs: {stream: Stream}\n"),
    "unknown_axis": PANED.replace("      y: [low", "      depth: [low"),
    "unknown_folder_key": TRAINED.replace("to: folder", "to: nowhere"),
    "two_contracts": DELIVERING + "second: !class:recordstream.ops.contract.GraphContract {gives: {dataset: {}}}\n",
    "subgraphed": SUBGRAPHED,
    "streamed_subgraph": STREAMED_SUBGRAPH,
    "shared": SHARED,
    "gated": GATED,
    "gated_twice_inside": GATED_SUBGRAPH.replace("{requires: low}", "{requires: high}"),
    "gated_subgraph": GATED_SUBGRAPH,
    "gated_in_a_stream": "stream: !class:recordstream.core.stream.Stream\n  ops:\n    - !class:twins.Grade {}\n"
    "    - !class:twins.When {requires: high}\n",
    "subgraph_needs": "flow:\n  prep:\n    op: !class:recordstream.flow.subgraph.Subgraph\n      steps:\n"
    "        seen: !class:twins.Needs {}\noutputs: prep\n",
    "subgraph_no_result": "flow:\n  prep:\n    op: !class:recordstream.flow.subgraph.Subgraph\n      steps:\n"
    "        double: !class:twins.Times {}\n      result: nosuch\noutputs: prep\n",
}
RECORD = {"number": 3.0, "label": "x", "values": [1, 2.5], "none": None, "flag": True, "count": 4}

Call = Tuple[str, Dict[str, Any]]


#: A flow beside two cards, one reading the other: the card read is removed with the reference to it.
CARDED = """\
counting: !class:twins.Count {}
total: !class:twins.Total
  source: !ref:counting
flow:
  first:
    op: !class:twins.Times {}
"""


def _wire(graph: str, source: str, source_socket: str, target: str, target_socket: str) -> Dict[str, Any]:
    """The arguments of a wire tool."""
    return {
        "graph": graph,
        "source": source,
        "source_socket": source_socket,
        "target": target,
        "target_socket": target_socket,
    }


def _step(graph: str, after: str, class_path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The arguments of ``add_step`` adding a list member, named ``member`` (a member takes its place's name)."""
    found: Dict[str, Any] = {"graph": graph, "name": "member", "after": after, "class_path": class_path}
    if params is not None:
        found["params"] = params
    return found


#: Seven steps in a row: several of them are removed together.
ROW = """\
flow:
  a: !class:twins.Times {}
  b: !class:twins.Plus {}
  # about c
  c: !class:twins.Plus {amount: 2.0}
  d:
    op: !class:twins.Plus {amount: 3.0}
    from: b
"""
#: Two settings, set together.
SETTINGS = """\
flow:
  first:
    op: !class:twins.Times {}
  then:
    op: !class:twins.Plus {}
app:
  inputs:
    - [Times, factor]
    - [Plus, amount]
"""


def _cases() -> List[Tuple[str, Dict[str, str], List[Call]]]:
    """Each case: its name, the files written into the empty folder, the calls made there."""
    shared, gated, moved = f"{FOLDER}/shared.yaml", f"{FOLDER}/gated.yaml", f"{FOLDER}/moved.yaml"
    row, settings = f"{FOLDER}/row.yaml", f"{FOLDER}/settings.yaml"
    numbers = f"{FOLDER}/numbers.yaml"
    branches = f"{FOLDER}/branches.yaml"
    described = f"{FOLDER}/described.yaml"
    contracted = f"{FOLDER}/contracted.yaml"
    streamed = f"{FOLDER}/streamed.yaml"
    trained = f"{FOLDER}/trained.yaml"
    wiring = f"{FOLDER}/wiring.yaml"
    subgraphed = f"{FOLDER}/subgraphed.yaml"
    return [
        (
            "shared_list",
            {"shared.yaml": SHARED, "alone.yaml": SHARED.split("val:")[0]},
            [
                ("describe_graph", {"graph": shared}),
                ("set_param", {"graph": shared, "node": "prepare[0]", "param": "text", "value": "y"}),
                ("move_member", {"graph": shared, "node": "prepare[1]", "index": 0}),
                ("remove_step", {"graph": shared, "name": "val"}),
                ("run_graph", {"graph": f"{FOLDER}/alone.yaml", "record": {"number": 1.0}}),
            ],
        ),
        (
            "gated",
            {
                "gated.yaml": GATED,
                "late.yaml": GATED.replace("from: up", "from: late").replace(
                    "  up:\n", "  late:\n    op: !class:twins.When {requires: nothing}\n  up:\n"
                ),
                "twice.yaml": GATED.replace("  up:\n", "  again:\n    op: !class:twins.Grade {}\n  up:\n"),
                "subgraph.yaml": GATED_SUBGRAPH,
            },
            [
                ("run_graph", {"graph": gated, "record": {"number": 7.0}}),
                ("run_graph", {"graph": f"{FOLDER}/late.yaml", "record": {"number": 7.0}}),
                ("run_graph", {"graph": f"{FOLDER}/twice.yaml", "record": {"number": 7.0}}),
                ("run_graph", {"graph": f"{FOLDER}/subgraph.yaml", "record": {"number": 7.0}}),
                ("set_param", {"graph": gated, "node": "up", "param": "requires", "value": "hihg"}),
                ("set_param", {"graph": gated, "node": "up", "param": "requires", "value": "low"}),
                ("remove_step", {"graph": gated, "name": "grade"}),
            ],
        ),
        (
            "move_members",
            {"moved.yaml": MOVED, "two.yaml": TWO_STREAMS},
            [
                ("move_members", {"graph": moved, "names": ["stream.ops[2]", "stream.ops[1]"], "index": 0}),
                ("move_members", {"graph": moved, "names": ["stream.ops[0]", "stream.ops[2]"], "index": 1}),
                ("move_members", {"graph": moved, "names": ["stream.ops[1]", "stream.ops[2]"], "index": 1}),
                ("move_members", {"graph": moved, "names": ["stream.ops[1]", "stream.ops[2]"], "index": 2}),
                ("move_members", {"graph": moved, "names": ["stream.ops[1]", "stream.ops[7]"], "index": 0}),
                ("move_members", {"graph": moved, "names": ["counting"], "index": 0}),
                ("move_members", {"graph": moved, "names": [], "index": 0}),
                (
                    "move_members",
                    {"graph": f"{FOLDER}/two.yaml", "names": ["stream.ops[0]", "other.ops[0]"], "index": 0},
                ),
            ],
        ),
        (
            "remove_steps",
            {"row.yaml": ROW, "moved.yaml": MOVED, "wiring.yaml": WIRING},
            [
                ("remove_steps", {"graph": row, "names": ["d", "nowhere"]}),
                ("remove_steps", {"graph": row, "names": ["a", "b", "c", "d"]}),
                ("remove_steps", {"graph": row, "names": []}),
                ("remove_steps", {"graph": row, "names": ["b", "d", "b"]}),
                ("remove_steps", {"graph": moved, "names": ["stream.ops[0]", "stream.ops[2]"]}),
                ("remove_steps", {"graph": wiring, "names": ["total", "other"]}),
            ],
        ),
        (
            "set_settings",
            {"settings.yaml": SETTINGS, "settings.settings.yaml": "# kept\nflow.first.op.factor: 5.0\n"},
            [
                (
                    "set_settings",
                    {"graph": settings, "values": {"flow.then.op.amount": 4.0, "flow.first.op.factor": 3.0}},
                ),
                (
                    "set_settings",
                    {"graph": settings, "values": {"flow.first.op.factor": 1.0, "flow.then.op.amout": 4.0}},
                ),
                ("set_settings", {"graph": settings, "values": {"flow.then.op.amount": 6.0}}),
                ("set_settings", {"graph": settings, "values": {}}),
            ],
        ),
        (
            "describe",
            {"described.yaml": DESCRIBED, "described.settings.yaml": "flow.first.op.factor: 3.0\namount: 0.5\n"},
            [
                ("describe_graph", {"graph": described}),
                ("describe_graph", {"graph": f"{FOLDER}/absent.yaml"}),
            ],
        ),
        (
            "describe_named",
            {"named.yaml": NAMED, "named.settings.yaml": "flow.then.op.amount: 2.0\n"},
            [("describe_graph", {"graph": f"{FOLDER}/named.yaml"})],
        ),
        (
            "run_and_rerun",
            {"numbers.yaml": NUMBERS},
            [
                ("run_graph", {"graph": numbers, "record": RECORD}),
                ("rerun_node", {"run": "run-1", "node": "then", "params": {"amount": 4.0}}),
                ("rerun_node", {"run": "run-1", "node": "first", "params": {}}),
                ("rerun_node", {"run": "run-1", "node": "thn"}),
                ("rerun_node", {"run": "run-9", "node": "then"}),
            ],
        ),
        (
            "params_for_one_run",
            {"numbers.yaml": NUMBERS, "numbers.settings.yaml": "flow.first.op.factor: 5.0\n"},
            [
                ("run_graph", {"graph": numbers, "record": {"number": 3.0}}),
                ("run_graph", {"graph": numbers, "record": {"number": 3.0}, "params": {"flow.first.op.factor": 10.0}}),
                ("run_graph", {"graph": numbers, "record": {"number": 3.0}, "params": {"factor": 7.0}}),
                ("run_graph", {"graph": numbers, "record": {"number": 3.0}, "params": {"flow.then.op.amount": 1.0}}),
            ],
        ),
        (
            "until",
            {"numbers.yaml": NUMBERS},
            [
                ("run_graph", {"graph": numbers, "record": {"number": 3.0}, "until": "then"}),
                ("rerun_node", {"run": "run-1", "node": "then"}),
                ("run_graph", {"graph": numbers, "record": {"number": 3.0}, "until": "first"}),
                ("rerun_node", {"run": "run-2", "node": "then"}),
                ("run_graph", {"graph": numbers, "record": {"number": 3.0}, "until": "nowhere"}),
            ],
        ),
        (
            "branches",
            {"branches.yaml": BRANCHES},
            [
                ("run_graph", {"graph": branches, "record": {"number": 3.0}}),
                ("rerun_node", {"run": "run-1", "node": "keep", "params": {"at_least": 10.0}}),
                ("rerun_node", {"run": "run-1", "node": "join", "params": {"at_least": 10.0}}),
                ("rerun_node", {"run": "run-1", "node": "side"}),
            ],
        ),
        (
            "set_setting",
            {"numbers.yaml": NUMBERS, "numbers.settings.yaml": "# kept\nflow.first.op.factor: 5.0\n"},
            [
                ("set_setting", {"graph": numbers, "key": "flow.first.op.factor", "value": 10.0}),
                ("set_setting", {"graph": numbers, "key": "flow.then.op.amout", "value": 1.0}),
                ("run_graph", {"graph": numbers, "record": {"number": 1.0}}),
            ],
        ),
        (
            "set_param",
            {"numbers.yaml": NUMBERS},
            [
                ("set_param", {"graph": numbers, "node": "then", "param": "amount", "value": 5.0}),
                ("set_param", {"graph": numbers, "node": "first", "param": "factor", "value": 3.0}),
                ("set_param", {"graph": numbers, "node": "then", "param": "amout", "value": 5.0}),
                ("set_param", {"graph": numbers, "node": "thn", "param": "amount", "value": 5.0}),
                ("run_graph", {"graph": numbers, "record": {"number": 1.0}}),
            ],
        ),
        (
            "set_param_shapes",
            {"shapes.yaml": SHAPES},
            [
                ("set_param", {"graph": f"{FOLDER}/shapes.yaml", "node": "first", "param": "factor", "value": 3.0}),
                ("set_param", {"graph": f"{FOLDER}/shapes.yaml", "node": "then", "param": "amount", "value": 4.0}),
                ("set_param", {"graph": f"{FOLDER}/shapes.yaml", "node": "keep", "param": "at_least", "value": 5.0}),
                ("run_graph", {"graph": f"{FOLDER}/shapes.yaml", "record": {"number": 1.0}}),
            ],
        ),
        (
            "set_param_locked",
            {"locked.yaml": LOCKED},
            [
                ("set_param", {"graph": f"{FOLDER}/locked.yaml", "node": "then", "param": "amount", "value": 5.0}),
                ("set_param", {"graph": f"{FOLDER}/locked.yaml", "node": "first", "param": "factor", "value": 3.0}),
            ],
        ),
        (
            "add_step",
            {"numbers.yaml": NUMBERS},
            [
                (
                    "add_step",
                    {
                        "graph": numbers,
                        "name": "mid",
                        "after": "first",
                        "class_path": "twins.Plus",
                        "params": {"amount": 10.0},
                    },
                ),
                ("add_step", {"graph": numbers, "name": "tail", "after": "then", "class_path": "twins.Times"}),
                ("add_step", {"graph": numbers, "name": "first", "after": "then", "class_path": "twins.Times"}),
                ("add_step", {"graph": numbers, "name": "x", "after": "nowhere", "class_path": "twins.Times"}),
                ("add_step", {"graph": numbers, "name": "", "after": "first", "class_path": "twins.Times"}),
                ("add_step", {"graph": numbers, "name": "prep/x", "after": "first", "class_path": "twins.Times"}),
                ("run_graph", {"graph": numbers, "record": {"number": 1.0}}),
            ],
        ),
        (
            "remove_step",
            {"chain.yaml": CHAIN},
            [
                ("remove_step", {"graph": f"{FOLDER}/chain.yaml", "name": "mid"}),
                ("remove_step", {"graph": f"{FOLDER}/chain.yaml", "name": "nope"}),
                ("remove_step", {"graph": f"{FOLDER}/chain.yaml", "name": "then"}),
                ("remove_step", {"graph": f"{FOLDER}/chain.yaml", "name": "first"}),
                ("run_graph", {"graph": f"{FOLDER}/chain.yaml", "record": {"number": 1.0}}),
            ],
        ),
        (
            "rename_node",
            {
                "branches.yaml": BRANCHES,
                "numbers.yaml": NUMBERS,
                "numbers.settings.yaml": "flow.first.op.factor: 5.0\n",
            },
            [
                ("rename_node", {"graph": branches, "old": "first", "new": "start"}),
                ("rename_node", {"graph": branches, "old": "side", "new": "keep"}),
                ("rename_node", {"graph": branches, "old": "side", "new": "a/b"}),
                ("rename_node", {"graph": branches, "old": "nope", "new": "b"}),
                ("rename_node", {"graph": numbers, "old": "then", "new": "last"}),
                ("rename_node", {"graph": numbers, "old": "first", "new": "start"}),
                ("run_graph", {"graph": branches, "record": {"number": 3.0}}),
            ],
        ),
        (
            "edits_locked",
            {"locked.yaml": LOCKED},
            [
                (
                    "add_step",
                    {"graph": f"{FOLDER}/locked.yaml", "name": "x", "after": "first", "class_path": "twins.Times"},
                ),
                ("remove_step", {"graph": f"{FOLDER}/locked.yaml", "name": "then"}),
                ("rename_node", {"graph": f"{FOLDER}/locked.yaml", "old": "then", "new": "last"}),
            ],
        ),
        (
            "chain",
            {"labelled.yaml": LABELLED, "unlabelled.yaml": "flow:\n  need:\n    op: !class:twins.Needs {}\n"},
            [
                ("run_graph", {"graph": f"{FOLDER}/labelled.yaml", "record": {"number": 1.0}}),
                ("run_graph", {"graph": f"{FOLDER}/unlabelled.yaml", "record": {"number": 1.0}}),
                ("run_graph", {"graph": f"{FOLDER}/unlabelled.yaml", "record": {"label": "given"}}),
                ("remove_step", {"graph": f"{FOLDER}/labelled.yaml", "name": "label"}),
            ],
        ),
        (
            "card_removed",
            {
                "carded.yaml": CARDED,
                "read.yaml": "counting: !class:twins.Count {}\nflow:\n  first:\n    op: !class:twins.Needs\n"
                '      note: "${ref:counting}"\n',
            },
            [
                ("remove_step", {"graph": f"{FOLDER}/read.yaml", "name": "counting"}),
                ("remove_step", {"graph": f"{FOLDER}/carded.yaml", "name": "counting"}),
                ("remove_step", {"graph": f"{FOLDER}/carded.yaml", "name": "total"}),
                ("remove_step", {"graph": f"{FOLDER}/carded.yaml", "name": "counting"}),
            ],
        ),
        (
            "add_node",
            {
                "streamed.yaml": STREAMED,
                "delivering.yaml": DELIVERING,
                "numbers.yaml": NUMBERS,
                "whole.yaml": WHOLE,
            },
            [
                ("add_node", {"graph": streamed, "class_path": "twins.Count", "params": {"stop": 5}}),
                ("add_node", {"graph": streamed, "class_path": "twins.Count"}),
                ("add_node", {"graph": streamed, "class_path": "twins.Times"}),
                ("add_node", {"graph": streamed, "class_path": "twins.Nowhere"}),
                ("add_node", {"graph": f"{FOLDER}/delivering.yaml", "class_path": "twins.Count"}),
                ("add_node", {"graph": numbers, "class_path": "twins.Count"}),
                ("add_node", {"graph": f"{FOLDER}/whole.yaml", "class_path": "twins.Count"}),
                ("run_graph", {"graph": streamed, "record": {"number": 1.0}}),
            ],
        ),
        (
            "add_wire",
            {"wiring.yaml": WIRING, "delivering.yaml": DELIVERING, "numbers.yaml": NUMBERS, "whole.yaml": WHOLE},
            [
                ("add_wire", _wire(wiring, "other", "stream", "stream", "source")),
                ("add_wire", _wire(wiring, "other", "stream", "stream", "source")),
                ("add_wire", _wire(wiring, "other", "nope", "stream", "source")),
                ("add_wire", _wire(wiring, "other", "stream", "stream", "nope")),
                ("add_wire", _wire(wiring, "other", "stream", "stream", "ops[0]")),
                ("add_wire", _wire(wiring, "stream.ops[0]", "record", "stream.ops[1]", "record")),
                ("add_wire", _wire(wiring, "stream.ops[0]", "op", "total", "source")),
                ("add_wire", _wire(wiring, "stream.ops[0]", "label", "total", "source")),
                ("add_wire", _wire(wiring, "stream", "stream", "total", "source")),
                ("add_wire", _wire(f"{FOLDER}/delivering.yaml", "stream", "stream", "contract", "stream")),
                ("add_wire", _wire(f"{FOLDER}/delivering.yaml", "counting", "stream", "contract", "name")),
                ("add_wire", _wire(numbers, "first", "record", "then", "record")),
                ("add_wire", _wire(f"{FOLDER}/whole.yaml", "whole.ops[0]", "op", "whole", "source")),
                ("describe_graph", {"graph": wiring}),
            ],
        ),
        (
            "remove_wire",
            {
                "wiring.yaml": WIRING,
                "delivering.yaml": DELIVERING.replace("dataset: {}", "dataset: {from: stream}"),
                "trained.yaml": TRAINED,
                "paned.yaml": PANED,
            },
            [
                ("remove_wire", _wire(wiring, "counting", "stream", "stream", "source")),
                ("remove_wire", _wire(wiring, "counting", "stream", "total", "source")),
                ("remove_wire", _wire(wiring, "counting", "stream", "total", "source")),
                ("remove_wire", _wire(wiring, "stream.ops[0]", "record", "stream.ops[1]", "record")),
                ("remove_wire", _wire(wiring, "stream.ops[0]", "op", "stream", "ops[0]")),
                ("remove_wire", _wire(wiring, "stream.ops[0]", "label", "stream.ops[1]", "label")),
                ("remove_wire", _wire(f"{FOLDER}/delivering.yaml", "stream", "stream", "contract", "stream")),
                ("remove_wire", _wire(f"{FOLDER}/trained.yaml", "stream.ops[1]", "label", "contract", "name")),
                ("remove_wire", _wire(f"{FOLDER}/trained.yaml", "total", "object", "contract", "view")),
                ("remove_wire", _wire(f"{FOLDER}/trained.yaml", "stream", "stream", "contract", "stream")),
                ("remove_wire", _wire(f"{FOLDER}/paned.yaml", "label", "label", "contract", "label")),
                ("remove_wire", _wire(f"{FOLDER}/paned.yaml", "<host>", "y", "within", "low")),
            ],
        ),
        (
            "moved_out",
            {"nested.yaml": NESTED, "inside.yaml": NESTED},
            [
                ("add_wire", _wire(f"{FOLDER}/nested.yaml", "total.source", "stream", "other", "source")),
                ("add_wire", _wire(f"{FOLDER}/nested.yaml", "block.source", "stream", "third", "source")),
                ("remove_wire", _wire(f"{FOLDER}/inside.yaml", "total.source", "stream", "total", "source")),
                ("describe_graph", {"graph": f"{FOLDER}/nested.yaml"}),
            ],
        ),
        (
            "record_entry",
            {
                "records.yaml": RECORDS,
                "undelivered.yaml": RECORDS.replace("      from: stream\n", ""),
                "streamless.yaml": RECORDS.replace(
                    "    dataset:\n      from: stream\n      record: {label: Any}\n", "    record: {label: Any}\n"
                ),
                "quoted.yaml": RECORDS.replace("{label: Any}", "{label: {type: Any, from: 'null'}}"),
                "bare.yaml": RECORDS.replace("{label: Any}", "{label: {type: Any, from: null}}"),
            },
            [
                ("add_wire", _wire(f"{FOLDER}/records.yaml", "stream.ops[0]", "label", "contract", "label")),
                ("add_wire", _wire(f"{FOLDER}/records.yaml", "other.ops[0]", "label", "contract", "label")),
                ("add_wire", _wire(f"{FOLDER}/records.yaml", "counting", "stream", "contract", "label")),
                ("add_wire", _wire(f"{FOLDER}/records.yaml", "stream.ops[2]", "label", "contract", "label")),
                ("add_wire", _wire(f"{FOLDER}/records.yaml", "stream.ops[2]", "label", "contract", "label")),
                ("describe_graph", {"graph": f"{FOLDER}/records.yaml"}),
                ("remove_wire", _wire(f"{FOLDER}/records.yaml", "stream.ops[2]", "label", "contract", "label")),
                ("add_wire", _wire(f"{FOLDER}/undelivered.yaml", "stream.ops[2]", "label", "contract", "label")),
                ("add_wire", _wire(f"{FOLDER}/streamless.yaml", "stream.ops[2]", "label", "contract", "label")),
                ("describe_graph", {"graph": f"{FOLDER}/quoted.yaml"}),
                ("describe_graph", {"graph": f"{FOLDER}/bare.yaml"}),
            ],
        ),
        (
            "members",
            {
                "streamed.yaml": STREAMED,
                "inline.yaml": "stream: !class:recordstream.core.stream.Stream\n  source: !class:twins.Count {}\n"
                "  ops: [!class:twins.Times {}]\n",
                "whole.yaml": WHOLE,
            },
            [
                ("describe_graph", {"graph": streamed}),
                ("add_step", _step(streamed, "stream.ops[0]", "twins.Keep", {"at_least": 1.0})),
                ("add_step", _step(streamed, "stream.ops[2]", "twins.Times")),
                ("remove_step", {"graph": streamed, "name": "stream.ops[1]"}),
                ("run_graph", {"graph": streamed, "record": {"number": 1.0}}),
                ("add_step", _step(streamed, "counting", "twins.Times")),
                ("add_step", _step(streamed, "stream.ops[0]", "twins.Count")),
                ("add_step", _step(f"{FOLDER}/inline.yaml", "stream.ops[0]", "twins.Plus")),
                ("remove_step", {"graph": f"{FOLDER}/inline.yaml", "name": "stream.ops[0]"}),
                ("remove_step", {"graph": f"{FOLDER}/inline.yaml", "name": "stream.ops[0]"}),
                ("remove_step", {"graph": f"{FOLDER}/inline.yaml", "name": "stream.ops[0]"}),
                ("add_step", _step(f"{FOLDER}/whole.yaml", "whole.ops[0]", "twins.Plus")),
                ("remove_step", {"graph": f"{FOLDER}/whole.yaml", "name": "whole.ops[0]"}),
            ],
        ),
        (
            "moved",
            {
                "moved.yaml": MOVED,
                "line.yaml": "stream: !class:recordstream.core.stream.Stream\n"
                "  ops: [!class:twins.Times {}, !class:twins.Plus {}]\n",
            },
            [
                ("move_member", {"graph": f"{FOLDER}/moved.yaml", "node": "stream.ops[1]", "index": 2}),
                ("move_member", {"graph": f"{FOLDER}/moved.yaml", "node": "stream.ops[2]", "index": 0}),
                ("run_graph", {"graph": f"{FOLDER}/moved.yaml", "record": {"number": 1.0}}),
                ("move_member", {"graph": f"{FOLDER}/moved.yaml", "node": "stream.ops[1]", "index": 1}),
                ("move_member", {"graph": f"{FOLDER}/moved.yaml", "node": "counting", "index": 0}),
                ("move_member", {"graph": f"{FOLDER}/moved.yaml", "node": "stream.ops[0]", "index": 3}),
                ("move_member", {"graph": f"{FOLDER}/moved.yaml", "node": "stream.ops[5]", "index": 0}),
                ("move_member", {"graph": f"{FOLDER}/moved.yaml", "node": "stream.ops[0]", "index": -1}),
                ("move_member", {"graph": f"{FOLDER}/line.yaml", "node": "stream.ops[0]", "index": 0}),
                ("move_member", {"graph": f"{FOLDER}/line.yaml", "node": "stream.ops[1]", "index": 0}),
            ],
        ),
        (
            "chain_rooted",
            {"rooted.yaml": ROOTED},
            [
                ("remove_step", {"graph": f"{FOLDER}/rooted.yaml", "name": "label"}),
                (
                    "add_step",
                    {"graph": f"{FOLDER}/rooted.yaml", "name": "again", "after": "label", "class_path": "twins.Needs"},
                ),
                ("rename_node", {"graph": f"{FOLDER}/rooted.yaml", "old": "label", "new": "first"}),
            ],
        ),
        (
            "contract_names",
            {"trained.yaml": TRAINED, "paned.yaml": PANED},
            [
                ("describe_graph", {"graph": trained}),
                ("set_param", {"graph": trained, "node": "stream.ops[0]", "param": "factor", "value": 4.0}),
                ("set_setting", {"graph": trained, "key": "Label.text", "value": "y"}),
                ("set_setting", {"graph": trained, "key": "limit", "value": 5}),
                ("set_param", {"graph": trained, "node": "counting", "param": "stop", "value": 6}),
                ("set_param", {"graph": trained, "node": "contract", "param": "classes", "value": ["bird"]}),
                ("set_param", {"graph": trained, "node": "contract", "param": "stream", "value": "other"}),
                ("rename_node", {"graph": trained, "old": "stream", "new": "kept"}),
                ("rename_node", {"graph": trained, "old": "total", "new": "counted"}),
                ("remove_step", {"graph": trained, "name": "counted"}),
                ("remove_step", {"graph": trained, "name": "kept"}),
                ("describe_graph", {"graph": trained}),
                ("describe_graph", {"graph": f"{FOLDER}/paned.yaml"}),
                ("remove_step", {"graph": f"{FOLDER}/paned.yaml", "name": "label"}),
                ("rename_node", {"graph": f"{FOLDER}/paned.yaml", "old": "within", "new": "inside"}),
            ],
        ),
        (
            "contract_declared",
            {"contracted.yaml": CONTRACTED},
            [
                ("describe_graph", {"graph": contracted}),
                ("set_param", {"graph": contracted, "node": "absent", "param": "x", "value": 1}),
                ("set_param", {"graph": contracted, "node": "contract", "param": "kinds", "value": {}}),
                ("set_param", {"graph": contracted, "node": "extra", "param": "factor", "value": 4.0}),
                ("set_param", {"graph": contracted, "node": "contract", "param": "takes", "value": {"values": {}}}),
                ("set_param", {"graph": contracted, "node": "contract", "param": "name", "value": "other"}),
                ("remove_step", {"graph": contracted, "name": "contract"}),
                ("remove_step", {"graph": contracted, "name": "<host>"}),
                ("set_param", {"graph": contracted, "node": "<host>", "param": "x", "value": 1}),
                ("rename_node", {"graph": contracted, "old": "<host>", "new": "host"}),
                ("add_step", {"graph": contracted, "name": "n", "after": "extra", "class_path": "twins.Times"}),
                ("add_step", {"graph": contracted, "name": "extra", "after": "label", "class_path": "twins.Times"}),
                ("rename_node", {"graph": contracted, "old": "extra", "new": "times"}),
                ("remove_step", {"graph": contracted, "name": "times"}),
                ("rename_node", {"graph": contracted, "old": "contract", "new": "need"}),
            ],
        ),
        (
            "stream",
            {"streamed.yaml": STREAMED},
            [
                ("describe_graph", {"graph": streamed}),
                ("run_graph", {"graph": streamed, "record": {"number": 1.0}}),
                ("rerun_node", {"run": "run-1", "node": "stream.ops[1]", "params": {"amount": 2.0}}),
                ("rerun_node", {"run": "run-1", "node": "stream.ops[2]"}),
                ("set_param", {"graph": streamed, "node": "stream.ops[0]", "param": "factor", "value": 3.0}),
                ("set_param", {"graph": streamed, "node": "stream.ops[1]", "param": "amout", "value": 3.0}),
                ("set_param", {"graph": streamed, "node": "counting", "param": "stop", "value": 5}),
                ("set_param", {"graph": streamed, "node": "stream.ops[9]", "param": "factor", "value": 3.0}),
                ("rename_node", {"graph": streamed, "old": "stream.ops[0]", "new": "x"}),
                ("rename_node", {"graph": streamed, "old": "counting", "new": "count"}),
                ("run_graph", {"graph": streamed, "record": {"number": 1.0}}),
            ],
        ),
        (
            "stream_whole",
            {"whole.yaml": WHOLE, "bare.yaml": "stream: !class:recordstream.core.stream.Stream {}\n"},
            [
                ("describe_graph", {"graph": f"{FOLDER}/bare.yaml"}),
                ("run_graph", {"graph": f"{FOLDER}/bare.yaml", "record": {"number": 1.0}}),
                ("describe_graph", {"graph": f"{FOLDER}/whole.yaml"}),
                ("run_graph", {"graph": f"{FOLDER}/whole.yaml", "record": {"number": 1.0}}),
                (
                    "set_param",
                    {"graph": f"{FOLDER}/whole.yaml", "node": "whole.ops[0]", "param": "factor", "value": 4.0},
                ),
                ("run_graph", {"graph": f"{FOLDER}/whole.yaml", "record": {"number": 1.0}}),
            ],
        ),
        (
            "stream_refused",
            {"two.yaml": TWO_STREAMS, "none.yaml": "counting: !class:twins.Count {}\n"},
            [
                ("run_graph", {"graph": f"{FOLDER}/two.yaml", "record": {"number": 1.0}}),
                ("run_graph", {"graph": f"{FOLDER}/none.yaml", "record": {"number": 1.0}}),
            ],
        ),
        (
            "subgraph",
            {"subgraphed.yaml": SUBGRAPHED, "subgraphed.settings.yaml": "Times.factor: 3.0\n"},
            [
                ("describe_graph", {"graph": subgraphed}),
                ("run_graph", {"graph": subgraphed, "record": {"number": 1.0}}),
                ("rerun_node", {"run": "run-1", "node": "prep/double", "params": {"factor": 10.0}}),
                ("rerun_node", {"run": "run-1", "node": "prep/inner/label", "params": {"text": "again"}}),
                ("rerun_node", {"run": "run-1", "node": "prep/nosuch"}),
                ("run_graph", {"graph": subgraphed, "record": {"number": 1.0}, "until": "prep/seen"}),
                ("rerun_node", {"run": "run-2", "node": "prep/seen"}),
                ("run_graph", {"graph": subgraphed, "record": {"number": 1.0}, "params": {"Times.factor": 5.0}}),
                ("set_setting", {"graph": subgraphed, "key": "Times.factor", "value": 4.0}),
                ("set_param", {"graph": subgraphed, "node": "prep/inner/label", "param": "text", "value": "set"}),
                ("set_param", {"graph": subgraphed, "node": "prep/double", "param": "factr", "value": 1.0}),
                ("run_graph", {"graph": subgraphed, "record": {"number": 1.0}}),
            ],
        ),
        (
            "stream_subgraph",
            {"streamed_subgraph.yaml": STREAMED_SUBGRAPH},
            [
                ("describe_graph", {"graph": f"{FOLDER}/streamed_subgraph.yaml"}),
                ("run_graph", {"graph": f"{FOLDER}/streamed_subgraph.yaml", "record": {"number": 1.0}}),
                ("rerun_node", {"run": "run-1", "node": "stream.ops[1]/double", "params": {"factor": 3.0}}),
                (
                    "set_param",
                    {
                        "graph": f"{FOLDER}/streamed_subgraph.yaml",
                        "node": "stream.ops[1]/double",
                        "param": "factor",
                        "value": 4.0,
                    },
                ),
                ("run_graph", {"graph": f"{FOLDER}/streamed_subgraph.yaml", "record": {"number": 1.0}}),
            ],
        ),
        (
            "refusals",
            {"numbers.yaml": NUMBERS},
            [
                ("run_graph", {"graph": numbers}),
                ("run_graph", {"graph": numbers, "record": {"number": 1.0}, "file": "x.npy"}),
                ("run_graph", {"graph": f"{FOLDER}/absent.yaml", "record": {"number": 1.0}}),
                ("run_graph", {"graph": numbers, "record": {"number": 1.0}, "params": {"flow.then.op.amout": 1.0}}),
            ],
        ),
        (
            "runs_kept",
            {"numbers.yaml": NUMBERS},
            [("run_graph", {"graph": numbers, "record": {"number": float(n)}}) for n in range(1, 10)]
            + [
                ("rerun_node", {"run": "run-1", "node": "then"}),
                ("rerun_node", {"run": "run-2", "node": "then"}),
            ],
        ),
    ]


def _in(value: Any, folder: str) -> Any:  # value: a tool's arguments
    """``value`` with ``{folder}`` made the real folder."""
    if isinstance(value, str):
        return value.replace(FOLDER, folder)
    if isinstance(value, dict):
        return {key: _in(inner, folder) for key, inner in value.items()}
    if isinstance(value, list):
        return [_in(inner, folder) for inner in value]
    return value


def _out(value: Any, folder: str) -> Any:  # value: a tool's answer
    """``value`` with the real folder written ``{folder}``, every time ``None`` and an object's repr without its
    address (``<twins.Times object>``): the folder, the times and the addresses are the run's own."""
    if isinstance(value, str):
        return ADDRESS.sub(" object>", value.replace(folder, FOLDER))
    if isinstance(value, dict):
        return {key: None if key in ("ms", "total_ms") else _out(inner, folder) for key, inner in value.items()}
    if isinstance(value, list):
        return [_out(inner, folder) for inner in value]
    return value


def _edit(tool: str, graph: str, **arguments: Any) -> Dict[str, Any]:
    """The edits of a ``Graph`` the server has no tool for — several nodes or settings at once — answered as a tool's:
    the nodes' new names where the edit gives them, the files written, or the refusal."""
    try:
        held = Graph.open(Path(graph))
        moved = getattr(held, tool)(*arguments.values())
        answer = {"files": [str(file) for file in held.write()]}
        return {"nodes": moved, **answer} if isinstance(moved, list) else answer
    except KeyError as exc:
        return {"error": str(exc.args[0])}
    except Exception as exc:
        return {"error": str(exc)}


def _call(tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if tool in GRAPH_EDITS:
        return _edit(tool, **arguments)
    answer = asyncio.run(mcp_server.server.call_tool(tool, arguments))
    assert isinstance(answer, CallToolResult) and answer.is_error is False, answer
    assert answer.structured_content is not None
    return dict(answer.structured_content["result"])


def _tools() -> List[Dict[str, Any]]:
    """What the server says of the tools the Rust server has: name, description, input and output schema."""
    tools = asyncio.run(mcp_server.server.list_tools())
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": tool.input_schema,
            "outputSchema": tool.output_schema,
        }
        for tool in sorted(tools, key=lambda tool: RUST_TOOLS.index(tool.name) if tool.name in RUST_TOOLS else 99)
        if tool.name in RUST_TOOLS
    ]


def _models() -> List[Dict[str, Any]]:
    """Each document of :data:`MODELS` with its model and its problems, every path written ``{folder}``."""
    models = []
    for name, text in MODELS.items():
        with tempfile.TemporaryDirectory() as made:
            folder = str(Path(made).resolve())
            path = Path(folder) / f"{name}.yaml"
            path.write_text(text)
            graph = Graph.open(path)
            drawn = _drawn(graph.model)
            drawn["problems"] = [problem.message for problem in graph.check()]
            models.append({"name": name, "text": text, "model": _out(drawn, folder)})
    return models


def _drawn(model: Model) -> Dict[str, Any]:
    """A model's nodes, wires and own problems, and — only when it has one — each subgraph's inside, drawn alike."""
    drawn = {
        "nodes": [
            {
                "node": node.name,
                "class": node.class_path,
                "kind": node.kind,
                "loc": node.loc,
                "params": list(node.params),
                "inputs": [
                    {"name": s.name, "type": s.type, "required": s.required, "entry": s.entry} for s in node.inputs
                ],
                "outputs": [{"name": s.name, "type": s.type, "entry": s.entry} for s in node.outputs],
            }
            for node in model.nodes
        ],
        "wires": [
            {
                "source": wire.source,
                "source_socket": wire.source_socket,
                "target": wire.target,
                "target_socket": wire.target_socket,
                "kind": wire.kind,
                "type": wire.type,
            }
            for wire in model.wires
        ],
        "problems": [problem.message for problem in model.problems],
    }
    if model.inside:
        drawn["inside"] = {name: _drawn(inner) for name, inner in model.inside.items()}
    return drawn


@contextmanager
def _own_axes() -> Iterator[None]:
    """Inside: a selection's axes are recordstream's own words alone, whatever a package imported before registered."""
    registered = dict(sides._AXIS_WORDS)
    sides._AXIS_WORDS.clear()
    sides._AXIS_WORDS.update({"y": "y", "x": "x"})
    try:
        yield
    finally:
        sides._AXIS_WORDS.clear()
        sides._AXIS_WORDS.update(registered)


def build() -> Dict[str, Any]:
    """Every answer, as the file holds it."""
    with _own_axes():
        return _answers()


def _answers() -> Dict[str, Any]:
    cases = []
    for name, files, calls in _cases():
        mcp_server.RUNS.clear()
        with tempfile.TemporaryDirectory() as made:
            folder = str(Path(made).resolve())
            for file, text in files.items():
                (Path(folder) / file).write_text(text)
            answered = [
                [tool, arguments, _out(_call(tool, _in(arguments, folder)), folder)] for tool, arguments in calls
            ]
            after = {path.name: path.read_text() for path in sorted(Path(folder).iterdir())}
        mcp_server.RUNS.clear()
        cases.append({"name": name, "files": files, "calls": answered, "after": after})
    return {"instructions": mcp_server.INSTRUCTIONS, "tools": _tools(), "cases": cases, "models": _models()}


def text() -> str:
    """The file's text."""
    return json.dumps(build(), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    FILE.write_text(text())
    print(f"wrote {FILE}")
