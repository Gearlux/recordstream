"""Op lists are editable: a class is added to a ``Stream``'s ``ops`` (a ``Pipeline``'s ``transforms``) as a MEMBER,
and members are removed — the user's answer "yes" to "Pipeline graphs: adding and removing work on ``ops`` list
members" (2026-09-29).

Measured before this change, on a ``stream: Stream {ops: [...]}`` graph (New ▸ Pipeline, ``demo.yaml``)::

    add_step("threshold", after="stream.ops[3]", …)
        -> ValueError: 'stream.ops[3]' is not a flow step (the steps are: [])
    remove_step("stream.ops[3]")                      -> the same refusal
    remove_steps(["stream.ops[2]", "stream.ops[3]"])  -> the same refusal

Now:

* ``add_step(…, after="stream.ops[1]")`` inserts the new member right after that member, and
  ``add_step(…, after=None, into="stream.ops")`` appends it — written in the list's own style: a ``- !class:X {…}``
  line in a block list, ``, !class:X {…}`` inside a one-line ``[…]`` list, and an empty one-line ``ops: []`` under
  a block marker becomes a block list with one member. The new member's name is answered (``stream.ops[2]``).
* ``remove_step`` / ``remove_steps`` take members out; several at once are ONE edit (one undo); removing every
  member leaves ``ops: []`` — the identity stream, which is valid.
* The positions and group members of LATER members follow them (``stream.ops[3]`` → ``stream.ops[2]``), as a
  Convert or a Paste of members already did, and an undo moves them back; a member added between two others is
  laid out, never drawn on the place the sidecar kept for the member that used to have its name.
* Every line the edit does not touch — comments included — stays byte-identical.
"""

import difflib
from pathlib import Path
from typing import Any, Dict, List

import pytest
from confluid import configurable

from recordstream import Record
from recordstream.flow.document import Graph

MOD = __name__
PROBE = "recordstream.ops.debug.PrintRecordOp"
STREAM = "recordstream.core.stream.Stream"
PIPELINE = "recordstream.transform.Pipeline"
FILES = "recordstream.sources.files.FilesSource"

PIPE_TEXT = f"""\
# a pipeline: each op reads the record the op above it returns
stream: !class:{STREAM}
  ops:
    # first
    - !class:{PROBE} {{label: a}}
    - !class:{PROBE} {{label: b}}   # the middle one
    - !class:{PROBE}
      label: c
    # below the last one
  # about the source, written left of the list
  source: !class:{FILES} {{files: []}}
"""

EMPTY_TEXT = f"""\
stream: !class:{STREAM}
  ops: []   # nothing yet
"""

ONE_LINE_TEXT = f"""\
stream: !class:{STREAM}
  ops: [!class:{PROBE} {{label: a}}, !class:{PROBE} {{label: b}}]   # two
"""

NO_OPS_TEXT = f"""\
stream: !class:{STREAM}
  source: !class:{FILES} {{files: []}}   # nothing runs yet
"""

PIPELINE_TEXT = f"""\
pipe: !class:{PIPELINE}
  transforms:
    - !class:{PROBE} {{label: a}}
"""


@configurable(category="op", group="op-lists-test")
class MakesFloor:
    """Write a ``floor`` entry — what :class:`UsesFloor` reads, by NAME."""

    produces = {"floor": "*"}

    def __call__(self, record: Record) -> Record:
        return {**record, "floor": 0.0}


@configurable(category="op", group="op-lists-test")
class UsesFloor:
    """Read the ``floor`` entry — without :class:`MakesFloor` before it, the chain check refuses it."""

    consumes = {"floor": "*"}

    def __call__(self, record: Record) -> Record:
        return record


FLOOR_TEXT = f"""\
stream: !class:{STREAM}
  ops:
    - !class:{PROBE} {{label: head}}
    - !class:{MOD}.MakesFloor {{}}
    - !class:{MOD}.UsesFloor {{}}
"""


def _doc(tmp_path: Path, text: str, name: str = "demo") -> Graph:
    path = tmp_path / f"{name}.yaml"
    path.write_text(text)
    return Graph.open(path)


def _changed_lines(before: str, after: str) -> List[str]:
    """The lines an edit added or removed (``+x`` / ``-x``) — everything else is byte-identical."""
    return [
        line
        for line in difflib.ndiff(before.splitlines(), after.splitlines())
        if line.startswith(("+ ", "- ")) and not line.startswith(("+++", "---"))
    ]


# ------------------------------------------------------------------------------------------------
# adding a member
# ------------------------------------------------------------------------------------------------


class TestAddAMember:
    def test_after_a_member_the_new_member_is_the_next_line_of_the_block_list(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, PIPE_TEXT)
        added = document.add_step("ignored", "stream.ops[1]", PROBE, {"label": "added"})
        assert added == "stream.ops[2]"
        assert _changed_lines(PIPE_TEXT, document.text) == [f"+     - !class:{PROBE} {{label: added}}"]
        assert f"# the middle one\n    - !class:{PROBE} {{label: added}}\n    - !class:{PROBE}\n      label: c" in (
            document.text
        )
        assert document.model.node("stream.ops[2]").params["label"].value == "added"
        assert document.model.node("stream.ops[3]").params["label"].value == "c"
        assert document.check() == []
        assert (tmp_path / "demo.yaml").read_text() == PIPE_TEXT  # held by the editor until Save

    def test_with_no_member_named_it_goes_to_the_end_of_the_list_its_comments_staying_where_they_are(
        self, tmp_path: Path
    ) -> None:
        document = _doc(tmp_path, PIPE_TEXT)
        assert document.add_step("", None, PROBE, {"label": "last"}, into="stream.ops") == "stream.ops[3]"
        assert _changed_lines(PIPE_TEXT, document.text) == [f"+     - !class:{PROBE} {{label: last}}"]
        # the comment below the last member travels with it; the one written left of the list is about `source:`
        assert (
            f"      label: c\n    # below the last one\n    - !class:{PROBE} {{label: last}}\n"
            "  # about the source, written left of the list\n"
        ) in document.text
        assert document.check() == []

    def test_an_empty_one_line_list_becomes_a_block_list_with_one_member(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, EMPTY_TEXT)
        assert document.add_step("", None, PROBE, {"label": "first"}, into="stream.ops") == "stream.ops[0]"
        assert document.text == (
            f"stream: !class:{STREAM}\n  ops:   # nothing yet\n    - !class:{PROBE} {{label: first}}\n"
        )
        assert document.check() == []

    def test_a_one_line_list_keeps_its_style(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, ONE_LINE_TEXT)
        assert document.add_step("", "stream.ops[0]", PROBE, {"label": "mid"}) == "stream.ops[1]"
        assert document.text == (
            f"stream: !class:{STREAM}\n  ops: [!class:{PROBE} {{label: a}}, !class:{PROBE} {{label: mid}}, "
            f"!class:{PROBE} {{label: b}}]   # two\n"
        )
        assert document.add_step("", None, PROBE, {}, into="stream.ops") == "stream.ops[3]"
        assert document.text.endswith(f"!class:{PROBE} {{label: b}}, !class:{PROBE} {{}}]   # two\n")
        assert document.check() == []

    def test_an_empty_list_inside_a_one_line_marker_is_filled_in_place(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, f"stream: !class:{STREAM} {{ops: []}}   # one line\n")
        assert document.add_step("", None, PROBE, {"label": "a"}, into="stream.ops") == "stream.ops[0]"
        assert document.text == f"stream: !class:{STREAM} {{ops: [!class:{PROBE} {{label: a}}]}}   # one line\n"

    def test_a_stream_that_spells_no_ops_gets_its_list(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, NO_OPS_TEXT)
        assert document.add_step("", None, PROBE, {"label": "a"}, into="stream.ops") == "stream.ops[0]"
        assert document.text == (
            f"stream: !class:{STREAM}\n  ops:\n    - !class:{PROBE} {{label: a}}\n"
            f"  source: !class:{FILES} {{files: []}}   # nothing runs yet\n"
        )
        assert document.check() == []

    def test_a_pipelines_transforms_is_an_op_list_too(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, PIPELINE_TEXT)
        assert document.add_step("", "pipe.transforms[0]", PROBE, {"label": "b"}) == "pipe.transforms[1]"
        assert document.text == PIPELINE_TEXT + f"    - !class:{PROBE} {{label: b}}\n"
        assert document.add_step("", None, PROBE, {}, into="pipe.transforms") == "pipe.transforms[2]"
        assert document.text.endswith(f"    - !class:{PROBE} {{}}\n")


class TestAddRefusals:
    def test_neither_a_member_nor_a_list_is_refused_naming_both(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="needs 'after' .* or 'list'"):
            _doc(tmp_path, PIPE_TEXT).add_step("", None, PROBE, {})

    def test_a_slot_that_is_not_an_op_list_is_refused_naming_the_op_lists(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, PIPE_TEXT)
        with pytest.raises(ValueError) as refused:
            document.add_step("", None, PROBE, {}, into="stream.source")
        assert str(refused.value) == (
            "'stream.source' is not an op list — a class is added to the ops of a Stream or the transforms of a "
            "Pipeline ('<node>.ops', '<node>.transforms')"
        )
        assert document.text == PIPE_TEXT

    def test_a_list_of_an_unknown_node_is_a_key_error_naming_the_nodes(self, tmp_path: Path) -> None:
        with pytest.raises(KeyError, match="no node 'nowhere'"):
            _doc(tmp_path, PIPE_TEXT).add_step("", None, PROBE, {}, into="nowhere.ops")

    def test_a_member_named_with_another_list_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"'stream.ops\[0\]' is a member of stream.ops, not of pipe.transforms"):
            _doc(tmp_path, PIPE_TEXT).add_step("", "stream.ops[0]", PROBE, {}, into="pipe.transforms")

    def test_a_node_that_takes_no_such_list_is_refused(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, PIPE_TEXT)
        with pytest.raises(ValueError) as refused:
            document.add_step("", None, PROBE, {}, into="stream.source.ops")
        assert str(refused.value) == f"stream.source ({FILES}) takes no ops list"

    def test_a_list_over_several_lines_in_brackets_is_refused_located(self, tmp_path: Path) -> None:
        text = f"stream: !class:{STREAM}\n  ops: [!class:{PROBE} {{label: a}},\n        !class:{PROBE} {{label: b}}]\n"
        document = _doc(tmp_path, text)
        with pytest.raises(ValueError) as refused:
            document.add_step("", "stream.ops[0]", PROBE, {})
        assert str(refused.value) == (
            f"{(tmp_path / 'demo.yaml').resolve()}:2:8: stream.ops is written in brackets over several lines — "
            "spell it as a block list (one '- ' item per line) to add to it or remove from it"
        )

    def test_a_list_from_an_included_file_is_edited_there(self, tmp_path: Path) -> None:
        (tmp_path / "parts.yaml").write_text(f"stream: !class:{STREAM}\n  ops:\n    - !class:{PROBE} {{label: a}}\n")
        document = _doc(tmp_path, "include: parts.yaml\n")
        with pytest.raises(ValueError, match=r"stream.ops comes from .*parts.yaml; edit that list there"):
            document.add_step("", "stream.ops[0]", PROBE, {})

    def test_an_add_the_chain_check_refuses_changes_nothing(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, FLOOR_TEXT)
        with pytest.raises(ValueError) as refused:
            document.add_step("", "stream.ops[0]", f"{MOD}.UsesFloor", {})
        assert str(refused.value).startswith(f"add {MOD}.UsesFloor to stream.ops at [1] refused at ")
        assert "floor" in str(refused.value)
        assert document.text == FLOOR_TEXT

    def test_a_flow_step_after_which_a_list_is_named_is_refused(self, tmp_path: Path) -> None:
        text = f"flow:\n  a:\n    op: !class:{PROBE} {{label: a}}\noutputs: a\n"
        with pytest.raises(ValueError, match="'a' is not a member of stream.ops"):
            _doc(tmp_path, text).add_step("b", "a", PROBE, {}, into="stream.ops")

    def test_a_flow_step_still_needs_a_name(self, tmp_path: Path) -> None:
        text = f"flow:\n  a:\n    op: !class:{PROBE} {{label: a}}\noutputs: a\n"
        with pytest.raises(ValueError, match="a new flow step needs a name"):
            _doc(tmp_path, text).add_step("", "a", PROBE, {})


# ------------------------------------------------------------------------------------------------
# removing members
# ------------------------------------------------------------------------------------------------


class TestRemoveMembers:
    def test_a_middle_member_goes_with_its_own_line_and_nothing_else_changes(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, PIPE_TEXT)
        document.remove_step("stream.ops[1]")
        assert _changed_lines(PIPE_TEXT, document.text) == [f"-     - !class:{PROBE} {{label: b}}   # the middle one"]
        assert [document.model.node(f"stream.ops[{i}]").params["label"].value for i in range(2)] == ["a", "c"]
        assert document.check() == []

    def test_the_last_member_goes_with_the_comment_below_it_not_the_one_left_of_the_list(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, PIPE_TEXT)
        document.remove_step("stream.ops[2]")
        assert _changed_lines(PIPE_TEXT, document.text) == [
            f"-     - !class:{PROBE}",
            "-       label: c",
            "-     # below the last one",
        ]

    def test_the_first_member_leaves_the_comment_written_above_the_list(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, PIPE_TEXT)
        document.remove_step("stream.ops[0]")
        assert _changed_lines(PIPE_TEXT, document.text) == [f"-     - !class:{PROBE} {{label: a}}"]

    def test_removing_every_member_leaves_the_identity_stream(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, PIPE_TEXT)
        document.remove_steps(["stream.ops[0]", "stream.ops[1]", "stream.ops[2]"])
        assert document.text == (
            "# a pipeline: each op reads the record the op above it returns\n"
            f"stream: !class:{STREAM}\n"
            "  ops: []\n"
            "    # first\n"
            "  # about the source, written left of the list\n"
            f"  source: !class:{FILES} {{files: []}}\n"
        )
        assert document.check() == []
        assert [name for name in document.model.names() if name.startswith("stream.ops")] == []

    def test_a_one_line_list_loses_the_member_and_one_comma(self, tmp_path: Path) -> None:
        three = ONE_LINE_TEXT.replace("{label: b}]", f"{{label: b}}, !class:{PROBE} {{label: c}}]")
        document = _doc(tmp_path, three)
        document.remove_step("stream.ops[1]")
        assert f"[!class:{PROBE} {{label: a}}, !class:{PROBE} {{label: c}}]   # two" in document.text
        document.remove_step("stream.ops[0]")
        assert f"  ops: [!class:{PROBE} {{label: c}}]   # two\n" in document.text
        document.remove_step("stream.ops[0]")
        assert document.text == f"stream: !class:{STREAM}\n  ops: []   # two\n"

    def test_a_member_of_a_list_that_is_not_an_op_list_is_still_refused(self, tmp_path: Path) -> None:
        text = f"joint: !class:recordstream.core.stream.JointStream\n  streams:\n    - !class:{STREAM} {{}}\n"
        with pytest.raises(ValueError, match=r"'joint.streams\[0\]' is not a flow step"):
            _doc(tmp_path, text).remove_step("joint.streams[0]")


#: The finding's own document (P2): a comment on its own line above a member is about THAT member.
COMMENTED_TEXT = """\
stream: !class:recordstream.core.stream.Stream
  ops:
    # read first
    - !class:recordstream.ops.image.ReadImage {}
    - !class:recordstream.ops.image.ConvertMode {mode: L}   # one channel
    # then the mask
    - !class:recordstream.ops.numpy.Threshold {low_level: 0.5}
  # after the list
"""


class TestTheCommentAboveAMemberIsThatMembers:
    """Measured before (P2): a member ran up to the next member's ``-`` line, so removing ``ConvertMode`` also took
    ``# then the mask``, a member added after ``ConvertMode`` landed between that comment and ``Threshold``, and a cut
    of ``Threshold`` left its comment behind."""

    def test_removing_a_member_takes_only_its_own_line(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, COMMENTED_TEXT)
        document.remove_step("stream.ops[1]")
        assert _changed_lines(COMMENTED_TEXT, document.text) == [
            "-     - !class:recordstream.ops.image.ConvertMode {mode: L}   # one channel"
        ]

    def test_a_member_added_after_one_goes_above_the_comment_of_the_next(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, COMMENTED_TEXT)
        document.add_step("", "stream.ops[1]", PROBE, {})
        assert (
            "    - !class:recordstream.ops.image.ConvertMode {mode: L}   # one channel\n"
            f"    - !class:{PROBE} {{}}\n"
            "    # then the mask\n"
            "    - !class:recordstream.ops.numpy.Threshold {low_level: 0.5}\n"
        ) in document.text

    def test_a_member_with_a_comment_above_it_goes_with_it(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, COMMENTED_TEXT)
        document.remove_step("stream.ops[2]")
        assert _changed_lines(COMMENTED_TEXT, document.text) == [
            "-     # then the mask",
            "-     - !class:recordstream.ops.numpy.Threshold {low_level: 0.5}",
        ]
        assert document.text.endswith("  # after the list\n")

    def test_cut_and_paste_carries_the_comment_with_its_member(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, COMMENTED_TEXT)
        clip, kind = document.copy_text(["stream.ops[2]"])
        assert (clip, kind) == ("# then the mask\n- !class:recordstream.ops.numpy.Threshold {low_level: 0.5}\n", "ops")
        document.remove_step("stream.ops[2]")
        document.paste_text(clip, "stream.ops[0]")
        assert document.text == (
            "stream: !class:recordstream.core.stream.Stream\n"
            "  ops:\n"
            "    # read first\n"
            "    - !class:recordstream.ops.image.ReadImage {}\n"
            "    # then the mask\n"
            "    - !class:recordstream.ops.numpy.Threshold {low_level: 0.5}\n"
            "    - !class:recordstream.ops.image.ConvertMode {mode: L}   # one channel\n"
            "  # after the list\n"
        )

    def test_the_comment_above_the_first_member_stays_with_the_list(self, tmp_path: Path) -> None:
        document = _doc(tmp_path, COMMENTED_TEXT)
        document.remove_step("stream.ops[0]")
        assert _changed_lines(COMMENTED_TEXT, document.text) == ["-     - !class:recordstream.ops.image.ReadImage {}"]

    def test_a_comment_deeper_than_the_dash_stays_with_the_member_above_it(self, tmp_path: Path) -> None:
        text = (
            "stream: !class:recordstream.core.stream.Stream\n  ops:\n"
            f"    - !class:{PROBE}\n      label: a\n      # about a's label\n"
            f"    - !class:{PROBE} {{label: b}}\n"
        )
        document = _doc(tmp_path, text)
        document.remove_step("stream.ops[1]")
        assert _changed_lines(text, document.text) == [f"-     - !class:{PROBE} {{label: b}}"]


# ------------------------------------------------------------------------------------------------
# positions and groups follow the members
# ------------------------------------------------------------------------------------------------

SAVED_POSITIONS = {
    "stream": (0.0, 0.0),
    "stream.source": (0.0, 300.0),
    "stream.ops[0]": (100.0, 0.0),
    "stream.ops[1]": (200.0, 0.0),
    "stream.ops[2]": (300.0, 0.0),
}
GROUP = {"id": "g1", "title": "tail", "color": "#111", "nodes": ["stream.ops[1]", "stream.ops[2]"]}


# ------------------------------------------------------------------------------------------------
# the routes
# ------------------------------------------------------------------------------------------------


def _post(client: Any, url: str, body: Dict[str, Any], status: int = 200) -> Dict[str, Any]:
    response = client.post(url, json=body)
    assert response.status_code == status, response.get_json()
    answer: Dict[str, Any] = response.get_json()
    return answer
