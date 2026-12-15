"""Patch a YAML text at the line a marker came from — never re-dump the document.

Why a text patcher exists at all: re-emitting a loaded document loses what the loader never
kept. Measured on a shipped pane graph: ``confluid.dump``
turns 275 lines with 148 comment lines into 179 lines with 0, and bakes ``$DATA_ROOT`` into
the value it resolved to. Patching the one line that changed keeps every other byte.

How a marker's line is found: PyYAML's COMPOSED node tree (``yaml.compose``) carries a start
mark for every node, and those marks coincide with the location confluid stamps on its
markers (``confluid.format_yaml_loc``) — a ``!class:`` marker is located at its tag, a
``_target_:`` mapping at its first key (both come from the same node's ``start_mark``). So a
marker's ``file:line:col`` names exactly one composed node, and every edit here is expressed
against that node's marks: the value span of a kwarg, the line span of a step, the character
span of a ``!ref:`` tag. Composing (not constructing) tolerates any tag, so the tree is built
with the plain SafeLoader and no constructor ever runs.

Two spellings are handled for a marker's kwargs — the block form (keys on their own lines)
and the one-line flow form (``{a: 1, b: 2}``) — plus the bare tag with no kwargs at all. A
multi-line block VALUE is replaced by one flow-style line, so a comment inside that value is
the one thing a patch may lose; everything outside the patched span survives byte for byte.
A ``!ref:`` written into a flow mapping is followed by a space (``{thing: !ref:source }``):
PyYAML reads ``!ref:source}`` as one tag and refuses the text.

A wire saved by the editor may MOVE a card: a ``!ref:`` names a top-level key only, so a card
written in another card's slot is moved out to one (:meth:`YamlText.hoist_edits`) — its text
whole, its later lines dedented by the slot's column, so its settings and comments come along.

A step name is SCOPED to the steps mapping it is a key of: the ``steps:`` of a ``Subgraph`` marker is
a flow of its own, whose ``from:`` / ``merge_from:`` / ``bind:`` name ITS steps. So every walk that
follows a step name (a rename, the references to a step) skips the ``steps:`` value of a subgraph
marker it passes through (:func:`is_subgraph_marker`) — measured before this rule: renaming an outer
step ``grey`` also rewrote a subgraph's inner ``from: grey``, and the saved file stopped running. A
``!ref:`` names a top-level key, which a subgraph's inside may use too, so the ``!ref:`` walk is not
scoped.
"""

import re
from functools import lru_cache
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple, TypeGuard

import yaml

#: The step-grammar keys a rename must follow (``recordstream.flow.steps.RESERVED_STEP_KEYS``), spelled
#: here because this module knows YAML text and nothing about the engine.
_FROM_KEYS = ("from", "merge_from")
_BIND_KEY = "bind"
_REF_KEY = "_ref_"
_OUTPUTS_KEY = "outputs"
#: A subgraph marker's inner flow (``recordstream.flow.subgraph.Subgraph(steps, result)``): its short class
#: name as the ``!class:`` tag spells it, and the key holding the steps — the two things the scoping reads.
_SUBGRAPH_CLASS = "Subgraph"
_STEPS_KEY = "steps"
#: A graph's contract (``recordstream.ops.contract.GraphContract``), by its short class name, and its two blocks: what
#: they point at is a plain NAME (``docs/architecture.md`` §81).
_CONTRACT_CLASS = "GraphContract"
_SIDES = ("takes", "gives")
#: What ``gives`` reads from an object of the graph, beside its dataset.
_GIVEN_SLOTS = ("sink", "classes", "view")


def is_subgraph_marker(node: yaml.Node) -> bool:
    """A ``!class:…Subgraph`` marker, told by the class's SHORT name in its tag — this module reads text and
    imports no engine code (the engine's own test is the class attribute ``Subgraph.FLOW_SUBGRAPH``).

    The ``!class:`` tag is the spelling the editor writes and the one recognised; a ``_target_:`` mapping
    naming a Subgraph is not scoped (a documented limit, not a second rule)."""
    tag = str(node.tag or "")
    return tag.startswith("!class:") and tag[len("!class:") :].rsplit(".", 1)[-1] == _SUBGRAPH_CLASS


def is_contract_marker(node: yaml.Node) -> bool:
    """A ``GraphContract`` marker, in either of confluid's spellings (``!class:…``, ``_target_:``), told by its short
    class name as :func:`is_subgraph_marker` tells a subgraph's."""
    if not isinstance(node, yaml.MappingNode):
        return False
    target = YamlText.pair(node, "_target_")
    named = target[1].value if target is not None and isinstance(target[1], yaml.ScalarNode) else ""
    spelled = (str(node.tag).rsplit(":", 1)[-1], str(named))
    return any(one.split("(", 1)[0].rsplit(".", 1)[-1] == _CONTRACT_CLASS for one in spelled)


def contract_marker(root: Optional[yaml.Node]) -> Optional[yaml.MappingNode]:
    """The contract a graph's text holds — a top-level key's value, or the root itself; ``None`` without one."""
    if not isinstance(root, yaml.MappingNode):
        return None
    nodes = [root, *(value for _key, value in root.value)]
    return next((node for node in nodes if isinstance(node, yaml.MappingNode) and is_contract_marker(node)), None)


def contract_block(root: Optional[yaml.Node], side: str) -> Optional[yaml.MappingNode]:
    """The ``takes`` or ``gives`` block (``side``) of the contract the text holds; ``None`` without one."""
    marker = contract_marker(root)
    found = YamlText.pair(marker, side) if marker is not None else None
    return found[1] if found is not None and isinstance(found[1], yaml.MappingNode) else None


def _within(block: yaml.Node, *keys: str) -> Optional[yaml.Node]:
    """The node under a chain of mapping keys from ``block``, or ``None``."""
    node: Optional[yaml.Node] = block
    for key in keys:
        found = YamlText.pair(node, key) if isinstance(node, yaml.MappingNode) else None
        node = found[1] if found is not None else None
    return node


#: One text edit: replace ``text[start:stop]`` by ``replacement``.
Edit = Tuple[int, int, str]


def spell(value: Any) -> str:  # a document value: a scalar or a plain container of them
    """One-line YAML for a value — what a patched line carries after the ``:``.

    PyYAML's own dumper decides the quoting (``smooth`` stays bare, ``'1.0'`` gets quotes so it
    stays a string, ``$DATA_ROOT/x`` needs none), containers come out in flow style, and the
    ``...`` document-end marker a bare scalar is dumped with is stripped. A mapping keeps the order of its names:
    the order a person typed them in is theirs.
    """
    dumped = yaml.safe_dump(value, default_flow_style=True, width=10**9, sort_keys=False).strip()
    if dumped.endswith("\n..."):
        dumped = dumped[: -len("\n...")].strip()
    return dumped


def spell_mapping(values: Dict[str, Any]) -> str:
    """A one-line flow mapping ``{a: 1, b: x}`` — ``{}`` when empty — for a freshly inserted marker."""
    return "{" + ", ".join(f"{key}: {spell(value)}" for key, value in values.items()) + "}"


@lru_cache(maxsize=32)
def _composed(text: str) -> Optional[yaml.Node]:
    """The node tree of ``text``, parsed once for every reader of that text: one edit of a graph reads the same text in
    a dozen places, each through a :class:`YamlText` of its own, and parsing it each time was a third of the edit. The
    tree is SHARED, so it is only read: an edit makes a new text. The last 32 texts are kept — a graph's, its
    settings file's and its included files', before and after an edit."""
    tree: Optional[yaml.Node] = yaml.compose(text, Loader=yaml.SafeLoader)
    return tree


class YamlText:
    """A YAML text and its composed node tree; every edit returns a NEW text.

    Args:
        text: The document text, exactly as read from the file.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self._line_starts: Optional[List[int]] = None

    # -- the tree ----------------------------------------------------------------------------

    @property
    def root(self) -> Optional[yaml.Node]:
        """The composed root node, ``None`` for a text holding no document (empty, or comments only); a syntax error
        raises PyYAML's located error. Shared by every reader of this text, never changed (:func:`_composed`)."""
        return _composed(self.text)

    def node_at(self, line: int, col: int) -> yaml.Node:
        """The OUTERMOST node starting at the 1-based ``line:col`` — a marker's stamped location.

        Outermost matters: a ``_target_:`` mapping and its first key start on the same mark, and
        the mapping is the marker.
        """
        wanted = (line - 1, col - 1)
        for node in self.nodes():
            if (node.start_mark.line, node.start_mark.column) == wanted:
                return node
        raise ValueError(f"no YAML node starts at {line}:{col}")

    def path(self, *keys: str) -> Optional[yaml.Node]:
        """The node under a chain of mapping keys from the root, or ``None``."""
        node: Optional[yaml.Node] = self.root
        for key in keys:
            if not isinstance(node, yaml.MappingNode):
                return None
            found = self.pair(node, key)
            node = found[1] if found else None
        return node

    @staticmethod
    def pair(mapping: yaml.MappingNode, key: str) -> Optional[Tuple[yaml.ScalarNode, yaml.Node]]:
        """``(key node, value node)`` of ``key`` in ``mapping``, or ``None``."""
        for key_node, value in mapping.value:
            if isinstance(key_node, yaml.ScalarNode) and key_node.value == key:
                return key_node, value
        return None

    @staticmethod
    def keys(mapping: yaml.MappingNode) -> List[str]:
        return [key.value for key, _value in mapping.value if isinstance(key, yaml.ScalarNode)]

    # -- positions ---------------------------------------------------------------------------

    def line_start(self, line: int) -> int:
        """Character index where 0-based ``line`` starts (``len(text)`` past the last line)."""
        if self._line_starts is None:
            starts, at = [0], 0
            for piece in self.text.splitlines(keepends=True):
                at += len(piece)
                starts.append(at)
            self._line_starts = starts
        return self._line_starts[min(line, len(self._line_starts) - 1)]

    def line_count(self) -> int:
        return len(self.text.splitlines())

    def lines(self, start: int, stop: int) -> str:
        """The text of 0-based lines ``start`` up to (not including) ``stop``, line ends kept."""
        return self.text[self.line_start(start) : self.line_start(stop)]

    def nodes(self) -> List[yaml.Node]:
        """Every node of the tree, parents before children, in document order; none for a text holding no document."""
        root = self.root
        return [] if root is None else _walk(root)

    def item_stop_line(self, sequence: yaml.SequenceNode, index: int) -> int:
        """The first 0-based line AFTER item ``index`` of a BLOCK sequence — where the next item's ``- `` is.

        The same rule as :meth:`pair_stop_line`: a comment between two items travels with the one above
        it, a multi-line last item ends where the next token starts, a one-line last item is its line.
        """
        item = sequence.value[index]
        if index + 1 < len(sequence.value):
            return int(sequence.value[index + 1].start_mark.line)
        end = item.end_mark
        if end.index >= len(self.text):
            return self.line_count()
        if end.line > item.start_mark.line:
            return int(end.line)
        return int(item.start_mark.line) + 1

    def pair_stop_line(self, key: yaml.ScalarNode, value: yaml.Node) -> int:
        """The first 0-based line AFTER a mapping pair — where the next sibling begins.

        A block value's end mark IS the next token's position (after the blank and comment lines
        between), so a comment written below a step travels with that step. A one-line value ends
        on the key's own line, so its pair is exactly that line. A value running to the end of
        the text has no next token; the pair then runs to the last line.
        """
        end = value.end_mark
        if end.index >= len(self.text):
            return self.line_count()
        if end.line > key.start_mark.line:
            return end.line
        return key.start_mark.line + 1

    # -- edits -------------------------------------------------------------------------------

    def apply(self, edits: Sequence[Edit]) -> str:
        """The text with every ``(start, stop, replacement)`` applied — bottom-up, so spans stay valid."""
        text = self.text
        for start, stop, replacement in sorted(edits, key=lambda edit: edit[0], reverse=True):
            text = text[:start] + replacement + text[stop:]
        return text

    def set_kwarg(self, line: int, col: int, key: str, value: Any) -> str:  # value: a document value
        """The text with ``key: value`` set on the marker located at 1-based ``line:col``.

        A key the marker already spells is rewritten in place (block or flow form; a multi-line
        block value becomes one flow-style line). A key it does not spell is inserted: right under
        the marker's head line in block form, appended inside the braces of a one-line flow
        mapping, or as ``{key: value}`` after a bare tag.
        """
        node = self.node_at(line, col)
        spelled = spell(value)
        if isinstance(node, yaml.MappingNode):
            found = self.pair(node, key)
            if found is not None:
                key_node, value_node = found
                if value_node.start_mark.line == value_node.end_mark.line:
                    return self.apply([(value_node.start_mark.index, value_node.end_mark.index, spelled)])
                stop = (
                    self.line_start(value_node.end_mark.line)
                    if value_node.end_mark.index < len(self.text)
                    else len(self.text)
                )
                return self.apply([(key_node.end_mark.index, stop, f": {spelled}\n")])
        return self._insert_pair(node, line, col, key, spelled)

    def set_marker(self, line: int, col: int, key: str, marker: str) -> str:
        """The text with ``key: <marker>`` set on the marker located at 1-based ``line:col`` — ``marker`` already
        spelled (``!class:x.Y {a: 1}``): a slot of the marker gets a new object.

        What the key holds is REPLACED and every comment outside it stays: a one-line value in place (a comment
        after it on its line stays too), a block value through its last line of CONTENT — the comment lines below
        it belong to what follows, where :meth:`set_kwarg` would take them along — and an empty ``key:`` gets the
        marker after its colon. A key the marker does not spell is inserted as :meth:`set_kwarg` inserts one.
        """
        return self.apply([self.set_marker_edit(line, col, key, marker)])

    def set_marker_edit(self, line: int, col: int, key: str, marker: str) -> Edit:
        """:meth:`set_marker` as ONE edit of this text — for a change that patches several places of it at once (a
        wire whose producer moves out of its slot and whose target gets ``!ref:`` to it)."""
        node = self.node_at(line, col)
        if isinstance(node, yaml.MappingNode):
            found = self.pair(node, key)
            if found is not None:
                return self.replace_value_edit(*found, marker)
        return self._insert_pair_edit(node, line, col, key, marker)

    def replace_value_edit(self, key_node: yaml.ScalarNode, value_node: yaml.Node, spelled: str) -> Edit:
        """The edit replacing what a mapping pair holds by ``spelled`` — :meth:`set_marker`'s rule: an empty value gets
        it after the colon, a one-line value is replaced in place, a block value through its last line of content."""
        if isinstance(value_node, yaml.ScalarNode) and value_node.tag == _NULL_TAG and value_node.value == "":
            colon = self.text.index(":", key_node.end_mark.index)
            return (colon + 1, colon + 1, f" {spelled}{self._gap(spelled, colon + 1)}")
        if value_node.start_mark.line == value_node.end_mark.line:
            end = value_node.end_mark.index
            return (value_node.start_mark.index, end, spelled + self._gap(spelled, end))
        stop = self.line_start(_last_content_line(value_node) + 1)
        return (key_node.end_mark.index, stop, f": {spelled}\n")

    def _gap(self, spelled: str, at: int) -> str:
        """``" "`` when ``spelled`` is a bare tag (``!ref:source``) and the text at ``at`` ends or separates a flow
        collection: PyYAML reads ``{thing: !ref:source}`` as the tag ``!ref:source}`` and refuses it (``expected ' ',
        but found '}'``, measured 2026-10-04), so the tag needs the space ``{thing: !ref:source }``."""
        return " " if _BARE_TAG.fullmatch(spelled) and self.text[at : at + 1] in (",", "]", "}") else ""

    def _insert_pair(self, node: yaml.Node, line: int, col: int, key: str, spelled: str) -> str:
        """The text with ``key: <spelled>`` inserted into the marker ``node`` (located at ``line:col``), which does not
        spell ``key``: right under its head line in block form, appended inside the braces of a one-line flow mapping,
        or as ``{key: value}`` after a bare tag."""
        return self.apply([self._insert_pair_edit(node, line, col, key, spelled)])

    def _insert_pair_edit(self, node: yaml.Node, line: int, col: int, key: str, spelled: str) -> Edit:
        """:meth:`_insert_pair` as one edit."""
        if isinstance(node, yaml.MappingNode):
            if node.flow_style:
                return self.append_pair_edit(node, key, spelled)
            first_key, first_value = node.value[0]
            indent = " " * first_key.start_mark.column
            insert_line = (
                first_key.start_mark.line
                if first_key.start_mark.line > node.start_mark.line
                else self.pair_stop_line(first_key, first_value)
            )
            at = self.line_start(insert_line)
            return (at, at, f"{indent}{key}: {spelled}\n")
        if isinstance(node, yaml.ScalarNode) and node.tag.startswith("!") and node.value == "":
            at = node.end_mark.index
            return (at, at, f" {{{key}: {spelled}{' ' if _BARE_TAG.fullmatch(spelled) else ''}}}")
        raise ValueError(f"the node at {line}:{col} is a {type(node).__name__}, not a marker mapping")

    def append_pair_edit(self, mapping: yaml.MappingNode, key: str, spelled: str) -> Edit:
        """The edit adding ``key: <spelled>`` as the LAST pair of ``mapping``: inside the braces of a one-line flow
        mapping, else on a line of its own after the last line of content of the last pair (the comment lines below it
        belong to what follows), at the column of its keys."""
        where = f"{mapping.start_mark.line + 1}:{mapping.start_mark.column + 1}"
        if mapping.flow_style:
            if mapping.start_mark.line != mapping.end_mark.line:
                raise ValueError(f"the flow mapping at {where} spans several lines — spell it in block form")
            close = mapping.end_mark.index - 1
            if self.text[close] != "}":
                raise ValueError(f"the flow mapping at {where} does not end in '}}'")
            insertion = f"{key}: {spelled}" if not mapping.value else f", {key}: {spelled}"
            return (close, close, insertion + (" " if _BARE_TAG.fullmatch(spelled) else ""))
        indent = " " * mapping.value[0][0].start_mark.column
        at = self._after_line(_last_content_line(mapping.value[-1][1]))
        return (at, at, f"{self._lead(at)}{indent}{key}: {spelled}\n")

    def _after_line(self, line: int) -> int:
        """The index where the 0-based line after ``line`` starts (the end of the text past the last line)."""
        return self.line_start(line + 1)

    def _lead(self, at: int) -> str:
        """The line end a text inserted at ``at`` needs first: one when ``at`` is the end of a last line that has
        none."""
        return "" if at == 0 or self.text[at - 1] == "\n" else "\n"

    def set_entry_edits(self, line: int, col: int, mapping_key: str, entry: str, spelled: str) -> List[Edit]:
        """The edits setting ``entry: <spelled>`` in the mapping the marker at ``line:col`` holds under ``mapping_key``
        (a root's ``delivered:``): replaced when the entry is spelled, else appended as the mapping's last entry; a
        mapping the marker does not spell yet is ADDED as its last pair, in the marker's own form — a block
        ``delivered:`` under a block marker, ``delivered: {entry: …}`` inside a one-line one."""
        marker = self.node_at(line, col)
        if isinstance(marker, yaml.MappingNode):
            found = self.pair(marker, mapping_key)
            if found is not None:
                key_node, value = found
                if isinstance(value, yaml.MappingNode):
                    entry_found = self.pair(value, entry)
                    if entry_found is not None:
                        return [self.replace_value_edit(*entry_found, spelled)]
                    if value.flow_style or value.value:
                        return [self.append_pair_edit(value, entry, spelled)]
                if isinstance(value, yaml.ScalarNode) and value.tag == _NULL_TAG and value.value == "":
                    if marker.flow_style:
                        return [self.replace_value_edit(key_node, value, f"{{{entry}: {spelled}}}")]
                    at = self._after_line(int(key_node.start_mark.line))
                    return [(at, at, f"{' ' * (key_node.start_mark.column + 2)}{entry}: {spelled}\n")]
                raise ValueError(
                    f"{line}:{col}: {mapping_key} holds a {type(value).__name__} — it must be a mapping to take "
                    f"{entry!r}"
                )
            if not marker.flow_style:
                indent = " " * marker.value[0][0].start_mark.column
                at = self._after_line(_last_content_line(marker.value[-1][1]))
                return [(at, at, f"{self._lead(at)}{indent}{mapping_key}:\n{indent}  {entry}: {spelled}\n")]
        gap = " " if _BARE_TAG.fullmatch(spelled) else ""
        return [self._insert_pair_edit(marker, line, col, mapping_key, f"{{{entry}: {spelled}{gap}}}")]

    def cut_pair_edit(self, mapping: yaml.MappingNode, key: str) -> Edit:
        """The edit taking the pair ``key`` out of ``mapping``: in block form its key line through the last line of
        content of its value (the comment lines below it belong to what follows), in a one-line flow mapping its text
        and one separating comma (:meth:`drop_pair_edit`)."""
        if mapping.flow_style:
            return self.drop_pair_edit(mapping, key)
        found = self.pair(mapping, key)
        assert found is not None
        key_node, value = found
        return (self.line_start(key_node.start_mark.line), self._after_line(_last_content_line(value)), "")

    def cut_entry_edit(self, line: int, col: int, mapping_key: str, entry: str) -> Edit:
        """The edit taking ``entry`` out of the mapping the marker at ``line:col`` holds under ``mapping_key`` — the
        whole ``mapping_key`` pair when ``entry`` was its only entry (no empty ``delivered: {}`` is left behind)."""
        marker = self.node_at(line, col)
        found = self.pair(marker, mapping_key) if isinstance(marker, yaml.MappingNode) else None
        if found is None or not isinstance(found[1], yaml.MappingNode) or self.pair(found[1], entry) is None:
            raise ValueError(f"{line}:{col}: the marker spells no {mapping_key}.{entry}")
        assert isinstance(marker, yaml.MappingNode)
        if len(found[1].value) == 1:
            return self.cut_pair_edit(marker, mapping_key)
        return self.cut_pair_edit(found[1], entry)

    def top_key_line(self, key: str, *, last: bool = False) -> int:
        """The 0-based line a new top-level key goes on to stand directly ABOVE the top-level key ``key`` — above the
        comment lines written at the left edge directly over it, which are about that key (the first key's are the
        file's own, and stay above everything). ``last``: above the LAST of several ``key`` (``include:`` may be
        written more than once, each pasted where it stands)."""
        root = self.root
        assert isinstance(root, yaml.MappingNode)
        keys = [node for node, _value in root.value]
        places = [index for index, node in enumerate(keys) if isinstance(node, yaml.ScalarNode) and node.value == key]
        found = places[-1] if last else places[0]
        line = int(keys[found].start_mark.line)
        if found == 0:
            return line
        lines = self.text.splitlines()
        while line > 0 and lines[line - 1].startswith("#"):
            line -= 1
        return line

    def hoist_edits(
        self, mapping: yaml.MappingNode, slot: str, new_key: str, above: int, *, keep_slot: bool
    ) -> List[Edit]:
        """The edits MOVING what ``mapping`` holds under ``slot`` (a card written inside another card's slot) out to a
        top-level key ``new_key`` inserted at the 0-based line ``above`` — its text kept whole, the lines after its
        first dedented by the slot's column, so the card's own settings and comments come along. The slot then reads
        ``!ref:<new_key>`` (``keep_slot``, a wire stays between them) or is taken out (the wire is removed, both cards
        stay)."""
        found = self.pair(mapping, slot)
        assert found is not None
        key_node, value = found
        if value.start_mark.line == value.end_mark.line:
            stop = int(value.end_mark.index)
        else:
            stop = self._after_line(_last_content_line(value))
            stop -= 1 if self.text[stop - 1 : stop] == "\n" else 0
        first, newline, rest = self.text[value.start_mark.index : stop].partition("\n")
        moved = f"{new_key}: {first}" + (f"\n{dedent(rest, int(key_node.start_mark.column))}" if newline else "") + "\n"
        at = self.line_start(above)
        edits: List[Edit] = [(at, at, moved)]
        if keep_slot:
            edits.append(self.replace_value_edit(key_node, value, f"!ref:{new_key}"))
        else:
            edits.append(self.cut_pair_edit(mapping, slot))
        return edits

    def remove_pair_edit(self, key: yaml.ScalarNode, value: yaml.Node) -> Edit:
        """The edit removing a mapping pair's lines (its key line through the end of its value)."""
        return (self.line_start(key.start_mark.line), self.line_start(self.pair_stop_line(key, value)), "")

    def drop_pair_edit(self, mapping: yaml.MappingNode, key: str) -> Edit:
        """The edit removing the pair ``key`` of ``mapping``, in either spelling: its lines in block form, its
        text and ONE separating comma in a one-line flow mapping (``{op: x, from: a}`` → ``{op: x}``)."""
        index = next(i for i, (k, _v) in enumerate(mapping.value) if isinstance(k, yaml.ScalarNode) and k.value == key)
        key_node, value = mapping.value[index]
        if not mapping.flow_style:
            return self.remove_pair_edit(key_node, value)
        if index > 0:
            return (mapping.value[index - 1][1].end_mark.index, value.end_mark.index, "")
        if len(mapping.value) > 1:
            return (key_node.start_mark.index, mapping.value[1][0].start_mark.index, "")
        return (key_node.start_mark.index, value.end_mark.index, "")

    def insert_lines_edit(self, line: int, lines: Sequence[str]) -> Edit:
        """The edit inserting ``lines`` (no newlines) BEFORE 0-based ``line``."""
        at = self.line_start(line)
        return (at, at, "".join(f"{piece}\n" for piece in lines))

    @staticmethod
    def replace_scalar_edit(node: yaml.ScalarNode, replacement: str) -> Edit:
        return (node.start_mark.index, node.end_mark.index, replacement)

    def rename_edits(self, old: str, new: str, *, flow_key: Optional[str] = "flow") -> List[Edit]:
        """Every edit that renames the node ``old`` to ``new`` across the text.

        The key itself (a step under ``flow:``, or a top-level key), every ``from:`` /
        ``merge_from:`` that names it, the step half of every ``bind:`` reference
        (``old.attr`` / ``old[key]`` / ``old``), the root ``outputs:``, every ``!ref:old`` and
        ``!ref:old.<key>`` tag, every ``${old.<key>}`` inside a value, and every ``_ref_: old`` value. A slot KEY
        that happens to equal the name (a ``delivered: {stream: !ref:stream}`` entry) is a parameter name, not a
        node, and stays.
        ``flow_key=None`` is a text whose ROOT is the steps mapping (a steps file, a clipboard).
        The step references inside a subgraph's ``steps:`` name ITS steps and are never followed (the
        module docstring); a ``!ref:`` there names a top-level key like any other and is.
        """
        edits: List[Edit] = []
        root = self.root
        if not isinstance(root, yaml.MappingNode):
            return edits
        for container in (self.path(flow_key) if flow_key is not None else None, root):
            if isinstance(container, yaml.MappingNode):
                found = self.pair(container, old)
                if found is not None:
                    edits.append(self.replace_scalar_edit(found[0], new))
        outputs = self.pair(root, _OUTPUTS_KEY)
        if outputs is not None and isinstance(outputs[1], yaml.ScalarNode) and outputs[1].value == old:
            edits.append(self.replace_scalar_edit(outputs[1], new))
        ref_tag = f"!ref:{old}"
        interpolation = f"${{{old}."
        for node in _walk(root):
            start = node.start_mark.index
            dotted = str(node.tag).startswith(f"{ref_tag}.")  # a key of a values card: !ref:old.key
            if (node.tag == ref_tag or dotted) and self.text[start : start + len(ref_tag)] == ref_tag:
                edits.append((start, start + len(ref_tag), f"!ref:{new}"))
            if isinstance(node, yaml.ScalarNode) and not str(node.tag).startswith("!") and interpolation in node.value:
                spelled = self.text[start : node.end_mark.index]  # ${old.key} inside a value, as the text spells it
                at = spelled.find(interpolation)
                while at >= 0:
                    edits.append((start + at + 2, start + at + 2 + len(old), new))
                    at = spelled.find(interpolation, at + 1)
            if not isinstance(node, yaml.MappingNode):
                continue
            for key_node, value in node.value:
                if isinstance(key_node, yaml.ScalarNode) and key_node.value == _REF_KEY:
                    edits.extend(self.replace_scalar_edit(s, new) for s in _scalars_of(value) if s.value == old)
        edits.extend(self._step_reference_edits(_walk(root, scoped=True), old, new))
        edits.extend(self._contract_name_edits(root, old, new))
        return _dedupe(edits)

    def _contract_name_edits(self, root: yaml.Node, old: str, new: str) -> List[Edit]:
        """The names of a contract's two blocks that say ``old``: what ``gives`` is read from, the parameters ``takes``
        names of it (``old.level``) and the key a dataset's folder is put in. A record entry's ``from:`` names a key of
        the record, never an object, and stays."""
        takes, gives = contract_block(root, "takes"), contract_block(root, "gives")
        named: List[Optional[yaml.Node]] = []
        if gives is not None:
            named.append(_within(gives, "dataset", "from"))
            for slot in _GIVEN_SLOTS:
                named += [_within(gives, slot), _within(gives, slot, "from")]
        if takes is not None:
            several, methods = _within(takes, "datasets"), _within(takes, "methods")
            named += [_within(takes, "dataset", "to"), _within(takes, "model")]
            named += [_within(one, "to") for _key, one in several.value] if _is_map(several) else []
            for _key, method in methods.value if _is_map(methods) else ():
                named += [_within(method, "pick"), *_items_of(_within(method, "parameters"))]
            named += _items_of(_within(takes, "parameters"))
        edits: List[Edit] = []
        for node in named:
            if isinstance(node, yaml.ScalarNode) and (node.value == old or node.value.startswith(f"{old}.")):
                edits.append(self.replace_scalar_edit(node, spell(new + node.value[len(old) :])))
        return edits

    def rename(self, old: str, new: str, *, flow_key: str = "flow") -> str:
        return self.apply(self.rename_edits(old, new, flow_key=flow_key))

    def reference_edits(
        self, steps: yaml.MappingNode, old: str, new: str, *, only: Optional[Collection[str]] = None
    ) -> List[Edit]:
        """Every edit re-pointing a reference to the step ``old`` of ONE steps mapping at ``new``: the
        ``from:`` / ``merge_from:`` values and the step half of the ``bind:`` references of its steps
        (only the steps named in ``only``, when given) — never inside a nested subgraph's ``steps:``."""
        nodes: List[yaml.Node] = []
        for key_node, value in steps.value:
            if isinstance(key_node, yaml.ScalarNode) and (only is None or key_node.value in only):
                nodes.extend(_walk(value, scoped=True))
        return _dedupe(self._step_reference_edits(nodes, old, new))

    def step_rename_edits(self, steps: yaml.MappingNode, old: str, new: str) -> List[Edit]:
        """Every edit renaming the step ``old`` of ONE steps mapping (a subgraph's ``steps:``, a steps file):
        its key and every reference to it among that mapping's steps (:meth:`reference_edits`)."""
        edits: List[Edit] = []
        found = self.pair(steps, old)
        if found is not None:
            edits.append(self.replace_scalar_edit(found[0], new))
        return _dedupe(edits + self.reference_edits(steps, old, new))

    def _step_reference_edits(self, nodes: Sequence[yaml.Node], old: str, new: str) -> List[Edit]:
        """The ``from:`` / ``merge_from:`` / ``bind:`` values among ``nodes`` that name the step ``old``."""
        edits: List[Edit] = []
        for node in nodes:
            if not isinstance(node, yaml.MappingNode):
                continue
            for key_node, value in node.value:
                if not isinstance(key_node, yaml.ScalarNode):
                    continue
                if key_node.value in _FROM_KEYS:
                    edits.extend(self.replace_scalar_edit(s, new) for s in _scalars_of(value) if s.value == old)
                elif key_node.value == _BIND_KEY and isinstance(value, yaml.MappingNode):
                    for _param, ref in value.value:
                        if isinstance(ref, yaml.ScalarNode) and _bind_step(ref.value) == old:
                            edits.append(self.replace_scalar_edit(ref, new + ref.value[len(old) :]))
        return edits


#: The tag PyYAML's resolver gives a plain empty value (``key:`` with nothing after it).
_NULL_TAG = "tag:yaml.org,2002:null"
#: A tag written with no value after it — ``!ref:source`` — which needs a space before a flow collection's ``,``/``}``.
_BARE_TAG = re.compile(r"![^\s{}\[\],]*")


def _last_content_line(node: yaml.Node) -> int:
    """The 0-based line of the last character a value's own content occupies. A BLOCK collection's end mark is the
    NEXT token's position — past the blank and comment lines between — so the walk goes down to its last child; a
    scalar or a flow collection ends on its own last line (a block scalar's end mark sits at the start of the line
    after it)."""
    while isinstance(node, (yaml.MappingNode, yaml.SequenceNode)) and not node.flow_style and node.value:
        node = node.value[-1][1] if isinstance(node, yaml.MappingNode) else node.value[-1]
    end = node.end_mark
    return int(end.line) if end.column > 0 else int(end.line) - 1


def dedent(block: str, by: int) -> str:
    """``block`` with up to ``by`` leading spaces taken off every line — a line indented less (a comment
    written further left) loses what it has, so the relative indentation of the rest is kept."""
    out: List[str] = []
    for line in block.splitlines(keepends=True):
        spaces = len(line) - len(line.lstrip(" "))
        out.append(line[min(spaces, by) :])
    return "".join(out)


def indent_lines(block: str, prefix: str) -> List[str]:
    """``block``'s lines (no line ends) with ``prefix`` in front of each — a blank line stays empty."""
    return [prefix + line if line.strip() else "" for line in block.splitlines()]


def _bind_step(ref: str) -> str:
    """The step half of a ``bind:`` reference — ``step``, ``step.attr`` or ``step[key]``."""
    if ref.endswith("]") and "[" in ref:
        head = ref[: ref.index("[")]
        if "." not in head:
            return head
    return ref.partition(".")[0]


def _scalars_of(node: yaml.Node) -> List[yaml.ScalarNode]:
    if isinstance(node, yaml.ScalarNode):
        return [node]
    if isinstance(node, yaml.SequenceNode):
        return [item for item in node.value if isinstance(item, yaml.ScalarNode)]
    return []


def _walk(node: yaml.Node, *, scoped: bool = False) -> List[yaml.Node]:
    """Every node of the tree, parents before children, in document order — with ``scoped``, never the
    ``steps:`` value of a subgraph marker (a flow of its own; the module docstring), nor a contract's two blocks (a
    ``from:`` there names an object or a record's entry, never a step)."""
    out: List[yaml.Node] = [node]
    if isinstance(node, yaml.MappingNode):
        inner_flow = scoped and is_subgraph_marker(node)
        contract = scoped and is_contract_marker(node)
        for key, value in node.value:
            out.extend(_walk(key, scoped=scoped))
            if inner_flow and isinstance(key, yaml.ScalarNode) and key.value == _STEPS_KEY:
                continue
            if contract and isinstance(key, yaml.ScalarNode) and key.value in _SIDES:
                continue
            out.extend(_walk(value, scoped=scoped))
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            out.extend(_walk(item, scoped=scoped))
    return out


def _is_map(node: Optional[yaml.Node]) -> TypeGuard[yaml.MappingNode]:
    return isinstance(node, yaml.MappingNode)


def _items_of(node: Optional[yaml.Node]) -> List[yaml.Node]:
    return list(node.value) if isinstance(node, yaml.SequenceNode) else []


def _dedupe(edits: List[Edit]) -> List[Edit]:
    seen: set[Tuple[int, int]] = set()
    unique: List[Edit] = []
    for edit in edits:
        if (edit[0], edit[1]) not in seen:
            seen.add((edit[0], edit[1]))
            unique.append(edit)
    return unique
