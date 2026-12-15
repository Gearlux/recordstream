"""The two cards of a contract written as ``takes`` / ``gives`` (``docs/architecture.md`` §81): what each one lists,
and the text edits a wire drawn into the ``gives`` card is saved as.

A card lists SOCKETS — what a wire leaves or enters — under section titles (``dataset · train, val``, ``record``,
``boxes``), and ROWS, lines no wire ends at: a parameter a person sets in the app, the metrics a training reports.
:mod:`recordstream.flow.document` draws them and wires them; this module knows the blocks and the text, no graph.
"""

from typing import List, NamedTuple, Optional, Tuple

import yaml

from recordstream.flow.yamltext import Edit, YamlText, contract_block, spell
from recordstream.matching import ANY_TYPE
from recordstream.ops.contract import ContractError
from recordstream.sides import GIVEN_DATASET, TAKEN_DATASET, Entries, Given, Taken

#: The sections of the two cards. A dataset's, a method's and the parameters' are worked out from the block.
DATASET, RECORD, SELECTION, VALUES = "dataset", "record", "selection", "values"
PLOT, LABEL, BOXES, MODEL, METRICS = "plot", "label", "boxes", "model", "metrics"
#: ``{slot: its section}`` of what a graph gives from an object of its own, beside its dataset.
SLOT_SECTIONS = {"sink": "sink", "classes": "class names", "view": "view"}


class Line(NamedTuple):
    """One socket of a card, as the blocks declare it.

    Args:
        name: The socket's name, one of its kind on the card.
        kind: The declared type: an item type, a graph slot kind, ``*``.
        section: The title it stands under.
        entry: The record entry it is, blank for what is none (a dataset, a sink, an axis of the selection).
        optional: Whether the app, or the record, can do without it.
        read_from: What ``gives`` says it is read from: an object's name, or the key of a record entry.
        fills: The names it fills: the two parameters of an axis, the key a dataset's folder is put in.
    """

    name: str
    kind: str
    section: str
    entry: str = ""
    optional: bool = False
    read_from: str = ""
    fills: Tuple[str, ...] = ()


def _entry_lines(entries: Entries, section: str, under: str = "") -> List[Line]:
    """The entries of a record; with ``under`` (one of several datasets) each is named ``<under>.<entry>`` and is no
    entry of the record the steps read — which dataset they read is the app's to say."""
    return [
        Line(
            f"{under}.{entry}" if under else entry,
            kind,
            section,
            "" if under else entry,
            entry in entries.optional,
            entries.read_from.get(entry, ""),
        )
        for entry, kind in entries.types.items()
    ]


def _named_apart(lines: List[Line]) -> List[Line]:
    """The lines with every name once: a second one of a name is called by its section too (``label: psd``)."""
    found: List[Line] = []
    for line in lines:
        taken = {one.name for one in found}
        found.append(line._replace(name=f"{line.section}: {line.name}") if line.name in taken else line)
    return found


def taken_lines(taken: Taken) -> List[Line]:
    """The sockets of the ``takes`` card: each dataset with its records' entries, the open record's, the other values,
    and the axes of the selection."""
    lines: List[Line] = []
    several = len(taken.datasets) > 1 or TAKEN_DATASET not in taken.datasets
    for slot, dataset in taken.datasets.items():
        title = f"{DATASET} {slot}" if several else DATASET
        section = " · ".join([title, ", ".join(dataset.parts)]) if dataset.parts else title
        name = dataset.to or slot
        lines.append(Line(name, "str" if dataset.to else "Stream", section, fills=(dataset.to,) * bool(dataset.to)))
        lines += _entry_lines(dataset.record, section, slot if several else "")
    lines += _entry_lines(taken.record, RECORD)
    lines += [Line(name, kind, VALUES) for name, kind in taken.values.items()]
    if taken.selection is not None:
        lines += [Line(word, "number", SELECTION, fills=pair) for word, pair in taken.selection.axes.items()]
    return _named_apart(lines)


def given_lines(given: Given) -> List[Line]:
    """The sockets of the ``gives`` card: the dataset with its records' entries — or the one record's, its plots, its
    label and its boxes — then the sink, the class names and the view."""
    lines: List[Line] = []
    if given.dataset is not None:
        lines.append(Line(GIVEN_DATASET, "Stream", DATASET, read_from=given.dataset))
    for line in _entry_lines(given.record, DATASET if given.dataset is not None else RECORD):
        lines.append(line._replace(section=PLOT) if line.name in given.plots else line)
    lines += [Line(plot, ANY_TYPE, PLOT, plot) for plot in given.plots if plot not in given.record.types]
    if given.label:
        lines.append(Line(given.label, ANY_TYPE, LABEL, given.label.split(".", 1)[0]))
    lines += _entry_lines(given.boxes, BOXES)
    for slot, one in given.slots.items():
        lines.append(Line(slot, one.kind, SLOT_SECTIONS[slot], optional=one.optional, read_from=one.read_from))
    return _named_apart(lines)


# ------------------------------------------------------------------------------------ the text of a wire


def _gives(text: YamlText) -> yaml.MappingNode:
    block = contract_block(text.root, "gives")
    if block is None:  # pragma: no cover - the card was drawn from it
        raise ContractError("the graph's contract has no gives block")
    return block


def _pair(mapping: yaml.MappingNode, key: str) -> Tuple[yaml.ScalarNode, yaml.Node]:
    found = YamlText.pair(mapping, key)
    if found is None:
        raise ContractError(f"the contract's gives block says no {key}")
    return found


def _inner(mapping: yaml.MappingNode, key: str) -> yaml.MappingNode:
    value = _pair(mapping, key)[1]
    if not isinstance(value, yaml.MappingNode):  # pragma: no cover - read_given refused it
        raise ContractError(f"{key} is no block of names")
    return value


def _set(text: YamlText, mapping: yaml.MappingNode, key: str, spelled: str) -> Edit:
    """``key: <spelled>`` in ``mapping``, above its other keys where it is new: ``from`` reads before ``record``."""
    found = YamlText.pair(mapping, key)
    if found is not None:
        return text.replace_value_edit(*found, spelled)
    if mapping.flow_style and not mapping.value:
        return text.append_pair_edit(mapping, key, spelled)
    first = mapping.value[0][0]
    at = int(first.start_mark.index)
    if mapping.flow_style:
        return (at, at, f"{key}: {spelled}, ")
    return (at, at, f"{key}: {spelled}\n{' ' * int(first.start_mark.column)}")


def wire_edits(text: YamlText, socket: str, name: str) -> List[Edit]:
    """The edits reading the ``gives`` card's ``socket`` (its dataset, its sink, …) from the object ``name``."""
    gives = _gives(text)
    if socket == GIVEN_DATASET:
        return [_set(text, _inner(gives, DATASET), "from", spell(name))]
    key, value = _pair(gives, socket)
    if isinstance(value, yaml.MappingNode):
        return [_set(text, value, "from", spell(name))]
    return [text.replace_value_edit(key, value, spell(name))]


def unwire_edits(text: YamlText, socket: str) -> List[Edit]:
    """The edits after which ``socket`` is read from nothing: the dataset loses its ``from``, a slot its name."""
    gives = _gives(text)
    key, value = _pair(gives, DATASET if socket == GIVEN_DATASET else socket)
    if not isinstance(value, yaml.MappingNode):
        return [(int(value.start_mark.index), int(value.end_mark.index), "")]
    if YamlText.pair(value, "from") is None:
        return []
    if len(value.value) == 1:
        return [text.replace_value_edit(key, value, "{}" if socket == GIVEN_DATASET else "")]
    return [text.cut_pair_edit(value, "from")]


def entry_edits(text: YamlText, entry: str, key: Optional[str]) -> List[Edit]:
    """The edits reading the given dataset's ``entry`` from the record key ``key``: ``{type: Label, from: class}`` — or,
    with ``None`` or the entry's own name, its plain type."""
    record = _inner(_inner(_gives(text), DATASET), RECORD)
    key_node, value = _pair(record, entry)
    typed = YamlText.pair(value, "type") if isinstance(value, yaml.MappingNode) else (None, value)
    kind = typed[1].value if typed is not None and isinstance(typed[1], yaml.ScalarNode) else "Any"
    spelled = spell(kind) if key is None or key == entry else spell({"type": kind, "from": key})
    return [text.replace_value_edit(key_node, value, spelled)]


__all__ = ["Line", "entry_edits", "given_lines", "taken_lines", "unwire_edits", "wire_edits"]
