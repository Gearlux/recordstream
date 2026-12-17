//! A graph's cards, wires and list members — `flow/document.py`'s `Graph.add_node`,
//! `add_wire`, `remove_wires` and the op-list members `add_step` / `remove_step` add and take
//! out: each a text patch where it belongs, checked as every edit is (`document::check`) and
//! written only when the candidate gains no problem.
//!
//! A card is a top-level key `<key>: !class:<Class> {…}`, its key the class name in snake case.
//! A wire is spelled in the document's own words: `<slot>: !ref:<card>` on the card it enters, or
//! the card's name in what the graph's contract gives (`dataset: {from: stream}`); after the edit the
//! model must draw exactly that wire. A member of an op list (`stream.ops[1]`) is written in the list's own
//! style, and the members after it take the next places.
//!
//! A wire from a card written inside another card's slot first moves that card out to a
//! top-level key named after its class, directly above the key it was written under; removing
//! such a wire moves it out too, and drops the slot.
//!
//! A wire into a record entry of the contract is `<entry>: {type: …, from: <key>}`, the key the
//! card writes into the stream the contract gives.
//!
//! Not here: a card added with a wire or into a runnable's slot.

use std::path::{Path, PathBuf};

use confluid::global_registry;

use crate::document::{
    check, composed, find, is_contract, node_loc, refuse_locked, spell_mapping, stem, steps_of,
    written, TOP_LEVEL_NOT_NODES,
};
use crate::error::{repr, repr_list, Error};
use crate::model::{accepted_types, choose_output, derive, kind_of, meets, unwired, Model};
use crate::session::read_text;
use crate::settings::is_include_key;
use crate::side_cards::{entry_edits, unwire_edits, wire_edits};
use crate::value::Value;
use crate::yamltext::{
    apply, cut_entry_edit, cut_pair_edit, dash_line, drop_item_edit, first_line, flow_style,
    hoist_edits, insert_lines_edit, line_of, line_start, located, pair_stop_line, set_marker_edit,
    top_key_line, Edit, Node, Yaml,
};

/// `WIRE_CHANGES_ORDER`.
const WIRE_CHANGES_ORDER: &str =
    "This wire would change the order of the steps — the editor can't save that yet.";
/// `WIRE_IN_A_FLOW`.
const WIRE_IN_A_FLOW: &str = "The editor can't save wires in this kind of graph yet.";
/// `WIRE_NOT_YET`.
const WIRE_NOT_YET: &str = "The editor can't save this wire yet.";
/// `WIRE_INSIDE_A_SUBGRAPH`.
const WIRE_INSIDE_A_SUBGRAPH: &str = "The editor can't save wires inside a subgraph yet.";
/// `WIRE_ONE_OBJECT`.
const WIRE_ONE_OBJECT: &str = "The editor can't save wires in this graph yet: the whole file is \
                               one object, with no top-level name a wire can point at.";
/// `WIRE_FROM_THE_HOST`.
const WIRE_FROM_THE_HOST: &str =
    "The host fills this when it runs the graph — it isn't a wire you can remove.";
/// `CARD_ONE_OBJECT`.
const CARD_ONE_OBJECT: &str = "The editor can't add a card to this graph yet: the whole file is \
                               one object, with no top-level name a card can take.";
/// The op lists of a node (`OP_LISTS`): the slots that take a list of ops.
const OP_LISTS: [&str; 2] = ["ops", "transforms"];
/// The type of a record wire.
const RECORD: &str = "Record";

/// The kind a registered class declares by its confluid category or role, `None` when it
/// declares none (`_declared_kind`).
pub(crate) fn declared_kind_of(class_path: &str) -> Result<Option<&'static str>, Error> {
    let entry = global_registry()
        .get_entry(class_path, None, None)
        .ok()
        .flatten()
        .ok_or_else(|| Error::Value(format!("cannot resolve the class {}", repr(class_path))))?;
    let (inside, outside) = (kind_of(&entry.marks, true), kind_of(&entry.marks, false));
    Ok((inside == outside).then_some(inside))
}

/// The kind `class_path` declares, `None` when it declares none or does not resolve.
pub(crate) fn declared_kind(class_path: &str) -> Option<&'static str> {
    declared_kind_of(class_path).ok().flatten()
}

/// The article a node kind takes in a sentence (`_a`): `an engine`, `a value`.
fn article(kind: &str) -> &'static str {
    if kind.starts_with(['a', 'e', 'i', 'o', 'u']) {
        "an"
    } else {
        "a"
    }
}

/// A step name made from any text (`_step_name_of`): every other character becomes `_`, and one
/// that could not start a name gets a `_` in front.
fn step_name_of(text: &str) -> String {
    let mut name: String = text
        .chars()
        .map(|ch| {
            if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if name.is_empty() {
        name.push('_');
    }
    let starts = name
        .chars()
        .next()
        .is_some_and(|ch| ch.is_ascii_alphabetic() || ch == '_');
    if starts && name != "include" {
        name
    } else {
        format!("_{name}")
    }
}

/// `recordstream.ops.image.ConvertMode` → `convert_mode` (`_snake`): the key a card of the class
/// takes.
fn snake(class_path: &str) -> String {
    let last: Vec<char> = class_path
        .rsplit('.')
        .next()
        .unwrap_or(class_path)
        .chars()
        .collect();
    let mut out = String::new();
    for (at, &ch) in last.iter().enumerate() {
        if at > 0 {
            let before = last[at - 1];
            let next_lower = last.get(at + 1).is_some_and(char::is_ascii_lowercase);
            if (before.is_ascii_lowercase() || before.is_ascii_digit()) && ch.is_ascii_uppercase()
                || before.is_ascii_uppercase() && ch.is_ascii_uppercase() && next_lower
            {
                out.push('_');
            }
        }
        out.push(ch);
    }
    step_name_of(&out.to_lowercase())
}

/// The key a card of `class_path` takes (`_free_key`): its class in snake case, else the first
/// free `_2`, `_3` …. Taken is a top-level key, a loader word, a node, and a constructor
/// parameter of any card — confluid hands a top-level key to every parameter of that name.
fn free_key(class_path: &str, root: Option<&Node>, model: Option<&Model>) -> String {
    let mut taken: Vec<String> = root
        .and_then(Node::pairs)
        .unwrap_or_default()
        .iter()
        .filter_map(|(key, _)| key.scalar().map(str::to_owned))
        .collect();
    taken.extend(TOP_LEVEL_NOT_NODES.iter().map(|word| (*word).to_owned()));
    for node in model
        .map(|model| model.nodes.as_slice())
        .unwrap_or_default()
    {
        taken.push(node.name.clone());
        if let Ok(Some(entry)) = global_registry().get_entry(&node.class_path, None, None) {
            taken.extend(entry.slots.iter().map(|slot| slot.name.to_owned()));
        }
    }
    let wanted = snake(class_path);
    if !taken.contains(&wanted) {
        return wanted;
    }
    (2..)
        .map(|index| format!("{wanted}_{index}"))
        .find(|name| !taken.contains(name))
        .expect("some suffix is free")
}

/// The text's tree, refused as `add_node` refuses a text that does not parse (`_card_root`).
fn card_root(graph: &Path, text: &str) -> Result<Option<Node>, Error> {
    crate::yamltext::compose(text).map_err(|_| {
        let place = saphyr_parser::Parser::new_from_str(text)
            .find_map(|event| event.err())
            .map(|error| {
                let marker = error.marker();
                format!(":{}:{}", marker.line(), marker.col() + 1)
            })
            .unwrap_or_default();
        Error::Value(format!(
            "{}{place}: the text does not parse — fix it, then add the card",
            crate::graph::absolute(graph)
                .map(|path| path.display().to_string())
                .unwrap_or_default()
        ))
    })
}

/// Whether the whole document is one object — no top-level name a card or a wire can take.
fn one_object(root: &Node) -> bool {
    root.pairs().is_none() || root.tag.is_some() || root.get("_target_").is_some()
}

/// Add `class_path` — a class that is not an op — as a card of its own and write it
/// (`Graph.add_node`): `<key>: !class:<class_path> {params}`, directly above the graph's
/// contract and the comment lines over it, else above a last `include:` line (the one naming
/// the settings file), else at the end. Answers the key and the files
/// written.
pub(crate) fn add_node(
    graph: &Path,
    class_path: &str,
    params: &[(&str, Value)],
) -> Result<(String, Vec<PathBuf>), Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let model = derive(graph, Some(&text)).ok();
    let kind = declared_kind_of(class_path)?.unwrap_or("value");
    if kind == "op" {
        return Err(Error::Value(format!(
            "{} is an op — the editor adds it after a step or to an op list, never as a card of \
             its own.",
            class_path.rsplit('.').next().unwrap_or(class_path)
        )));
    }
    let root = card_root(graph, &text)?;
    if let Some(root) = &root {
        if one_object(root) {
            return Err(Error::Value(CARD_ONE_OBJECT.to_owned()));
        }
        if root.get("flow").is_some() {
            return Err(Error::Value(format!(
                "The editor can't add {} {kind} card to a flow graph yet — pick an op.",
                article(kind)
            )));
        }
    }
    let name = free_key(class_path, root.as_ref(), model.as_ref());
    let line = format!("{name}: !class:{class_path} {}", spell_mapping(params)?);
    let above = root.as_ref().and_then(|root| {
        let pairs = root.pairs()?;
        match pairs.iter().find(|(_, value)| is_contract(value)) {
            Some((key, _)) => top_key_line(&text, root, key.scalar()?, false),
            // above the line naming the settings file, which stays last so each setting wins
            None => match pairs.last() {
                Some((key, _)) if key.scalar().is_some_and(is_include_key) => {
                    top_key_line(&text, root, key.scalar()?, true)
                }
                _ => None,
            },
        }
    });
    let edit = match above {
        Some(line_at) => insert_lines_edit(&text, line_at, &[line]),
        None => {
            let lead = if !text.is_empty() && !text.ends_with('\n') {
                "\n"
            } else {
                ""
            };
            (text.len(), text.len(), format!("{lead}{line}\n"))
        }
    };
    let patched = apply(&text, &[edit]);
    check(
        graph,
        Some(&patched),
        None,
        &format!("add {class_path} as {name}"),
        "",
        &[],
    )?;
    Ok((name, written(graph, &patched)?.into_iter().collect()))
}

/// The top-level key a node name starts with (`_head`): `stream` for `stream.ops[1]`.
fn head(name: &str) -> &str {
    name.split(['.', '[', '/']).next().unwrap_or(name)
}

/// The node `name` of the model, refused naming the nodes there are (`Model.node`).
fn model_node<'a>(model: &'a Model, name: &str) -> Result<&'a crate::model::ModelNode, Error> {
    model.node(name).ok_or_else(|| {
        Error::Key(format!(
            "no node {} (the nodes are: {})",
            repr(name),
            repr_list(model.names())
        ))
    })
}

/// Whether the model draws the wire with these four ends.
fn drawn(model: &Model, ends: (&str, &str, &str, &str)) -> bool {
    model.wires.iter().any(|wire| {
        (
            wire.source.as_str(),
            wire.source_socket.as_str(),
            wire.target.as_str(),
            wire.target_socket.as_str(),
        ) == ends
    })
}

/// Refuse a wire between `names` the editor has no spelling for by where they are
/// (`_refuse_wire_place`): inside a subgraph, in a document that is one object, in a flow.
fn refuse_wire_place(text: &str, names: &[&str]) -> Result<(), Error> {
    if names.iter().any(|name| name.contains('/')) {
        return Err(Error::Value(WIRE_INSIDE_A_SUBGRAPH.to_owned()));
    }
    let Ok(root) = crate::yamltext::compose(text) else {
        return Err(Error::Value(WIRE_NOT_YET.to_owned()));
    };
    if root.as_ref().map_or(true, one_object) {
        return Err(Error::Value(WIRE_ONE_OBJECT.to_owned()));
    }
    let steps = steps_of(root.as_ref());
    if names.iter().any(|name| {
        steps
            .iter()
            .any(|(step, _)| step.scalar() == Some(head(name)))
    }) {
        return Err(Error::Value(WIRE_IN_A_FLOW.to_owned()));
    }
    Ok(())
}

/// The marker the node `name` is written as, in the tree `root` of the graph's text.
fn marker_of<'a>(root: Option<&'a Node>, graph: &Path, name: &str) -> Result<&'a Node, Error> {
    let found = find(root, &stem(graph), name)?;
    found
        .marker()
        .map(|(_, marker)| marker)
        .ok_or_else(|| Error::Value(WIRE_NOT_YET.to_owned()))
}

/// Save the wire `source.source_socket → target.target_socket` in the document's own spelling
/// and write it (`Graph.add_wire`): `<slot>: !ref:<source>` on the card it enters, or the source's
/// name in what the graph's contract gives (`dataset: {from: <source>}`). Answers the source's name and
/// the files written.
pub(crate) fn add_wire(
    graph: &Path,
    source: &str,
    source_socket: &str,
    target: &str,
    target_socket: &str,
) -> Result<(String, Vec<PathBuf>), Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let model = derive(graph, Some(&text))?;
    let (producer, taker) = (model_node(&model, source)?, model_node(&model, target)?);
    let output = producer.output(source_socket).ok_or_else(|| {
        let shown: Vec<&str> = producer.outputs.iter().map(|s| s.name.as_str()).collect();
        Error::Value(format!(
            "{source} has no output {} (its outputs are: {})",
            repr(source_socket),
            shown.join(", ")
        ))
    })?;
    let socket = taker.input(target_socket);
    if socket.is_none() && taker.param(target_socket).is_none() {
        let shown: Vec<&str> = taker
            .inputs
            .iter()
            .map(|s| s.name.as_str())
            .chain(
                taker
                    .params
                    .iter()
                    .filter(|param| taker.input(&param.name).is_none())
                    .map(|param| param.name.as_str()),
            )
            .collect();
        return Err(Error::Value(format!(
            "{target} has no input {} (its inputs are: {})",
            repr(target_socket),
            shown.join(", ")
        )));
    }
    refuse_wire_place(&text, &[source, target])?;
    if drawn(&model, (source, source_socket, target, target_socket)) {
        return Err(Error::Value(format!(
            "{source}.{source_socket} is already wired into {target}.{target_socket}."
        )));
    }
    if output.type_ == RECORD || socket.is_some_and(|socket| socket.type_ == RECORD) {
        return Err(Error::Value(WIRE_CHANGES_ORDER.to_owned()));
    }
    if let Some(slot) = target_socket
        .strip_suffix(']')
        .and_then(|open| open.rsplit_once('['))
        .filter(|(slot, at)| {
            !slot.is_empty() && !at.is_empty() && at.bytes().all(|b| b.is_ascii_digit())
        })
        .map(|(slot, _)| slot)
    {
        if OP_LISTS.contains(&slot) {
            return Err(Error::Value(WIRE_CHANGES_ORDER.to_owned()));
        }
        return Err(Error::Value(format!(
            "The editor can't save this wire yet: {target}.{target_socket} is a member of a list."
        )));
    }
    let accepted = accepted_types(taker, target_socket);
    if !accepted.iter().any(|type_| meets(&output.type_, type_)) {
        return Err(Error::Value(format!(
            "{source}.{source_socket} ({}) cannot be wired into {target}.{target_socket} ({}): the \
             types do not meet.",
            output.type_,
            accepted.join(" | ")
        )));
    }
    if let Some(socket) =
        socket.filter(|socket| taker.kind == "contract" && !socket.entry.is_empty())
    {
        return wire_record_entry(graph, &text, &model, source, output, target, &socket.name);
    }
    if !output.entry.is_empty() {
        return Err(Error::Value(format!(
            "The editor can't save this wire yet: {source}.{source_socket} is an entry of every \
             record, and only a record entry of the graph's root can take one."
        )));
    }
    if let Some(socket) = socket.filter(|socket| !socket.entry.is_empty()) {
        return Err(Error::Value(format!(
            "The editor can't save this wire yet: {target}.{target_socket} reads the record entry \
             '{}' from the record it is handed.",
            socket.entry
        )));
    }
    let under = target == source
        || [".", "/", "["]
            .iter()
            .any(|cut| target.starts_with(&format!("{source}{cut}")));
    if producer.kind == "host" || taker.kind == "host" || taker.loc.is_empty() || under {
        return Err(Error::Value(WIRE_NOT_YET.to_owned()));
    }
    if taker.kind == "contract" && socket.is_none() {
        return Err(Error::Value(WIRE_NOT_YET.to_owned()));
    }
    let root = composed(graph, &text)?;
    let top = root
        .as_ref()
        .and_then(Node::pairs)
        .unwrap_or_default()
        .iter()
        .any(|(key, _)| key.scalar() == Some(source));
    let moved = if top {
        None
    } else {
        Some(movable(&model, source)?)
    };
    let first = choose_output(producer, &accepted);
    if first.as_ref().map(|first| first.name.as_str()) != Some(source_socket) {
        let only = first.map_or_else(|| "none".to_owned(), |first| first.name);
        return Err(Error::Value(format!(
            "{source} has more than one output that fits {target}.{target_socket}; only {only} \
             can be wired into it."
        )));
    }
    // a card written inside a slot moves out first, to a key named after its class
    let mut edits: Vec<Edit> = Vec::new();
    let mut name = source.to_owned();
    if let Some((owner, slot)) = moved {
        name = free_key(&producer.class_path, root.as_ref(), Some(&model));
        edits = hoist(
            &text,
            root.as_ref(),
            graph,
            owner,
            slot,
            source,
            &name,
            true,
        )?;
    }
    let marker = marker_of(root.as_ref(), graph, target)?;
    let reference = format!("!ref:{name}");
    edits.extend(
        if taker.kind == "contract" {
            // its blocks hold names, never a reference
            wire_edits(&text, marker, target_socket, &name)
        } else {
            set_marker_edit(&text, marker, target_socket, &reference).map(|edit| vec![edit])
        }
        .map_err(Error::Value)?,
    );
    let patched = apply(&text, &edits);
    let what = format!("the wire {source}.{source_socket} → {target}.{target_socket}");
    check(graph, Some(&patched), None, &what, &taker.loc, &[])?;
    let after = derive(graph, Some(&patched))?;
    if !drawn(&after, (&name, source_socket, target, target_socket)) {
        return Err(Error::Value(WIRE_NOT_YET.to_owned()));
    }
    Ok((name, written(graph, &patched)?.into_iter().collect()))
}

/// `add_wire` into a record entry of the root (`_wire_record_entry`): `<entry>: {type: …, from:
/// <key>}`, the key `output` writes — a plain word, never a `!ref:`. Only an entry output can
/// feed it, and only the card that writes that key last into the stream the root delivers.
fn wire_record_entry(
    graph: &Path,
    text: &str,
    model: &Model,
    source: &str,
    output: &crate::model::Socket,
    root: &str,
    entry: &str,
) -> Result<(String, Vec<PathBuf>), Error> {
    if output.entry.is_empty() {
        return Err(Error::Value(format!(
            "Only a record entry — like a source's image — can be wired into {entry}."
        )));
    }
    let Some((slot, stream)) = model.delivered_stream(root) else {
        return Err(Error::Value(format!(
            "{root} gives one record, not a dataset: {entry} is read from it under its own name."
        )));
    };
    let Some(stream) = stream else {
        return Err(Error::Value(format!(
            "Wire a stream into {root}.{slot} first — {root}.{entry} is read from the records it \
             delivers."
        )));
    };
    if !model
        .stream_cards(&stream)
        .iter()
        .any(|card| card == source)
    {
        return Err(Error::Value(format!(
            "{source} does not feed the stream {root} delivers ({stream}) — {root}.{entry} is read \
             from that stream's records."
        )));
    }
    if let Some((writer, written_by)) = model.record_writer(root, &output.entry) {
        if writer != source {
            return Err(Error::Value(format!(
                "{root}.{entry} would be read from {writer}.{}, which writes '{}' after {source} \
                 does.",
                written_by.name, output.entry
            )));
        }
    }
    let tree = composed(graph, text)?;
    let marker = marker_of(tree.as_ref(), graph, root)?;
    let edits = entry_edits(text, marker, entry, Some(&output.entry)).map_err(Error::Value)?;
    let patched = apply(text, &edits);
    let loc = model_node(model, root)?.loc.clone();
    let what = format!("the wire {source}.{} → {root}.{entry}", output.name);
    check(graph, Some(&patched), None, &what, &loc, &[])?;
    let after = derive(graph, Some(&patched))?;
    if !drawn(&after, (source, &output.name, root, entry)) {
        return Err(Error::Value(WIRE_NOT_YET.to_owned()));
    }
    Ok((
        source.to_owned(),
        written(graph, &patched)?.into_iter().collect(),
    ))
}

/// The edits moving the card `source`, written in the slot `slot` of the card `owner`, out to
/// the top-level key `name` directly above the key it was written under (`hoist_edits`): its
/// slot then reads `!ref:<name>` (`keep_slot`) or is taken out.
#[allow(clippy::too_many_arguments)]
fn hoist(
    text: &str,
    root: Option<&Node>,
    graph: &Path,
    owner: &str,
    slot: &str,
    source: &str,
    name: &str,
    keep_slot: bool,
) -> Result<Vec<Edit>, Error> {
    let mapping = marker_of(root, graph, owner)?;
    let above = root
        .and_then(|root| top_key_line(text, root, head(source), false))
        .ok_or_else(|| Error::Value(WIRE_NOT_YET.to_owned()))?;
    hoist_edits(text, mapping, slot, name, above, keep_slot)
        .ok_or_else(|| Error::Value(WIRE_NOT_YET.to_owned()))
}

/// `(owner, slot)` of a card written in a single slot of another card — the card a wire from it
/// moves out (`_movable`) — or the refusal saying why it cannot move: it sits inside a list, or
/// in a plain mapping.
fn movable<'a>(model: &Model, name: &'a str) -> Result<(&'a str, &'a str), Error> {
    if let Some(close) = name.find(']') {
        return Err(Error::Value(format!(
            "The editor can't save a wire from {name} yet: it sits inside a list ({}).",
            &name[..=close]
        )));
    }
    let (owner, slot) = name.rsplit_once('.').unwrap_or(("", name));
    if model.node(owner).map_or(true, |owner| owner.loc.is_empty()) {
        return Err(Error::Value(format!(
            "The editor can't save a wire from {name} yet: it sits in a plain mapping ({owner}), \
             not in a card's slot."
        )));
    }
    Ok((owner, slot))
}

/// Take the wire `source.source_socket → target.target_socket` out and write it
/// (`Graph.remove_wires` with one wire): a `!ref:` drops its pair, what the contract gives the name
/// it is read from. The input it leaves open may be required.
pub(crate) fn remove_wire(
    graph: &Path,
    source: &str,
    source_socket: &str,
    target: &str,
    target_socket: &str,
) -> Result<Vec<PathBuf>, Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let model = derive(graph, Some(&text))?;
    let ends = (source, source_socket, target, target_socket);
    let Some(wire) = model.wires.iter().find(|wire| {
        (
            wire.source.as_str(),
            wire.source_socket.as_str(),
            wire.target.as_str(),
            wire.target_socket.as_str(),
        ) == ends
    }) else {
        return Err(Error::Value(format!(
            "{source}.{source_socket} → {target}.{target_socket} is not a wire of this graph"
        )));
    };
    if wire.kind == "host" {
        return Err(Error::Value(WIRE_FROM_THE_HOST.to_owned()));
    }
    refuse_wire_place(&text, &[source, target])?;
    match wire.kind.as_str() {
        "record" | "list" => return Err(Error::Value(WIRE_CHANGES_ORDER.to_owned())),
        "bind" | "gate" => return Err(Error::Value(WIRE_IN_A_FLOW.to_owned())),
        "entry" if model_node(&model, target)?.kind == "contract" => {
            return Err(Error::Value(format!(
                "{target}.{target_socket} is read from the record under its own name — wire \
                 another entry into it, or take it out of the contract in the text tab."
            )))
        }
        "entry" => {
            return Err(Error::Value(format!(
                "The editor can't save this wire yet: {target}.{target_socket} is fed by what the \
                 steps before it write into the record, which no setting spells."
            )))
        }
        _ => {}
    }
    let taker = model_node(&model, target)?;
    let allow: Vec<String> = taker
        .input(target_socket)
        .filter(|socket| socket.required)
        .map(|socket| unwired(taker, socket))
        .into_iter()
        .collect();
    let what = format!("removing the wire {source}.{source_socket} → {target}.{target_socket}");
    let root = composed(graph, &text)?;
    let marker = marker_of(root.as_ref(), graph, target)?;
    let commit = |edits: Vec<Edit>| -> Result<Vec<PathBuf>, Error> {
        let patched = apply(&text, &edits);
        check(graph, Some(&patched), None, &what, &taker.loc, &allow)?;
        Ok(written(graph, &patched)?.into_iter().collect())
    };
    if taker.kind == "contract" {
        let edits = match taker.input(target_socket) {
            Some(socket) if !socket.entry.is_empty() => {
                entry_edits(&text, marker, &socket.entry, None)
            }
            _ => unwire_edits(&text, marker, target_socket),
        };
        return commit(edits.map_err(Error::Value)?);
    }
    let Some(held) = marker.get(target_socket) else {
        if let Some((param, entry)) = target_socket.split_once('.') {
            let reads = marker
                .get(param)
                .and_then(|held| held.get(entry))
                .and_then(|held| held.tag.as_deref())
                .is_some_and(|tag| tag.starts_with("!ref:"));
            if reads {
                return commit(vec![
                    cut_entry_edit(&text, marker, param, entry).map_err(Error::Value)?
                ]);
            }
        }
        return Err(Error::Value(WIRE_NOT_YET.to_owned()));
    };
    if source == format!("{target}.{target_socket}") {
        // the card written inside the slot moves out to a top-level key, and the slot goes
        let card = model_node(&model, source)?;
        let name = free_key(&card.class_path, root.as_ref(), Some(&model));
        let edits = hoist(
            &text,
            root.as_ref(),
            graph,
            target,
            target_socket,
            source,
            &name,
            false,
        )?;
        return commit(edits);
    }
    if held
        .tag
        .as_deref()
        .is_some_and(|tag| tag.starts_with("!ref:"))
    {
        if let Some(edit) = cut_pair_edit(&text, marker, target_socket) {
            return commit(vec![edit]);
        }
    }
    Err(Error::Value(WIRE_NOT_YET.to_owned()))
}

/// `(the list, its owner, its slot, the index)` when `name` is a member of an op list
/// (`_op_member`): `stream.ops[1]` → `("stream.ops", "stream", "ops", 1)`.
pub(crate) fn op_member(name: &str) -> Option<(&str, &str, &str, usize)> {
    let (owner_path, index) = name.strip_suffix(']')?.rsplit_once('[')?;
    if owner_path.is_empty() || index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (owner, slot) = owner_path.rsplit_once('.')?;
    if owner.is_empty() || slot.contains('/') || !OP_LISTS.contains(&slot) {
        return None;
    }
    Some((owner_path, owner, slot, index.parse().ok()?))
}

/// The op list `owner_path` as the text spells it (`_op_list`): the key and the sequence of the
/// marker `owner` — refused, naming why, when it is no list of the document or is written in
/// brackets over several lines.
fn op_list<'a>(
    graph: &Path,
    text: &str,
    root: Option<&'a Node>,
    owner_path: &str,
    owner: &str,
    slot: &str,
) -> Result<(&'a Node, &'a Node), Error> {
    let file = crate::graph::absolute(graph)?
        .to_string_lossy()
        .into_owned();
    let found = find(root, &stem(graph), owner)?;
    let loc = node_loc(graph, text, found)?;
    let marker = found.marker().map(|(_, marker)| marker);
    let Some((key, value)) = marker.and_then(|marker| crate::yamltext::pair(marker, slot)) else {
        return Err(Error::Value(format!(
            "{loc}: {owner} spells no {slot} list"
        )));
    };
    let at = located(&file, text, value.tag_at.unwrap_or(value.start));
    if !matches!(value.yaml, Yaml::Seq(_)) {
        return Err(Error::Value(format!(
            "{at}: {owner_path} is not a list the document spells — write it as a list ({slot}: \
             []) to add to it"
        )));
    }
    if flow_style(text, value) && line_of(text, value.start) != line_of(text, value.end) {
        return Err(Error::Value(format!(
            "{at}: {owner_path} is written in brackets over several lines — spell it as a block \
             list (one '- ' item per line) to add to it or remove from it"
        )));
    }
    Ok((key, value))
}

/// The members of a sequence.
fn members(sequence: &Node) -> &[Node] {
    match &sequence.yaml {
        Yaml::Seq(members) => members,
        _ => &[],
    }
}

/// The column of a block list's `-`.
fn dash_column(text: &str, sequence: &Node) -> usize {
    let line = members(sequence)
        .first()
        .map_or(0, |item| dash_line(text, item));
    let own = text.lines().nth(line).unwrap_or_default();
    own.len() - own.trim_start_matches(' ').len()
}

/// The first 0-based line of member `index` of a block list (`_member_start`): its `-` line with
/// the comment lines written directly above it at the `-`'s column; the first member's comments
/// stay with the list.
fn member_start(text: &str, sequence: &Node, index: usize) -> usize {
    let dash = dash_line(text, &members(sequence)[index]);
    if index == 0 {
        return dash;
    }
    let lines: Vec<&str> = text.lines().collect();
    let column = dash_column(text, sequence);
    let mut start = dash;
    while start > 0 {
        let above = lines[start - 1];
        let indent = above.len() - above.trim_start().len();
        if !above.trim_start().starts_with('#') || indent != column {
            break;
        }
        start -= 1;
    }
    start
}

/// The first 0-based line after member `index` of a block list (`_member_stop`): where the next
/// member starts; for the last, its stop moved up past the blank lines and the comments written
/// left of the `-`.
fn member_stop(text: &str, sequence: &Node, index: usize) -> usize {
    let items = members(sequence);
    if index + 1 < items.len() {
        return member_start(text, sequence, index + 1);
    }
    let item = &items[index];
    let stop = pair_stop_line(text, item, item);
    let column = dash_column(text, sequence);
    let lines: Vec<&str> = text.lines().collect();
    let first = first_line(text, item);
    let mut own = stop;
    for line in (first + 1..stop.min(lines.len())).rev() {
        let stripped = lines[line].trim();
        let indent = lines[line].len() - lines[line].trim_start().len();
        if !stripped.is_empty() && !(stripped.starts_with('#') && indent < column) {
            break;
        }
        own = line;
    }
    own
}

/// `add_step` after the member `after` of an op list (`_add_member`): the new member written in
/// the list's own style — a `- !class:…` line in a block list, `, !class:…` in a one-line `[…]`.
/// Answers its name, `<list>[<place>]`.
pub(crate) fn add_member(
    graph: &Path,
    after: &str,
    class_path: &str,
    params: &[(&str, Value)],
) -> Result<(String, Vec<PathBuf>), Error> {
    let text = read_text(graph)?;
    let root = composed(graph, &text)?;
    let anchor = find(root.as_ref(), &stem(graph), after)?;
    let (owner_path, owner, slot, index) = op_member(after).expect("add_step routes members here");
    let (_, sequence) = op_list(graph, &text, root.as_ref(), owner_path, owner, slot)?;
    let items = members(sequence);
    let position = index + 1;
    let spelled = format!("!class:{class_path} {}", spell_mapping(params)?);
    let edit = if !flow_style(&text, sequence) {
        let line = if position < items.len() {
            member_start(&text, sequence, position)
        } else {
            member_stop(&text, sequence, items.len() - 1)
        };
        let indent = " ".repeat(dash_column(&text, sequence));
        insert_lines_edit(&text, line, &[format!("{indent}- {spelled}")])
    } else {
        let end = items[position - 1].end;
        (end, end, format!(", {spelled}"))
    };
    let patched = apply(&text, &[edit]);
    let what = format!("add {class_path} to {owner_path} at [{position}]");
    check(
        graph,
        Some(&patched),
        None,
        &what,
        &node_loc(graph, &text, anchor)?,
        &[],
    )?;
    Ok((
        format!("{owner_path}[{position}]"),
        written(graph, &patched)?.into_iter().collect(),
    ))
}

/// `text` without a member of an op list (`_remove_member`): its lines, or its text and one comma
/// in a one-line `[…]`, go; the last member of a block list leaves `ops: []`.
pub(crate) fn without_member(graph: &Path, text: &str, name: &str) -> Result<String, Error> {
    let root = composed(graph, text)?;
    let (owner_path, owner, slot, index) =
        op_member(name).expect("remove_step routes members here");
    let (key, sequence) = op_list(graph, text, root.as_ref(), owner_path, owner, slot)?;
    let items = members(sequence);
    if index >= items.len() {
        return Err(Error::Key(format!("no member {}", repr(name))));
    }
    let mut edits: Vec<Edit> = Vec::new();
    if flow_style(text, sequence) {
        edits.extend(drop_item_edit(text, sequence, index));
    } else {
        edits.push((
            line_start(text, member_start(text, sequence, index)),
            line_start(text, member_stop(text, sequence, index)),
            String::new(),
        ));
        if items.len() == 1 {
            let colon = text[key.end..].find(':').map_or(key.end, |at| key.end + at);
            edits.push((colon + 1, colon + 1, " []".to_owned()));
        }
    }
    Ok(apply(text, &edits))
}

/// Move the member `name` of an op list to place `index` of its list (`move_member`): a
/// [`move_members`] of one.
pub(crate) fn move_member(
    graph: &Path,
    name: &str,
    index: i64,
) -> Result<(String, Vec<PathBuf>), Error> {
    let (mut moved, files) = move_members(graph, &[name], index)?;
    Ok((moved.remove(0), files))
}

/// Move several members of ONE op list together (`move_members`) so that, in their list order and
/// side by side, the first of them is at place `index` of the list they make. Each member's lines
/// move with the comment lines written above it; every other line stays. Answers their new
/// names, in list order; members that stay where they are write nothing. Refused: no name, a node
/// that is no member of a list, a member the list has not, members of two lists, a place the
/// list has not, a list written on one line.
pub(crate) fn move_members(
    graph: &Path,
    names: &[&str],
    index: i64,
) -> Result<(Vec<String>, Vec<PathBuf>), Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let Some(first) = names.first() else {
        return Err(Error::Value(
            "no member to move — name one or more members of a list".to_owned(),
        ));
    };
    let root = composed(graph, &text)?;
    let mut places = Vec::with_capacity(names.len());
    for name in names {
        places.push(op_member(name).ok_or_else(|| {
            Error::Value(format!(
                "{} is not a member of a list — only a list's members move",
                repr(name)
            ))
        })?);
    }
    let mut owners: Vec<&str> = places.iter().map(|place| place.0).collect();
    owners.sort_unstable();
    owners.dedup();
    if owners.len() > 1 {
        return Err(Error::Value(format!(
            "{} are members of {} lists ({}) — members move together only within one list",
            names.join(", "),
            owners.len(),
            owners.join(", ")
        )));
    }
    let (owner_path, owner, slot, _) = places[0];
    let (_, sequence) = op_list(graph, &text, root.as_ref(), owner_path, owner, slot)?;
    let count = members(sequence).len();
    if let Some((name, _)) = names
        .iter()
        .zip(&places)
        .find(|(_, place)| place.3 >= count)
    {
        return Err(Error::Key(format!("no member {}", repr(name))));
    }
    let mut group: Vec<usize> = places.iter().map(|place| place.3).collect();
    group.sort_unstable();
    group.dedup();
    let last = count - group.len();
    let place = usize::try_from(index).ok().filter(|place| *place <= last);
    let Some(place) = place else {
        return Err(Error::Value(if group.len() == 1 {
            format!("{owner_path} has {count} members — [{index}] is no place in it")
        } else {
            format!(
                "{owner_path} has {count} members — {} moved together start at [0] … [{last}], \
                 not at [{index}]",
                group.len()
            )
        }));
    };
    let mut order: Vec<usize> = (0..count).filter(|at| !group.contains(at)).collect();
    order.splice(place..place, group.iter().copied());
    let moved = (0..group.len())
        .map(|offset| format!("{owner_path}[{}]", place + offset))
        .collect();
    if order.iter().copied().eq(0..count) {
        return Ok((moved, Vec::new()));
    }
    if flow_style(&text, sequence) {
        let file = crate::graph::absolute(graph)?
            .to_string_lossy()
            .into_owned();
        return Err(Error::Value(format!(
            "{}: {owner_path} is written on one line ([…]) — spell it as a block list (one '- ' \
             item per line) to move its members",
            located(&file, &text, sequence.tag_at.unwrap_or(sequence.start))
        )));
    }
    let body = if text.ends_with('\n') {
        text.clone()
    } else {
        format!("{text}\n")
    };
    let lines: Vec<&str> = body.split_inclusive('\n').collect();
    let starts: Vec<usize> = (0..count)
        .map(|member| member_start(&text, sequence, member))
        .collect();
    let stops: Vec<usize> = (0..count)
        .map(|member| member_stop(&text, sequence, member))
        .collect();
    let mut patched: String = lines[..starts[0]].concat();
    for member in &order {
        patched.push_str(&lines[starts[*member]..stops[*member]].concat());
    }
    patched.push_str(&lines[stops[count - 1]..].concat());
    let what = if names.len() == 1 {
        repr(first)
    } else {
        format!("{} members of {owner_path}", group.len())
    };
    check(
        graph,
        Some(&patched),
        None,
        &format!("move {what} to [{place}]"),
        &node_loc(graph, &text, find(root.as_ref(), &stem(graph), first)?)?,
        &[],
    )?;
    Ok((moved, written(graph, &patched)?.into_iter().collect()))
}

#[cfg(test)]
mod tests {
    use super::{op_member, snake};

    // Python: tests/test_flow_document_wires.py::TestTheMovedOutCardIsNamedAfterItsClass::
    // test_the_key_is_the_class_name_in_snake_case
    #[test]
    fn a_class_name_becomes_a_key_in_snake_case() {
        assert_eq!(snake("recordstream.ops.image.ConvertMode"), "convert_mode");
        assert_eq!(snake("x.HTTPServer"), "http_server");
        assert_eq!(snake("x.HuggingFaceSource"), "hugging_face_source");
        assert_eq!(snake("Count"), "count");
    }

    // Python: tests/test_flow_document_op_lists.py — a member of an op list is named
    // `<owner>.<slot>[<i>]` (`Graph._op_member`); a top-level list or another slot is none
    #[test]
    fn a_member_of_an_op_list_is_read_off_its_name() {
        assert_eq!(
            op_member("stream.ops[1]"),
            Some(("stream.ops", "stream", "ops", 1))
        );
        assert_eq!(op_member("ops[1]"), None);
        assert_eq!(op_member("stream.source"), None);
        assert_eq!(op_member("stream.sources[0]"), None);
    }
}
