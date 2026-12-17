//! A graph's edits — `flow/document.py`'s `Graph` edits for a `flow:` graph: the text patched
//! where it changes (`yamltext`), the candidate loaded before anything is written, and written
//! only when it loads.
//!
//! Python checks a candidate by deriving its model and refusing an edit that gains a problem
//! (`Graph._commit`). Here the candidate must LOAD as [`Graph`] loads any graph — its settings
//! read, every op built by confluid's registry —, its model must show no new problem (a wire
//! whose types do not meet, a required input left unwired, the contract's declaration refused;
//! `model.rs`) and, in a graph with a contract, its chain must hold (`check_chain` over each
//! step's lineage, what the contract takes provided). A graph that had a problem before the edit
//! may keep it, never gain another.

use std::path::{Path, PathBuf};

use confluid::global_registry;

use crate::error::{repr, repr_list, value_repr, Error};
use crate::graph::{absolute, refused_settings, setting_nodes, Graph, RESERVED_STEP_KEYS};
use crate::model::{derive, derive_held};
use crate::session::read_text;
use crate::settings::{
    declared_settings, include_settings, included_settings, set_line, settings_path, spell,
    SettingField, SettingNode, GATE_PARAM, LOCKED, SETTINGS_ONLY, WIRED_SLOTS,
};
use crate::side_cards::{given_lines, unwire_edits};
use crate::trace::check_rows;
use crate::value::Value;
use crate::wiring::{add_member, add_node, declared_kind, op_member, without_member};
use crate::yamltext::{
    apply, compose, drop_item_edit, drop_pair_edit, insert_lines_edit, located, marker_start,
    one_line, pair, pair_stop_line, remove_pair_edit, rename, replace_scalar_edit, set_kwarg, Edit,
    Node, Yaml,
};

/// The synthetic node of a contract's host, drawn and never written (`HOST`).
pub(crate) const HOST: &str = "<host>";

/// The top-level keys that are never a node (`_TOP_LEVEL_NOT_NODES`).
pub(crate) const TOP_LEVEL_NOT_NODES: [&str; 7] = [
    "flow",
    "outputs",
    "app",
    "include",
    "import",
    "default_scopes",
    "scope_aliases",
];

/// The graph's name: its file's stem.
pub(crate) fn stem(graph: &Path) -> String {
    graph
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `message` with every location taken out (`_where_free`): what stays the same when an edit
/// only moves lines.
fn where_free(message: &str) -> String {
    message
        .split(' ')
        .map(|word| {
            let parts: Vec<&str> = word.split(':').collect();
            let located = parts.windows(2).position(|pair| {
                pair.iter()
                    .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
            });
            match located {
                Some(at) if at > 0 => match &parts[at + 2..] {
                    [] => "<loc>".to_owned(),
                    tail => format!("<loc>:{}", tail.join(":")),
                },
                _ => word.to_owned(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether the object is a graph contract: its class is `GraphContract`.
pub(crate) fn is_contract(value: &Node) -> bool {
    class_of(value).is_some_and(|class| class.rsplit('.').next() == Some("GraphContract"))
}

/// The problems of the graph — its text `text` (`None`: its file) with the settings text `held`
/// (`None`: its file) — in Python's order (`check`): its refusal to load alone, else its model's
/// problems ([`Model::check`](crate::model::Model::check): a wire whose types do not meet, a required input nothing is wired
/// into, the contract's declaration) and, when it has a contract, the chain refused with what the
/// contract takes provided. A graph without a contract has its host provide whatever a step reads, so its
/// chain is refused for an outcome alone (`_Builder.provided`).
fn problems(graph: &Path, text: Option<&str>, held: Option<String>) -> Result<Vec<String>, Error> {
    if let Ok(Some(file)) = included_settings(graph, text) {
        let lines = match &held {
            Some(held) => Some(held.clone()),
            None => read_text(&file).ok(),
        };
        // each refused line a problem of its own
        if let Some(Ok(refused)) =
            lines.map(|lines| refused_settings(graph, text, &absolute(&file)?, &lines))
        {
            if !refused.is_empty() {
                return Ok(refused);
            }
        }
    }
    let loaded = match Graph::load_runnable(graph, text, held.clone()) {
        Ok(loaded) => loaded,
        Err(refused) => return Ok(vec![refused.to_string()]),
    };
    let text = match text {
        Some(text) => text.to_owned(),
        None => read_text(graph)?,
    };
    // the settings the candidate's include: line names, held when they are not written yet
    let settings = match (included_settings(graph, Some(&text))?, held) {
        (Some(file), Some(held)) => Some((file, held)),
        _ => None,
    };
    let model = match derive_held(graph, Some(&text), settings) {
        Ok(model) => model,
        Err(refused) => return Ok(vec![refused.to_string()]),
    };
    let mut found = model.check();
    let Some(loaded) = loaded else {
        return Ok(found);
    };
    let provided = model.provided().unwrap_or_else(|| model.read_entries());
    found.extend(check_rows(&loaded, &provided, &graph.to_string_lossy()).1);
    Ok(found)
}

/// Check the candidate — the graph's text `text` (`None`: its file) with the settings text
/// `held` (`None`: its file) — and refuse it, naming `what` at `loc`, when it gains a problem
/// the graph as it is does not have (`_commit`, problems compared without their locations and
/// counted): it does not load, its contract's declaration is refused, or its chain is.
pub(crate) fn check(
    graph: &Path,
    text: Option<&str>,
    held: Option<String>,
    what: &str,
    loc: &str,
    allow: &[String],
) -> Result<(), Error> {
    check_against(graph, None, text, held, what, loc, allow)
}

/// [`check`], the graph as it is held as `was` (`None`: its file): one edit of several made
/// together, the ones before it not yet written.
fn check_against(
    graph: &Path,
    was: Option<&str>,
    text: Option<&str>,
    held: Option<String>,
    what: &str,
    loc: &str,
    allow: &[String],
) -> Result<(), Error> {
    let after = problems(graph, text, held)?;
    if after.is_empty() {
        return Ok(());
    }
    let mut before: Vec<String> = problems(graph, was, None)?
        .iter()
        .map(|problem| where_free(problem))
        .collect();
    let mut spare: Vec<String> = allow.iter().map(|problem| where_free(problem)).collect();
    let mut gained = Vec::new();
    for problem in after {
        let key = where_free(&problem);
        if let Some(at) = before.iter().position(|kept| *kept == key) {
            before.remove(at);
        } else if let Some(at) = spare.iter().position(|allowed| *allowed == key) {
            spare.remove(at);
        } else {
            gained.push(problem);
        }
    }
    if gained.is_empty() {
        return Ok(());
    }
    let at = if loc.is_empty() {
        String::new()
    } else {
        format!(" at {loc}")
    };
    Err(Error::Value(format!(
        "{what} refused{at}: {}",
        gained.join("; ")
    )))
}

/// Write `text` to `file` unless the disk holds it already; the file when it was written.
pub(crate) fn written(file: &Path, text: &str) -> Result<Option<PathBuf>, Error> {
    if std::fs::read_to_string(file).ok().as_deref() == Some(text) {
        return Ok(None);
    }
    std::fs::write(file, text)
        .map_err(|error| Error::Value(format!("{}: {error}", file.display())))?;
    Ok(Some(file.to_path_buf()))
}

/// The class a step's op marker names: its `!class:` tag, else its `_target_`.
fn class_of(op: &Node) -> Option<String> {
    if let Some(class) = op
        .tag
        .as_deref()
        .and_then(|tag| tag.strip_prefix("!class:"))
    {
        return Some(class.to_owned());
    }
    op.get("_target_").and_then(Node::scalar).map(str::to_owned)
}

/// Set the parameter `param` of the node `node` to `value` and write it (`Graph.set_param`):
/// a SETTING (a field the graph's `app:` block, or what its contract takes, names) goes to the settings file, its line there
/// replaced or appended; any other parameter is patched on the node's line in the graph's own
/// file, or inserted under the node when the file left it at its default. Answers the files
/// written.
pub(crate) fn set_param(
    graph: &Path,
    node: &str,
    param: &str,
    value: &Value,
) -> Result<Vec<PathBuf>, Error> {
    let file = graph.to_string_lossy();
    let text = read_text(graph)?;
    let root = composed(graph, &text)?;
    let op = if node == HOST
        && node_names(root.as_ref(), &stem(graph))
            .iter()
            .any(|name| name == HOST)
    {
        None
    } else {
        find(root.as_ref(), &stem(graph), node)?.marker()
    };
    let params: Vec<String> = match op {
        // what its blocks write in place are parameters of the card, its blocks are not
        Some((_, op)) if is_contract(op) => derive(graph, Some(&text))?
            .node(node)
            .map(|card| card.params.iter().map(|param| param.name.clone()).collect())
            .unwrap_or_default(),
        _ => op
            .and_then(|(_, op)| class_of(op))
            .and_then(|class| global_registry().input_specs(&class).ok())
            .map(|specs| specs.into_iter().map(|spec| spec.name).collect())
            .unwrap_or_default(),
    };
    if !params.iter().any(|name| name == param) {
        return Err(Error::Value(format!(
            "{node} has no parameter {} (its parameters are: {})",
            repr(param),
            repr_list(params.iter().map(String::as_str))
        )));
    }
    let (op_key, op) = op.expect("a node with parameters has an op");
    let knob = pair(op, param)
        .and_then(|(_, held)| held.tag.as_deref())
        .and_then(|tag| tag.strip_prefix("!ref:"));
    let whole = absolute(graph)?;
    let loc = located(
        &whole.to_string_lossy(),
        &text,
        marker_start(&text, op_key, op),
    );
    let what = format!("{node}.{param} = {}", value_repr(value));
    let declared = declared_settings(&text, &file, &setting_nodes(graph)?);
    if let Some(knob) = knob {
        let taken = declared
            .fields
            .iter()
            .any(|field| field.node.is_empty() && field.param == knob);
        let place = match knob.split_once('.') {
            _ if taken => format!("set {knob} on the takes card"),
            Some((card, entry)) => format!("set {entry} on the {card} card"),
            None => format!("change {knob} in the text tab"),
        };
        return Err(Error::Value(format!(
            "{node}.{param} is the value of the top-level key {knob} (!ref:{knob}) — {place}"
        )));
    }
    if let Some(field) = declared
        .fields
        .iter()
        .find(|field| field.node == node && field.param == param)
    {
        return set_fields(graph, &text, &[(field, value)], &what, &loc);
    }
    if let Some(why) = declared
        .unaddressable
        .get(&(node.to_owned(), param.to_owned()))
    {
        return Err(Error::Value(format!("{node}.{param} cannot be set: {why}")));
    }
    if declared.mode == SETTINGS_ONLY {
        return Err(Error::Value(LOCKED.replace("{name}", &stem(graph))));
    }
    let patched = set_kwarg(&text, op_key, op, param, &spell(value)?).map_err(Error::Value)?;
    check(graph, Some(&patched), None, &what, &loc, &[])?;
    Ok(written(graph, &patched)?.into_iter().collect())
}

/// Set the settings `values` names by their key as ONE edit (`Graph.set_settings`): the settings
/// file gets every line, then the graph is checked once, all of them together — two settings may
/// hold only together. Refused, changing nothing: a key that is none of the graph's settings,
/// and values the graph gains a problem with.
pub(crate) fn set_settings(graph: &Path, values: &[(&str, Value)]) -> Result<Vec<PathBuf>, Error> {
    let text = read_text(graph)?;
    let declared = declared_settings(&text, &graph.to_string_lossy(), &setting_nodes(graph)?);
    let mut chosen = Vec::new();
    let mut unknown = Vec::new();
    for (key, value) in values {
        match declared.fields.iter().find(|field| field.key == *key) {
            Some(field) => chosen.push((field, value)),
            None => unknown.push(*key),
        }
    }
    if !unknown.is_empty() {
        let known: Vec<&str> = declared.fields.iter().map(|f| f.key.as_str()).collect();
        return Err(Error::Value(format!(
            "{} is not a setting of {} — its settings are: {}",
            unknown.join(", "),
            stem(graph),
            if known.is_empty() {
                "none".to_owned()
            } else {
                known.join(", ")
            }
        )));
    }
    match chosen.as_slice() {
        [] => Ok(Vec::new()),
        [(field, value)] if !field.node.is_empty() => {
            set_param(graph, &field.node, &field.param, value)
        }
        [(field, value)] => {
            let what = format!("{} = {}", field.param, value_repr(value));
            set_fields(graph, &text, &chosen, &what, "")
        }
        // each problem names its own place
        several => set_fields(
            graph,
            &text,
            several,
            &format!("{} settings", several.len()),
            "",
        ),
    }
}

/// Write `fields` with their values into the settings file the graph `text` names in its include:
/// line, else the one beside it — named by the same edit, so the graph file alone stays the whole
/// document (`_set_fields`, `_including`).
fn set_fields(
    graph: &Path,
    text: &str,
    fields: &[(&SettingField, &Value)],
    what: &str,
    loc: &str,
) -> Result<Vec<PathBuf>, Error> {
    let settings = match included_settings(graph, Some(text))? {
        Some(named) => given(graph, &named)?,
        None => settings_path(graph),
    };
    let mut changed = if settings.is_file() {
        read_text(&settings)?
    } else {
        String::new()
    };
    for (field, value) in fields {
        changed = set_line(&changed, field, &spell(value)?);
    }
    let including = include_settings(text, graph, &settings)?;
    let naming = (including != text).then_some(including.as_str());
    check(graph, naming, Some(changed.clone()), what, loc, &[])?;
    // written in the order of their paths, as `Graph.write` writes its texts
    let mut files = vec![(settings, changed)];
    if let Some(including) = naming {
        files.push((graph.to_path_buf(), including.to_owned()));
    }
    files.sort_by(|a, b| {
        let key = |path: &Path| absolute(path).unwrap_or_else(|_| path.to_path_buf());
        key(&a.0).cmp(&key(&b.0))
    });
    let mut wrote = Vec::new();
    for (file, text) in files {
        wrote.extend(written(&file, &text)?);
    }
    Ok(wrote)
}

/// `file` (a resolved path) as the caller named the graph's folder (`_given`).
fn given(graph: &Path, file: &Path) -> Result<PathBuf, Error> {
    let folder = absolute(graph)?;
    let folder = folder.parent().unwrap_or(Path::new("/"));
    Ok(match (file.strip_prefix(folder), graph.parent()) {
        (Ok(relative), Some(parent)) => parent.join(relative),
        _ => file.to_path_buf(),
    })
}

/// The text's tree, refused at the file when it does not parse.
pub(crate) fn composed(graph: &Path, text: &str) -> Result<Option<Node>, Error> {
    compose(text).map_err(|error| Error::Value(format!("{}: {error}", graph.display())))
}

/// The steps of the `flow:` mapping: each step's key node and value node, in document order.
pub(crate) fn steps_of(root: Option<&Node>) -> Vec<(&Node, &Node)> {
    root.and_then(|root| root.get("flow"))
        .and_then(Node::pairs)
        .map(|pairs| pairs.iter().map(|(name, step)| (name, step)).collect())
        .unwrap_or_default()
}

/// The objects at the top of the document beside `flow:` — each key whose value is a class's
/// marker, a card — in document order.
pub(crate) fn cards_of(root: &Node) -> Vec<(&Node, &Node)> {
    root.pairs()
        .map(|pairs| {
            pairs
                .iter()
                .filter(|(key, value)| key.scalar() != Some("flow") && class_of(value).is_some())
                .map(|(key, value)| (key, value))
                .collect()
        })
        .unwrap_or_default()
}

/// The graph's nodes beside its flow steps as nodes — the objects at the top of the document
/// (the document itself when it is one) and every marker inside them — each with its name, class
/// and the parameters a value is typed into, in document order: what `setting_nodes` lists before
/// the steps. `text` is read in place of the file.
pub(crate) fn card_nodes(graph: &Path, text: Option<&str>) -> Result<Vec<SettingNode>, Error> {
    let text = match text {
        Some(text) => text.to_owned(),
        None => read_text(graph)?,
    };
    let Some(root) = composed(graph, &text)? else {
        return Ok(Vec::new());
    };
    Ok(nodes_of(&root, &stem(graph))
        .into_iter()
        .filter(|(_, found)| !found.step && !found.inner)
        .filter_map(|(name, found)| {
            let class_path = class_of(found.value)?;
            let contract = is_contract(found.value);
            let params: Vec<String> = global_registry()
                .input_specs(&class_path)
                .map(|specs| {
                    specs
                        .into_iter()
                        .map(|spec| spec.name)
                        // a contract's two blocks are its cards' lines, never a parameter
                        .filter(|param| !(contract && matches!(param.as_str(), "takes" | "gives")))
                        .filter(|param| contract || typed(&root, found.value, param))
                        // a subgraph's steps are its inside, never a parameter
                        .filter(|param| !(class_path == SUBGRAPH && param == "steps"))
                        .collect()
                })
                .unwrap_or_default();
            Some(SettingNode {
                name,
                class_path,
                params,
            })
        })
        .collect())
}

/// The nodes inside the graph's subgraphs (`prep/grey`), each with its class and the
/// parameters a value is typed into, as `setting_nodes` lists them after the steps: a
/// subgraph's `steps` is its inside, never a parameter. `text` is read in place of the file.
pub(crate) fn inner_nodes(graph: &Path, text: Option<&str>) -> Result<Vec<SettingNode>, Error> {
    let text = match text {
        Some(text) => text.to_owned(),
        None => read_text(graph)?,
    };
    let Some(root) = composed(graph, &text)? else {
        return Ok(Vec::new());
    };
    Ok(nodes_of(&root, &stem(graph))
        .into_iter()
        .filter(|(_, found)| found.inner)
        .filter_map(|(name, found)| {
            let (_, marker) = found.marker()?;
            let class_path = class_of(marker)?;
            let params = global_registry()
                .input_specs(&class_path)
                .map(|specs| {
                    specs
                        .into_iter()
                        .map(|spec| spec.name)
                        .filter(|param| {
                            typed(&root, marker, param)
                                && !(class_path == SUBGRAPH && param == "steps")
                        })
                        .collect()
                })
                .unwrap_or_default();
            Some(SettingNode {
                name,
                class_path,
                params,
            })
        })
        .collect())
}

/// Refuse a change of the graph's structure that names a node inside a subgraph: the Rust
/// server sets an inner node's parameters, and changes nothing else inside.
pub(crate) fn refuse_inside(graph: &Path, names: &[&str]) -> Result<(), Error> {
    let text = read_text(graph)?;
    let Some(root) = composed(graph, &text)? else {
        return Ok(());
    };
    let inner: Vec<String> = nodes_of(&root, &stem(graph))
        .into_iter()
        .filter(|(_, found)| found.inner)
        .map(|(name, _)| name)
        .collect();
    if let Some(name) = names
        .iter()
        .find(|name| inner.iter().any(|inner| inner == *name))
    {
        return Err(Error::Value(format!(
            "{name} is a node inside a subgraph — the Rust server sets its parameters \
             (set_param), and adds, removes, renames and wires nothing inside a subgraph"
        )));
    }
    Ok(())
}

/// Whether a value is typed into the parameter `param` of the marker `value` (`_typed_params`):
/// none of the step grammar's keys, the gate or a slot another node is wired into — by name, or
/// because the document `root` puts a marker or a reference to one there. A reference to a plain
/// value at the top (`stop: !ref:limit`) is that value, typed there.
fn typed(root: &Node, value: &Node, param: &str) -> bool {
    let plain = value
        .get(param)
        .and_then(|held| held.tag.as_deref())
        .and_then(|tag| tag.strip_prefix("!ref:"))
        .is_some_and(|key| holds_value(root, key));
    let wired = |held: &Node| {
        held.tag.is_some() && !held.tag.as_deref().is_some_and(|tag| tag.starts_with("!!"))
    };
    let in_document = value.get(param).is_some_and(|held| match &held.yaml {
        Yaml::Seq(members) => wired(held) || members.iter().any(wired),
        _ => wired(held),
    });
    !RESERVED_STEP_KEYS.contains(&param)
        && param != GATE_PARAM
        && !WIRED_SLOTS.contains(&param)
        && (plain || !in_document)
}

/// Whether `key` names a plain value at the top of the document, or a key inside a plain mapping
/// there (`standardize.only`).
fn holds_value(root: &Node, key: &str) -> bool {
    let mut parts = key.split('.');
    let head = parts.next().and_then(|head| root.get(head));
    let plain = |node: &&Node| class_of(node).is_none() && node.tag.is_none();
    parts
        .fold(head.filter(plain), |held, part| {
            held?.get(part).filter(plain)
        })
        .is_some()
}

/// A node of the graph — a flow step, an object at the top of the document, or a marker inside
/// one (`stream.source`, `stream.ops[1]`) — its key and its value. A marker inside another has
/// no key of its own: its key is itself.
#[derive(Clone, Copy)]
pub(crate) struct Found<'a> {
    pub(crate) key: &'a Node,
    pub(crate) value: &'a Node,
    pub(crate) step: bool,
    pub(crate) nested: bool,
    /// A node inside a subgraph (`prep/grey`).
    pub(crate) inner: bool,
}

/// The class a subgraph node is built from.
const SUBGRAPH: &str = "recordstream.flow.subgraph.Subgraph";

/// A subgraph met while listing a level's nodes: its node's name and its `steps:` mapping.
type Inside<'a> = (String, &'a Node);

/// Every node of the document, named as Python's `setting_nodes` names them, in its order: the
/// document itself when it is a marker (under `stem`), each object at its top with the markers
/// inside them, then the flow's steps, then the inside of each subgraph met, depth first
/// (`prep/grey`).
fn nodes_of<'a>(root: &'a Node, stem: &str) -> Vec<(String, Found<'a>)> {
    let mut found = Vec::new();
    let mut insides: Vec<Inside<'a>> = Vec::new();
    if class_of(root).is_some() {
        marker_nodes(stem.to_owned(), root, root, false, &mut found, &mut insides);
        inside_nodes(insides, &mut found);
        return found;
    }
    for (key, value) in root.pairs().unwrap_or_default() {
        let Some(name) = key.scalar() else { continue };
        if crate::settings::not_a_node(name) {
            continue;
        }
        if class_of(value).is_some() {
            marker_nodes(name.to_owned(), key, value, false, &mut found, &mut insides);
            continue;
        }
        match &value.yaml {
            Yaml::Map(pairs) => {
                for (sub, item) in pairs {
                    if let (Some(sub), Some(_)) = (sub.scalar(), class_of(item)) {
                        marker_nodes(
                            format!("{name}.{sub}"),
                            sub_key(sub, pairs),
                            item,
                            true,
                            &mut found,
                            &mut insides,
                        );
                    }
                }
            }
            Yaml::Seq(members) => {
                for (index, item) in members.iter().enumerate() {
                    if class_of(item).is_some() {
                        marker_nodes(
                            format!("{name}[{index}]"),
                            item,
                            item,
                            true,
                            &mut found,
                            &mut insides,
                        );
                    }
                }
            }
            Yaml::Scalar(_) => {}
        }
    }
    for (key, value) in steps_of(Some(root)) {
        if let Some(name) = key.scalar() {
            found.push((
                name.to_owned(),
                Found {
                    key,
                    value,
                    step: true,
                    nested: false,
                    inner: false,
                },
            ));
            note_inside(name, step_op(value), &mut insides);
        }
    }
    inside_nodes(insides, &mut found);
    found
}

/// A step's op marker: the step itself, or its `op:`.
fn step_op(step: &Node) -> Option<&Node> {
    if class_of(step).is_some() {
        return Some(step);
    }
    pair(step, "op").map(|(_, op)| op)
}

/// Keep the `steps:` of `op` when it is a subgraph's marker, to list its inside later.
fn note_inside<'a>(name: &str, op: Option<&'a Node>, insides: &mut Vec<Inside<'a>>) {
    let Some(op) = op else { return };
    if class_of(op).as_deref() != Some(SUBGRAPH) {
        return;
    }
    if let Some(steps) = op.get("steps") {
        insides.push((name.to_owned(), steps));
    }
}

/// The nodes inside each subgraph of `insides`: its steps named `<node>/<step>`, then the
/// inside of each subgraph among them, depth first.
fn inside_nodes<'a>(insides: Vec<Inside<'a>>, found: &mut Vec<(String, Found<'a>)>) {
    for (name, steps) in insides {
        let mut nested: Vec<Inside<'a>> = Vec::new();
        for (key, value) in steps.pairs().unwrap_or_default() {
            let Some(step) = key.scalar() else { continue };
            let Some(op) = step_op(value) else { continue };
            let inner = format!("{name}/{step}");
            let bare = std::ptr::eq(op, value);
            found.push((
                inner.clone(),
                Found {
                    key,
                    value,
                    step: !bare,
                    nested: false,
                    inner: true,
                },
            ));
            note_inside(&inner, Some(op), &mut nested);
        }
        inside_nodes(nested, found);
    }
}

/// The key node of the pair `name` among `pairs`.
fn sub_key<'a>(name: &str, pairs: &'a [(Node, Node)]) -> &'a Node {
    pairs
        .iter()
        .find(|(key, _)| key.scalar() == Some(name))
        .map(|(key, _)| key)
        .expect("the pair is among the pairs")
}

/// The node of the marker `value` named `name`, then the nodes of the markers its values hold
/// (`_Nodes.marker`).
fn marker_nodes<'a>(
    name: String,
    key: &'a Node,
    value: &'a Node,
    nested: bool,
    found: &mut Vec<(String, Found<'a>)>,
    insides: &mut Vec<Inside<'a>>,
) {
    found.push((
        name.clone(),
        Found {
            key,
            value,
            step: false,
            nested,
            inner: false,
        },
    ));
    if class_of(value).as_deref() == Some(SUBGRAPH) {
        // its steps are its inside, listed after this level
        note_inside(&name, Some(value), insides);
        return;
    }
    for (param, held) in value.pairs().unwrap_or_default() {
        let Some(param) = param.scalar() else {
            continue;
        };
        if RESERVED_STEP_KEYS.contains(&param) {
            continue;
        }
        if class_of(held).is_some() {
            marker_nodes(format!("{name}.{param}"), held, held, true, found, insides);
            continue;
        }
        match &held.yaml {
            Yaml::Seq(members) => {
                for (index, item) in members.iter().enumerate() {
                    if class_of(item).is_some() {
                        marker_nodes(
                            format!("{name}.{param}[{index}]"),
                            item,
                            item,
                            true,
                            found,
                            insides,
                        );
                    }
                }
            }
            Yaml::Map(pairs) if held.tag.is_none() => {
                for (sub, item) in pairs {
                    if let (Some(sub), Some(_)) = (sub.scalar(), class_of(item)) {
                        marker_nodes(
                            format!("{name}.{param}.{sub}"),
                            item,
                            item,
                            true,
                            found,
                            insides,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

impl<'a> Found<'a> {
    /// The marker its parameters are set on: a step's `op`, a card itself.
    pub(crate) fn marker(&self) -> Option<(&'a Node, &'a Node)> {
        if self.step {
            pair(self.value, "op")
        } else {
            Some((self.key, self.value))
        }
    }
}

/// Every node, in the order Python's model has them: the objects at the top with the markers
/// inside them, the steps, and the synthetic `<host>` of a contract: what the graph takes.
fn node_names(root: Option<&Node>, stem: &str) -> Vec<String> {
    let Some(root) = root else {
        return Vec::new();
    };
    let host = cards_of(root).iter().any(|(_, value)| is_contract(value));
    let mut names: Vec<String> = nodes_of(root, stem)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    if host {
        names.push(HOST.to_owned());
    }
    names
}

/// The node `node`, refused naming the nodes there are (`Model.node`).
pub(crate) fn find<'a>(root: Option<&'a Node>, stem: &str, node: &str) -> Result<Found<'a>, Error> {
    root.and_then(|root| {
        nodes_of(root, stem)
            .into_iter()
            .find(|(name, _)| name == node)
            .map(|(_, found)| found)
    })
    .ok_or_else(|| {
        Error::Key(format!(
            "no node {} (the nodes are: {})",
            repr(node),
            repr_list(node_names(root, stem).iter().map(String::as_str))
        ))
    })
}

/// Refuse to remove a node written inside another that is no member of an op list.
fn refuse_member(found: Found, name: &str) -> Result<(), Error> {
    if found.nested {
        return Err(Error::Value(format!(
            "{name} is a member of an object, not a flow step — the Rust server does not add or \
             remove one"
        )));
    }
    Ok(())
}

/// Refuse to write the synthetic `<host>` (`HOST_NOT_A_NODE`): it is drawn, never written.
fn refuse_host(root: Option<&Node>, stem: &str, name: &str) -> Result<(), Error> {
    if name == HOST && node_names(root, stem).iter().any(|node| node == HOST) {
        return Err(Error::Value(format!(
            "{name} is the host's side of the graph, not a node of the document"
        )));
    }
    Ok(())
}

/// Refuse a name another node has (`_refuse_taken`).
fn refuse_taken(root: Option<&Node>, stem: &str, name: &str) -> Result<(), Error> {
    let names = node_names(root, stem);
    if names.iter().any(|node| node == name) {
        return Err(Error::Value(format!(
            "{} is already a node (the nodes are: {})",
            repr(name),
            repr_list(names.iter().map(String::as_str))
        )));
    }
    Ok(())
}

/// Where the node is located: a card's marker, a step's as [`step_loc`] has it.
pub(crate) fn node_loc(graph: &Path, text: &str, found: Found) -> Result<String, Error> {
    if found.step {
        return step_loc(graph, text, found.value);
    }
    Ok(located(
        &absolute(graph)?.to_string_lossy(),
        text,
        marker_start(text, found.key, found.value),
    ))
}

/// Where the step is located, as its node is: its op's marker, else its own mapping.
fn step_loc(graph: &Path, text: &str, step: &Node) -> Result<String, Error> {
    let at = match pair(step, "op") {
        Some((key, op)) => marker_start(text, key, op),
        None => step.tag_at.unwrap_or(step.start),
    };
    Ok(located(&absolute(graph)?.to_string_lossy(), text, at))
}

/// Refuse every change of a graph that offers its settings only (`_structural`) — before any
/// check of the change's own.
pub(crate) fn refuse_locked(graph: &Path, text: &str) -> Result<(), Error> {
    let declared = declared_settings(text, &graph.to_string_lossy(), &setting_nodes(graph)?);
    if declared.mode == SETTINGS_ONLY {
        return Err(Error::Value(LOCKED.replace("{name}", &stem(graph))));
    }
    Ok(())
}

/// Refuse a change of steps written on one line (`_refuse_one_line`).
fn refuse_one_line(graph: &Path, text: &str, root: &Node, what: &str) -> Result<(), Error> {
    let Some(flow) = root.get("flow") else {
        return Ok(());
    };
    if !one_line(text, flow) {
        return Ok(());
    }
    let at = located(&absolute(graph)?.to_string_lossy(), text, flow.start);
    Err(Error::Value(format!(
        "{at}: the steps of the flow are written on one line ({{…}}) — spell them as a block \
         mapping, one step per line, to {what}"
    )))
}

/// The edit re-pointing the spelled `outputs:` from `old` to `new` (`_result_edit`).
fn outputs_edit(root: &Node, old: &str, new: &str) -> Option<Edit> {
    root.get("outputs")
        .filter(|outputs| outputs.scalar() == Some(old))
        .map(|outputs| replace_scalar_edit(outputs, new))
}

/// `values` as one flow mapping, `{a: 1, b: x}` (`spell_mapping`).
pub(crate) fn spell_mapping(values: &[(&str, Value)]) -> Result<String, Error> {
    let spelled: Result<Vec<String>, Error> = values
        .iter()
        .map(|(key, value)| Ok(format!("{key}: {}", spell(value)?)))
        .collect();
    Ok(format!("{{{}}}", spelled?.join(", ")))
}

/// Add a step of `class_path` named `name` after the step `after` and write it
/// (`Graph.add_step`): the step that read `after` now reads the new one, and `outputs:` moves to
/// it when `after` was the tail. Answers the new step's name and the files written.
pub(crate) fn add_step(
    graph: &Path,
    name: &str,
    after: &str,
    class_path: &str,
    params: &[(&str, Value)],
) -> Result<(String, Vec<PathBuf>), Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let root = composed(graph, &text)?;
    let steps = steps_of(root.as_ref());
    let found = find(root.as_ref(), &stem(graph), after)?;
    if declared_kind(class_path).is_some_and(|kind| kind != "op") {
        return add_node(graph, class_path, params);
    }
    if op_member(after).is_some() {
        return add_member(graph, after, class_path, params);
    }
    if !found.step {
        return Err(Error::Value(format!(
            "{} is not a flow step (the steps are: {})",
            repr(after),
            repr_list(steps.iter().filter_map(|(name, _)| name.scalar()))
        )));
    }
    let (anchor_key, anchor) = (found.key, found.value);
    if name.is_empty() {
        return Err(Error::Value(format!(
            "a new flow step needs a name — after {}, it has none",
            repr(after)
        )));
    }
    let local = match name.rsplit_once('/') {
        None => name,
        Some(("", tail)) => tail,
        Some((_, tail)) => {
            return Err(Error::Value(format!(
                "{} is not a name on the level of {} — name it {}",
                repr(name),
                repr(after),
                repr(tail)
            )))
        }
    };
    refuse_taken(root.as_ref(), &stem(graph), local)?;
    let root = root.as_ref().expect("a graph with a step has a root");
    refuse_one_line(graph, &text, root, "add a step")?;
    let indent = " ".repeat(anchor_key.col - 1);
    let lines = vec![
        format!("{indent}{local}:"),
        format!(
            "{indent}  op: !class:{class_path} {}",
            spell_mapping(params)?
        ),
        format!("{indent}  from: {after}"),
    ];
    let mut edits = vec![insert_lines_edit(
        &text,
        pair_stop_line(&text, anchor_key, anchor),
        &lines,
    )];
    let position = steps
        .iter()
        .position(|(key, _)| key.scalar() == Some(after))
        .unwrap_or_default();
    match steps.get(position + 1) {
        Some((_, following)) => {
            if let Some(reads) = following
                .get("from")
                .filter(|reads| reads.scalar() == Some(after))
            {
                edits.push(replace_scalar_edit(reads, local));
            }
        }
        None => edits.extend(outputs_edit(root, after, local)),
    }
    let patched = apply(&text, &edits);
    let what = format!("add_step {} after {}", repr(local), repr(after));
    check(
        graph,
        Some(&patched),
        None,
        &what,
        &step_loc(graph, &text, anchor)?,
        &[],
    )?;
    Ok((
        local.to_owned(),
        written(graph, &patched)?.into_iter().collect(),
    ))
}

/// Remove the step `name` and write it (`Graph.remove_step`): what read it now reads what it
/// read from, and `outputs:` moves to that step when the removed one was the output.
pub(crate) fn remove_step(graph: &Path, name: &str) -> Result<Vec<PathBuf>, Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let patched = without_step(graph, &text, name)?;
    Ok(written(graph, &patched)?.into_iter().collect())
}

/// Remove several nodes as ONE edit, all of them or none (`Graph.remove_steps`): the last in the
/// document first, each as [`remove_step`] removes it. A step inside a subgraph that goes too
/// goes with it.
pub(crate) fn remove_steps(graph: &Path, names: &[&str]) -> Result<Vec<PathBuf>, Error> {
    let mut text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    if names.is_empty() {
        return Err(Error::Value("remove needs at least one node".to_owned()));
    }
    let root = composed(graph, &text)?;
    for name in names {
        refuse_host(root.as_ref(), &stem(graph), name)?;
        find(root.as_ref(), &stem(graph), name)?;
    }
    let within = |name: &str, other: &str| {
        name.strip_prefix(other)
            .is_some_and(|rest| rest.starts_with('/'))
    };
    let mut removed: Vec<&str> = names
        .iter()
        .filter(|name| !names.iter().any(|other| within(name, other)))
        .copied()
        .collect();
    let order = node_names(root.as_ref(), &stem(graph));
    removed.sort_by_key(|name| std::cmp::Reverse(order.iter().position(|node| node == name)));
    removed.dedup();
    refuse_inside(graph, &removed)?;
    for name in removed {
        text = without_step(graph, &text, name)?;
    }
    Ok(written(graph, &text)?.into_iter().collect())
}

/// `text` without the node `name`, checked against `text` as it is.
fn without_step(graph: &Path, text: &str, name: &str) -> Result<String, Error> {
    let root = composed(graph, text)?;
    refuse_host(root.as_ref(), &stem(graph), name)?;
    let found = find(root.as_ref(), &stem(graph), name)?;
    if op_member(name).is_some() {
        let patched = without_member(graph, text, name)?;
        let what = format!("remove {}", repr(name));
        let loc = node_loc(graph, text, found)?;
        check_against(graph, Some(text), Some(&patched), None, &what, &loc, &[])?;
        return Ok(patched);
    }
    refuse_member(found, name)?;
    let root = root.as_ref().expect("a graph with a node has a root");
    if !found.step {
        return without_card(graph, text, found, name);
    }
    let steps = steps_of(Some(root));
    let (key, step) = (found.key, found.value);
    refuse_one_line(graph, text, root, "remove a step")?;
    let position = steps
        .iter()
        .position(|(other, _)| other.scalar() == Some(name))
        .unwrap_or_default();
    let upstream = match step.get("from") {
        Some(reads) => reads.scalar().map(str::to_owned),
        None if position > 0 => steps[position - 1].0.scalar().map(str::to_owned),
        None => None,
    };
    let mut edits = vec![remove_pair_edit(text, key, step)];
    for (other, value) in &steps {
        if other.scalar() == Some(name) || value.pairs().is_none() {
            continue;
        }
        if let Some(reads) = value
            .get("from")
            .filter(|reads| reads.scalar() == Some(name))
        {
            match &upstream {
                Some(upstream) => edits.push(replace_scalar_edit(reads, upstream)),
                None => edits.extend(drop_pair_edit(text, value, "from")),
            }
        }
    }
    let output = match root.get("outputs").and_then(Node::scalar) {
        Some(spelled) if !spelled.is_empty() => spelled,
        _ => steps
            .last()
            .and_then(|(last, _)| last.scalar())
            .unwrap_or_default(),
    };
    if output == name {
        let Some(upstream) = &upstream else {
            return Err(Error::Value(format!(
                "{} is the only step of the flow — nothing would be left to output",
                repr(name)
            )));
        };
        edits.extend(outputs_edit(root, name, upstream));
    }
    let patched = apply(text, &edits);
    let what = format!("remove_step {}", repr(name));
    let loc = step_loc(graph, text, step)?;
    check_against(graph, Some(text), Some(&patched), None, &what, &loc, &[])?;
    Ok(patched)
}

/// `text` without the card `found`, named `name` (`_remove_card`): its key's lines go, and
/// every `!ref:<name>` with it — its pair, or its list item — and the name in what the contract
/// gives, so what read it is left unwired,
/// its required input open (allowed). Refused, changing nothing: the graph's contract (it says
/// what the graph takes and gives), and a card a text reads another way (`"${ref:<name>}"` inside
/// a value, `_ref_: <name>`) — that line is the person's to change first.
fn without_card(graph: &Path, text: &str, found: Found, name: &str) -> Result<String, Error> {
    if is_contract(found.value) {
        return Err(Error::Value(format!(
            "{name} is the graph's root — it says what the graph takes and gives; it can't be \
             removed"
        )));
    }
    let Some(root) = composed(graph, text)? else {
        return Ok(text.to_owned());
    };
    let file = absolute(graph)?.to_string_lossy().into_owned();
    let mut edits = vec![remove_pair_edit(text, found.key, found.value)];
    reference_edits(text, &file, &root, found.value, name, &mut edits)?;
    let model = derive(graph, Some(text)).ok();
    if let Some((contract, (_, marker))) = model
        .as_ref()
        .and_then(|model| model.contract.as_ref())
        .zip(
            cards_of(&root)
                .into_iter()
                .find(|(_, card)| is_contract(card)),
        )
    {
        for line in given_lines(&contract.sides.given) {
            if line.entry.is_empty() && line.read_from == name {
                edits.extend(unwire_edits(text, marker, &line.name).map_err(Error::Value)?);
            }
        }
    }
    let patched = apply(text, &edits);
    let allow = model.map(|model| model.filled_by(name)).unwrap_or_default();
    let what = format!("remove {name}");
    let loc = node_loc(graph, text, found)?;
    check_against(graph, Some(text), Some(&patched), None, &what, &loc, &allow)?;
    Ok(patched)
}

/// The edits dropping every `!ref:<name>` under `node` outside the card `card` — its pair, or
/// its list item; refused naming the place when a text reads the card another way.
fn reference_edits(
    text: &str,
    file: &str,
    node: &Node,
    card: &Node,
    name: &str,
    edits: &mut Vec<Edit>,
) -> Result<(), Error> {
    let tag = format!("!ref:{name}");
    let inside = |value: &Node| value.start >= card.start && value.end <= card.end;
    let at = |value: &Node| located(file, text, value.tag_at.unwrap_or(value.start));
    let read = |value: &Node| -> Result<(), Error> {
        if let (Some(spelled), None) = (value.scalar(), &value.tag) {
            if spelled.contains(&format!("${{ref:{name}}}")) {
                return Err(Error::Value(format!(
                    "{} reads {name} inside its text — change that line first, then remove {name}",
                    at(value)
                )));
            }
        }
        Ok(())
    };
    match &node.yaml {
        Yaml::Map(pairs) => {
            for (key, value) in pairs {
                read(value)?;
                if key.scalar() == Some("_ref_")
                    && scalars(value)
                        .iter()
                        .any(|scalar| scalar.scalar() == Some(name))
                {
                    return Err(Error::Value(format!(
                        "{} names {name} — change that line first, then remove {name}",
                        at(value)
                    )));
                }
                if value.tag.as_deref() == Some(tag.as_str()) && !inside(value) {
                    if let Some(key) = key.scalar() {
                        edits.extend(drop_pair_edit(text, node, key));
                    }
                    continue;
                }
                reference_edits(text, file, value, card, name, edits)?;
            }
        }
        Yaml::Seq(items) => {
            for (index, item) in items.iter().enumerate() {
                read(item)?;
                if item.tag.as_deref() == Some(tag.as_str()) && !inside(item) {
                    edits.extend(drop_item_edit(text, node, index));
                    continue;
                }
                reference_edits(text, file, item, card, name, edits)?;
            }
        }
        Yaml::Scalar(_) => {}
    }
    Ok(())
}

/// The scalar `node`, or the scalar members of the sequence `node`.
fn scalars(node: &Node) -> Vec<&Node> {
    match &node.yaml {
        Yaml::Scalar(_) => vec![node],
        Yaml::Seq(members) => members.iter().filter(|m| m.scalar().is_some()).collect(),
        Yaml::Map(_) => Vec::new(),
    }
}

/// Rename the node `old` to `new` and write it (`Graph.rename_node`): its key, and every
/// `from:` / `merge_from:` / `bind:` / `!ref:` / `outputs:` that names it. A settings line
/// naming the old step is not rewritten: the rename is refused while one does.
pub(crate) fn rename_node(graph: &Path, old: &str, new: &str) -> Result<Vec<PathBuf>, Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let root = composed(graph, &text)?;
    refuse_host(root.as_ref(), &stem(graph), old)?;
    let loc = node_loc(graph, &text, find(root.as_ref(), &stem(graph), old)?)?;
    let local = match new.rsplit_once('/') {
        None => new,
        Some(("", tail)) => tail,
        Some(_) => {
            return Err(Error::Value(format!(
                "{loc}: {old} can only be renamed on its own level — a name without '/', not {}",
                repr(new)
            )))
        }
    };
    refuse_taken(root.as_ref(), &stem(graph), local)?;
    if old.contains('[') {
        return Err(Error::Value(format!(
            "{old} is a list member, named by its position — move it instead"
        )));
    }
    if old.contains('.') {
        return Err(Error::Value(format!(
            "{old} is nested and named by the slot it fills — rename the slot's owner instead"
        )));
    }
    let root = root.as_ref().expect("a graph with a node has a root");
    let patched = rename(&text, root, old, local);
    let what = format!("rename {} to {}", repr(old), repr(local));
    check(graph, Some(&patched), None, &what, &loc, &[])?;
    Ok(written(graph, &patched)?.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::where_free;

    // Python: tests/test_flow_document_document.py — `_where_free` takes a location out of a
    // problem's message, so a problem an edit only moved is not gained.
    #[test]
    fn a_location_is_taken_out_of_a_message() {
        assert_eq!(
            where_free("/x/g.yaml:10:9: keep: refused"),
            "<loc>: keep: refused"
        );
        assert_eq!(where_free("no node 'a'"), "no node 'a'");
    }
}
