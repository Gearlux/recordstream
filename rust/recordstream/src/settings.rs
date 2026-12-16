//! A graph's settings file: the settings its contract or its `app:` block declares, the lines a
//! settings file may hold, and a line laid over a text — `flow/settings.py`, word for word.

use std::path::{Path, PathBuf};

use confluid::global_registry;
use indexmap::IndexMap;

use crate::error::Error;
use crate::value::Value;
use crate::yamltext::{apply, compose, replace_value_edit, spell_text, Node, Yaml};

/// The suffix of a graph's settings file (`view.yaml` → `view.settings.yaml`).
pub(crate) const SETTINGS_SUFFIX: &str = ".settings.yaml";
/// The parameter a branch's gate sets: never a setting.
pub(crate) const GATE_PARAM: &str = "requires";
/// Constructor parameters another node is wired into, by name: never a setting.
pub(crate) const WIRED_SLOTS: [&str; 8] = [
    "source",
    "sources",
    "stream",
    "streams",
    "sink",
    "op",
    "ops",
    "transforms",
];
/// The two halves of a range, which name ONE setting.
const RANGE_HALVES: [&str; 2] = ["__lo", "__hi"];
const FLOW: &str = "flow";
const OP: &str = "op";
const APP: &str = "app";
const INPUTS: &str = "inputs";
const MODE: &str = "graph";
/// What a graph lets a person change, by the word its `app: {graph: …}` gives.
pub(crate) const GRAPH_MODES: [&str; 2] = ["editable", SETTINGS_ONLY];
/// The mode of a graph that offers its settings only: every other change is refused.
pub(crate) const SETTINGS_ONLY: &str = "settings-only";
/// The refusal of a change to a graph that offers its settings only.
pub(crate) const LOCKED: &str =
    "{name} offers its settings only — its graph is fixed where it is shipped";

/// One node of a graph: its name, its class and the parameters a value is typed into.
pub(crate) struct SettingNode {
    pub(crate) name: String,
    pub(crate) class_path: String,
    pub(crate) params: Vec<String>,
}

/// One setting: a node's parameter and the key that names it in the settings file.
#[derive(Clone)]
pub(crate) struct SettingField {
    pub(crate) param: String,
    pub(crate) key: String,
    /// Blank for a value at the top of the graph (`batch_size: 8`).
    pub(crate) node: String,
}

/// A graph's settings, as its contract's `takes` block or its `app:` block declares them.
pub(crate) struct Declared {
    /// What the graph lets a person change (one of [`GRAPH_MODES`]).
    pub(crate) mode: &'static str,
    /// The located problem of every entry that names nothing, and of a mode word the graph does
    /// not know.
    pub(crate) problems: Vec<String>,
    pub(crate) fields: Vec<SettingField>,
    /// `(node, param)` no setting can reach, with why.
    pub(crate) unaddressable: IndexMap<(String, String), String>,
    /// A parameter one node alone has → its setting's key.
    bare: IndexMap<String, String>,
    /// A declared parameter several nodes have → why a bare line is refused.
    ambiguous: IndexMap<String, String>,
}

/// The settings file of `graph`: beside it, under its name.
pub(crate) fn settings_path(graph: &Path) -> PathBuf {
    graph
        .with_extension("")
        .with_extension(&SETTINGS_SUFFIX[1..])
}

/// The graph a settings file belongs to, by name (`view.settings.yaml` → `view`).
pub(crate) fn graph_name(settings: &Path) -> String {
    let name = settings
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    match name.strip_suffix(SETTINGS_SUFFIX) {
        Some(stem) => stem.to_owned(),
        None => settings
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default(),
    }
}

/// The held document that is `graph` with `settings` over it: its path, beside the settings
/// under a hidden name, and its text, confluid's `include:` of the two in that order.
pub(crate) fn composed(graph: &Path, settings: &Path) -> (PathBuf, String) {
    let folder = settings.parent().unwrap_or(Path::new("."));
    let wrapper = folder.join(format!(".{}.composed.yaml", graph_name(settings)));
    let quoted = |path: &Path| json_string(&path.to_string_lossy());
    (
        wrapper,
        format!("include: [{}, {}]\n", quoted(graph), quoted(settings)),
    )
}

/// confluid's directive naming the files a document includes — how a graph names its settings
/// file.
pub(crate) const INCLUDE_KEY: &str = "include";
/// The include a graph names its settings file in when it already holds an `include:`
/// (`SETTINGS_INCLUDE_KEY`): confluid reads every `include-<name>:` key as an include, pasted
/// where it stands, so no key is written twice.
pub(crate) const SETTINGS_INCLUDE_KEY: &str = "include-settings";

/// Whether `key` is an include of its mapping: `include:` or a named `include-<name>:`.
pub(crate) fn is_include_key(key: &str) -> bool {
    confluid::keys::is_include_key(key)
}

/// Whether the top-level `key` is one of the document's own words, never a node (`_not_a_node`).
pub(crate) fn not_a_node(key: &str) -> bool {
    crate::document::TOP_LEVEL_NOT_NODES.contains(&key) || is_include_key(key)
}

/// Whether `path` is a graph's settings file (never a graph of its own).
pub(crate) fn is_settings_file(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.to_string_lossy().ends_with(SETTINGS_SUFFIX))
}

/// The graph text's top mapping (`None` for a text that holds none) — `_include_pair`.
fn include_root(text: &str) -> Option<Node> {
    if text.trim().is_empty() {
        return None;
    }
    compose(text)
        .ok()
        .flatten()
        .filter(|root| root.pairs().is_some())
}

/// The file names an `include:` value spells: one name, or a list of them (`_named`).
fn include_names(value: &Node) -> Vec<String> {
    match &value.yaml {
        Yaml::Scalar(name) => vec![name.clone()],
        Yaml::Seq(items) => items
            .iter()
            .filter_map(|item| item.scalar().map(str::to_owned))
            .collect(),
        Yaml::Map(_) => Vec::new(),
    }
}

/// `name` under `folder`, `~` expanded, made absolute as Python's `Path.resolve()` makes it.
fn under(folder: &Path, name: &str) -> PathBuf {
    let expanded = match (name.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ if name == "~" => std::env::var_os("HOME").map_or_else(|| name.into(), PathBuf::from),
        _ => PathBuf::from(name),
    };
    let joined = folder.join(expanded);
    absolute(&joined).unwrap_or(joined)
}

/// `path` made absolute (`Path.resolve()`); itself when its folder is not there.
fn absolute(path: &Path) -> Result<PathBuf, Error> {
    crate::graph::absolute(path)
}

/// The settings file `graph` names in its own `include:` line — the included file whose name
/// ends in `.settings.yaml`, resolved against the graph's folder — or `None` for a graph that
/// includes none (`included_settings`). Nothing is found by a naming rule: a settings file the
/// graph does not include is no part of it.
///
/// `text` is the graph's text when it is held (an edit's candidate, not written); else the file
/// is read.
pub(crate) fn included_settings(
    graph: &Path,
    text: Option<&str>,
) -> Result<Option<PathBuf>, Error> {
    let read;
    let text = match text {
        Some(text) => text,
        None => {
            read = crate::session::read_text(graph)?;
            &read
        }
    };
    let Some(root) = include_root(text) else {
        return Ok(None);
    };
    let folder = folder_of(graph);
    // the last include: first — confluid reads each where it stands
    Ok(include_pairs(&root)
        .into_iter()
        .rev()
        .flat_map(|(_, value)| include_names(value))
        .find(|name| is_settings_file(Path::new(name.as_str())))
        .map(|name| under(&folder, &name)))
}

/// The top-level include pairs of `root`, in their order (`_include_pairs`): `include:` and
/// every named `include-<name>:`, each pasted where it stands.
fn include_pairs(root: &Node) -> Vec<(&Node, &Node)> {
    root.pairs()
        .unwrap_or_default()
        .iter()
        .filter(|(key, _)| key.scalar().is_some_and(is_include_key))
        .map(|(key, value)| (key, value))
        .collect()
}

/// The folder of `graph`, made absolute.
fn folder_of(graph: &Path) -> PathBuf {
    let whole = absolute(graph).unwrap_or_else(|_| graph.to_path_buf());
    whole
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

/// The graph `text` naming `settings` in its `include:` line — `text` itself when it does
/// already (`include_settings`). The line is the graph's LAST top-level pair, so each setting
/// wins over what the graph spells (confluid pastes an include at its line; position is its one
/// precedence). A graph whose last pair is an `include:` gets the settings added after the files
/// it names; any other gets an `include: <name>` line of its own appended — after an `include:`
/// of a base written first and overridden below it too, since confluid reads each `include:`
/// where it stands. The name is relative to the graph's folder.
///
/// Refused when the text holds no top mapping.
pub(crate) fn include_settings(text: &str, graph: &Path, settings: &Path) -> Result<String, Error> {
    let folder = folder_of(graph);
    let target = absolute(settings).unwrap_or_else(|_| settings.to_path_buf());
    let name = match target.strip_prefix(&folder) {
        Ok(relative) => relative.to_string_lossy().into_owned(),
        Err(_) => target.to_string_lossy().into_owned(),
    };
    let Some(root) = include_root(text) else {
        return Err(Error::Value(format!(
            "{}: holds no mapping to include {name} in",
            graph.display()
        )));
    };
    let pairs = include_pairs(&root);
    let named = |value: &Node| {
        include_names(value)
            .into_iter()
            .any(|item| under(&folder, &item) == target)
    };
    if pairs.iter().any(|(_, value)| named(value)) {
        return Ok(text.to_owned());
    }
    let last = root.pairs().and_then(<[(Node, Node)]>::last);
    if let (Some((key, value)), Some((last_key, _))) = (pairs.last(), last) {
        if std::ptr::eq(*key, last_key) {
            let listed: Vec<Value> = include_names(value)
                .into_iter()
                .chain([name])
                .map(Value::Text)
                .collect();
            let spelled = spell(&Value::List(listed))?;
            return Ok(apply(
                text,
                &[replace_value_edit(text, key, value, &spelled)],
            ));
        }
    }
    let lead = if text.ends_with('\n') || text.is_empty() {
        ""
    } else {
        "\n"
    };
    let taken: Vec<&str> = pairs.iter().filter_map(|(key, _)| key.scalar()).collect();
    let key_name = [INCLUDE_KEY.to_owned(), SETTINGS_INCLUDE_KEY.to_owned()]
        .into_iter()
        .chain((2..taken.len() + 3).map(|n| format!("{SETTINGS_INCLUDE_KEY}-{n}")))
        .find(|candidate| !taken.contains(&candidate.as_str()))
        .expect("more candidates than keys taken");
    Ok(format!(
        "{text}{lead}{key_name}: {}\n",
        spell_text(&name, false)
    ))
}

/// Write the settings `text` of `graph` and make the graph include it ([`include_settings`]),
/// so the graph file alone is the whole document (`write_settings`): `settings` is the file the
/// graph includes, else `<graph>.settings.yaml` beside it (where a new one is put). An empty
/// text is written as an empty file — the graph names it. Answers the files written.
pub(crate) fn write_settings(
    graph: &Path,
    text: &str,
    settings: Option<&Path>,
) -> Result<Vec<PathBuf>, Error> {
    let file = match settings {
        Some(settings) => settings.to_path_buf(),
        None => included_settings(graph, None)?.unwrap_or_else(|| settings_path(graph)),
    };
    let graph_text = crate::session::read_text(graph)?;
    let including = include_settings(&graph_text, graph, &file)?;
    let mut written = Vec::new();
    if std::fs::read_to_string(&file).ok().as_deref() != Some(text) {
        write(&file, text)?;
        written.push(file);
    }
    if including != graph_text {
        write(graph, &including)?;
        written.push(graph.to_path_buf());
    }
    Ok(written)
}

fn write(file: &Path, text: &str) -> Result<(), Error> {
    std::fs::write(file, text).map_err(|error| Error::Value(format!("{}: {error}", file.display())))
}

fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn short(class_path: &str) -> &str {
    class_path.rsplit('.').next().unwrap_or(class_path)
}

/// The parameter an `app:` entry names among `known`: itself, or `<param>` for a range's half.
fn field_param(param: &str, known: &[String]) -> Option<String> {
    if known.iter().any(|name| name == param) {
        return Some(param.to_owned());
    }
    RANGE_HALVES.iter().find_map(|half| {
        let whole = param.strip_suffix(half)?;
        known
            .iter()
            .any(|name| name == whole)
            .then(|| whole.to_owned())
    })
}

/// What the graph `text` (the file `file`) lets a person change — its `app: {graph: …}` word,
/// `editable` without one — and the located problem of a word that is not one of
/// [`GRAPH_MODES`] (the graph is then `editable`): `graph_mode`.
fn graph_mode(root: Option<&Node>, file: &str) -> (&'static str, Option<String>) {
    let Some(word) = root
        .and_then(|root| root.get(APP))
        .and_then(|app| app.get(MODE))
    else {
        return (GRAPH_MODES[0], None);
    };
    if let Some(known) = GRAPH_MODES
        .iter()
        .find(|mode| word.scalar() == Some(**mode))
    {
        return (known, None);
    }
    let spelled = word.scalar().unwrap_or("a block");
    (
        GRAPH_MODES[0],
        Some(format!(
            "{}: graph: {spelled} is not what a graph lets a person change — one of: {}",
            word.at(file),
            GRAPH_MODES.join(", ")
        )),
    )
}

/// One setting a contract's `takes` names: where it is written, the node or class and the
/// parameter it splits into, and whether it may be an object of the graph.
struct Named<'a> {
    node: &'a Node,
    word: &'a str,
    param: &'a str,
    spelled: &'a str,
    may_be_object: bool,
}

/// What the `takes` block of the graph's contract names for a person to set, in the order a form
/// shows it (`_taken_settings`): the model, each method with its parameters, then the parameters.
/// What is no name is left out: the contract itself refuses it, in its own words.
fn taken_settings(root: &Node) -> Vec<Named<'_>> {
    fn take<'a>(node: Option<&'a Node>, may_be_object: bool, found: &mut Vec<Named<'a>>) {
        match node.map(|node| (node, &node.yaml)) {
            Some((_, Yaml::Seq(members))) => {
                for one in members {
                    take(Some(one), false, found);
                }
            }
            Some((node, Yaml::Scalar(spelled))) if !spelled.is_empty() => {
                let (word, param) = spelled.rsplit_once('.').unwrap_or(("", spelled));
                found.push(Named {
                    node,
                    word,
                    param,
                    spelled,
                    may_be_object,
                });
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    let Some(takes) = crate::document::cards_of(root)
        .into_iter()
        .find(|(_, card)| crate::document::is_contract(card))
        .and_then(|(_, contract)| contract.get("takes"))
    else {
        return found;
    };
    take(takes.get("model"), true, &mut found);
    for (_, method) in takes
        .get("methods")
        .and_then(Node::pairs)
        .unwrap_or_default()
    {
        take(method.get("pick"), false, &mut found);
        take(method.get("parameters"), false, &mut found);
    }
    take(takes.get("parameters"), false, &mut found);
    found
}

/// The settings the graph `text` (the file `file`) declares, resolved against its `nodes`
/// (`declared_settings`): what its contract's `takes` names, else its `app: inputs`. An
/// entry that names nothing is a located problem, never a refusal.
pub(crate) fn declared_settings(text: &str, file: &str, nodes: &[SettingNode]) -> Declared {
    let root = compose(text).ok().flatten();
    let (mode, mode_problem) = graph_mode(root.as_ref(), file);
    let mut declared = Declared {
        mode,
        problems: mode_problem.into_iter().collect(),
        fields: Vec::new(),
        unaddressable: IndexMap::new(),
        bare: IndexMap::new(),
        ambiguous: IndexMap::new(),
    };
    let Some(root) = root else {
        return declared;
    };
    let inputs = root
        .get(APP)
        .and_then(|app| app.get(INPUTS))
        .and_then(|inputs| match &inputs.yaml {
            Yaml::Seq(members) => Some((inputs, members.as_slice())),
            _ => None,
        });
    let taken = taken_settings(&root);
    let mut listed = inputs.map_or(&[][..], |(_, members)| members);
    if let (Some((inputs, [_, ..])), false) = (inputs, taken.is_empty()) {
        declared.problems.push(format!(
            "{}: the graph lists its settings twice, as app: inputs and in what its contract takes",
            inputs.at(file)
        ));
        listed = &[];
    }
    if taken.is_empty() && listed.is_empty() {
        return declared;
    }
    let top: Vec<&str> = root
        .pairs()
        .map(|pairs| pairs.iter().filter_map(|(key, _)| key.scalar()).collect())
        .unwrap_or_default();
    let steps: Vec<&str> = root
        .get(FLOW)
        .and_then(Node::pairs)
        .map(|pairs| {
            pairs
                .iter()
                .filter(|(_, value)| value.pairs().is_some() && value.get(OP).is_some())
                .filter_map(|(key, _)| key.scalar())
                .collect()
        })
        .unwrap_or_default();
    let classed: Vec<&SettingNode> = nodes
        .iter()
        .filter(|node| !node.class_path.is_empty())
        .collect();
    let mut users: IndexMap<&str, Vec<&str>> = IndexMap::new();
    for node in &classed {
        users
            .entry(node.class_path.as_str())
            .or_default()
            .push(node.name.as_str());
    }
    let mut classes: Vec<&str> = classed.iter().map(|node| short(&node.class_path)).collect();
    classes.sort_unstable();
    classes.dedup();
    let classes = if classes.is_empty() {
        "none".to_owned()
    } else {
        classes.join(", ")
    };
    // The head of a named node's key — a flow step, a top-level object — and `None` for any other.
    let by_name = |node: &SettingNode| -> Option<String> {
        if steps.contains(&node.name.as_str()) {
            return Some(format!("{FLOW}.{}.{OP}", node.name));
        }
        if top.contains(&node.name.as_str()) && !node.name.contains(['.', '[', '/']) {
            return Some(node.name.clone());
        }
        None
    };
    let owner = |node: &SettingNode| -> Option<String> {
        by_name(node).or_else(|| {
            (users[node.class_path.as_str()].len() == 1).then(|| short(&node.class_path).to_owned())
        })
    };
    let named: IndexMap<&str, &SettingNode> = classed
        .iter()
        .filter(|node| by_name(node).is_some())
        .map(|node| (node.name.as_str(), *node))
        .collect();
    let mut names: Vec<&str> = named.keys().copied().collect();
    names.sort_unstable();
    let names = if names.is_empty() {
        "none".to_owned()
    } else {
        names.join(", ")
    };
    let known_names = format!("its named nodes are: {names}; its classes are: {classes}");

    let what = if taken.is_empty() {
        "app input"
    } else {
        "parameter"
    };
    let entries = taken
        .iter()
        .map(|one| (one.node, Some(one)))
        .chain(listed.iter().map(|entry| (entry, None)));
    let mut at_top: Vec<(String, String)> = Vec::new();
    for (entry, one) in entries {
        let loc = entry.at(file);
        let (word, param, spelled) = match one {
            Some(one) => (one.word, one.param, one.spelled.to_owned()),
            None => match app_entry(entry) {
                Some([word, param]) => (word, param, format!("[{word}, {param}]")),
                None => {
                    declared.problems.push(format!(
                        "{loc}: an app input is a [node, param] or [Class, param] pair"
                    ));
                    continue;
                }
            },
        };
        let may_be_object = one.is_some_and(|one| one.may_be_object);
        if param == GATE_PARAM {
            declared.problems.push(format!(
                "{loc}: the {what} {spelled} is the gate a branch sets, not a setting — it is \
                 never a field"
            ));
            continue;
        }
        if one.is_some() && word.is_empty() {
            // a value at the top of the graph, set by its own key
            let is_object = classed.iter().any(|node| node.name == param)
                || root.get(param).is_some_and(|held| {
                    held.tag
                        .as_deref()
                        .is_some_and(|tag| tag.starts_with("!class:"))
                });
            if !top.contains(&param) {
                declared.problems.push(format!(
                    "{loc}: the {what} {spelled} is nothing at the top of this graph"
                ));
            } else if is_object && !may_be_object {
                declared.problems.push(format!(
                    "{loc}: the {what} {spelled} is an object of this graph, not a value"
                ));
            } else if !is_object && !declared.fields.iter().any(|field| field.key == param) {
                at_top.push((param.to_owned(), loc));
                declared.fields.push(SettingField {
                    key: param.to_owned(),
                    param: param.to_owned(),
                    node: String::new(),
                });
            }
            continue;
        }
        let mut matched: Vec<&SettingNode> = classed
            .iter()
            .copied()
            .filter(|node| word == node.class_path || word == short(&node.class_path))
            .collect();
        if let Some(node) = named.get(word) {
            if !matched.is_empty() {
                declared.problems.push(format!(
                    "{loc}: the {what} {spelled} names both the node {word} and the class \
                     {word} — give the node another name"
                ));
                continue;
            }
            matched = vec![*node];
        }
        let Some(first) = matched.first() else {
            declared.problems.push(format!(
                "{loc}: the {what} {spelled} names no node of this graph ({known_names})"
            ));
            continue;
        };
        let wired = || {
            global_registry()
                .input_specs(&first.class_path)
                .is_ok_and(|specs| specs.iter().any(|spec| spec.name == param))
        };
        let found = field_param(param, &first.params);
        if found.is_none() && may_be_object && wired() {
            continue; // a model that is an object of the graph is no field
        }
        let Some(param) = found else {
            let mut known: Vec<&str> = first.params.iter().map(String::as_str).collect();
            known.sort_unstable();
            let listed = if known.is_empty() {
                "none".to_owned()
            } else {
                known.join(", ")
            };
            declared.problems.push(format!(
                "{loc}: the {what} {spelled} names no parameter of {word} (its parameters are: \
                 {listed})"
            ));
            continue;
        };
        let mut shared: Vec<String> = Vec::new();
        for node in matched {
            let pair = (node.name.clone(), param.clone());
            if declared
                .fields
                .iter()
                .any(|field| field.node == node.name && field.param == param)
                || declared.unaddressable.contains_key(&pair)
            {
                continue;
            }
            match owner(node) {
                Some(head) => declared.fields.push(SettingField {
                    key: format!("{head}.{param}"),
                    param: param.clone(),
                    node: node.name.clone(),
                }),
                None => {
                    let sharing = &users[node.class_path.as_str()];
                    let why = format!(
                        "{} is the class of {} nodes with no name ({}) — a setting cannot tell them \
                         apart; give them names (flow steps) to set each",
                        short(&node.class_path),
                        sharing.len(),
                        sharing.join(", ")
                    );
                    declared.unaddressable.insert(pair, why.clone());
                    shared.push(why);
                }
            }
        }
        if let Some(why) = shared.first() {
            declared
                .problems
                .push(format!("{loc}: the {what} {spelled} names {why}"));
        }
    }

    for (param, loc) in at_top {
        let sharing = declared
            .fields
            .iter()
            .find(|field| !field.node.is_empty() && field.param == param)
            .map(|field| field.key.clone());
        if let Some(key) = sharing {
            // its line would be read as that node's bare one
            declared.problems.push(format!(
                "{loc}: the parameter {param} is a value at the top of the graph and {key} a \
                 parameter of the same name — a line {param}: could mean either, so name only one"
            ));
            declared
                .fields
                .retain(|field| !(field.node.is_empty() && field.param == param));
        }
    }

    let mut carriers: IndexMap<&str, Vec<&SettingNode>> = IndexMap::new();
    for node in &classed {
        for param in &node.params {
            carriers.entry(param.as_str()).or_default().push(node);
        }
    }
    for (param, holders) in carriers {
        let keyed: Vec<&SettingField> = declared
            .fields
            .iter()
            .filter(|field| field.param == param && !field.node.is_empty())
            .collect();
        let named = holders.iter().any(|node| {
            declared
                .unaddressable
                .contains_key(&(node.name.clone(), param.to_owned()))
        });
        if keyed.is_empty() && !named {
            continue;
        }
        if holders.len() == 1 {
            let key = keyed[0].key.clone();
            declared.bare.insert(param.to_owned(), key);
        } else {
            let names: Vec<&str> = holders.iter().map(|node| node.name.as_str()).collect();
            let how = if keyed.is_empty() {
                "give them names (flow steps) to set each".to_owned()
            } else {
                let keys: Vec<&str> = keyed.iter().map(|field| field.key.as_str()).collect();
                format!("write {}", keys.join(" or "))
            };
            declared.ambiguous.insert(
                param.to_owned(),
                format!(
                    "{param} is a parameter of {} nodes ({}) — a bare line would set them all; {how}",
                    holders.len(),
                    names.join(", ")
                ),
            );
        }
    }
    declared
}

/// `[class, param]` of one `app.inputs` entry: a sequence of two scalars.
fn app_entry(entry: &Node) -> Option<[&str; 2]> {
    match &entry.yaml {
        Yaml::Seq(members) if members.len() == 2 => {
            Some([members[0].scalar()?, members[1].scalar()?])
        }
        _ => None,
    }
}

/// How a settings line's key is read against the graph's settings.
struct Reader<'a> {
    declared: &'a Declared,
    graph: &'a str,
    listed: String,
    owners: Vec<String>,
    /// A class two nodes with no name share → why it is no setting.
    shared: IndexMap<String, String>,
}

impl<'a> Reader<'a> {
    fn new(declared: &'a Declared, graph: &'a str) -> Self {
        let mut keys: Vec<&str> = declared.fields.iter().map(|f| f.key.as_str()).collect();
        keys.sort_unstable();
        keys.dedup();
        let mut listed = if keys.is_empty() {
            "none — it has no app: block naming any".to_owned()
        } else {
            keys.join(", ")
        };
        if !declared.bare.is_empty() {
            let mut bare: Vec<&str> = declared.bare.keys().map(String::as_str).collect();
            bare.sort_unstable();
            listed.push_str(&format!(
                " (a parameter one node alone has may be written bare: {})",
                bare.join(", ")
            ));
        }
        let owners = declared
            .fields
            .iter()
            .map(|field| {
                field
                    .key
                    .rsplit_once('.')
                    .map_or("", |(head, _)| head)
                    .to_owned()
            })
            .collect();
        let shared = declared
            .unaddressable
            .values()
            .map(|why| (why.split(' ').next().unwrap_or("").to_owned(), why.clone()))
            .collect();
        Self {
            declared,
            graph,
            listed,
            owners,
            shared,
        }
    }

    /// The setting `key` names, or the refusal of the line at `loc`.
    fn take(&self, key: &str, loc: &str) -> Result<SettingField, String> {
        let field = self
            .declared
            .fields
            .iter()
            .find(|field| field.key == key)
            .or_else(|| {
                let full = self.declared.bare.get(key)?;
                self.declared.fields.iter().find(|field| &field.key == full)
            });
        if let Some(field) = field {
            return Ok(field.clone());
        }
        if let Some(why) = self.declared.ambiguous.get(key) {
            return Err(format!("{loc}: {why}"));
        }
        if key.matches('.').count() == 1 {
            if let Some(why) = self.shared.get(key.split('.').next().unwrap_or("")) {
                return Err(format!("{loc}: {why}"));
            }
        }
        Err(format!(
            "{loc}: {key} is not a setting of {} — its settings are: {}",
            self.graph, self.listed
        ))
    }
}

/// What a settings file sets: each setting a line names, with the keys down to its value in
/// the text (one key, or an owner's block and its parameter).
pub(crate) type Entries = Vec<(SettingField, Vec<String>)>;

/// The settings the settings `text` (the file `file`) sets, and the refusal of every line that
/// is not one of the graph `graph`'s settings (`read_settings`). A text that does not parse
/// answers nothing here: loading it reports that, in the settings file.
pub(crate) fn read_settings(
    text: &str,
    file: &str,
    declared: &Declared,
    graph: &str,
) -> (Entries, Vec<String>) {
    let Ok(Some(root)) = compose(text) else {
        return (Vec::new(), Vec::new());
    };
    let Some(pairs) = root.pairs() else {
        return (
            Vec::new(),
            vec![format!(
                "{}: a settings file maps each setting to its value, one per line \
                 (flow.<step>.op.<param>: value)",
                root.at(file)
            )],
        );
    };
    let reader = Reader::new(declared, graph);
    let mut entries = Vec::new();
    let mut refused = Vec::new();
    for (key_node, value_node) in pairs {
        let key = key_node.scalar().unwrap_or_default();
        let loc = key_node.at(file);
        if key == FLOW && value_node.pairs().is_some() {
            let (path, leaf) = first_leaf(value_node, vec![FLOW.to_owned()]);
            refused.push(format!(
                "{loc}: a flow: block moves its steps to the end of the flow — write each setting \
                 on a line of its own: {}: {}",
                path.join("."),
                written(leaf, text)
            ));
            continue;
        }
        let owned =
            reader.owners.iter().any(|owner| owner == key) || reader.shared.contains_key(key);
        if let (true, Some(inner)) = (owned, value_node.pairs()) {
            for (inner_key, _) in inner {
                let param = inner_key.scalar().unwrap_or_default();
                match reader.take(&format!("{key}.{param}"), &inner_key.at(file)) {
                    Ok(field) => entries.push((field, vec![key.to_owned(), param.to_owned()])),
                    Err(why) => refused.push(why),
                }
            }
            continue;
        }
        match reader.take(key, &loc) {
            Ok(field) => entries.push((field, vec![key.to_owned()])),
            Err(why) => refused.push(why),
        }
    }
    (entries, refused)
}

/// The setting a value for one run names, read as a line of the settings file `file` is.
pub(crate) fn field_of(
    declared: &Declared,
    key: &str,
    file: &str,
    graph: &str,
) -> Result<SettingField, Error> {
    Reader::new(declared, graph)
        .take(key, &format!("{file}:1:1"))
        .map_err(Error::Value)
}

/// The key path down to the first value of `node` that is not a mapping.
fn first_leaf(mut node: &Node, mut path: Vec<String>) -> (Vec<String>, &Node) {
    while let Some([(key, value), ..]) = node.pairs() {
        path.push(key.scalar().unwrap_or_default().to_owned());
        node = value;
    }
    (path, node)
}

/// A value as the text writes it: a scalar's text, else the collection as written.
fn written(node: &Node, text: &str) -> String {
    match node.scalar() {
        Some(scalar) => scalar.to_owned(),
        None => text[node.start..node.end].to_owned(),
    }
}

/// The settings `text` with `field` set to `spelled` (`set_setting`): its own line replaced where
/// the text has it (as one line, or as a parameter of its owner's block), else a line of its own
/// appended. Every other line stays as it was.
pub(crate) fn set_line(text: &str, field: &SettingField, spelled: &str) -> String {
    if let Ok(Some(root)) = compose(text) {
        if root.pairs().is_some() {
            let (owner, param) = field.key.rsplit_once('.').unwrap_or(("", &field.key));
            let found = root
                .get(&field.key)
                .or_else(|| root.get(&field.param))
                .or_else(|| {
                    let block = root.get(owner)?;
                    let flow_style = text.as_bytes().get(block.start) == Some(&b'{');
                    (!flow_style).then(|| block.get(param)).flatten()
                });
            if let Some(value) = found {
                return replaced(text, value, spelled);
            }
        }
    }
    let lead = if text.is_empty() || text.ends_with('\n') {
        ""
    } else {
        "\n"
    };
    format!("{text}{lead}{}: {spelled}\n", field.key)
}

fn replaced(text: &str, value: &Node, spelled: &str) -> String {
    let gap = if text[..value.start].ends_with(':') {
        " "
    } else {
        ""
    };
    format!(
        "{}{gap}{spelled}{}",
        &text[..value.start],
        &text[value.end..]
    )
}

/// One-line YAML for a value: what a settings line carries after the `:` (`spell`), its texts
/// spelled as PyYAML spells them ([`spell_text`]).
pub(crate) fn spell(value: &Value) -> Result<String, Error> {
    spelled(value, false)
}

/// `value` spelled; `flow` inside a flow collection.
fn spelled(value: &Value, flow: bool) -> Result<String, Error> {
    Ok(match value {
        Value::Null => "null".to_owned(),
        Value::Bool(flag) => flag.to_string(),
        Value::Int(number) => number.to_string(),
        Value::Float(number) if number.is_nan() => ".nan".to_owned(),
        Value::Float(number) if number.is_infinite() => {
            if *number > 0.0 { ".inf" } else { "-.inf" }.to_owned()
        }
        Value::Float(number) => format!("{number:?}"),
        Value::Text(text) => spell_text(text, flow),
        Value::List(members) => {
            let spelled: Result<Vec<String>, Error> =
                members.iter().map(|member| spelled(member, true)).collect();
            format!("[{}]", spelled?.join(", "))
        }
        Value::Map(record) => {
            let mut members = Vec::with_capacity(record.len());
            for (key, member) in record {
                members.push(format!(
                    "{}: {}",
                    spell_text(key, true),
                    spelled(member, true)?
                ));
            }
            format!("{{{}}}", members.join(", "))
        }
        other => {
            return Err(Error::Type(format!(
                "a {} is not a value a settings line holds",
                other.type_name()
            )))
        }
    })
}

#[cfg(test)]
mod tests {
    //! Twins of `tests/test_flow_settings.py::TestAGraphNamesItsSettingsFile`: the graph names
    //! its settings file in its own last line (`include:`), and nothing is found by a naming
    //! rule.

    use std::path::PathBuf;

    use super::{include_settings, included_settings, write_settings};

    const TOP_TEXT: &str = "knobs: !class:tests.SetKnobs {level: 0.25}\n\
        stream: !class:recordstream.core.stream.Stream\n  ops:\n    - !ref:knobs\n\
        app:\n  inputs:\n    - [SetKnobs, level]\n";

    fn folder(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "recordstream-include-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        path.canonicalize().unwrap()
    }

    /// `test_the_line_is_appended_once_and_read_back`
    #[test]
    fn the_line_is_appended_once_and_read_back() {
        let dir = folder("appended");
        let graph = dir.join("top.yaml");
        let settings = dir.join("top.settings.yaml");
        let including = include_settings(TOP_TEXT, &graph, &settings).unwrap();
        assert_eq!(including, format!("{TOP_TEXT}include: top.settings.yaml\n"));
        assert_eq!(
            include_settings(&including, &graph, &settings).unwrap(),
            including
        );
        assert_eq!(
            included_settings(&graph, Some(&including)).unwrap(),
            Some(settings)
        );
        assert_eq!(included_settings(&graph, Some(TOP_TEXT)).unwrap(), None);
    }

    /// `test_a_graph_that_includes_other_files_lists_the_settings_after_them`
    #[test]
    fn a_graph_that_includes_other_files_lists_the_settings_after_them() {
        let dir = folder("others");
        let text = format!("{TOP_TEXT}include: common.yaml\n");
        let including =
            include_settings(&text, &dir.join("top.yaml"), &dir.join("top.settings.yaml")).unwrap();
        assert!(
            including.ends_with("include: [common.yaml, top.settings.yaml]\n"),
            "{including}"
        );
    }

    /// `test_a_graph_that_includes_a_base_first_names_its_settings_in_a_last_line_of_its_own`
    #[test]
    fn a_graph_that_includes_a_base_first_names_its_settings_in_a_last_line_of_its_own() {
        // the base stays first, overridden by the graph's own lines; the settings come last
        let dir = folder("base");
        let graph = dir.join("top.yaml");
        let settings = dir.join("top.settings.yaml");
        let text = format!("include: common.yaml\n{TOP_TEXT}");
        let named = include_settings(&text, &graph, &settings).unwrap();
        assert_eq!(
            named,
            format!("{text}include-settings: top.settings.yaml\n")
        );
        assert_eq!(
            included_settings(&graph, Some(&named)).unwrap(),
            Some(settings.clone())
        );
        assert_eq!(include_settings(&named, &graph, &settings).unwrap(), named);
    }

    /// `test_a_text_plain_yaml_does_not_read_names_no_settings_file`
    #[test]
    fn a_text_plain_yaml_does_not_read_names_no_settings_file() {
        let dir = folder("unread");
        assert_eq!(
            included_settings(&dir.join("top.yaml"), Some("sources: [!ref:own]\n")).unwrap(),
            None
        );
    }

    /// `test_the_graph_file_alone_loads_with_its_settings` (the files written; the load is
    /// `tests/test_graph.rs`'s `the_settings_file_the_graph_includes_applies`)
    #[test]
    fn the_settings_and_the_line_naming_them_are_written_together() {
        let dir = folder("written");
        let graph = dir.join("top.yaml");
        std::fs::write(&graph, TOP_TEXT).unwrap();
        let settings = dir.join("top.settings.yaml");
        assert_eq!(
            write_settings(&graph, "knobs.level: 0.9\n", None).unwrap(),
            [settings.clone(), graph.clone()]
        );
        assert_eq!(
            std::fs::read_to_string(&graph).unwrap(),
            format!("{TOP_TEXT}include: top.settings.yaml\n")
        );
        // named once: the next text changes the settings file alone; an empty one is kept
        assert_eq!(
            write_settings(&graph, "", None).unwrap(),
            std::slice::from_ref(&settings)
        );
        assert_eq!(std::fs::read_to_string(&settings).unwrap(), "");
    }
}
