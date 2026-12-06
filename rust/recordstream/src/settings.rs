//! A graph's settings file: the settings its `app:` block declares, the lines a settings file
//! may hold, and a line laid over a text — `flow/settings.py`, word for word.

use std::path::{Path, PathBuf};

use indexmap::IndexMap;

use crate::error::Error;
use crate::value::Value;
use crate::yamltext::{compose, spell_text, Node, Yaml};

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
    pub(crate) node: String,
}

/// A graph's settings, as its `app:` block declares them.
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

/// The settings the graph `text` (the file `file`) declares, resolved against its `nodes`
/// (`declared_settings`). An entry that names nothing is a located problem, never a refusal.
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
    let Some(Yaml::Seq(inputs)) = root
        .get(APP)
        .and_then(|app| app.get(INPUTS))
        .map(|n| &n.yaml)
    else {
        return declared;
    };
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

    for entry in inputs {
        let loc = entry.at(file);
        let Some([word, param]) = app_entry(entry) else {
            declared.problems.push(format!(
                "{loc}: an app input is a [node, param] or [Class, param] pair"
            ));
            continue;
        };
        let spelled = format!("[{word}, {param}]");
        if param == GATE_PARAM {
            declared.problems.push(format!(
                "{loc}: the app input {spelled} is the gate a branch sets, not a setting — it is \
                 never a field"
            ));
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
                    "{loc}: the app input {spelled} names both the node {word} and the class \
                     {word} — give the node another name"
                ));
                continue;
            }
            matched = vec![*node];
        }
        let Some(first) = matched.first() else {
            declared.problems.push(format!(
                "{loc}: the app input {spelled} names no node of this graph ({known_names})"
            ));
            continue;
        };
        let Some(param) = field_param(param, &first.params) else {
            let mut known: Vec<&str> = first.params.iter().map(String::as_str).collect();
            known.sort_unstable();
            let listed = if known.is_empty() {
                "none".to_owned()
            } else {
                known.join(", ")
            };
            declared.problems.push(format!(
                "{loc}: the app input {spelled} names no parameter of {word} (its parameters are: \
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
                .push(format!("{loc}: the app input {spelled} names {why}"));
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
            .filter(|field| field.param == param)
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
