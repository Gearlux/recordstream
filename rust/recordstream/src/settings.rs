//! A graph's settings file: the settings its `app:` block declares, the lines a settings file
//! may hold, and a line laid over a text — `flow/settings.py`, word for word.

use std::path::{Path, PathBuf};

use indexmap::IndexMap;

use crate::error::Error;
use crate::value::Value;
use crate::yamltext::{compose, Node, Yaml};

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
    node: String,
}

/// A graph's settings, as its `app:` block declares them.
#[derive(Default)]
pub(crate) struct Declared {
    fields: Vec<SettingField>,
    /// `(node, param)` no setting can reach, with why.
    unaddressable: IndexMap<(String, String), String>,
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

/// The settings the graph `text` declares, resolved against its `nodes` (`declared_settings`).
///
/// An entry that names nothing is a problem Python lists and never refuses on loading; it is
/// passed over here.
pub(crate) fn declared_settings(text: &str, nodes: &[SettingNode]) -> Declared {
    let Ok(Some(root)) = compose(text) else {
        return Declared::default();
    };
    let Some(Yaml::Seq(inputs)) = root
        .get("app")
        .and_then(|app| app.get("inputs"))
        .map(|n| &n.yaml)
    else {
        return Declared::default();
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
    let owner = |node: &SettingNode| -> Option<String> {
        if steps.contains(&node.name.as_str()) {
            return Some(format!("{FLOW}.{}.{OP}", node.name));
        }
        if top.contains(&node.name.as_str()) && !node.name.contains(['.', '[', '/']) {
            return Some(node.name.clone());
        }
        (users[node.class_path.as_str()].len() == 1).then(|| short(&node.class_path).to_owned())
    };

    let mut declared = Declared::default();
    for entry in inputs {
        let Some([class_name, param]) = app_entry(entry) else {
            continue;
        };
        if param == GATE_PARAM {
            continue;
        }
        let matched: Vec<&SettingNode> = classed
            .iter()
            .copied()
            .filter(|node| class_name == node.class_path || class_name == short(&node.class_path))
            .collect();
        let Some(first) = matched.first() else {
            continue;
        };
        let Some(param) = field_param(param, &first.params) else {
            continue;
        };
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
                    declared.unaddressable.insert(pair, why);
                }
            }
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

/// The refusal of every line of the settings `text` (the file `file`) that is not one of the
/// graph `graph`'s settings (`read_settings`). A text that does not parse answers nothing here:
/// loading it reports that, in the settings file.
pub(crate) fn read_settings(
    text: &str,
    file: &str,
    declared: &Declared,
    graph: &str,
) -> Vec<String> {
    let Ok(Some(root)) = compose(text) else {
        return Vec::new();
    };
    let Some(pairs) = root.pairs() else {
        return vec![format!(
            "{}: a settings file maps each setting to its value, one per line \
             (flow.<step>.op.<param>: value)",
            root.at(file)
        )];
    };
    let reader = Reader::new(declared, graph);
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
                let name = format!("{key}.{}", inner_key.scalar().unwrap_or_default());
                if let Err(why) = reader.take(&name, &inner_key.at(file)) {
                    refused.push(why);
                }
            }
            continue;
        }
        if let Err(why) = reader.take(key, &loc) {
            refused.push(why);
        }
    }
    refused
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

/// One-line YAML for a value: what a settings line carries after the `:` (`spell`).
pub(crate) fn spell(value: &Value) -> Result<String, Error> {
    Ok(match value {
        Value::Null => "null".to_owned(),
        Value::Bool(flag) => flag.to_string(),
        Value::Int(number) => number.to_string(),
        Value::Float(number) if number.is_nan() => ".nan".to_owned(),
        Value::Float(number) if number.is_infinite() => {
            if *number > 0.0 { ".inf" } else { "-.inf" }.to_owned()
        }
        Value::Float(number) => format!("{number:?}"),
        Value::Text(text) => format!("'{}'", text.replace('\'', "''")),
        Value::List(members) => {
            let spelled: Result<Vec<String>, Error> = members.iter().map(spell).collect();
            format!("[{}]", spelled?.join(", "))
        }
        Value::Map(record) => {
            let mut spelled = Vec::with_capacity(record.len());
            for (key, member) in record {
                spelled.push(format!(
                    "{}: {}",
                    spell(&Value::from(key.as_str()))?,
                    spell(member)?
                ));
            }
            format!("{{{}}}", spelled.join(", "))
        }
        other => {
            return Err(Error::Type(format!(
                "a {} is not a value a settings line holds",
                other.type_name()
            )))
        }
    })
}
