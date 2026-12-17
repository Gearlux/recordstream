//! A graph's model — `flow/document.py`'s `_Builder` and `check`: the nodes a document holds,
//! each with its kind, parameters and typed sockets, the wires between them, and the problems
//! they show.
//!
//! The kind of a node is the confluid `category` its class is registered with (`_CATEGORY_KINDS`).
//! Its sockets come from the class's Rust types: a `SharedTrait<dyn Source>` field is a `Source`
//! socket, a `Vec<SharedTrait<dyn Op>>` field a list of `Op` sockets, the engine grammar's slots
//! (`source`, `ops`, …) by name as in Python. An op's record entries are read off the op built
//! from its own parameters, as Python reads them (`_build`).
//!
//! Derived, in Python's order: the top-level nodes (a nested marker a node of its own, wired
//! into its parent's slot), then the flow (record, bind and entry wires along each step's
//! lineage), then every `!ref:`, the entry wires along each stream's ops, and what the contract
//! says: its own card is what the graph `gives`, each line wired from what it is read from, and
//! the `<host>` card what it `takes`, wired to where the app puts it. A document's problems
//! ([`Model::check`]): what deriving found — a wire whose types do not meet, a reference that
//! names nothing —, a required input nothing is wired into, and the contract's declaration.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use confluid::{
    flow_value, format_yaml_loc, global_registry, load_with, LoadInput, LoadOptions, SchemaContext,
    SharedTrait, Stage, TargetMarker,
};
use indexmap::IndexMap;
use serde_json::{json, Value as Json};

use crate::contract::Sides;
use crate::error::{repr, repr_list, Error};
use crate::flow::{Entries, Op};
use crate::graph::{absolute, RESERVED_STEP_KEYS};
use crate::settings::not_a_node;
use crate::side_cards::{given_lines, taken_lines, Line, Section};
use crate::sides::{Given, Taken};
use crate::stream::Source;
use crate::subgraph::Subgraph;
use crate::value::item_type_names;

/// A socket that takes anything (`ANY`).
const ANY: &str = "*";
const RECORD: &str = "Record";
const OP: &str = "Op";
const SOURCE: &str = "Source";
const STREAM: &str = "Stream";
const SINK: &str = "Sink";
const OBJECT: &str = "object";
const LIST_STR: &str = "List[str]";

/// The synthetic node of what the host hands in (`HOST`).
const HOST: &str = "<host>";
/// The class a subgraph node is built from.
const SUBGRAPH: &str = "recordstream.flow.subgraph.Subgraph";

/// The constructor slots wired by NAME — the engine grammar (`_NAMED_SLOTS`): the type, and
/// whether the slot takes a list.
const NAMED_SLOTS: [(&str, &str, bool); 8] = [
    ("source", SOURCE, false),
    ("sources", SOURCE, true),
    ("stream", STREAM, false),
    ("streams", STREAM, true),
    ("sink", SINK, false),
    ("op", OP, false),
    ("ops", OP, true),
    ("transforms", OP, true),
];

/// One socket of a node.
#[derive(Debug, Clone, PartialEq)]
pub struct Socket {
    /// Its name: a slot, `ops[1]`, a record entry.
    pub name: String,
    /// What it carries: `Record`, `Op`, `Source`, `number`, an item, `*`.
    pub type_: String,
    /// Whether an input must be wired.
    pub required: bool,
    /// The record entry it stands for; empty for any other socket.
    pub entry: String,
}

impl Socket {
    fn new(name: &str, type_: &str) -> Self {
        Self {
            name: name.to_owned(),
            type_: type_.to_owned(),
            required: false,
            entry: String::new(),
        }
    }

    fn required(mut self, required: bool) -> Self {
        self.required = required;
        self
    }

    fn entry(mut self, entry: &str) -> Self {
        self.entry = entry.to_owned();
        self
    }
}

/// One parameter of a node: a constructor parameter that is not a socket.
#[derive(Debug, Clone)]
pub struct Param {
    /// Its name.
    pub name: String,
    /// The socket types its schema accepts (`_schema_types`).
    pub types: Vec<String>,
    /// The value the document spells, when it spells one.
    pub value: Option<confluid::Value>,
    /// Whether it stands for what a contract's `gives` writes in place (`DELIVERED_LITERALLY`):
    /// class names typed as a list, the name an object or a record entry is read from.
    pub literal: bool,
    /// The top-level value it reads with `!ref:<key>`; empty for any other.
    pub reference: String,
}

/// One node: a marker of the document, a fan-in step, or the host.
#[derive(Debug, Clone)]
pub struct ModelNode {
    /// Its name: a top-level key, a flow step, `<parent>.<slot>`, `<host>`.
    pub name: String,
    /// The class the marker names, registered; empty for a fan-in step and the host.
    pub class_path: String,
    /// `op`, `source`, `engine`, `sink`, `value`, `contract`, `runnable`, `host`.
    pub kind: String,
    /// Where its marker stands, `file:line:col`; empty when nothing is written for it.
    pub loc: String,
    /// Its parameters, in the constructor's order.
    pub params: Vec<Param>,
    /// What is wired into it.
    pub inputs: Vec<Socket>,
    /// What it hands on.
    pub outputs: Vec<Socket>,
}

impl ModelNode {
    pub(crate) fn input(&self, name: &str) -> Option<&Socket> {
        self.inputs.iter().find(|socket| socket.name == name)
    }

    pub(crate) fn output(&self, name: &str) -> Option<&Socket> {
        self.outputs.iter().find(|socket| socket.name == name)
    }

    pub(crate) fn param(&self, name: &str) -> Option<&Param> {
        self.params.iter().find(|param| param.name == name)
    }
}

/// One wire: an output of one node into an input of another.
#[derive(Debug, Clone, PartialEq)]
pub struct Wire {
    pub source: String,
    pub source_socket: String,
    pub target: String,
    pub target_socket: String,
    /// `record`, `bind`, `entry`, `list`, `ref`, `delivered`, `host`.
    pub kind: String,
    /// What it carries: the output's type.
    pub type_: String,
}

/// A document's nodes, wires and the problems deriving them found.
#[derive(Debug, Clone, Default)]
pub struct Model {
    pub nodes: Vec<ModelNode>,
    pub wires: Vec<Wire>,
    /// What deriving found, each located; a problem inside a subgraph is listed here too.
    pub problems: Vec<String>,
    /// The inside of each subgraph node, by the node's name: its inner steps named
    /// `<node>/<step>`, between the boundary nodes `<node>/<in>` (the record the subgraph
    /// receives) and `<node>/<out>` (the record of its result step).
    pub inside: IndexMap<String, Model>,
    /// The graph's contract, when it has one that can be read.
    pub(crate) contract: Option<Contract>,
}

/// A graph's contract as its model holds it.
#[derive(Debug, Clone)]
pub(crate) struct Contract {
    /// The node it is drawn as.
    pub(crate) root: String,
    pub(crate) sides: Sides,
    /// The document's other top-level keys: what its blocks may name.
    pub(crate) top: Vec<String>,
}

impl Model {
    pub(crate) fn node(&self, name: &str) -> Option<&ModelNode> {
        self.nodes.iter().find(|node| node.name == name)
    }

    fn node_mut(&mut self, name: &str) -> Option<&mut ModelNode> {
        self.nodes.iter_mut().find(|node| node.name == name)
    }

    pub(crate) fn names(&self) -> Vec<&str> {
        self.nodes.iter().map(|node| node.name.as_str()).collect()
    }

    /// The names of every level's nodes: each subgraph node followed by its inside
    /// (`all_names`).
    pub fn all_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for node in &self.nodes {
            names.push(node.name.clone());
            if let Some(inside) = self.inside.get(&node.name) {
                names.extend(inside.all_names());
            }
        }
        names
    }

    /// The node `name` on any level: `prep/grey` is found inside `prep`.
    pub fn find(&self, name: &str) -> Option<&ModelNode> {
        self.node(name)
            .or_else(|| self.inside.values().find_map(|inside| inside.find(name)))
    }

    /// The required inputs the card `name` fills through a reference, a delivery or a list
    /// member, each as the problem its removal leaves (`_remove_card`'s `allow`).
    pub(crate) fn filled_by(&self, name: &str) -> Vec<String> {
        self.wires
            .iter()
            .filter(|wire| {
                wire.source == name && matches!(wire.kind.as_str(), "ref" | "delivered" | "list")
            })
            .filter_map(|wire| {
                let taker = self.node(&wire.target)?;
                let socket = taker.input(&wire.target_socket)?;
                socket.required.then(|| unwired(taker, socket))
            })
            .collect()
    }

    /// `(the root's Stream output slot, the card wired into it)` (`_delivered_stream`): `None`
    /// when the root declares no `Stream` output, `(slot, None)` when nothing is wired into it.
    pub(crate) fn delivered_stream(&self, root: &str) -> Option<(String, Option<String>)> {
        let node = self.node(root)?;
        let slot = node
            .inputs
            .iter()
            .find(|socket| socket.entry.is_empty() && socket.type_ == STREAM)?
            .name
            .clone();
        let wired = self
            .wires
            .iter()
            .find(|wire| wire.target == root && wire.target_socket == slot)
            .map(|wire| wire.source.clone());
        Some((slot, wired))
    }

    /// The cards of a Stream in the order they write into its records (`_stream_cards`): its
    /// source, then its `ops` members.
    pub(crate) fn stream_cards(&self, stream: &str) -> Vec<String> {
        let mut cards: Vec<String> = self
            .wires
            .iter()
            .find(|wire| {
                wire.target == stream
                    && wire.target_socket == "source"
                    && meets(&wire.type_, SOURCE)
            })
            .map(|wire| wire.source.clone())
            .into_iter()
            .collect();
        let mut members: Vec<(usize, String)> = self
            .wires
            .iter()
            .filter(|wire| wire.target == stream && wire.kind == "list")
            .filter_map(|wire| {
                let at = wire.target_socket.strip_prefix("ops[")?.strip_suffix(']')?;
                Some((at.parse().ok()?, wire.source.clone()))
            })
            .collect();
        members.sort();
        cards.extend(members.into_iter().map(|(_, name)| name));
        cards
    }

    /// The card — and its output — that writes the record key `key` into the stream the root
    /// delivers (`_record_writer`): the last of its cards that produces `key`.
    pub(crate) fn record_writer(&self, root: &str, key: &str) -> Option<(String, Socket)> {
        let (_, stream) = self.delivered_stream(root)?;
        self.stream_cards(&stream?).iter().rev().find_map(|name| {
            let node = self.node(name)?;
            let output = node.outputs.iter().find(|socket| socket.entry == key)?;
            Some((node.name.clone(), output.clone()))
        })
    }

    /// Every problem of the document (`check`, its chain aside): what deriving found, the
    /// required inputs nothing is wired into, then the contract's declaration.
    pub fn check(&self) -> Vec<String> {
        let mut problems = self.problems.clone();
        problems.extend(self.dangling());
        problems.extend(self.contract_problem());
        problems
    }

    /// The required inputs nothing is wired into (`_dangling`): an entry is the chain check's,
    /// a slot spelled literally is filled, and a wire refused into it is reported already.
    fn dangling(&self) -> Vec<String> {
        let refused: Vec<&String> = self
            .problems
            .iter()
            .filter(|problem| problem.starts_with("cannot wire "))
            .collect();
        let mut out = Vec::new();
        for node in &self.nodes {
            for socket in &node.inputs {
                let wired = self
                    .wires
                    .iter()
                    .any(|wire| wire.target == node.name && wire.target_socket == socket.name);
                if !socket.required || wired || !socket.entry.is_empty() {
                    continue;
                }
                if node
                    .param(&socket.name)
                    .is_some_and(|param| param.value.is_some())
                {
                    continue;
                }
                let into = format!(" into {}.{} (", node.name, socket.name);
                if refused.iter().any(|problem| problem.contains(&into)) {
                    continue;
                }
                out.push(unwired(node, socket));
            }
        }
        out
    }

    /// What the contract's declaration is refused for (`_contract_problems`): a type or an axis
    /// nothing registered, a name that is nothing at the top of the graph.
    fn contract_problem(&self) -> Option<String> {
        let contract = self.contract.as_ref()?;
        let loc = &self.node(&contract.root)?.loc;
        contract
            .sides
            .check_declaration()
            .and_then(|()| contract.sides.check_names(&contract.top))
            .err()
            .map(|refused| format!("{refused} at {loc}"))
    }

    /// What the contract's app hands in, by name (`_Builder.provided`); `None` without one.
    pub(crate) fn provided(&self) -> Option<Vec<&str>> {
        self.contract
            .as_ref()
            .map(|contract| contract.sides.taken.inputs())
    }

    /// Every entry a step of any level reads: what the host of a graph without a contract provides.
    pub(crate) fn read_entries(&self) -> Vec<&str> {
        let mut entries: Vec<&str> = Vec::new();
        let inside = self.inside.values().flat_map(Model::read_entries);
        let own = self.nodes.iter().flat_map(|node| &node.inputs);
        for entry in own.map(|socket| socket.entry.as_str()).chain(inside) {
            if !entry.is_empty() && !entries.contains(&entry) {
                entries.push(entry);
            }
        }
        entries
    }

    /// The model as `tests/mcp_rust_references.py` writes it: every node, every wire, and the
    /// document's problems.
    pub fn to_json(&self) -> Json {
        let socket = |socket: &Socket, input: bool| {
            if input {
                json!({"name": socket.name, "type": socket.type_, "required": socket.required,
                       "entry": socket.entry})
            } else {
                json!({"name": socket.name, "type": socket.type_, "entry": socket.entry})
            }
        };
        let mut model = json!({
            "nodes": self.nodes.iter().map(|node| json!({
                "node": node.name,
                "class": node.class_path,
                "kind": node.kind,
                "loc": node.loc,
                "params": node.params.iter().map(|param| param.name.as_str()).collect::<Vec<_>>(),
                "inputs": node.inputs.iter().map(|s| socket(s, true)).collect::<Vec<_>>(),
                "outputs": node.outputs.iter().map(|s| socket(s, false)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "wires": self.wires.iter().map(|wire| json!({
                "source": wire.source,
                "source_socket": wire.source_socket,
                "target": wire.target,
                "target_socket": wire.target_socket,
                "kind": wire.kind,
                "type": wire.type_,
            })).collect::<Vec<_>>(),
            "problems": self.check(),
        });
        if !self.inside.is_empty() {
            model["inside"] = Json::Object(
                self.inside
                    .iter()
                    .map(|(name, inside)| (name.clone(), inside.to_json()))
                    .collect(),
            );
        }
        model
    }
}

/// The problem of a required input nothing is wired into (`_unwired`).
pub(crate) fn unwired(node: &ModelNode, socket: &Socket) -> String {
    format!(
        "{}.{} ({}) is required and nothing is wired into it at {}",
        node.name, socket.name, socket.type_, node.loc
    )
}

fn scalar_text(value: &confluid::Value) -> String {
    match value {
        confluid::Value::Str(text) => text.clone(),
        confluid::Value::Null => "None".to_owned(),
        other => other.short_display(),
    }
}

/// The model of the graph at `graph`, its text `text` read in place of its file when given.
pub fn derive(graph: &Path, text: Option<&str>) -> Result<Model, Error> {
    derive_held(graph, text, None)
}

/// [`derive`] with the settings file the graph includes held as `settings` (its path and text)
/// in place of the file: an edit's candidate, its settings not yet written.
pub(crate) fn derive_held(
    graph: &Path,
    text: Option<&str>,
    settings: Option<(PathBuf, String)>,
) -> Result<Model, Error> {
    let whole = absolute(graph)?;
    let mut options = LoadOptions::default().until(Stage::Document);
    let mut texts = HashMap::new();
    if let Some(text) = text {
        texts.insert(whole.clone(), text.to_owned());
    }
    texts.extend(settings);
    if !texts.is_empty() {
        options.texts = Some(texts);
    }
    let document = load_with(LoadInput::Path(whole), &options)
        .map_err(|error| Error::Value(error.to_string()))?;
    let stem = graph
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut builder = Builder::default();
    builder.derive(&document, &stem);
    Ok(builder.model)
}

/// A step of the flow as the lineage reads it.
struct Step {
    name: String,
    source: Option<String>,
    merge_from: Vec<String>,
}

#[derive(Default)]
struct Builder {
    model: Model,
    /// `(target, socket, the name referred to, wire kind)` — resolved once every node is there.
    pending: Vec<(String, String, String, &'static str)>,
    /// The top-level plain values, by key.
    values: IndexMap<String, confluid::Value>,
    contract: Option<String>,
    sides: Option<Sides>,
    host: Option<ModelNode>,
    /// Each engine with ops, and its members in order: their entries are wired once every
    /// reference is, since a source may be one.
    streams: Vec<(String, Vec<String>)>,
    /// The top-level lists of cards, by key, as the cards' names: what a Stream's
    /// `ops: !ref:prepare` hands over (`wire_list`).
    lists: IndexMap<String, Vec<String>>,
    /// Per node whose op declares some, the outcomes it raises and the one it hangs off.
    outcomes: HashMap<String, (Vec<String>, String)>,
    /// The flow's result step and the steps its record came through, the nearest first.
    result: Option<(String, Vec<String>)>,
    /// What this level's node names start with: `prep/` inside the subgraph `prep`.
    prefix: String,
}

impl Builder {
    fn derive(&mut self, document: &confluid::Value, stem: &str) {
        match document {
            confluid::Value::Target(marker) => {
                let marker = read(marker);
                self.add_marker(stem, &marker, false);
            }
            confluid::Value::Map(top) => {
                for (key, value) in top {
                    let key = key.to_key_string();
                    if !not_a_node(key.as_str()) && !holds_fluid(value) {
                        self.values.insert(key, value.clone());
                    }
                }
                self.chain_values(top);
                for (key, value) in top {
                    let key = key.to_key_string();
                    if not_a_node(key.as_str()) {
                        continue;
                    }
                    match value {
                        confluid::Value::Target(marker) => {
                            let marker = read(marker);
                            self.add_marker(&key, &marker, false);
                        }
                        confluid::Value::Map(mapping) if mapping.values().any(is_fluid) => {
                            for (sub, item) in mapping {
                                if let confluid::Value::Target(marker) = item {
                                    let marker = read(marker);
                                    self.add_marker(
                                        &format!("{key}.{}", sub.to_key_string()),
                                        &marker,
                                        false,
                                    );
                                }
                            }
                        }
                        confluid::Value::Seq(items) if items.iter().any(is_fluid) => {
                            for (index, item) in items.iter().enumerate() {
                                if let confluid::Value::Target(marker) = item {
                                    let marker = read(marker);
                                    self.add_marker(&format!("{key}[{index}]"), &marker, false);
                                }
                            }
                            let cards: Option<Vec<String>> = items
                                .iter()
                                .enumerate()
                                .map(|(index, item)| match item {
                                    confluid::Value::Target(_) => Some(format!("{key}[{index}]")),
                                    confluid::Value::Reference(one) => Some(one.path.clone()),
                                    _ => None,
                                })
                                .collect();
                            if let Some(cards) = cards {
                                self.lists.insert(key, cards);
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(confluid::Value::Map(flow)) = top
                    .iter()
                    .find(|(key, _)| key.to_key_string() == "flow")
                    .map(|(_, value)| value)
                {
                    let outputs = match top
                        .iter()
                        .find(|(key, _)| key.to_key_string() == "outputs")
                        .map(|(_, value)| value)
                    {
                        Some(confluid::Value::Str(outputs)) => outputs.clone(),
                        _ => String::new(),
                    };
                    self.derive_flow(flow, &outputs);
                }
            }
            _ => {}
        }
        self.resolve_references();
        self.stream_entry_wires();
        if let (Some(root), Some(sides)) = (self.contract.clone(), self.sides.take()) {
            self.given_wires(&root, &sides.given);
            self.taken_wires(&sides.taken, sides.given.dataset.as_deref());
            let top = match document {
                confluid::Value::Map(top) => top
                    .keys()
                    .map(|key| key.to_key_string())
                    .filter(|key| *key != root)
                    .collect(),
                _ => Vec::new(),
            };
            self.model.contract = Some(Contract { root, sides, top });
        }
        if let Some(host) = self.host.take() {
            self.model.nodes.push(host);
        }
    }

    /// A top-level key that is a `!ref:` to another plain value IS that value (`chain_values`).
    fn chain_values(&mut self, top: &confluid::ValueMap) {
        for _ in 0..top.len() {
            let mut added = false;
            for (key, value) in top {
                let key = key.to_key_string();
                let confluid::Value::Reference(reference) = value else {
                    continue;
                };
                if self.values.contains_key(&key) || not_a_node(key.as_str()) {
                    continue;
                }
                if let Some(found) = self.value_of(&reference.path) {
                    self.values.insert(key, found);
                    added = true;
                }
            }
            if !added {
                return;
            }
        }
    }

    /// The plain value `key` names: a top-level key, then one key of a mapping per dotted part.
    fn value_of(&self, key: &str) -> Option<confluid::Value> {
        let mut parts = key.split('.');
        let mut value = self.values.get(parts.next()?)?.clone();
        for part in parts {
            let confluid::Value::Map(mapping) = &value else {
                return None;
            };
            value = mapping
                .iter()
                .find(|(sub, _)| sub.to_key_string() == part)?
                .1
                .clone();
        }
        Some(value)
    }

    fn problem(&mut self, message: String) {
        self.model.problems.push(message);
    }

    /// A node for a marker: its class described, its nested values wired into its slots
    /// (`add_marker`).
    fn add_marker(&mut self, name: &str, marker: &TargetMarker, in_flow: bool) {
        let loc = format_yaml_loc(marker.yaml_loc.as_ref());
        let mut kwargs: IndexMap<String, confluid::Value> = marker
            .kwargs
            .iter()
            .filter(|(key, _)| !RESERVED_STEP_KEYS.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let Ok(Some(entry)) = global_registry().get_entry(&marker.target, None, None) else {
            let (inputs, outputs) = if in_flow {
                (
                    vec![Socket::new("record", RECORD)],
                    vec![Socket::new("record", RECORD), Socket::new("op", OP)],
                )
            } else {
                (Vec::new(), Vec::new())
            };
            self.model.nodes.push(ModelNode {
                name: name.to_owned(),
                class_path: marker.target.clone(),
                kind: if in_flow { "op" } else { "value" }.to_owned(),
                loc: loc.clone(),
                params: Vec::new(),
                inputs,
                outputs,
            });
            self.problem(format!(
                "{name}: cannot resolve the class {} at {loc}",
                repr(&marker.target)
            ));
            return;
        };
        let subgraph = entry.name == SUBGRAPH;
        let kind = if subgraph {
            "subgraph"
        } else {
            kind_of(&entry.marks, in_flow)
        };
        // A subgraph's steps are its inside, never a parameter or a nested card.
        let steps = if subgraph {
            kwargs.shift_remove("steps")
        } else {
            None
        };
        // A parameter that reads a top-level plain value is described and built with the value
        // (`value_references`): a field of the card, never a slot waiting for one.
        let mut read: IndexMap<String, String> = IndexMap::new();
        if kind != "contract" {
            for (param, value) in kwargs.iter_mut() {
                if let confluid::Value::Reference(reference) = value {
                    if let Some(found) = self.value_of(&reference.path) {
                        read.insert(param.clone(), reference.path.clone());
                        *value = found;
                    }
                }
            }
        }
        let mut node = ModelNode {
            name: name.to_owned(),
            class_path: entry.name.clone(),
            kind: kind.to_owned(),
            loc: loc.clone(),
            params: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        };
        if kind == "contract" {
            let blocks = ["takes".to_owned(), "gives".to_owned()];
            node.params = params(&entry.slots, &kwargs, &blocks);
            let sides = Sides::read(&kwargs);
            if let Ok(sides) = &sides {
                describe_gives(&mut node, &sides.given);
            }
            self.model.nodes.push(node);
            match sides {
                Ok(sides) if self.contract.is_none() => self.side_cards(sides),
                Ok(_) => {}
                Err(refused) => self.problem(format!("{name}: {refused} at {loc}")),
            }
            match self.contract.clone() {
                None => self.contract = Some(name.to_owned()),
                Some(root) => self.problem(format!(
                    "{name}: a second graph contract at {loc} — the root is {root}"
                )),
            }
            return; // its blocks hold names, never an object
        }
        let (mut sockets, names) = slot_sockets(&entry.slots, &kwargs);
        node.params = params(&entry.slots, &kwargs, &names);
        for param in &mut node.params {
            param.reference = read.get(&param.name).cloned().unwrap_or_default();
        }
        if subgraph {
            sockets.retain(|socket| socket_slot(&socket.name) != "steps");
            node.params.retain(|param| param.name != "steps");
        }
        let built = if subgraph {
            Some(build_subgraph(marker))
        } else {
            (!kwargs.values().any(holds_fluid)
                && !sockets.iter().any(|socket| {
                    socket.required && !kwargs.contains_key(socket_slot(&socket.name))
                }))
            .then(|| build(marker, &kwargs))
        };
        let inside = steps.map(|steps| {
            let consumes = match &built {
                Some(Ok(built)) => built.consumes.clone(),
                _ => Entries::new(),
            };
            self.derive_inside(name, &steps, &kwargs, &consumes)
        });
        let reported_inside = inside
            .as_ref()
            .is_some_and(|inside| !inside.problems.is_empty());
        let built = match built {
            Some(Ok(built)) => built,
            Some(Err(refused)) => {
                // a refusal for a problem the inside reports names nothing new
                if !reported_inside {
                    self.problem(format!("{name}: {refused}"));
                }
                Declares::default()
            }
            None => Declares::default(),
        };
        let (consumes, produces) = (built.consumes, built.produces);
        // an outcome a step INSIDE hangs off is the inside's business: its output is left off the
        // card, and `gate_wires` puts it back where a step outside hangs off it too
        let answered: Vec<String> = inside.iter().flat_map(gated_on).collect();
        let raises: Vec<Socket> = built
            .flags
            .iter()
            .filter(|flag| !answered.contains(flag))
            .map(|flag| outcome(flag))
            .collect();
        self.outcomes
            .insert(name.to_owned(), (built.flags, built.requires));
        if let Some(inside) = inside {
            self.model.problems.extend(inside.problems.iter().cloned());
            self.model.inside.insert(name.to_owned(), inside);
        }
        let outputs = entry
            .outputs
            .iter()
            .map(|spec| Socket::new(spec.name, output_type(spec.type_label)));
        match kind {
            "op" | "subgraph" => {
                node.inputs = std::iter::once(Socket::new("record", RECORD))
                    .chain(sockets)
                    .chain(consumes.iter().map(|(key, type_)| {
                        Socket::new(key, &entry_type(type_))
                            .required(true)
                            .entry(key)
                    }))
                    .collect();
                node.outputs = [Socket::new("record", RECORD), Socket::new("op", OP)]
                    .into_iter()
                    .chain(
                        produces
                            .iter()
                            .map(|(key, type_)| Socket::new(key, &entry_type(type_)).entry(key)),
                    )
                    .chain(outputs)
                    .chain(raises)
                    .collect();
            }
            "source" => {
                node.inputs = sockets;
                node.outputs = std::iter::once(Socket::new("stream", SOURCE))
                    .chain(
                        produces
                            .iter()
                            .map(|(key, type_)| Socket::new(key, &entry_type(type_)).entry(key)),
                    )
                    .chain(outputs)
                    .collect();
            }
            "engine" | "sink" | "runnable" => {
                let (out, type_) = match kind {
                    "engine" => ("stream", STREAM),
                    "sink" => ("sink", SINK),
                    _ => ("runnable", OBJECT),
                };
                node.inputs = sockets;
                node.outputs = std::iter::once(Socket::new(out, type_))
                    .chain(outputs)
                    .collect();
            }
            _ => {
                node.inputs = sockets;
                node.outputs = outputs
                    .chain(std::iter::once(Socket::new("object", OBJECT)))
                    .collect();
            }
        }
        self.model.nodes.push(node);
        let mut members = Vec::new();
        for (key, value) in &kwargs {
            if !read.contains_key(key) {
                self.wire_value(name, key, value, &mut members);
            }
        }
        if kind == "engine" && !members.is_empty() {
            self.chain(&members);
            self.streams.push((name.to_owned(), members));
        }
    }

    /// The `takes` card of a contract (`side_cards`): one output per dataset and entry, per axis
    /// of the selection, per other value the app hands in.
    fn side_cards(&mut self, sides: Sides) {
        if self.prefix.is_empty() && self.host.is_none() {
            let outputs = taken_lines(&sides.taken).iter().map(side_socket).collect();
            self.host = Some(host_node(outputs));
        }
        self.sides = Some(sides);
    }

    /// What each line of the `gives` card is read from (`given_wires`): the object the block
    /// names, wired `delivered`; and for a record entry the card that writes its key last into the
    /// records the graph gives — `delivered` where the block names the key, else an `entry` wire.
    fn given_wires(&mut self, root: &str, given: &Given) {
        let lines = given_lines(given);
        for line in &lines {
            if !line.entry.is_empty() || line.read_from.is_empty() {
                continue;
            }
            if self.model.node(&line.read_from).is_some() {
                self.wire_into(&line.read_from, root, &line.name, "delivered");
            } else if self.value_of(&line.read_from).is_some() {
                let loc = self
                    .model
                    .node(root)
                    .map(|node| node.loc.clone())
                    .unwrap_or_default();
                self.problem(format!(
                    "{root}: gives {} is read from {}, which is a value and no object of the \
                     graph at {loc}",
                    line.name,
                    repr(&line.read_from)
                ));
            }
        }
        let mut written: IndexMap<String, (String, Socket)> = IndexMap::new();
        for name in self.given_records(given) {
            let Some(card) = self.model.node(&name) else {
                continue;
            };
            for output in card.outputs.iter().filter(|out| !out.entry.is_empty()) {
                written.insert(output.entry.clone(), (name.clone(), output.clone()));
            }
        }
        for line in lines.iter().filter(|line| !line.entry.is_empty()) {
            let named = !line.read_from.is_empty();
            let key = if named { &line.read_from } else { &line.entry };
            let Some((writer, output)) = written.get(key) else {
                continue;
            };
            let accepted = match self
                .model
                .node(root)
                .and_then(|root| root.input(&line.name))
            {
                // a path into the entry, not the entry
                Some(_) if line.section == Section::Label => ANY.to_owned(),
                Some(socket) => socket.type_.clone(),
                None => continue,
            };
            let kind = if named { "delivered" } else { "entry" };
            self.wire(writer, output, root, &line.name, kind, &[accepted]);
        }
    }

    /// The cards that write the records a graph gives, in order (`given_records`): the given
    /// stream's, else the steps its result step comes after and that step, else the one
    /// stream's the graph holds.
    fn given_records(&self, given: &Given) -> Vec<String> {
        if let Some(stream) = &given.dataset {
            return match self.model.node(stream) {
                Some(_) => self.stream_cards(stream, &[]),
                None => Vec::new(),
            };
        }
        if let Some((last, before)) = &self.result {
            return before
                .iter()
                .rev()
                .chain([last])
                .filter(|name| self.model.node(name).is_some())
                .cloned()
                .collect();
        }
        match self.streams.as_slice() {
            [(stream, _)] => self.stream_cards(stream, &[]),
            _ => Vec::new(),
        }
    }

    /// The cards a stream's records pass, in order (`stream_cards`): its source — where that is
    /// a stream itself, the cards of that one — then its ops.
    fn stream_cards(&self, stream: &str, inner: &[&str]) -> Vec<String> {
        let mut passed = vec![stream];
        passed.extend(inner);
        let mut cards = Vec::new();
        for name in self.model.stream_cards(stream) {
            let nested = self
                .model
                .node(&name)
                .is_some_and(|node| node.kind == "engine")
                && !passed.contains(&name.as_str());
            if nested {
                cards.extend(self.stream_cards(&name, &passed));
            } else {
                cards.push(name);
            }
        }
        cards
    }

    /// Where the app puts what a graph takes, each a `host` wire (`taken_wires`): a dataset into
    /// the source slot the given stream leaves open (the last of its chain), or into every
    /// parameter reading the key its folder is put in; another value into the one card of that
    /// chain with a parameter of its name; a drawn box into every node holding both parameters of
    /// an axis.
    fn taken_wires(&mut self, taken: &Taken, stream: Option<&str>) {
        let Some(host) = self.host.clone() else {
            return;
        };
        let chain = stream.map_or_else(Vec::new, |stream| source_chain(&self.model, stream));
        let mut folders = Vec::new();
        for line in taken_lines(taken) {
            let Some(output) = host.output(&line.name) else {
                continue;
            };
            match line.section {
                Section::Selection => fill_wires(&mut self.model, &line, output),
                Section::Values => self.host_wire(output, &chain),
                Section::Dataset if !line.fills.is_empty() => folders.push((line, output)),
                _ if output.type_ == STREAM && taken.datasets.len() == 1 => {
                    let Some(last) = chain.last() else { continue };
                    let Some(card) = self.model.node_mut(last) else {
                        continue;
                    };
                    if !has_parameter(card, "source") {
                        continue;
                    }
                    if card.input("source").is_none() && card.param("source").is_none() {
                        card.inputs.push(Socket::new("source", STREAM));
                    }
                    self.model.wires.push(host_wire(output, last, "source"));
                }
                _ => {}
            }
        }
        for (line, output) in folders {
            folder_wires(&mut self.model, &line, output);
        }
    }

    /// A `host` wire into the parameter `output` names, when exactly one card of `chain` has one
    /// and takes its type (`host_wire`).
    fn host_wire(&mut self, output: &Socket, chain: &[String]) {
        let takers: Vec<&String> = chain
            .iter()
            .filter(|name| {
                self.model
                    .node(name)
                    .is_some_and(|card| has_parameter(card, &output.name))
            })
            .collect();
        let [taker] = takers.as_slice() else { return };
        let Some(card) = self.model.node_mut(taker) else {
            return;
        };
        if card.input(&output.name).is_none() && card.param(&output.name).is_none() {
            card.inputs.push(Socket::new(&output.name, &output.type_));
        }
        if accepted_types(card, &output.name)
            .iter()
            .any(|type_| meets(&output.type_, type_))
        {
            self.model
                .wires
                .push(host_wire(output, taker, &output.name));
        }
    }

    /// A nested marker, a reference, or a container of them under `key` → child nodes and
    /// wires (`wire_value`).
    fn wire_value(
        &mut self,
        node: &str,
        key: &str,
        value: &confluid::Value,
        members: &mut Vec<String>,
    ) {
        match value {
            confluid::Value::Reference(reference) => {
                self.pending.push((
                    node.to_owned(),
                    key.to_owned(),
                    reference.path.clone(),
                    "ref",
                ));
            }
            confluid::Value::Target(marker) => {
                let child = format!("{node}.{key}");
                self.add_marker(&child, &read(marker), false);
                self.wire_into(&child, node, key, "ref");
            }
            confluid::Value::Seq(items) if items.iter().any(is_fluid) => {
                for (index, item) in items.iter().enumerate() {
                    let socket = format!("{key}[{index}]");
                    match item {
                        confluid::Value::Reference(reference) => self.pending.push((
                            node.to_owned(),
                            socket,
                            reference.path.clone(),
                            "list",
                        )),
                        confluid::Value::Target(marker) => {
                            let child = format!("{node}.{socket}");
                            let named = NAMED_SLOTS.iter().any(|(slot, _, _)| *slot == key);
                            self.add_marker(&child, &read(marker), named);
                            self.wire_into(&child, node, &socket, "list");
                            if key == "ops" || key == "transforms" {
                                members.push(child);
                            }
                        }
                        _ => {}
                    }
                }
            }
            confluid::Value::Map(mapping) if mapping.values().any(is_fluid) => {
                for (sub, item) in mapping {
                    let sub = sub.to_key_string();
                    let socket = format!("{key}.{sub}");
                    match item {
                        confluid::Value::Reference(reference) => self.pending.push((
                            node.to_owned(),
                            socket,
                            reference.path.clone(),
                            "ref",
                        )),
                        confluid::Value::Target(marker) => {
                            let child = format!("{node}.{key}.{sub}");
                            self.add_marker(&child, &read(marker), false);
                            self.wire_into(&child, node, &socket, "ref");
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    /// What a target socket takes: the input's type, a parameter's schema types, or anything.
    fn accepted_types(&self, node: &str, socket: &str) -> Vec<String> {
        match self.model.node(node) {
            Some(node) => accepted_types(node, socket),
            None => vec![ANY.to_owned()],
        }
    }

    /// Wire a node's chosen output into `socket` of `target`, creating the socket when the class
    /// did not declare the slot (`wire_into`).
    fn wire_into(&mut self, source: &str, target: &str, socket: &str, kind: &str) {
        let mut accepted = self.accepted_types(target, socket);
        let (Some(source_node), Some(target_node)) =
            (self.model.node(source), self.model.node(target))
        else {
            return;
        };
        let Some(output) = choose_output(source_node, &accepted) else {
            let loc = target_node.loc.clone();
            self.problem(format!(
                "{target}.{socket}: {source} has no output socket at {loc}"
            ));
            return;
        };
        if target_node.input(socket).is_none() && target_node.param(socket).is_none() {
            let added = Socket::new(socket, &output.type_);
            if let Some(target_node) = self.model.node_mut(target) {
                target_node.inputs.push(added);
            }
            accepted = vec![output.type_.clone()];
        }
        self.wire(source, &output, target, socket, kind, &accepted);
    }

    /// Add a wire when the types meet, else a located problem (`wire`).
    fn wire(
        &mut self,
        source: &str,
        output: &Socket,
        target: &str,
        socket: &str,
        kind: &str,
        accepted: &[String],
    ) -> bool {
        if !accepted.iter().any(|type_| meets(&output.type_, type_)) {
            let loc = self
                .model
                .node(target)
                .map(|node| node.loc.clone())
                .unwrap_or_default();
            self.problem(format!(
                "cannot wire {source}.{} ({}) into {target}.{socket} ({}) at {loc}: the types do \
                 not meet",
                output.name,
                output.type_,
                accepted.join(" | ")
            ));
            return false;
        }
        self.model.wires.push(Wire {
            source: source.to_owned(),
            source_socket: output.name.clone(),
            target: target.to_owned(),
            target_socket: socket.to_owned(),
            kind: kind.to_owned(),
            type_: output.type_.clone(),
        });
        true
    }

    fn record_wire(&mut self, source: &str, target: &str, kind: &str) {
        self.wire(
            source,
            &Socket::new("record", RECORD),
            target,
            "record",
            kind,
            &[RECORD.to_owned()],
        );
    }

    /// Every pending `!ref:` wired, or refused naming what it names (`resolve_references`).
    fn resolve_references(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        for (target, socket, wanted, kind) in pending {
            let names: Vec<String> = self.model.names().iter().map(|n| (*n).to_owned()).collect();
            let Some(target_node) = self.model.node(&target) else {
                continue;
            };
            let known = names.contains(&wanted);
            let value = self.value_of(&wanted).is_some();
            if let Some(cards) = self.lists.get(&wanted) {
                if kind == "ref" && !known && cards.iter().all(|card| names.contains(card)) {
                    let cards = cards.clone();
                    self.wire_list(&target, &socket, &cards);
                    continue;
                }
            }
            if !known && value {
                let declared = target_node.input(&socket);
                if declared.map_or(true, |declared| declared.type_ == ANY) {
                    continue; // confluid hands the value over, as it does for a field
                }
            }
            if !known {
                let what = if value {
                    format!("names the top-level value {wanted}, and a card is wired here")
                } else {
                    "names no node and no top-level value".to_owned()
                };
                let loc = target_node.loc.clone();
                self.problem(format!(
                    "{target}.{socket}: !ref:{wanted} {what} at {loc} (the nodes are: {})",
                    repr_list(names.iter().map(String::as_str))
                ));
                continue;
            }
            self.wire_into(&wanted, &target, &socket, kind);
        }
    }

    /// `<socket>: !ref:<key>` of a top-level list of `cards`: one input per card, as a list written
    /// in place is drawn (`wire_list`). A Stream's `ops` read so are its steps — chained, their
    /// entries wired — and several Streams may share them: the cards are drawn once.
    fn wire_list(&mut self, target: &str, socket: &str, cards: &[String]) {
        let Some(node) = self.model.node_mut(target) else {
            return;
        };
        let first = format!("{socket}[0]");
        let at = node
            .inputs
            .iter()
            .position(|input| input.name == socket || input.name == first);
        let slot = match at {
            Some(at) => node.inputs.remove(at),
            None => Socket::new(socket, ANY),
        };
        let place = at.unwrap_or(node.inputs.len());
        let sockets = (0..cards.len()).map(|index| Socket {
            name: format!("{socket}[{index}]"),
            ..slot.clone()
        });
        node.inputs.splice(place..place, sockets);
        let steps = node.kind == "engine" && (socket == "ops" || socket == "transforms");
        for (index, card) in cards.iter().enumerate() {
            self.wire_into(card, target, &format!("{socket}[{index}]"), "list");
        }
        if steps {
            if !self.streams.iter().any(|(_, members)| members == cards) {
                self.chain(cards);
            }
            self.streams.push((target.to_owned(), cards.to_vec()));
        }
    }

    /// A stream's ops: a record chain in list order (`chain`).
    fn chain(&mut self, members: &[String]) {
        for pair in members.windows(2) {
            self.record_wire(&pair[0], &pair[1], "record");
        }
    }

    /// The entry wires of every stream's ops (`stream_entry_wires`): what an op reads comes from
    /// the ops before it, or from the source whose records the first of them is handed.
    fn stream_entry_wires(&mut self) {
        for (stream, members) in self.streams.clone() {
            let cards = self.stream_cards(&stream, &[]);
            for name in &members {
                let Some(at) = cards.iter().position(|card| card == name) else {
                    continue; // its wire into the list was refused, and its problem says why
                };
                let before: Vec<String> = cards[..at].iter().rev().cloned().collect();
                self.entry_wires(name, &before, false);
            }
        }
        // steps two streams share are walked once per stream: a wire between two of them, and a
        // refusal, is one
        let mut wires: Vec<Wire> = Vec::new();
        for wire in std::mem::take(&mut self.model.wires) {
            if !wires.contains(&wire) {
                wires.push(wire);
            }
        }
        self.model.wires = wires;
        let mut seen = Vec::new();
        self.model.problems.retain(|problem| {
            let fresh = !seen.contains(problem);
            if fresh {
                seen.push(problem.clone());
            }
            fresh
        });
    }

    /// The wires of the outcomes (`gate_wires`): a step that hangs off one (`requires`) is wired
    /// from that output of the EARLIER step that raises it; one no step raises is the chain
    /// check's to refuse.
    fn gate_wires(&mut self, steps: &[Step]) {
        let mut raised: HashMap<String, String> = HashMap::new();
        for step in steps {
            let (flags, requires) = self.outcomes.get(&step.name).cloned().unwrap_or_default();
            if let Some(producer) = raised.get(&requires) {
                let out = outcome(&requires);
                if let Some(node) = self.model.node_mut(producer) {
                    if node.output(&requires).is_none() {
                        node.outputs.push(out.clone()); // a subgraph's, its inside reads it as well
                    }
                }
                let producer = producer.clone();
                self.wire(
                    &producer,
                    &out,
                    &step.name,
                    "record",
                    "gate",
                    &[RECORD.to_owned()],
                );
            }
            for flag in flags {
                raised.entry(flag).or_insert_with(|| step.name.clone());
            }
        }
    }

    /// Who produced what `name` reads: the nearest node of its lineage with that entry, else
    /// the host (`entry_wires`).
    fn entry_wires(&mut self, name: &str, producers: &[String], host: bool) {
        let Some(node) = self.model.node(name) else {
            return;
        };
        let reads: Vec<Socket> = node
            .inputs
            .iter()
            .filter(|socket| !socket.entry.is_empty())
            .cloned()
            .collect();
        for socket in reads {
            let producer = producers.iter().find_map(|candidate| {
                let candidate = self.model.node(candidate)?;
                let out = candidate
                    .outputs
                    .iter()
                    .find(|out| out.entry == socket.entry)?;
                Some((candidate.name.clone(), out.clone()))
            });
            let accepted = [socket.type_.clone()];
            if let Some((producer, out)) = producer {
                self.wire(&producer, &out, name, &socket.name, "entry", &accepted);
                continue;
            }
            if self.contract.is_some() {
                let declared = self
                    .host
                    .as_ref()
                    .and_then(|host| host.output(&socket.entry).cloned());
                if let Some(out) = declared {
                    self.wire(HOST, &out, name, &socket.name, "entry", &accepted);
                }
                continue;
            }
            if host {
                let card = self.host.get_or_insert_with(|| host_node(Vec::new()));
                if card.output(&socket.entry).is_none() {
                    card.outputs
                        .push(Socket::new(&socket.entry, &socket.type_).entry(&socket.entry));
                }
                let out = card.output(&socket.entry).cloned().expect("added above");
                self.wire(HOST, &out, name, &socket.name, "entry", &accepted);
            }
        }
    }

    /// A `flow:` mapping: one node per step; record wires from `from:` (or the previous step)
    /// and `merge_from:`; bind wires; entry wires along each step's lineage (`derive_flow`).
    fn derive_flow(&mut self, flow: &confluid::ValueMap, outputs: &str) {
        let mut lineage = self.derive_steps(flow, None);
        let last = match flow.keys().last() {
            _ if !outputs.is_empty() => outputs.to_owned(),
            Some(last) => last.to_key_string(),
            None => String::new(),
        };
        let before = lineage.remove(&last).unwrap_or_default();
        self.result = Some((last, before));
    }

    /// The steps of `flow` (a `flow:` mapping or a subgraph's `steps:`), named with this level's
    /// prefix; the first reads the record `first` gives (a subgraph's `<in>`), when there is one.
    /// Answers per step the steps its record came through, the nearest first.
    fn derive_steps(
        &mut self,
        flow: &confluid::ValueMap,
        first: Option<String>,
    ) -> HashMap<String, Vec<String>> {
        let prefix = self.prefix.clone();
        let mut steps: Vec<Step> = Vec::new();
        let mut previous: Option<String> = first;
        for (raw, value) in flow {
            let name = format!("{prefix}{}", raw.to_key_string());
            let (marker, reserved) = match value {
                confluid::Value::Target(marker) => {
                    let marker = read(marker);
                    let reserved = reserved_of(marker.kwargs.iter().map(|(k, v)| (k.clone(), v)));
                    (Some(marker), reserved)
                }
                confluid::Value::Map(mapping) => {
                    let marker = mapping.iter().find_map(|(key, value)| match value {
                        confluid::Value::Target(marker) if key.to_key_string() == "op" => {
                            Some(read(marker))
                        }
                        _ => None,
                    });
                    let reserved = reserved_of(mapping.iter().map(|(k, v)| (k.to_key_string(), v)));
                    (marker, reserved)
                }
                _ => (None, IndexMap::new()),
            };
            match &marker {
                Some(marker) => self.add_marker(&name, marker, true),
                None => self.model.nodes.push(ModelNode {
                    name: name.clone(),
                    class_path: String::new(),
                    kind: "op".to_owned(),
                    loc: String::new(),
                    params: Vec::new(),
                    inputs: vec![Socket::new("record", RECORD)],
                    outputs: vec![Socket::new("record", RECORD)],
                }),
            }
            let loc = self
                .model
                .node(&name)
                .map(|node| node.loc.clone())
                .unwrap_or_default();
            let known: Vec<String> = steps.iter().map(|step| step.name.clone()).collect();
            let mut source = previous.clone();
            if let Some(from) = reserved.get("from") {
                let from = scalar_text(from);
                if known.contains(&format!("{prefix}{from}")) {
                    source = Some(format!("{prefix}{from}"));
                } else {
                    self.problem(format!(
                        "{name}: from: {} does not name an earlier step at {loc}",
                        repr(&from)
                    ));
                    source = None;
                }
            }
            let written: Vec<String> = match reserved.get("merge_from") {
                Some(confluid::Value::Seq(names)) => names.iter().map(scalar_text).collect(),
                Some(confluid::Value::Str(one)) => vec![one.clone()],
                _ => Vec::new(),
            };
            for reference in &written {
                if !known.contains(&format!("{prefix}{reference}")) {
                    self.problem(format!(
                        "{name}: merge_from: {} does not name an earlier step at {loc}",
                        repr(reference)
                    ));
                }
            }
            let bind: Vec<(String, String)> = match reserved.get("bind") {
                Some(confluid::Value::Map(binds)) => binds
                    .iter()
                    .map(|(param, reference)| (param.to_key_string(), scalar_text(reference)))
                    .collect(),
                _ => Vec::new(),
            };
            if let Some(source) = &source {
                self.record_wire(source, &name, "record");
            }
            let written: Vec<String> = written
                .iter()
                .map(|reference| format!("{prefix}{reference}"))
                .filter(|reference| known.contains(reference))
                .collect();
            for reference in &written {
                self.record_wire(reference, &name, "record");
            }
            for (param, reference) in &bind {
                self.bind_wire(&name, param, reference, &known, &loc);
            }
            steps.push(Step {
                name: name.clone(),
                source,
                merge_from: written,
            });
            previous = Some(name);
        }
        self.gate_wires(&steps);
        let mut lineage: HashMap<String, Vec<String>> = HashMap::new();
        for step in &steps {
            let mut reaching: Vec<String> = Vec::new();
            for head in step.source.iter().chain(step.merge_from.iter()) {
                let behind = lineage.get(head).cloned().unwrap_or_default();
                for candidate in std::iter::once(head.clone()).chain(behind) {
                    if !reaching.contains(&candidate) {
                        reaching.push(candidate);
                    }
                }
            }
            lineage.insert(step.name.clone(), reaching);
        }
        let host = self.contract.is_none() && prefix.is_empty();
        for step in &steps {
            let producers = lineage.get(&step.name).cloned().unwrap_or_default();
            self.entry_wires(&step.name, &producers, host);
        }
        lineage
    }

    /// The inside of the subgraph node `name`: a model of its `steps` (`_derive_subgraph`), the
    /// inner nodes named `<name>/<step>` between the boundary nodes `<name>/<in>`, which gives
    /// the record and every entry the inside reads from it (`consumes`), and `<name>/<out>`,
    /// which takes the record of the result step.
    fn derive_inside(
        &mut self,
        name: &str,
        steps: &confluid::Value,
        kwargs: &IndexMap<String, confluid::Value>,
        consumes: &Entries,
    ) -> Model {
        let mut inner = Builder {
            values: self.values.clone(),
            prefix: format!("{name}/"),
            ..Builder::default()
        };
        let enter = format!("{name}/<in>");
        let leave = format!("{name}/<out>");
        inner.model.nodes.push(ModelNode {
            name: enter.clone(),
            class_path: String::new(),
            kind: "boundary".to_owned(),
            loc: String::new(),
            params: Vec::new(),
            inputs: Vec::new(),
            outputs: std::iter::once(Socket::new("record", RECORD))
                .chain(
                    consumes
                        .iter()
                        .map(|(key, type_)| Socket::new(key, &entry_type(type_)).entry(key)),
                )
                .collect(),
        });
        let empty = confluid::ValueMap::default();
        let flow = match steps {
            confluid::Value::Map(flow) => flow,
            _ => &empty,
        };
        inner.derive_steps(flow, Some(enter.clone()));
        inner.resolve_references();
        inner.stream_entry_wires();
        inner.model.nodes.push(ModelNode {
            name: leave.clone(),
            class_path: String::new(),
            kind: "boundary".to_owned(),
            loc: String::new(),
            params: Vec::new(),
            inputs: vec![Socket::new("record", RECORD)],
            outputs: Vec::new(),
        });
        let result = match kwargs.get("result") {
            Some(confluid::Value::Str(result)) if !result.is_empty() => Some(result.clone()),
            Some(confluid::Value::Str(_)) | None => {
                flow.keys().last().map(|last| last.to_key_string())
            }
            _ => None,
        };
        if let Some(result) = result {
            let result = format!("{name}/{result}");
            if inner.model.node(&result).is_some() {
                inner.record_wire(&result, &leave, "record");
            }
        }
        inner.model
    }

    /// `bind: {param: step.attr | step[key] | step}` → a wire from that step's output into the
    /// parameter (`bind_wire`).
    fn bind_wire(&mut self, node: &str, param: &str, reference: &str, known: &[String], loc: &str) {
        let (step, attr, key) = split_bind(reference);
        let step = &format!("{}{step}", self.prefix);
        if !known.iter().any(|name| name == step) {
            self.problem(format!(
                "{node}.{param}: bind {} names no earlier step at {loc}",
                repr(reference)
            ));
            return;
        }
        let Some(producer) = self.model.node(step) else {
            return;
        };
        let output = if !attr.is_empty() {
            match producer.output(attr) {
                Some(output) => output.clone(),
                None => {
                    let outputs = repr_list(producer.outputs.iter().map(|s| s.name.as_str()));
                    self.problem(format!(
                        "{node}.{param}: bind {} — {step} has no output {} at {loc} (its outputs \
                         are: {outputs})",
                        repr(reference),
                        repr(attr)
                    ));
                    return;
                }
            }
        } else if !key.is_empty() {
            producer
                .outputs
                .iter()
                .find(|out| out.entry == key)
                .cloned()
                .unwrap_or_else(|| Socket::new(key, ANY).entry(key))
        } else {
            Socket::new("record", RECORD)
        };
        let accepted = self.accepted_types(node, param);
        let step = step.to_owned();
        self.wire(&step, &output, node, param, "bind", &accepted);
    }
}

/// The socket of a line of a contract's two cards (`_side_socket`).
fn side_socket(line: &Line) -> Socket {
    let type_ = if line.entry.is_empty() {
        slot_kind(&line.kind)
    } else {
        entry_type(&line.kind)
    };
    Socket::new(&line.name, &type_).entry(&line.entry)
}

/// A wire from the `takes` card's `output` into `target.socket`.
fn host_wire(output: &Socket, target: &str, socket: &str) -> Wire {
    Wire {
        source: HOST.to_owned(),
        source_socket: output.name.clone(),
        target: target.to_owned(),
        target_socket: socket.to_owned(),
        kind: "host".to_owned(),
        type_: output.type_.clone(),
    }
}

/// The wires of an axis of the selection into every node, on every level, that holds both of its
/// parameters.
fn fill_wires(level: &mut Model, line: &Line, output: &Socket) {
    for node in &level.nodes {
        if line.fills.iter().all(|name| node.param(name).is_some()) {
            level.wires.extend(
                line.fills
                    .iter()
                    .map(|name| host_wire(output, &node.name, name)),
            );
        }
    }
    for inside in level.inside.values_mut() {
        fill_wires(inside, line, output);
    }
}

/// The wires of a dataset put in a key of the graph, into every parameter, on every level, that
/// reads the key with `!ref:` (`_fill_sides`).
fn folder_wires(level: &mut Model, line: &Line, output: &Socket) {
    for node in &level.nodes {
        for param in node
            .params
            .iter()
            .filter(|param| line.fills.contains(&param.reference))
        {
            level.wires.push(host_wire(output, &node.name, &param.name));
        }
    }
    for inside in level.inside.values_mut() {
        folder_wires(inside, line, output);
    }
}

/// The card `card` (the stream a graph gives) and the cards its records come from
/// (`_source_chain`): the card wired into its `source` slot, that card's own, …
fn source_chain(model: &Model, card: &str) -> Vec<String> {
    let mut chain: Vec<String> = Vec::new();
    let mut next = model.node(card).map(|node| node.name.clone());
    while let Some(name) = next.filter(|name| !chain.contains(name)) {
        next = model
            .wires
            .iter()
            .find(|wire| {
                wire.target == name && wire.target_socket == "source" && meets(&wire.type_, SOURCE)
            })
            .map(|wire| wire.source.clone());
        chain.push(name);
    }
    chain
}

/// Whether the card's class has a constructor parameter `name` (`_parameter_names`).
fn has_parameter(card: &ModelNode, name: &str) -> bool {
    matches!(
        global_registry().get_entry(&card.class_path, None, None),
        Ok(Some(entry)) if entry.slots.iter().any(|slot| slot.name == name)
    )
}

fn host_node(outputs: Vec<Socket>) -> ModelNode {
    ModelNode {
        name: HOST.to_owned(),
        class_path: String::new(),
        kind: "host".to_owned(),
        loc: String::new(),
        params: Vec::new(),
        inputs: Vec::new(),
        outputs,
    }
}

/// What the socket `socket` of `node` takes (`accepted_types`): the input's type, a parameter's
/// schema types, or anything.
pub(crate) fn accepted_types(node: &ModelNode, socket: &str) -> Vec<String> {
    if let Some(input) = node.input(socket) {
        return vec![input.type_.clone()];
    }
    if let Some(param) = node.param(socket) {
        return param.types.clone();
    }
    vec![ANY.to_owned()]
}

/// A bind reference → `(step, attr, key)` (`_split_bind`).
fn split_bind(reference: &str) -> (&str, &str, &str) {
    if let Some(open) = reference.strip_suffix(']') {
        if let Some((head, inner)) = open.split_once('[') {
            if !head.is_empty() && !inner.is_empty() && !head.contains('.') {
                return (head, "", inner);
            }
        }
    }
    match reference.split_once('.') {
        Some((head, attr)) => (head, attr, ""),
        None => (reference, "", ""),
    }
}

/// A step's grammar keys: `from`, `merge_from`, `bind`, `compute`.
fn reserved_of<'a>(
    pairs: impl Iterator<Item = (String, &'a confluid::Value)>,
) -> IndexMap<String, confluid::Value> {
    pairs
        .filter(|(key, _)| RESERVED_STEP_KEYS.contains(&key.as_str()))
        .map(|(key, value)| (key, value.clone()))
        .collect()
}

fn read(marker: &confluid::SharedTarget) -> TargetMarker {
    marker
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

fn is_fluid(value: &confluid::Value) -> bool {
    matches!(
        value,
        confluid::Value::Target(_) | confluid::Value::Reference(_)
    )
}

/// Whether a document value holds a marker or a reference anywhere (`_holds_fluid`).
fn holds_fluid(value: &confluid::Value) -> bool {
    match value {
        confluid::Value::Seq(items) => items.iter().any(holds_fluid),
        confluid::Value::Map(mapping) => mapping.values().any(holds_fluid),
        other => is_fluid(other),
    }
}

/// The node kind a class declares by its confluid category or role (`_declared_kind`); a class
/// that declares none is an op where a record runs through it, else a value.
pub(crate) fn kind_of(marks: &confluid::EntryMarks, in_flow: bool) -> &'static str {
    match marks.category.as_deref() {
        Some("op") => "op",
        Some("source") => "source",
        Some("engine") => "engine",
        Some("sink") => "sink",
        Some("value" | "summary" | "view") => "value",
        Some("contract") => "contract",
        Some("runnable") => "runnable",
        _ if marks.role.as_deref() == Some("dataset") => "source",
        _ if in_flow => "op",
        _ => "value",
    }
}

/// A declared slot kind → socket type (`_slot_kind`): the scalars by their JSON word.
fn slot_kind(kind: &str) -> String {
    match kind {
        "str" => "string",
        "int" => "integer",
        "float" => "number",
        "bool" => "boolean",
        other => other,
    }
    .to_owned()
}

/// A `consumes` / `produces` value → socket type (`_entry_type`).
fn entry_type(declared: &str) -> String {
    if declared == ANY || item_type_names().contains(&declared) {
        return declared.to_owned();
    }
    slot_kind(declared)
}

/// The socket type of an `@output` read from its Rust type.
fn output_type(type_label: &str) -> &'static str {
    match type_label {
        "f64" | "f32" => "number",
        "i64" | "i32" | "u64" | "u32" | "usize" | "isize" => "integer",
        "String" | "str" | "&str" => "string",
        "bool" => "boolean",
        _ => OBJECT,
    }
}

/// Do two socket types meet — identical, a wildcard, a declared subtype (`_meets`).
pub(crate) fn meets(source: &str, target: &str) -> bool {
    source == target
        || source == ANY
        || target == ANY
        || (source == STREAM && target == SOURCE)
        || (source == "integer" && target == "number")
}

/// The output a bare reference to `node` means (`choose_output`): the first that is not an
/// entry and meets the target, else the node's primary output.
pub(crate) fn choose_output(node: &ModelNode, accepted: &[String]) -> Option<Socket> {
    let met = node.outputs.iter().find(|output| {
        output.entry.is_empty() && accepted.iter().any(|type_| meets(&output.type_, type_))
    });
    if let Some(met) = met {
        return Some(met.clone());
    }
    let primary = match node.kind.as_str() {
        "source" | "engine" => "stream",
        "op" | "subgraph" => "op",
        "sink" => "sink",
        "value" => "object",
        "runnable" => "runnable",
        _ => "",
    };
    node.output(primary).or(node.outputs.first()).cloned()
}

/// The schema of a slot's Rust type.
fn schema_of(slot: &confluid::SlotSpec) -> Json {
    (slot.schema_fn)(&mut SchemaContext::default())
}

/// The trait a schema names (`SharedTrait<dyn Source>` → `Source`), an `Option` looked through;
/// with whether it takes a list.
fn trait_of(schema: &Json) -> Option<(String, bool)> {
    if let Some(members) = schema.get("anyOf").and_then(Json::as_array) {
        let kept: Vec<&Json> = members
            .iter()
            .filter(|member| member.get("type").and_then(Json::as_str) != Some("null"))
            .collect();
        return match kept.as_slice() {
            [one] => trait_of(one),
            _ => None,
        };
    }
    if schema.get("type").and_then(Json::as_str) == Some("array") {
        return trait_of(schema.get("items")?).map(|(name, _)| (name, true));
    }
    let title = schema.get("title")?.as_str()?.strip_prefix("dyn ")?;
    let name = title.rsplit("::").next().unwrap_or(title);
    let type_ = match name {
        SOURCE | OP | SINK | STREAM => name,
        _ => OBJECT,
    };
    Some((type_.to_owned(), false))
}

/// The socket types a JSON-schema fragment accepts (`_schema_types`).
fn schema_types(schema: &Json) -> Vec<String> {
    fn visit(fragment: &Json, found: &mut Vec<String>) {
        if let Some(members) = fragment.get("anyOf").and_then(Json::as_array) {
            for member in members {
                visit(member, found);
            }
            return;
        }
        if fragment.get("$ref").is_some() {
            found.push(OBJECT.to_owned());
            return;
        }
        match fragment.get("type").and_then(Json::as_str) {
            None => found.push(ANY.to_owned()),
            Some("array") => {
                let strings = fragment
                    .get("items")
                    .and_then(|items| items.get("type"))
                    .and_then(Json::as_str)
                    == Some("string");
                found.push(if strings { LIST_STR } else { OBJECT }.to_owned());
            }
            Some("null") => {}
            Some(kind) => found.push(kind.to_owned()),
        }
    }
    let mut found = Vec::new();
    visit(schema, &mut found);
    let mut unique: Vec<String> = Vec::new();
    for type_ in found {
        if !unique.contains(&type_) {
            unique.push(type_);
        }
    }
    if unique.is_empty() {
        unique.push(ANY.to_owned());
    }
    unique
}

/// The slot a socket stands for: `ops[1]` → `ops`.
fn socket_slot(socket: &str) -> &str {
    socket.split('[').next().unwrap_or(socket)
}

/// Constructor slots that are WIRED (`_slot_sockets`): by name (the engine grammar), by their
/// Rust type (a shared trait object), or because the document puts a marker or a reference
/// there — with the names of those slots.
fn slot_sockets(
    slots: &[confluid::SlotSpec],
    kwargs: &IndexMap<String, confluid::Value>,
) -> (Vec<Socket>, Vec<String>) {
    let mut sockets = Vec::new();
    let mut names = Vec::new();
    for slot in slots {
        let name = slot.name;
        let value = kwargs.get(name);
        let named = NAMED_SLOTS.iter().find(|(slot, _, _)| *slot == name);
        let typed = match named {
            Some((_, type_, many)) => Some(((*type_).to_owned(), *many)),
            None => trait_of(&schema_of(slot)),
        };
        let found = typed.or_else(|| match value {
            Some(value) if is_fluid(value) => Some((ANY.to_owned(), false)),
            Some(confluid::Value::Seq(items)) if items.iter().any(is_fluid) => {
                Some((ANY.to_owned(), true))
            }
            _ => None,
        });
        let Some((type_, many)) = found else {
            continue;
        };
        names.push(name.to_owned());
        let required = slot.mandatory || !slot.has_default;
        if many {
            let count = match value {
                Some(confluid::Value::Seq(items)) if !items.is_empty() => items.len(),
                _ => 1,
            };
            sockets.extend(
                (0..count).map(|i| Socket::new(&format!("{name}[{i}]"), &type_).required(required)),
            );
        } else {
            sockets.push(Socket::new(name, &type_).required(required));
        }
    }
    (sockets, names)
}

/// Every constructor parameter that is not a socket, with the document's value (`_params`).
fn params(
    slots: &[confluid::SlotSpec],
    kwargs: &IndexMap<String, confluid::Value>,
    sockets: &[String],
) -> Vec<Param> {
    slots
        .iter()
        .filter(|slot| {
            !sockets.iter().any(|name| name == slot.name)
                && !RESERVED_STEP_KEYS.contains(&slot.name)
        })
        .map(|slot| Param {
            name: slot.name.to_owned(),
            types: schema_types(&schema_of(slot)),
            value: kwargs.get(slot.name).cloned(),
            literal: false,
            reference: String::new(),
        })
        .collect()
}

/// What a graph gives (`_describe_gives`): an input per line of the block, required when it is an
/// object the block must be given; what the block names or types in place is a parameter of the
/// line's name, spelled — so a name that is nothing of the graph is one problem, not two.
fn describe_gives(node: &mut ModelNode, given: &Given) {
    let mut spelled = Vec::new();
    for line in given_lines(given) {
        let required = line.entry.is_empty() && !line.optional;
        node.inputs.push(side_socket(&line).required(required));
        if !line.read_from.is_empty() {
            let value = confluid::Value::Str(line.read_from.clone());
            spelled.push((line.name, "string".to_owned(), value));
        }
    }
    for (slot, one) in &given.slots {
        if let Some(names) = &one.typed {
            let names = names.iter().cloned().map(confluid::Value::Str).collect();
            spelled.push((
                slot.clone(),
                slot_kind(&one.kind),
                confluid::Value::Seq(names),
            ));
        }
    }
    for (name, type_, value) in spelled {
        let param = Param {
            name,
            types: vec![type_],
            value: Some(value),
            literal: true,
            reference: String::new(),
        };
        match node
            .params
            .iter_mut()
            .find(|known| known.name == param.name)
        {
            Some(known) => *known = param,
            None => node.params.push(param),
        }
    }
}

/// What a built op declares of the record: the entries it reads and writes, the outcomes it
/// raises and the one it hangs off. A source declares what it writes.
#[derive(Default)]
struct Declares {
    consumes: Entries,
    produces: Entries,
    flags: Vec<String>,
    requires: String,
}

impl Declares {
    fn of(op: &dyn Op) -> Self {
        Self {
            consumes: op.consumes().unwrap_or_default(),
            produces: op.produces().unwrap_or_default(),
            flags: op.flags(),
            requires: op.requires(),
        }
    }
}

/// The output of an outcome a step raises: what a step that requires it hangs off (`_outcome`).
fn outcome(flag: &str) -> Socket {
    Socket::new(flag, RECORD)
}

/// The outcomes a step of `level`, or of a subgraph in it, hangs off.
fn gated_on(level: &Model) -> Vec<String> {
    let gates = level.wires.iter().filter(|wire| wire.kind == "gate");
    gates
        .map(|wire| wire.source_socket.clone())
        .chain(level.inside.values().flat_map(gated_on))
        .collect()
}

/// The record entries an op or a source built from its own parameters declares (`_build`):
/// what it consumes and what it produces.
/// A subgraph's derived `consumes` and `produces`: built, its inside parsed, as the engine
/// reads them; its refusal in the engine's words.
fn build_subgraph(marker: &TargetMarker) -> Result<Declares, String> {
    let built = flow_value(
        &confluid::Value::Target(std::sync::Arc::new(std::sync::RwLock::new(marker.clone()))),
        true,
    )
    .map_err(|error| error.to_string())?;
    let confluid::Value::Object(object) = built else {
        return Ok(Declares::default());
    };
    let Some(subgraph) = Subgraph::of(&object) else {
        return Ok(Declares::default());
    };
    let mut subgraph = subgraph
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    subgraph
        .ensure()
        .map_err(|refused| refused.error.to_string())?;
    Ok(Declares::of(&*subgraph))
}

fn build(
    marker: &TargetMarker,
    kwargs: &IndexMap<String, confluid::Value>,
) -> Result<Declares, String> {
    let loc = marker.yaml_loc.clone();
    let mut standalone = marker.clone();
    standalone.kwargs = kwargs.clone();
    let built = flow_value(
        &confluid::Value::Target(std::sync::Arc::new(std::sync::RwLock::new(standalone))),
        true,
    )
    .map_err(|error| error.to_string())?;
    let confluid::Value::Object(object) = built else {
        return Ok(Declares::default());
    };
    if let Ok(op) = SharedTrait::<dyn Op>::from_object(object.clone(), loc.as_ref()) {
        let op = op.read().unwrap_or_else(|poisoned| poisoned.into_inner());
        return Ok(Declares::of(&*op));
    }
    if let Ok(source) = SharedTrait::<dyn Source>::from_object(object, loc.as_ref()) {
        let source = source
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        return Ok(Declares {
            produces: source.produces().unwrap_or_default(),
            ..Declares::default()
        });
    }
    Ok(Declares::default())
}
