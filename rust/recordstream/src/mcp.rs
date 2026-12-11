//! The graph session as MCP tools over stdio — `mcp_server.py`'s server, for the tools the Rust
//! crate has: `describe_graph`, `run_graph`, `rerun_node`, `set_setting`, `set_param`,
//! `add_step`, `remove_step`, `move_member` and `rename_node`.
//!
//! A tool calls its [`session`] function and answers its JSON; a refusal is
//! answered in-band (`{"error": ...}`, the function's own words), never raised. A run is kept by
//! an id: `run_graph` answers `run`, `rerun_node` takes it. The last [`RUNS_KEPT`] runs are
//! kept, in this process only.
//!
//! confluid's registry is filled when the program is linked, and the linker keeps a crate's
//! registrations only with code of that crate the program uses. So the program that serves is a
//! domain crate's: it names the op crates its graphs build, then calls [`serve`].
//!
//! ```no_run
//! // a domain crate's `src/bin/<name>-mcp.rs`; naming one type of each op crate links its ops
//! fn main() -> std::io::Result<()> {
//!     // let _ = (my_ops::Times::default(),);
//!     recordstream::mcp::serve()
//! }
//! ```

use std::io::{BufRead, Write};
use std::path::Path;

use indexmap::IndexMap;
use serde_json::{json, Map, Value as Json};

use crate::error::{repr, Error};
use crate::session::{self, GraphRun};
use crate::value::{Record, Value};

/// How many runs are kept for `rerun_node`; the oldest goes first.
pub const RUNS_KEPT: usize = 8;

/// What the server tells a model about its tools.
pub const INSTRUCTIONS: &str = "\
Tools over recordstream graph files (YAML): describe, run on one record, and change them. No app needs to run.
Start with describe_graph: the graph's nodes (by name), its settings and its problems. run_graph sends one record
(or one file) through the graph and answers a trace — per node its status, time and what it changed, arrays
summarised — with a `run` id; rerun_node runs one node of that run again with new parameters, writing nothing.
To change a graph: set_setting / set_param for a value, add_step / remove_step for a step, add_node for a source or
sink of its own, add_wire / remove_wire, move_member, rename_node. Each edit is checked first and written at once;
it answers the files written. Every tool answers {\"error\": \"...\"} instead of raising: the message names the file,
line and column, and what to use instead.
";

/// The protocol revisions the `initialize` handshake agrees on, oldest first.
const PROTOCOL_VERSIONS: [&str; 4] = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];

/// The server's state: the runs it keeps.
#[derive(Debug, Default)]
pub struct Server {
    runs: IndexMap<String, GraphRun>,
    made: usize,
}

impl Server {
    /// A server keeping no run yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// The tools, as `tools/list` answers them: name, description, input and output schema.
    pub fn tools() -> Json {
        let graph = json!({
            "description": "Path of the graph's YAML file.",
            "title": "Graph",
            "type": "string",
        });
        let tool = |name: &str, description: &str, properties: Json, required: &[&str]| {
            json!({
                "name": name,
                "description": description,
                "inputSchema": {
                    "properties": properties,
                    "required": required,
                    "title": format!("{name}Arguments"),
                    "type": "object",
                },
                "outputSchema": {
                    "properties": {"result": {"title": "Result", "type": "object"}},
                    "required": ["result"],
                    "title": format!("{name}Output"),
                    "type": "object",
                },
            })
        };
        let optional_object = |title: &str, description: &str| {
            json!({
                "default": null,
                "description": description,
                "title": title,
                "type": "object",
                "nullable": true,
            })
        };
        let text = |title: &str, description: &str, default: Option<&str>| {
            let mut schema = Map::new();
            if let Some(default) = default {
                schema.insert("default".into(), json!(default));
            }
            schema.insert("description".into(), json!(description));
            schema.insert("title".into(), json!(title));
            schema.insert("type".into(), json!("string"));
            Json::Object(schema)
        };
        let wire = json!({
            "graph": graph,
            "source": text("Source", "The node the wire leaves.", None),
            "source_socket": text("Source Socket", "The output of `source` the wire leaves.", None),
            "target": text("Target", "The node the wire enters.", None),
            "target_socket": text("Target Socket", "The input of `target` the wire enters.", None),
        });
        json!([
            tool(
                "describe_graph",
                "Describe a graph file: its nodes (name, class, parameters), its settings, what its settings file sets, and its\n\
                 problems. Nothing is built or run. Start here: every other tool names nodes and settings as this one does.",
                json!({"graph": graph}),
                &["graph"],
            ),
            tool(
                "run_graph",
                "Run one record through a graph with its settings and answer the trace: per node its status, time, parameters\n\
                 and what it changed (arrays summarised, never dumped), the result, and a `run` id for rerun_node.",
                json!({
                    "graph": graph,
                    "record": optional_object(
                        "Record",
                        "The record to run, as entries by name. Give this or `file`.",
                    ),
                    "file": text(
                        "File",
                        "A file to read as the record (by its format). Give this or `record`.",
                        Some(""),
                    ),
                    "params": optional_object(
                        "Params",
                        "Settings for THIS run only, by settings key (see describe_graph); never written.",
                    ),
                    "until": text("Until", "Pause before this node; empty runs to the end.", Some("")),
                }),
                &["graph"],
            ),
            tool(
                "rerun_node",
                "Run one node of a kept run again with new parameters, and every node after it; the nodes before it do not run\n\
                 again. Nothing is written. Answers the trace as run_graph does.",
                json!({
                    "run": text("Run", "The `run` id run_graph answered.", None),
                    "node": text("Node", "The node to run again, named as describe_graph names it.", None),
                    "params": optional_object(
                        "Params",
                        "New constructor parameters of the node, for this rerun only.",
                    ),
                }),
                &["run", "node"],
            ),
            tool(
                "set_setting",
                "Set one setting of a graph in its settings file (<graph>.settings.yaml); the graph's own file gains only the\n\
                 line naming that file (include:, its last line). Answers the settings file.",
                json!({
                    "graph": graph,
                    "key": text("Key", "The setting, by its key (see describe_graph's `settings`).", None),
                    "value": {
                        "description": "Its value: a number, a text, a list or a mapping.",
                        "title": "Value",
                    },
                }),
                &["graph", "key", "value"],
            ),
            tool(
                "set_param",
                "Set one parameter of one node and write it: a declared setting goes to the settings file, any other parameter\n\
                 into the graph's own file. Answers the node and the files written.",
                json!({
                    "graph": graph,
                    "node": text("Node", "The node, named as describe_graph names it.", None),
                    "param": text("Param", "A constructor parameter of the node's class.", None),
                    "value": {
                        "description": "Its value: a number, a text, a list or a mapping.",
                        "title": "Value",
                    },
                }),
                &["graph", "node", "param", "value"],
            ),
            tool(
                "add_step",
                "Add an op after a node — a flow step, or a member of an op list — and write the graph. What read `after`\n\
                 reads the new node. Answers the name the node got and the files written.",
                json!({
                    "graph": graph,
                    "name": text(
                        "Name",
                        "The new step's name (a member of an op list is named by its place).",
                        None,
                    ),
                    "after": text("After", "The node the new one follows.", None),
                    "class_path": text(
                        "Class Path",
                        "The op's class, dotted (package.module.Class).",
                        None,
                    ),
                    "params": optional_object(
                        "Params",
                        "Constructor parameters by name; the ones left out keep their defaults.",
                    ),
                }),
                &["graph", "name", "after", "class_path"],
            ),
            tool(
                "remove_step",
                "Remove a step or a member of an op list and write the graph; what read it reads the node before it.",
                json!({
                    "graph": graph,
                    "name": text("Name", "The step or list member to remove.", None),
                }),
                &["graph", "name"],
            ),
            tool(
                "add_node",
                "Add an object of its own at the top level of a graph — a source, a sink, a value — and write the graph. An op\n\
                 is refused: it is a step (add_step). Answers the name it got, after its class.",
                json!({
                    "graph": graph,
                    "class_path": text(
                        "Class Path",
                        "The class, dotted (package.module.Class); not an op.",
                        None,
                    ),
                    "params": optional_object(
                        "Params",
                        "Constructor parameters by name; the ones left out keep their defaults.",
                    ),
                }),
                &["graph", "class_path"],
            ),
            tool(
                "add_wire",
                "Wire an output of one node into an input of another and write the graph (a reference in the slot the wire\n\
                 enters). Answers the name the source has afterwards and the files written.",
                wire.clone(),
                &["graph", "source", "source_socket", "target", "target_socket"],
            ),
            tool(
                "remove_wire",
                "Remove one wire, named by its four ends, and write the graph. The nodes stay.",
                wire,
                &["graph", "source", "source_socket", "target", "target_socket"],
            ),
            tool(
                "move_member",
                "Move a member of an op list to another place of its list and write the graph; its lines move with the\n\
                 comment written above it. Answers its new name and the files written (none when it stays where it is).",
                json!({
                    "graph": graph,
                    "node": text(
                        "Node",
                        "A member of an op list, named as describe_graph names it.",
                        None,
                    ),
                    "index": {
                        "description": "Its place in the list afterwards, from 0.",
                        "title": "Index",
                        "type": "integer",
                    },
                }),
                &["graph", "node", "index"],
            ),
            tool(
                "rename_node",
                "Rename a node and write the graph; every step, reference and output that names it follows. Refused while a\n\
                 line of the settings file names the old node.",
                json!({
                    "graph": graph,
                    "old": text("Old", "The node's name.", None),
                    "new": text("New", "Its new name.", None),
                }),
                &["graph", "old", "new"],
            ),
        ])
    }

    /// Call the tool `name` with `arguments` and answer its JSON; a refusal of the tool is the
    /// answer `{"error": ...}`. `Err` is a call the server cannot make: a tool it does not have,
    /// or arguments its schema refuses.
    pub fn call_tool(&mut self, name: &str, arguments: &Json) -> Result<Json, String> {
        let empty = Map::new();
        let arguments = match arguments {
            Json::Object(arguments) => arguments,
            Json::Null => &empty,
            _ => {
                return Err(format!(
                    "{name}: its arguments are a mapping of names to values"
                ))
            }
        };
        let answered = match name {
            "describe_graph" => {
                let graph = text(arguments, "graph", None)?;
                session::describe_graph(Path::new(&graph), None)
            }
            "run_graph" => self.run_graph(arguments)?,
            "rerun_node" => self.rerun_node(arguments)?,
            "set_setting" => {
                let graph = text(arguments, "graph", None)?;
                let key = text(arguments, "key", None)?;
                let value = arguments
                    .get("value")
                    .ok_or_else(|| "set_setting: the argument 'value' is required".to_owned())?;
                session::set_setting(Path::new(&graph), &key, &value_of(value), None)
                    .map(|file| json!({"file": file.to_string_lossy()}))
            }
            "set_param" => {
                let graph = text(arguments, "graph", None)?;
                let node = text(arguments, "node", None)?;
                let param = text(arguments, "param", None)?;
                let value = arguments
                    .get("value")
                    .ok_or_else(|| "set_param: the argument 'value' is required".to_owned())?;
                session::set_param(Path::new(&graph), &node, &param, &value_of(value))
            }
            "add_step" => {
                let graph = text(arguments, "graph", None)?;
                let name = text(arguments, "name", None)?;
                let after = text(arguments, "after", None)?;
                let class_path = text(arguments, "class_path", None)?;
                let params = pairs(mapping(arguments, "params")?);
                let params: Vec<(&str, Value)> = params
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.clone()))
                    .collect();
                session::add_step(Path::new(&graph), &name, &after, &class_path, &params)
            }
            "remove_step" => {
                let graph = text(arguments, "graph", None)?;
                let name = text(arguments, "name", None)?;
                session::remove_step(Path::new(&graph), &name)
            }
            "add_node" => {
                let graph = text(arguments, "graph", None)?;
                let class_path = text(arguments, "class_path", None)?;
                let params = pairs(mapping(arguments, "params")?);
                let params: Vec<(&str, Value)> = params
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.clone()))
                    .collect();
                session::add_node(Path::new(&graph), &class_path, &params)
            }
            "add_wire" | "remove_wire" => {
                let graph = text(arguments, "graph", None)?;
                let source = text(arguments, "source", None)?;
                let source_socket = text(arguments, "source_socket", None)?;
                let target = text(arguments, "target", None)?;
                let target_socket = text(arguments, "target_socket", None)?;
                let ends = [
                    source.as_str(),
                    source_socket.as_str(),
                    target.as_str(),
                    target_socket.as_str(),
                ];
                if name == "add_wire" {
                    session::add_wire(Path::new(&graph), ends)
                } else {
                    session::remove_wire(Path::new(&graph), ends)
                }
            }
            "move_member" => {
                let graph = text(arguments, "graph", None)?;
                let node = text(arguments, "node", None)?;
                let index = match arguments.get("index") {
                    Some(value) => value.as_i64().ok_or_else(|| {
                        format!("the argument 'index' is an integer, not {value}")
                    })?,
                    None => return Err("the argument 'index' is required".to_owned()),
                };
                session::move_member(Path::new(&graph), &node, index)
            }
            "rename_node" => {
                let graph = text(arguments, "graph", None)?;
                let old = text(arguments, "old", None)?;
                let new = text(arguments, "new", None)?;
                session::rename_node(Path::new(&graph), &old, &new)
            }
            other => return Err(format!("Unknown tool: {other}")),
        };
        Ok(answered.unwrap_or_else(|error| json!({"error": error.to_string()})))
    }

    fn run_graph(&mut self, arguments: &Map<String, Json>) -> Result<Result<Json, Error>, String> {
        let graph = text(arguments, "graph", None)?;
        let record = mapping(arguments, "record")?;
        let file = text(arguments, "file", Some(""))?;
        let params = mapping(arguments, "params")?;
        let until = text(arguments, "until", Some(""))?;
        if record.is_none() == file.is_empty() {
            return Ok(Err(Error::Value(
                "run_graph needs a record or a file, one of the two".into(),
            )));
        }
        let Some(record) = record else {
            return Ok(Err(Error::Value(format!(
                "{file}: a file is read as a record by a format, and the Rust crate reads none \
                 — give the record, its entries by name"
            ))));
        };
        let record: Record = record
            .iter()
            .map(|(k, v)| (k.clone(), value_of(v)))
            .collect();
        let params = pairs(params);
        let params: Vec<(&str, Value)> = params
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let until = (!until.is_empty()).then_some(until.as_str());
        Ok(
            session::run_graph(Path::new(&graph), record, &params, None, until).map(|run| {
                self.made += 1;
                let id = format!("run-{}", self.made);
                let answer = with_run(&id, run.to_json());
                self.runs.insert(id, run);
                while self.runs.len() > RUNS_KEPT {
                    self.runs.shift_remove_index(0);
                }
                answer
            }),
        )
    }

    fn rerun_node(&mut self, arguments: &Map<String, Json>) -> Result<Result<Json, Error>, String> {
        let id = text(arguments, "run", None)?;
        let node = text(arguments, "node", None)?;
        let params = pairs(mapping(arguments, "params")?);
        let params: Vec<(&str, Value)> = params
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let kept = if self.runs.is_empty() {
            "none".to_owned()
        } else {
            self.runs.keys().cloned().collect::<Vec<_>>().join(", ")
        };
        let Some(run) = self.runs.get_mut(&id) else {
            return Ok(Err(Error::Value(format!(
                "no run {} — the runs kept are: {kept} (run_graph makes one)",
                repr(&id)
            ))));
        };
        Ok(session::rerun_node(run, &node, &params).map(|()| with_run(&id, run.to_json())))
    }

    /// The answer to one JSON-RPC message; `None` for a notification, which is not answered.
    pub fn handle(&mut self, message: &Json) -> Option<Json> {
        let id = message.get("id")?.clone();
        let Some(method) = message.get("method").and_then(Json::as_str) else {
            return Some(failure(id, -32600, "Invalid Request".into()));
        };
        let params = message.get("params").cloned().unwrap_or(Json::Null);
        let result = match method {
            "initialize" => {
                let asked = params.get("protocolVersion").and_then(Json::as_str);
                let version = asked
                    .filter(|asked| PROTOCOL_VERSIONS.contains(asked))
                    .unwrap_or(PROTOCOL_VERSIONS[PROTOCOL_VERSIONS.len() - 1]);
                json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {"name": "recordstream", "version": env!("CARGO_PKG_VERSION")},
                    "instructions": INSTRUCTIONS,
                })
            }
            "ping" => json!({}),
            "tools/list" => json!({"tools": Self::tools()}),
            "tools/call" => {
                let name = params
                    .get("name")
                    .and_then(Json::as_str)
                    .unwrap_or_default();
                let arguments = params.get("arguments").cloned().unwrap_or(Json::Null);
                match self.call_tool(name, &arguments) {
                    Ok(answer) => json!({
                        "content": [{"type": "text", "text": pretty(&answer)}],
                        "structuredContent": {"result": answer},
                        "isError": false,
                    }),
                    Err(why) => json!({
                        "content": [{"type": "text", "text": why}],
                        "isError": true,
                    }),
                }
            }
            other => return Some(failure(id, -32601, format!("Method not found: {other}"))),
        };
        Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
    }
}

/// Serve the tools over stdio until the client closes it.
pub fn serve() -> std::io::Result<()> {
    serve_on(std::io::stdin().lock(), std::io::stdout().lock())
}

/// Serve the tools on `input` and `output`: one JSON-RPC message a line, each answered on a line
/// of its own.
pub fn serve_on(input: impl BufRead, mut output: impl Write) -> std::io::Result<()> {
    let mut server = Server::new();
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let answer = match serde_json::from_str::<Json>(&line) {
            Ok(message) => server.handle(&message),
            Err(error) => Some(failure(Json::Null, -32700, format!("Parse error: {error}"))),
        };
        if let Some(answer) = answer {
            writeln!(output, "{answer}")?;
            output.flush()?;
        }
    }
    Ok(())
}

fn failure(id: Json, code: i64, message: String) -> Json {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn pretty(answer: &Json) -> String {
    serde_json::to_string_pretty(answer).unwrap_or_else(|_| answer.to_string())
}

/// `{"run": id}` and then the trace's own keys.
fn with_run(id: &str, trace: Json) -> Json {
    let mut answer = Map::new();
    answer.insert("run".into(), json!(id));
    if let Json::Object(trace) = trace {
        answer.extend(trace);
    }
    Json::Object(answer)
}

/// The text argument `name`; `default` when it may be left out.
fn text(
    arguments: &Map<String, Json>,
    name: &str,
    default: Option<&str>,
) -> Result<String, String> {
    match (arguments.get(name), default) {
        (Some(Json::String(value)), _) => Ok(value.clone()),
        (None | Some(Json::Null), Some(default)) => Ok(default.to_owned()),
        (None, None) => Err(format!("the argument {} is required", repr(name))),
        (Some(other), _) => Err(format!(
            "the argument {} is a text, not {other}",
            repr(name)
        )),
    }
}

/// The mapping argument `name`, when given.
fn mapping<'a>(
    arguments: &'a Map<String, Json>,
    name: &str,
) -> Result<Option<&'a Map<String, Json>>, String> {
    match arguments.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Object(value)) => Ok(Some(value)),
        Some(other) => Err(format!(
            "the argument {} is a mapping, not {other}",
            repr(name)
        )),
    }
}

fn pairs(mapping: Option<&Map<String, Json>>) -> Vec<(String, Value)> {
    mapping
        .map(|mapping| {
            mapping
                .iter()
                .map(|(k, v)| (k.clone(), value_of(v)))
                .collect()
        })
        .unwrap_or_default()
}

/// A JSON value as a record's value: a whole number stays whole, a number written with a point
/// is real.
fn value_of(json: &Json) -> Value {
    match json {
        Json::Null => Value::Null,
        Json::Bool(flag) => Value::Bool(*flag),
        Json::Number(number) => match number.as_i64() {
            Some(whole) => Value::Int(whole),
            None => Value::Float(number.as_f64().unwrap_or(f64::NAN)),
        },
        Json::String(text) => Value::Text(text.clone()),
        Json::Array(members) => Value::List(members.iter().map(value_of).collect()),
        Json::Object(mapping) => Value::Map(
            mapping
                .iter()
                .map(|(k, v)| (k.clone(), value_of(v)))
                .collect(),
        ),
    }
}
