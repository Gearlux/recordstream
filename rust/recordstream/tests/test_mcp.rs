//! The MCP server answers as `recordstream-mcp` does.
//!
//! `tests/references/mcp_answers.json` holds what the Python server answered, written by
//! `tests/mcp_rust_references.py` (kept current by `tests/test_mcp_rust_references.py`): for each
//! case, the files written into an empty folder, the tool calls made there and each answer, and
//! the files afterwards. Each test below replays one case against [`Server`] and names it. The
//! ops and the source are the twins the reference file registers under `twins.<Class>`. Paths are written
//! `{folder}/<name>` and every time is `null` on both sides.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use confluid::{configurable, SharedTrait};
use recordstream::mcp::{serve_on, Server, INSTRUCTIONS, RUNS_KEPT};
use recordstream::model::derive;
use recordstream::session;
use recordstream::{register_item, Entries, Error, Item, Op, Record, Source, Value};
use serde_json::{json, Value as Json};

/// Multiply the number.
#[configurable(name = "twins.Times", category = "op", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Times {
    #[confluid(default = 2.0)]
    pub factor: f64,
}

impl Op for Times {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let number = record["number"].as_f64().unwrap_or(f64::NAN);
        record.insert("number".into(), Value::from(number * self.factor));
        Ok(Some(record))
    }
}

/// Add to the number; `amount` can be bound.
#[configurable(name = "twins.Plus", category = "op", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Plus {
    #[confluid(default = 1.0)]
    pub amount: f64,
}

impl Op for Plus {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let number = record["number"].as_f64().unwrap_or(f64::NAN);
        record.insert("number".into(), Value::from(number + self.amount));
        Ok(Some(record))
    }

    fn set_param(&mut self, name: &str, value: Value) -> Result<(), Error> {
        match (name, value.as_f64()) {
            ("amount", Some(amount)) => {
                self.amount = amount;
                Ok(())
            }
            _ => Err(Error::Attribute(format!("Plus takes no {name}"))),
        }
    }
}

/// Keep a record whose number is at least `at_least`; drop the others.
#[configurable(name = "twins.Keep", category = "op", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Keep {
    #[confluid(default = 0.0)]
    pub at_least: f64,
}

impl Op for Keep {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        let number = record["number"].as_f64().unwrap_or(f64::NAN);
        Ok((number >= self.at_least).then_some(record))
    }
}

/// Keep a record whose number lies between `low` and `high`; drop the others.
#[configurable(name = "twins.Between", category = "op", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Between {
    #[confluid(default = 0.0)]
    pub low: f64,
    #[confluid(default = 9.0)]
    pub high: f64,
}

impl Op for Between {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        let number = record["number"].as_f64().unwrap_or(f64::NAN);
        Ok((self.low..=self.high).contains(&number).then_some(record))
    }
}

/// Say whether the number is high or low.
#[configurable(name = "twins.Grade", category = "op", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Grade {
    #[confluid(default = 5.0)]
    pub limit: f64,
}

impl Op for Grade {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let high = record["number"].as_f64().unwrap_or(f64::NAN) >= self.limit;
        record.insert("high".into(), Value::from(high));
        record.insert("low".into(), Value::from(!high));
        Ok(Some(record))
    }

    fn flags(&self) -> Vec<String> {
        vec!["high".to_owned(), "low".to_owned()]
    }
}

/// Add to the number where an outcome fired.
#[configurable(name = "twins.When", category = "op", implements(recordstream::Op))]
#[derive(Debug)]
pub struct When {
    #[confluid(default = String::new())]
    pub requires: String,
    #[confluid(default = 1.0)]
    pub amount: f64,
}

impl Op for When {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let fired = matches!(record.get(&self.requires), Some(Value::Bool(true)));
        if self.requires.is_empty() || fired {
            let number = record["number"].as_f64().unwrap_or(f64::NAN);
            record.insert("number".into(), Value::from(number + self.amount));
        }
        Ok(Some(record))
    }

    fn requires(&self) -> String {
        self.requires.clone()
    }
}

/// Write the entry `label`.
#[configurable(name = "twins.Label", category = "op", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Label {
    #[confluid(default = "x".to_owned())]
    pub text: String,
}

impl Op for Label {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        record.insert("label".into(), Value::from(self.text.as_str()));
        Ok(Some(record))
    }

    fn produces(&self) -> Option<Entries> {
        Some(Entries::from([("label".to_owned(), "Any".to_owned())]))
    }
}

/// Read the entry `label`; hand the record on.
#[configurable(name = "twins.Needs", category = "op", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Needs {
    #[confluid(default = String::new())]
    pub note: String,
}

impl Op for Needs {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let label = record["label"].clone();
        record.insert("seen".into(), label);
        Ok(Some(record))
    }

    fn consumes(&self) -> Option<Entries> {
        Some(Entries::from([("label".to_owned(), "Any".to_owned())]))
    }
}

/// Count from zero: a record `{number: i}` for each `i` below `stop`.
#[configurable(
    name = "twins.Count",
    category = "source",
    implements(recordstream::Source)
)]
#[derive(Debug)]
pub struct Count {
    #[confluid(default = 3)]
    pub stop: i64,
}

impl Source for Count {
    fn records(&mut self) -> Result<Box<dyn Iterator<Item = Result<Record, Error>> + Send>, Error> {
        Ok(Box::new((0..self.stop).map(|i| {
            let mut record = Record::new();
            record.insert("number".into(), Value::from(i as f64));
            Ok(record)
        })))
    }
}

/// Count a source's records.
#[configurable(name = "twins.Total", category = "value")]
#[derive(Debug)]
pub struct Total {
    #[confluid(mandatory, default = None)]
    pub source: Option<SharedTrait<dyn Source>>,
    #[confluid(default = 0)]
    pub start: i64,
}

const FOLDER: &str = "{folder}";

/// An empty folder of its own, resolved, as Python's is: the answers name files by their
/// resolved paths.
fn folder() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "recordstream-mcp-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ));
    std::fs::create_dir_all(&path).unwrap();
    path.canonicalize().unwrap()
}

fn references() -> Json {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/references/mcp_answers.json");
    serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap()
}

/// `value` with `from` written `to` in every text, and every time `null` when `times` is set.
fn replaced(value: &Json, from: &str, to: &str, times: bool) -> Json {
    match value {
        Json::String(text) => json!(text.replace(from, to)),
        Json::Array(members) => Json::Array(
            members
                .iter()
                .map(|member| replaced(member, from, to, times))
                .collect(),
        ),
        Json::Object(mapping) => Json::Object(
            mapping
                .iter()
                .map(|(key, member)| {
                    let member = if times && (key == "ms" || key == "total_ms") {
                        Json::Null
                    } else {
                        replaced(member, from, to, times)
                    };
                    (key.clone(), member)
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The answer of an edit of several things at once, which a program makes and the server has no tool
/// for; `None` for a tool.
fn edited(edit: &str, arguments: &Json) -> Option<Json> {
    let graph = PathBuf::from(arguments["graph"].as_str().unwrap_or_default());
    let names: Vec<&str> = arguments["names"]
        .as_array()
        .map(|names| names.iter().map(|name| name.as_str().unwrap()).collect())
        .unwrap_or_default();
    let answer = match edit {
        "move_members" => {
            session::move_members(&graph, &names, arguments["index"].as_i64().unwrap())
        }
        "remove_steps" => session::remove_steps(&graph, &names),
        "set_settings" => {
            let values: Vec<(&str, Value)> = arguments["values"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(key, value)| (key.as_str(), Value::from(value.as_f64().unwrap())))
                .collect();
            session::set_settings(&graph, &values)
        }
        _ => return None,
    };
    Some(answer.unwrap_or_else(|refused| json!({"error": refused.to_string()})))
}

/// Replay the case `name` against a fresh server and compare every answer and the files after.
fn replay(name: &str) {
    let references = references();
    let case = references["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"));
    let folder = folder();
    let real = folder.to_string_lossy().into_owned();
    for (file, text) in case["files"].as_object().unwrap() {
        std::fs::write(folder.join(file), text.as_str().unwrap()).unwrap();
    }
    let mut server = Server::new();
    for call in case["calls"].as_array().unwrap() {
        let (tool, arguments, expected) = (call[0].as_str().unwrap(), &call[1], &call[2]);
        let given = replaced(arguments, FOLDER, &real, false);
        let answer =
            edited(tool, &given).unwrap_or_else(|| server.call_tool(tool, &given).unwrap());
        assert_eq!(
            &replaced(&answer, &real, FOLDER, true),
            expected,
            "{name}: {tool} {arguments}"
        );
    }
    let mut after = serde_json::Map::new();
    let mut files: Vec<_> = std::fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    files.sort();
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        after.insert(
            file.file_name().unwrap().to_string_lossy().into(),
            json!(text),
        );
    }
    assert_eq!(
        Json::Object(after),
        case["after"],
        "{name}: the files afterwards"
    );
}

// Python: mcp_rust_references.py case "describe" (test_mcp_server.py::
// test_a_graph_is_described_by_its_nodes_and_settings, test_a_graph_that_is_not_there_names_the_file)
#[test]
fn a_graph_is_described_by_its_nodes_settings_values_and_problems() {
    replay("describe");
}

// Python: case "describe_named" (test_flow_settings.py::TestAnInputNamesANodeOrAClass)
#[test]
fn an_app_input_naming_a_step_gives_that_step_alone_the_field() {
    replay("describe_named");
}

// Python: case "run_and_rerun" (test_a_record_runs_through_the_graph_and_the_run_gets_an_id,
// test_one_node_runs_again_by_the_runs_id, test_a_run_that_is_not_kept_is_refused_naming_the_runs_that_are)
#[test]
fn a_record_runs_and_one_node_runs_again_by_the_runs_id() {
    replay("run_and_rerun");
}

// Python: case "params_for_one_run" (test_a_value_for_this_run_is_not_written)
#[test]
fn a_value_for_one_run_wins_over_the_settings_file_and_is_not_written() {
    replay("params_for_one_run");
}

// Python: case "until" (Tracer.run's `until`, through run_graph)
#[test]
fn a_run_pauses_before_a_node_and_a_rerun_carries_on_from_it() {
    replay("until");
}

// Python: case "branches" (a bind, a fan-in step without an op, a dropped record)
#[test]
fn a_graph_that_branches_binds_and_drops_is_traced_node_by_node() {
    replay("branches");
}

// Python: case "set_setting" (test_a_setting_is_written_to_the_settings_file,
// test_a_setting_that_is_none_names_the_settings)
#[test]
fn a_setting_is_written_to_the_settings_file_and_a_wrong_one_refused() {
    replay("set_setting");
}

// Python: case "set_param" (test_flow_session_edits.py::TestSettingAParameter: every test of it)
#[test]
fn a_parameter_is_written_into_the_graph_and_a_setting_into_the_settings_file() {
    replay("set_param");
}

// Python: case "set_param_shapes" (test_flow_document_document.py::
// test_a_param_the_file_left_at_its_default_is_inserted_under_the_node, TestPatcher)
#[test]
fn a_parameter_is_patched_in_each_form_a_marker_is_written_in() {
    replay("set_param_shapes");
}

// Python: case "set_param_locked" (test_flow_settings.py — a settings-only graph takes its
// settings and refuses every other change)
#[test]
fn a_settings_only_graph_takes_a_setting_and_refuses_a_parameter() {
    replay("set_param_locked");
}

// Python: case "set_param_shapes" before its pydantic refusal was taken out (the words after
// "refused at <loc>:" are Rust confluid's own)
#[test]
fn a_parameter_value_the_class_refuses_is_not_written() {
    let made = folder();
    let graph = made.join("numbers.yaml");
    let text = "flow:\n  keep:\n    op: !class:twins.Keep {at_least: 1.0}\n";
    std::fs::write(&graph, text).unwrap();
    let path = graph.to_string_lossy();
    let answer = Server::new()
        .call_tool(
            "set_param",
            &json!({"graph": path, "node": "keep", "param": "at_least", "value": "x"}),
        )
        .unwrap();
    let error = answer["error"].as_str().unwrap();
    assert!(
        error.starts_with(&format!("keep.at_least = 'x' refused at {path}:3:9: ")),
        "{error}"
    );
    assert_eq!(std::fs::read_to_string(&graph).unwrap(), text);
}

// Python: case "add_step" (test_flow_session_edits.py::TestAddingAndRemovingASteps::
// test_a_step_is_added_after_another_and_the_next_one_reads_it,
// test_a_step_without_parameters_takes_the_class_defaults,
// test_a_name_that_is_taken_is_refused_and_nothing_is_written)
#[test]
fn a_step_is_added_after_another_and_what_read_it_reads_the_new_one() {
    replay("add_step");
}

// Python: case "remove_step" (TestAddingAndRemovingASteps::
// test_a_step_is_removed_and_the_next_one_reads_the_one_before,
// test_removing_a_step_that_is_not_there_is_refused_naming_the_nodes)
#[test]
fn a_step_is_removed_and_what_read_it_reads_the_one_before() {
    replay("remove_step");
}

// Python: case "rename_node" (test_flow_session_edits.py::TestRenamingANode: every test of it)
#[test]
fn a_step_is_renamed_and_every_reader_follows() {
    replay("rename_node");
}

// Python: case "edits_locked" (test_flow_settings.py — a settings-only graph refuses every edit
// of the graph itself first)
#[test]
fn a_settings_only_graph_refuses_every_step_edit() {
    replay("edits_locked");
}

// Python: TestAddingAndRemovingASteps::test_a_class_that_cannot_be_found_is_refused_at_its_line
// (the words after "refused at <loc>:" are Rust confluid's own)
#[test]
fn a_class_that_cannot_be_found_is_refused_and_nothing_is_written() {
    let made = folder();
    let graph = made.join("numbers.yaml");
    let text = "flow:\n  first:\n    op: !class:twins.Times {}\n";
    std::fs::write(&graph, text).unwrap();
    let path = graph.to_string_lossy();
    let answer = Server::new()
        .call_tool(
            "add_step",
            &json!({"graph": path, "name": "x", "after": "first", "class_path": "twins.Nowhere"}),
        )
        .unwrap();
    let error = answer["error"].as_str().unwrap();
    assert!(
        error.starts_with(&format!(
            "add_step 'x' after 'first' refused at {path}:3:9: "
        )),
        "{error}"
    );
    assert_eq!(std::fs::read_to_string(&graph).unwrap(), text);
}

// Python: case "chain" (test_trace.py::test_a_need_nothing_produces_is_refused_by_name_and_nothing_runs,
// test_flow_document_document.py::test_a_contract_less_graph_has_one_host_node_for_what_the_host_provides)
#[test]
fn a_run_checks_what_each_node_reads_before_it_runs() {
    replay("chain");
}

// Python: case "chain_rooted" (test_flow_document_document.py::test_a_change_that_breaks_the_chain_is_refused,
// test_the_roots_entries_are_what_the_chain_check_starts_from)
#[test]
fn an_edit_that_breaks_a_contracts_chain_is_refused() {
    replay("chain_rooted");
}

/// The item type the contract case declares a slot of.
#[derive(Debug)]
struct Image;

impl Item for Image {
    const NAME: &'static str = "Image";
}

// Python: mcp_rust_references.py case "contract_names" (test_graph_sides.py, test_flow_document_wires.py:
// what the blocks name is renamed, set and taken out with the object it names)
#[test]
fn the_names_in_a_contracts_blocks_follow_the_objects_they_name() {
    replay("contract_names");
}

// Python: case "contract_declared" (test_graph_contract.py::TestDeclaration, TestAnOptionalSlot,
// TestARecordEntryWiredIntoTheRoot, TestAnOptionalRecordEntry; test_flow_document_document.py's
// cards — a top-level object is a node, the root is not removed)
#[test]
fn an_edit_that_breaks_a_contracts_declaration_is_refused() {
    register_item::<Image>();
    replay("contract_declared");
}

// Python: case "stream" (test_flow_session.py::TestStreams::
// test_a_streams_ops_run_and_are_named_as_the_graph_names_them,
// test_a_member_of_a_streams_ops_is_named_as_the_graph_names_it;
// test_flow_document_document.py::test_a_stream_document_names_its_members_by_path_and_position)
#[test]
fn a_streams_ops_run_and_are_set_as_the_graph_names_them() {
    replay("stream");
}

// Python: case "stream_whole" (the document is the stream: its members are named after the file)
#[test]
fn a_document_that_is_a_stream_names_its_ops_after_the_file() {
    replay("stream_whole");
}

// Python: case "stream_refused" (test_flow_session.py::TestStreams, "neither a flow: nor a Stream";
// several streams)
#[test]
fn a_document_with_several_streams_or_none_is_refused() {
    replay("stream_refused");
}

// Python: case "refusals" (test_a_run_needs_a_record_or_a_file_and_not_both)
#[test]
fn a_run_refuses_in_band() {
    replay("refusals");
}

// Python: case "runs_kept" (test_only_the_last_runs_are_kept)
#[test]
fn only_the_last_runs_are_kept() {
    replay("runs_kept");
    assert_eq!(RUNS_KEPT, 8);
}

// Python: mcp_rust_references.py's `tools` (test_every_tool_says_what_it_does_and_names_its_arguments,
// test_every_advertised_schema_is_one_a_strict_client_accepts)
#[test]
fn the_tools_are_offered_as_python_offers_them() {
    assert_eq!(Server::tools(), references()["tools"]);
}

// Python: test_the_instructions_tell_a_model_where_to_start
#[test]
fn the_instructions_are_pythons() {
    let python = references()["instructions"].as_str().unwrap().to_owned();
    assert_eq!(INSTRUCTIONS, python);
}

// no Python twin: Python reads a file through its formats, the Rust crate has none
#[test]
fn a_file_for_the_record_is_refused_naming_it() {
    let made = folder();
    let graph = made.join("numbers.yaml");
    std::fs::write(&graph, "flow:\n  first:\n    op: !class:twins.Times {}\n").unwrap();
    let answer = Server::new()
        .call_tool(
            "run_graph",
            &json!({"graph": graph.to_string_lossy(), "file": "capture.npy"}),
        )
        .unwrap();
    let error = answer["error"].as_str().unwrap();
    assert!(
        error.starts_with("capture.npy: a file is read as a record by a format"),
        "{error}"
    );
}

// Python: test_a_value_a_class_refuses_on_a_rerun_keeps_the_run (the words are Rust's own)
#[test]
fn a_parameter_the_class_does_not_have_keeps_the_run() {
    let made = folder();
    let graph = made.join("numbers.yaml");
    std::fs::write(
        &graph,
        "flow:\n  first:\n    op: !class:twins.Times {}\n  then:\n    op: !class:twins.Plus {}\n",
    )
    .unwrap();
    let mut server = Server::new();
    let path = graph.to_string_lossy();
    server
        .call_tool(
            "run_graph",
            &json!({"graph": path, "record": {"number": 3.0}}),
        )
        .unwrap();
    let refused = server
        .call_tool(
            "rerun_node",
            &json!({"run": "run-1", "node": "then", "params": {"amout": 4.0}}),
        )
        .unwrap();
    assert_eq!(
        refused["error"],
        json!(format!(
            "{path}:then: Plus takes no parameter 'amout' (its parameters are: amount)"
        ))
    );
    let again = server
        .call_tool(
            "rerun_node",
            &json!({"run": "run-1", "node": "then", "params": {"amount": 4.0}}),
        )
        .unwrap();
    assert_eq!(again["result"][0]["number"]["value"], json!(10.0));
}

// no Python twin: the words are Rust confluid's own
#[test]
fn a_value_the_class_refuses_is_not_written() {
    let made = folder();
    let graph = made.join("numbers.yaml");
    std::fs::write(
        &graph,
        "flow:\n  first:\n    op: !class:twins.Times {}\napp:\n  inputs:\n    - [Times, factor]\n",
    )
    .unwrap();
    let answer = Server::new()
        .call_tool(
            "set_setting",
            &json!({"graph": graph.to_string_lossy(), "key": "factor", "value": [1, 2]}),
        )
        .unwrap();
    assert!(answer["error"].is_string(), "{answer}");
    assert!(!made.join("numbers.settings.yaml").exists());
}

// Python: the SDK's stdio transport — one JSON-RPC message a line
#[test]
fn the_server_speaks_json_rpc_over_lines() {
    let made = folder();
    let graph = made.join("numbers.yaml");
    std::fs::write(&graph, "flow:\n  first:\n    op: !class:twins.Times {}\n").unwrap();
    let call = json!({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "run_graph", "arguments": {"graph": graph.to_string_lossy(), "record": {"number": 1.5}}},
    });
    let input = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        call,
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "move_node", "arguments": {}}}),
        json!({"jsonrpc": "2.0", "id": 5, "method": "resources/list"}),
    ]
    .iter()
    .map(Json::to_string)
    .collect::<Vec<_>>()
    .join("\n")
        + "\nnot json\n";
    let mut output = Vec::new();
    serve_on(input.as_bytes(), &mut output).unwrap();
    let answers: Vec<Json> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(answers.len(), 6, "the notification is not answered");
    assert_eq!(answers[0]["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(answers[0]["result"]["serverInfo"]["name"], "recordstream");
    assert_eq!(answers[1]["result"]["tools"], Server::tools());
    let result = &answers[2]["result"];
    assert_eq!(result["isError"], false);
    assert_eq!(
        result["structuredContent"]["result"]["result"][0]["number"]["value"],
        json!(3.0)
    );
    let text: Json = serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(text, result["structuredContent"]["result"]);
    assert_eq!(answers[3]["result"]["isError"], true);
    assert_eq!(
        answers[3]["result"]["content"][0]["text"],
        "Unknown tool: move_node"
    );
    assert_eq!(answers[4]["error"]["code"], -32601);
    assert_eq!(answers[5]["error"]["code"], -32700);
    assert!(answers[5]["id"].is_null());
}

// Python: mcp_rust_references.py "models" (test_document_model.py: the model's nodes, sockets and
// wires; test_document_check.py: a wire whose types do not meet, a required input nothing is
// wired into, what a contract's blocks are refused for; test_graph_sides.py)
#[test]
fn a_documents_model_is_pythons_nodes_wires_and_problems() {
    let references = references();
    for case in references["models"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let folder = folder();
        let real = folder.to_string_lossy().into_owned();
        let graph = folder.join(format!("{name}.yaml"));
        std::fs::write(&graph, case["text"].as_str().unwrap()).unwrap();
        let model = derive(&graph, None).unwrap().to_json();
        assert_eq!(
            replaced(&model, &real, FOLDER, false),
            case["model"],
            "{name}"
        );
    }
}

// Python: mcp_rust_references.py case "card_removed" (test_document_edit.py: a card removed takes
// the references to it along)
#[test]
fn a_card_is_removed_with_the_references_to_it() {
    replay("card_removed");
}

// Python: mcp_rust_references.py case "add_node" (test_flow_document_add_node.py::TestWhereTheCardGoes,
// TestTheName::test_a_second_and_a_third_card_of_one_class_are_numbered)
#[test]
fn a_card_is_added_above_the_contract_named_after_its_class() {
    replay("add_node");
}

// Python: mcp_rust_references.py case "add_wire" (test_flow_document_wires.py::TestIntoACardsSlot,
// TestIntoARootsOutputSlot)
#[test]
fn a_wire_is_saved_as_a_reference_in_the_slot_it_enters() {
    replay("add_wire");
}

// Python: mcp_rust_references.py case "remove_wire" (test_flow_document_wires.py::TestRemoving)
#[test]
fn a_wire_is_removed_by_its_four_ends() {
    replay("remove_wire");
}

// Python: mcp_rust_references.py case "members" (test_flow_document_op_lists.py::TestAddAMember,
// TestRemoveMembers)
#[test]
fn a_member_of_an_op_list_is_added_and_removed_in_the_lists_own_style() {
    replay("members");
}

// Python: mcp_rust_references.py case "moved_out" (test_flow_document_wires.py::
// TestTheMovedOutCardIsNamedAfterItsClass, TestTheMovedCardKeepsItsPlace::
// test_the_wrapped_text_moves_whole_and_dedented, TestRemoving)
#[test]
fn a_card_inside_a_slot_moves_out_when_a_wire_leaves_it() {
    replay("moved_out");
}

// Python: mcp_rust_references.py case "record_entry" (test_flow_document_wires.py::TestARecordEntry,
// TestTheSockets::test_the_last_step_writing_the_key_is_the_card_it_is_read_from)
#[test]
fn a_record_entry_of_the_root_is_wired_by_the_key_its_writer_writes() {
    replay("record_entry");
}

// Python: mcp_rust_references.py case "moved" (test_flow_session_edits.py::TestMovingAMember,
// test_mcp_server.py::TestTheEdits::test_a_member_of_an_op_list_is_moved)
#[test]
fn a_member_of_an_op_list_moves_with_the_comment_above_it() {
    replay("moved");
}

// Python: mcp_rust_references.py case "subgraph" (test_trace_subgraph.py: a run, a rerun and a pause
// inside a subgraph; test_flow_settings.py: a class line reaching the node its class is alone;
// test_flow_session_edits.py: set_param on an inner node)
#[test]
fn a_subgraphs_inner_nodes_are_described_run_rerun_and_set() {
    replay("subgraph");
}

// Python: mcp_rust_references.py case "stream_subgraph" (test_trace_subgraph.py: a subgraph as an
// op list member, its inner nodes named after the member)
#[test]
fn a_subgraph_in_a_streams_op_list_is_run_rerun_and_set() {
    replay("stream_subgraph");
}

// Python: case "shared_list" (test_flow_document_shared_lists.py::TestASharedList)
#[test]
fn a_list_of_steps_several_streams_read_is_drawn_once_and_run() {
    replay("shared_list");
}

// Python: case "gated" (test_chain_contract.py::test_a_gate_on_a_flag_nobody_raises_is_refused)
#[test]
fn a_step_hangs_off_an_outcome_an_earlier_step_raises() {
    replay("gated");
}

// Python: case "move_members" (Graph.move_members)
#[test]
fn several_members_of_a_list_move_together() {
    replay("move_members");
}

// Python: case "remove_steps" (Graph.remove_steps)
#[test]
fn several_nodes_are_removed_as_one_edit_or_none() {
    replay("remove_steps");
}

// Python: case "set_settings" (Graph.set_settings)
#[test]
fn several_settings_are_set_as_one_edit() {
    replay("set_settings");
}
