//! `Graph`: one graph file loaded with its settings, its ops built by confluid's registry under the
//! class names the file gives, and one record run through it.
//!
//! Each test that has a Python twin names it. The twins are in `tests/test_flow_session.py`
//! (`TestRunningAGraphOnARecord`, `TestDescribingAGraph`) and, for a stream's records,
//! `tests/test_typed_flow.py`; the refusals are `flow/session.py`'s,
//! `flow/settings.py`'s and confluid's, word for word. The ops are the tests' own, as there.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use confluid::configurable;
use recordstream::{Error, Graph, Op, Record, Source, Stream, Value};

/// Multiply the record's `value`.
#[configurable(name = "tests.Times", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Times {
    /// What to multiply by — a setting.
    #[confluid(default = 2.0)]
    pub factor: f64,
    /// A parameter that is not a setting.
    #[confluid(default = String::new())]
    pub note: String,
}

impl Op for Times {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let value = record["value"].as_f64().unwrap();
        record.insert("value".into(), Value::from(value * self.factor));
        Ok(Some(record))
    }
}

/// Add to the record's `value`.
#[configurable(name = "tests.Plus", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Plus {
    /// What to add — a setting.
    #[confluid(default = 1.0)]
    pub amount: f64,
}

impl Op for Plus {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let value = record["value"].as_f64().unwrap();
        record.insert("value".into(), Value::from(value + self.amount));
        Ok(Some(record))
    }
}

/// Count from zero: a record `{value: i}` for each `i` below `stop`.
#[configurable(name = "tests.Count", implements(recordstream::Source))]
#[derive(Debug)]
pub struct Count {
    #[confluid(default = 3)]
    pub stop: i64,
}

impl Source for Count {
    fn records(&mut self) -> Result<Box<dyn Iterator<Item = Result<Record, Error>> + Send>, Error> {
        Ok(Box::new((0..self.stop).map(|i| {
            let mut record = Record::new();
            record.insert("value".into(), Value::from(i as f64));
            Ok(record)
        })))
    }
}

/// A host's window: an op that declares `start_s` and `stop_s` and reads neither.
#[configurable(name = "tests.Window", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Window {
    #[confluid(default = 0.0)]
    pub start_s: f64,
    #[confluid(default = 0.0)]
    pub stop_s: f64,
}

impl Op for Window {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        record.insert(
            "window".into(),
            Value::List(vec![self.start_s.into(), self.stop_s.into()]),
        );
        Ok(Some(record))
    }
}

/// A flow of three named steps: (value × 2 + 1) × 2 as written.
const FLOW_TEXT: &str = "\
flow:
  first:
    op: !class:tests.Times {}
  then:
    op: !class:tests.Plus {}
    from: first
  last:
    op: !class:tests.Times {}
    from: then
outputs: last
app:
  inputs:
    - [Times, factor]
    - [Plus, amount]
";

/// A document with nothing to run a record through.
const NOTHING_TEXT: &str = "knob: !class:tests.Plus {}\n";

/// A folder of its own for each test's files.
fn folder() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "recordstream-graph-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ));
    fs::create_dir_all(&path).unwrap();
    // resolved, as Python's tmp_path is: the messages name the files by their resolved paths
    path.canonicalize().unwrap()
}

fn write(folder: &Path, name: &str, text: &str) -> PathBuf {
    let path = folder.join(name);
    fs::write(&path, text).unwrap();
    path
}

/// The number the run's one result record holds.
fn value(graph: &mut Graph, value: f64) -> f64 {
    let mut record = Record::new();
    record.insert("value".into(), Value::from(value));
    let out = graph
        .run(record)
        .unwrap()
        .expect("no step drops the record");
    out["value"].as_f64().unwrap()
}

fn refusal(result: Result<Graph, Error>) -> String {
    match result {
        Err(error) => error.to_string(),
        Ok(_) => panic!("the graph was loaded"),
    }
}

// ------------------------------------------------------------------------------------------------
// loading and running
// ------------------------------------------------------------------------------------------------

/// `TestRunningAGraphOnARecord.test_a_record_handed_in_runs_through_the_flow`
#[test]
fn a_record_handed_in_runs_through_the_flow() {
    let dir = folder();
    let mut graph = Graph::load(&write(&dir, "sum.yaml", FLOW_TEXT)).unwrap();
    assert_eq!(value(&mut graph, 3.0), (3.0 * 2.0 + 1.0) * 2.0);
}

#[test]
fn the_steps_are_named_as_the_file_names_them_with_their_classes() {
    let dir = folder();
    let graph = Graph::load(&write(&dir, "sum.yaml", FLOW_TEXT)).unwrap();
    assert_eq!(graph.step_names(), ["first", "then", "last"]);
    assert_eq!(graph.class_of("then"), Some("tests.Plus"));
    assert_eq!(graph.class_of("nowhere"), None);
}

/// `TestRunningAGraphOnARecord.test_the_settings_file_beside_the_graph_applies`
#[test]
fn the_settings_file_beside_the_graph_applies() {
    let dir = folder();
    let graph = write(&dir, "sum.yaml", FLOW_TEXT);
    write(&dir, "sum.settings.yaml", "flow.then.op.amount: 10.0\n");
    assert_eq!(
        value(&mut Graph::load(&graph).unwrap(), 3.0),
        (3.0 * 2.0 + 10.0) * 2.0
    );
}

/// `TestRunningAGraphOnARecord.test_a_settings_file_elsewhere_is_named`
#[test]
fn a_settings_file_elsewhere_is_named() {
    let dir = folder();
    let graph = write(&dir, "sum.yaml", FLOW_TEXT);
    write(&dir, "sum.settings.yaml", "flow.then.op.amount: 10.0\n");
    let state = dir.join("state");
    fs::create_dir_all(&state).unwrap();
    let elsewhere = write(&state, "sum.settings.yaml", "flow.then.op.amount: 100.0\n");
    let mut graph = Graph::load_with(&graph, Some(&elsewhere), &[]).unwrap();
    assert_eq!(value(&mut graph, 3.0), (3.0 * 2.0 + 100.0) * 2.0);
}

/// `TestRunningAGraphOnARecord.test_a_value_for_this_run_wins_over_the_settings_file_and_is_not_written`
#[test]
fn a_value_for_this_run_wins_over_the_settings_file_and_is_not_written() {
    let dir = folder();
    let graph = write(&dir, "sum.yaml", FLOW_TEXT);
    let settings = write(&dir, "sum.settings.yaml", "flow.then.op.amount: 10.0\n");
    let params = [
        ("flow.then.op.amount", Value::from(0.0)),
        ("flow.last.op.factor", Value::from(5.0)),
    ];
    let mut graph = Graph::load_with(&graph, None, &params).unwrap();
    assert_eq!(value(&mut graph, 3.0), (3.0 * 2.0 + 0.0) * 5.0);
    assert_eq!(
        fs::read_to_string(&settings).unwrap(),
        "flow.then.op.amount: 10.0\n"
    );
    let mut names: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names, ["sum.settings.yaml", "sum.yaml"]);
}

/// `TestRunningAGraphOnARecord.test_a_value_is_named_as_a_line_of_the_settings_file_is`
#[test]
fn a_value_is_named_as_a_line_of_the_settings_file_is() {
    // a bare name where one node alone has the parameter; refused bare where two nodes have it
    let dir = folder();
    let graph = write(&dir, "sum.yaml", FLOW_TEXT);
    let mut bare = Graph::load_with(&graph, None, &[("amount", Value::from(0.0))]).unwrap();
    assert_eq!(value(&mut bare, 3.0), 12.0);
    let error = refusal(Graph::load_with(
        &graph,
        None,
        &[("factor", Value::from(5.0))],
    ));
    assert!(error.contains("flow.first.op.factor"), "{error}");
}

/// `TestRunningAGraphOnARecord.test_a_value_that_names_no_setting_is_refused_naming_the_settings`
#[test]
fn a_value_that_names_no_setting_is_refused_naming_the_settings() {
    let dir = folder();
    let graph = write(&dir, "sum.yaml", FLOW_TEXT);
    let error = refusal(Graph::load_with(
        &graph,
        None,
        &[("flow.first.op.note", Value::from("x"))],
    ));
    assert!(
        error.contains("flow.first.op.note is not a setting of sum"),
        "{error}"
    );
    assert!(error.contains("flow.first.op.factor"), "{error}");
}

/// `TestDescribingAGraph.test_a_settings_file_that_cannot_be_applied_is_refused_at_its_line`
#[test]
fn a_settings_file_that_cannot_be_applied_is_refused_at_its_line() {
    let dir = folder();
    let graph = write(&dir, "sum.yaml", FLOW_TEXT);
    let settings = write(&dir, "sum.settings.yaml", "flow.first.op.factr: 3.0\n");
    let error = refusal(Graph::load(&graph));
    assert!(
        error.starts_with(&format!("{}:1:1: ", settings.display())),
        "{error}"
    );
}

/// `TestRunningAGraphOnARecord.test_a_document_with_nothing_to_run_through_is_refused`
#[test]
fn a_document_with_nothing_to_run_through_is_refused() {
    let dir = folder();
    let graph = write(&dir, "nothing.yaml", NOTHING_TEXT);
    let error = refusal(Graph::load(&graph));
    assert_eq!(
        error,
        format!(
            "{}: neither a flow: nor a Stream — there is nothing to run a record through",
            graph.display()
        )
    );
}

/// confluid's refusal, as the Python graph gives it: `Cannot resolve class: <name> at <file>:<line>:<col>`
#[test]
fn a_class_no_crate_registered_is_refused_naming_it_and_its_place() {
    let dir = folder();
    let graph = write(
        &dir,
        "lost.yaml",
        "flow:\n  first:\n    op: !class:tests.Nowhere {}\noutputs: first\n",
    );
    let error = refusal(Graph::load(&graph));
    assert!(
        error.contains(&format!(
            "Cannot resolve class: tests.Nowhere at {}:3:9",
            graph.display()
        )),
        "{error}"
    );
}

#[test]
fn the_contract_is_read_and_never_built() {
    // the host's declaration of what the graph takes: no step, and no Rust class stands behind it
    let dir = folder();
    let text = format!(
        "{FLOW_TEXT}contract: !class:recordstream.ops.contract.GraphContract\n  name: sum\n  inputs: {{value: float}}\n  outputs: {{}}\n"
    );
    let mut graph = Graph::load(&write(&dir, "sum.yaml", &text)).unwrap();
    assert_eq!(value(&mut graph, 3.0), 14.0);
}

// ------------------------------------------------------------------------------------------------
// a host's fill: what it hands every op declaring a set of parameters (no Python twin here: a
// Python host sets the attributes of the built ops)
// ------------------------------------------------------------------------------------------------

const WINDOWED_TEXT: &str = "\
flow:
  window:
    op: !class:tests.Window {}
  first:
    op: !class:tests.Times {}
    from: window
outputs: first
";

#[test]
fn a_fill_reaches_only_the_ops_declaring_every_name() {
    let dir = folder();
    let mut graph = Graph::load(&write(&dir, "windowed.yaml", WINDOWED_TEXT)).unwrap();
    let window = [("start_s", Value::from(0.5)), ("stop_s", Value::from(1.5))];
    assert_eq!(graph.fill(&window).unwrap(), 1);
    assert_eq!(
        graph
            .fill(&[("f0_hz", Value::from(1.0)), ("f1_hz", Value::from(2.0))])
            .unwrap(),
        0
    );
    assert_eq!(graph.fill(&[("factor", Value::from(3.0))]).unwrap(), 1);
    let mut record = Record::new();
    record.insert("value".into(), Value::from(2.0));
    let out = graph.run(record).unwrap().unwrap();
    assert_eq!(out["value"].as_f64(), Some(6.0));
    let window: Vec<f64> = out["window"]
        .as_list()
        .unwrap()
        .iter()
        .map(|end| end.as_f64().unwrap())
        .collect();
    assert_eq!(window, [0.5, 1.5]);
}

#[test]
fn a_fill_of_another_type_is_refused_naming_the_step_and_the_parameter() {
    let dir = folder();
    let mut graph = Graph::load(&write(&dir, "windowed.yaml", WINDOWED_TEXT)).unwrap();
    let error = graph
        .fill(&[("factor", Value::from("twice"))])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("first") && error.contains("factor"),
        "{error}"
    );
}

/// The values of every record a stream written as `text` yields.
fn streamed(text: &str) -> Vec<f64> {
    let stream = confluid::load_as::<confluid::Shared<Stream>>(text).unwrap();
    let stream = stream.read().unwrap();
    stream
        .records()
        .unwrap()
        .map(|record| record.unwrap()["value"].as_f64().unwrap())
        .collect()
}

/// `test_typed_flow.py::TestRecordsThroughStream.test_stream_carries_record_dicts_verbatim`
#[test]
fn a_streams_records_run_through_its_ops_in_order() {
    let text = "!class:recordstream.core.stream.Stream\nsource: !class:tests.Count {stop: 3}\nops:\n  - !class:tests.Times {}\n  - !class:tests.Plus {}\n";
    assert_eq!(streamed(text), vec![1.0, 3.0, 5.0]);
}

/// No Python twin: Python's `Stream` takes any iterable as its source, a stream included
/// (`core/stream.py`, `Stream`).
#[test]
fn a_stream_is_the_source_of_another_stream() {
    let text = "!class:recordstream.core.stream.Stream\nsource: !class:recordstream.core.stream.Stream\n  source: !class:tests.Count {stop: 3}\n  ops: [!class:tests.Times {}]\nops:\n  - !class:tests.Plus {}\n";
    assert_eq!(streamed(text), vec![1.0, 3.0, 5.0]);
}

/// `test_typed_flow.py::TestOneExecutor.test_an_empty_ops_list_is_the_identity`
#[test]
fn a_stream_without_ops_yields_its_sources_records() {
    let text = "!class:recordstream.core.stream.Stream\nsource: !class:tests.Count {stop: 2}\n";
    assert_eq!(streamed(text), vec![0.0, 1.0]);
}

/// `TestRunningAGraphOnARecord.test_a_streams_ops_run_and_are_named_as_the_graph_names_them`
#[test]
fn a_streams_ops_are_the_steps_named_by_their_place() {
    let dir = folder();
    let graph = write(
        &dir,
        "streamed.yaml",
        "counting: !class:tests.Count {}\nstream: !class:recordstream.core.stream.Stream\n  source: !ref:counting\n  ops:\n    - !class:tests.Times {}\n    - !class:tests.Plus {}\n",
    );
    let mut loaded = Graph::load(&graph).unwrap();
    assert_eq!(loaded.step_names(), vec!["ops[0]", "ops[1]"]);
    assert_eq!(loaded.class_of("ops[1]"), Some("tests.Plus"));
    assert_eq!(value(&mut loaded, 1.5), 4.0);
}
