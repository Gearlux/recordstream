//! A `Tracer` looks inside a subgraph step: its inner nodes are traced on the same kernel and
//! named `<subgraph>/<inner>` (`prep/grey`; a stream member `ops[1]/grey`; nested
//! `prep/inner/x`), and `run`'s `until` and `rerun_from` take those names.
//!
//! Each test names its Python twin in `tests/test_trace_subgraph.py`, or says why it has none. The
//! ops are this file's own, registered under the names of the Python tests' ops
//! (`tests._subgraph_ops.*`), so a message that names a class reads as Python's.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use confluid::configurable;
use recordstream::{Entries, Error, Graph, Op, Record, Source, Tracer, Value};
use serde_json::Value as Json;

/// How many times each `SgCount` label ran; every test uses labels of its own.
static COUNTS: Mutex<Option<HashMap<String, usize>>> = Mutex::new(None);

fn counted(label: &str) -> usize {
    COUNTS
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|counts| counts.get(label).copied())
        .unwrap_or(0)
}

/// Count its runs under `label` and hand the record on.
#[configurable(
    name = "tests._subgraph_ops.SgCount",
    category = "op",
    implements(recordstream::Op)
)]
#[derive(Debug)]
pub struct SgCount {
    #[confluid(default = String::from("count"))]
    pub label: String,
}

impl Op for SgCount {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        *COUNTS
            .lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .entry(self.label.clone())
            .or_default() += 1;
        Ok(Some(record))
    }
}

/// Write `value` under `key` and append `key` to the record's `path`.
#[configurable(
    name = "tests._subgraph_ops.SgPut",
    category = "op",
    implements(recordstream::Op)
)]
#[derive(Debug)]
pub struct SgPut {
    #[confluid(default = String::from("put"))]
    pub key: String,
    #[confluid(default = confluid::Value::Float(0.0))]
    pub value: confluid::Value,
}

impl Op for SgPut {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let mut path = match record.get("path") {
            Some(Value::List(path)) => path.clone(),
            _ => Vec::new(),
        };
        path.push(Value::from(self.key.as_str()));
        record.insert("path".into(), Value::List(path));
        let value = match &self.value {
            confluid::Value::Str(text) => Value::from(text.as_str()),
            confluid::Value::Int(whole) => Value::from(*whole as f64),
            confluid::Value::Float(real) => Value::from(*real),
            _ => Value::Null,
        };
        record.insert(self.key.clone(), value);
        Ok(Some(record))
    }

    fn consumes(&self) -> Option<Entries> {
        Some(Entries::new())
    }

    fn produces(&self) -> Option<Entries> {
        Some(Entries::from([
            (self.key.clone(), "*".to_owned()),
            ("path".to_owned(), "*".to_owned()),
        ]))
    }
}

/// Refuse while `fail` is set; drop the record while `drop` is set; else mark it `survived`.
#[configurable(
    name = "tests._subgraph_ops.SgExplode",
    category = "op",
    implements(recordstream::Op)
)]
#[derive(Debug)]
pub struct SgExplode {
    #[confluid(default = true)]
    pub fail: bool,
    #[confluid(default = false)]
    pub drop: bool,
}

impl Op for SgExplode {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        if self.fail {
            return Err(Error::Value("boom: SgExplode was told to fail".to_owned()));
        }
        if self.drop {
            return Ok(None);
        }
        record.insert("survived".into(), Value::Bool(true));
        Ok(Some(record))
    }
}

/// Twice `fraction`, written as `doubled`.
#[configurable(
    name = "tests._subgraph_ops.SgDoubled",
    category = "op",
    implements(recordstream::Op)
)]
#[derive(Debug)]
pub struct SgDoubled {}

impl Op for SgDoubled {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let fraction = record
            .get("fraction")
            .and_then(Value::as_f64)
            .unwrap_or_default();
        record.insert("doubled".into(), Value::from(2.0 * fraction));
        Ok(Some(record))
    }

    fn consumes(&self) -> Option<Entries> {
        Some(Entries::from([("fraction".to_owned(), "*".to_owned())]))
    }

    fn produces(&self) -> Option<Entries> {
        Some(Entries::from([("doubled".to_owned(), "*".to_owned())]))
    }
}

/// Writes `fraction`.
#[configurable(
    name = "tests._subgraph_ops.SgMaskFraction",
    category = "op",
    implements(recordstream::Op)
)]
#[derive(Debug)]
pub struct SgMaskFraction {}

impl Op for SgMaskFraction {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        record.insert("fraction".into(), Value::from(0.5));
        Ok(Some(record))
    }

    fn consumes(&self) -> Option<Entries> {
        Some(Entries::from([("mask".to_owned(), "Mask".to_owned())]))
    }

    fn produces(&self) -> Option<Entries> {
        Some(Entries::from([("fraction".to_owned(), "*".to_owned())]))
    }
}

/// One empty record.
#[configurable(name = "tests._subgraph_ops.SgOne", implements(recordstream::Source))]
#[derive(Debug)]
pub struct SgOne {}

impl Source for SgOne {
    fn records(&mut self) -> Result<Box<dyn Iterator<Item = Result<Record, Error>> + Send>, Error> {
        Ok(Box::new(std::iter::once(Ok(Record::new()))))
    }
}

const SUBGRAPH: &str = "!class:recordstream.flow.subgraph.Subgraph";
const COUNT: &str = "!class:tests._subgraph_ops.SgCount";
const PUT: &str = "!class:tests._subgraph_ops.SgPut";
const EXPLODE: &str = "!class:tests._subgraph_ops.SgExplode";

/// A graph file of its own for `text`.
fn graph_file(text: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let folder = std::env::temp_dir().join(format!(
        "recordstream-trace-subgraph-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ));
    fs::create_dir_all(&folder).unwrap();
    let path = folder.join("demo.yaml");
    fs::write(&path, text).unwrap();
    path
}

fn tracer(text: &str) -> Tracer {
    Tracer::new(Graph::load(&graph_file(text)).unwrap(), "demo.yaml")
}

/// `head`, the subgraph `prep` (`first`, `grey`, `scaled`) and `mask`, each counting under `tag`
/// and writing its key: `_graph()` of the Python twin, with this file's ops.
fn graph(tag: &str) -> String {
    format!(
        "flow:\n  head: {COUNT} {{label: {tag}head}}\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        \
         first: {COUNT} {{label: {tag}first}}\n        grey: {PUT} {{key: grey, value: 1.0}}\n        \
         scaled: {PUT} {{key: scaled, value: 1.0}}\n  mask: {PUT} {{key: mask, value: 2.0}}\n"
    )
}

const NAMES: [&str; 6] = [
    "head",
    "prep",
    "prep/first",
    "prep/grey",
    "prep/scaled",
    "mask",
];

/// A graph with a subgraph `prep` that holds a subgraph `inner` (`x`) and then `y`.
fn nested(tag: &str) -> String {
    format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        inner:\n          op: {SUBGRAPH}\n            \
         steps:\n              x: {PUT} {{key: x, value: 1.0}}\n        y: {COUNT} {{label: {tag}y}}\n"
    )
}

fn rows(tracer: &Tracer) -> Vec<Json> {
    tracer.to_json()["nodes"].as_array().unwrap().clone()
}

fn row(tracer: &Tracer, node: &str) -> Json {
    rows(tracer)
        .into_iter()
        .find(|row| row["node"] == node)
        .unwrap_or_else(|| panic!("no row {node}"))
}

fn statuses(tracer: &Tracer) -> Vec<(String, String)> {
    rows(tracer)
        .iter()
        .map(|row| {
            (
                row["node"].as_str().unwrap().to_owned(),
                row["status"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

fn generations(tracer: &Tracer) -> Vec<Json> {
    rows(tracer)
        .iter()
        .map(|row| row["generation"].clone())
        .collect()
}

fn named<'a>(pairs: &[(&'a str, &'a str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(node, status)| ((*node).to_owned(), (*status).to_owned()))
        .collect()
}

/// The texts of a list value.
fn texts(value: &Value) -> Vec<String> {
    match value {
        Value::List(items) => items
            .iter()
            .map(|item| item.as_str().unwrap().to_owned())
            .collect(),
        other => panic!("not a list: {other:?}"),
    }
}

fn result(tracer: &Tracer) -> Json {
    tracer.to_json()["result"].clone()
}

/// The value of the result's `key`, as the trace summarises it.
fn result_value(tracer: &Tracer, key: &str) -> Json {
    result(tracer)[0][key]["value"].clone()
}

// Python: TestNamesAndReading::test_the_names_are_pre_order_and_qualified
#[test]
fn the_names_are_pre_order_and_qualified() {
    assert_eq!(tracer(&graph("names-")).names(), NAMES);
}

// Python: TestNamesAndReading::test_a_run_records_every_inner_node
#[test]
fn a_run_records_every_inner_node() {
    let mut tracer = tracer(&graph("every-"));
    tracer.run(Record::new(), None).unwrap();
    assert!(statuses(&tracer).iter().all(|(_, status)| status == "ok"));
    assert_eq!(statuses(&tracer).len(), NAMES.len());
    assert!(generations(&tracer)
        .iter()
        .all(|generation| generation == 0));
    assert_eq!(
        row(&tracer, "prep/scaled")["output"]["scaled"]["value"],
        1.0
    );
    assert_eq!(row(&tracer, "prep/scaled")["input"]["grey"]["value"], 1.0);
}

// Python: TestNamesAndReading::test_the_traced_run_is_the_plain_run
#[test]
fn the_traced_run_is_the_plain_run() {
    let path = graph_file(&graph("plain-"));
    let plain = Graph::load(&path)
        .unwrap()
        .run(Record::new())
        .unwrap()
        .unwrap();
    let mut tracer = Tracer::new(Graph::load(&path).unwrap(), "demo.yaml");
    tracer.run(Record::new(), None).unwrap();
    assert_eq!(
        result(&tracer)[0]["path"]["value"],
        serde_json::json!(["grey", "scaled", "mask"])
    );
    assert_eq!(texts(&plain["path"]), ["grey", "scaled", "mask"]);
}

// Python: TestNamesAndReading::test_to_dict_nests_by_parent_and_inner
#[test]
fn to_json_nests_by_parent_and_inner() {
    let mut tracer = tracer(&graph("nests-"));
    tracer.run(Record::new(), None).unwrap();
    let names: Vec<Json> = rows(&tracer)
        .iter()
        .map(|row| row["node"].clone())
        .collect();
    assert_eq!(names, NAMES);
    let prep = row(&tracer, "prep");
    assert_eq!(prep["op"], "Subgraph");
    assert_eq!(
        prep["inner"],
        serde_json::json!(["prep/first", "prep/grey", "prep/scaled"])
    );
    assert!(prep.get("parent").is_none() && row(&tracer, "mask").get("inner").is_none());
    for inner in ["prep/first", "prep/grey", "prep/scaled"] {
        assert_eq!(row(&tracer, inner)["parent"], "prep");
    }
    assert_eq!(row(&tracer, "prep/grey")["op"], "SgPut");
}

// Python: TestNamesAndReading::test_the_check_rows_nest_the_same_way
#[test]
fn the_check_rows_nest_the_same_way() {
    let mut tracer = tracer(&graph("check-"));
    let mut seed = Record::new();
    seed.insert("image".into(), Value::from(1.0));
    tracer.run(seed, None).unwrap();
    let check = tracer.to_json()["check"].as_array().unwrap().clone();
    let names: Vec<Json> = check.iter().map(|row| row["node"].clone()).collect();
    assert_eq!(names, NAMES);
    let by_node = |node: &str| {
        check
            .iter()
            .find(|row| row["node"] == node)
            .unwrap()
            .clone()
    };
    assert_eq!(
        by_node("prep")["inner"],
        serde_json::json!(["prep/first", "prep/grey", "prep/scaled"])
    );
    assert_eq!(by_node("prep/grey")["parent"], "prep");
    assert_eq!(
        by_node("prep/grey")["available"],
        serde_json::json!(["image"])
    );
    assert_eq!(
        by_node("prep/scaled")["available"],
        serde_json::json!(["grey", "image", "path"])
    );
}

// Python: TestNamesAndReading::test_an_unknown_inner_name_is_refused_with_every_name
#[test]
fn an_unknown_inner_name_is_refused_with_every_name() {
    let mut tracer = tracer(&graph("unknown-"));
    for name in ["prep/nosuch", "mask/x", "nosuch/grey"] {
        let refused = tracer.run(Record::new(), Some(name)).unwrap_err();
        assert_eq!(
            refused.to_string(),
            format!(
                "demo.yaml: no node '{name}' — the nodes are: {}",
                NAMES.join(", ")
            )
        );
    }
}

// Python: TestNamesAndReading::test_a_stream_member_is_descended_too
#[test]
fn a_stream_member_is_descended_too() {
    let mut tracer = tracer(&format!(
        "!class:recordstream.core.stream.Stream\nsource: !class:tests._subgraph_ops.SgOne {{}}\nops:\n  \
         - {COUNT} {{label: stream-head}}\n  - {SUBGRAPH}\n    steps:\n      first: {COUNT} {{label: stream-first}}\n      \
         grey: {PUT} {{key: grey}}\n  - {PUT} {{key: mask}}\n"
    ));
    assert_eq!(
        tracer.names(),
        ["ops[0]", "ops[1]", "ops[1]/first", "ops[1]/grey", "ops[2]"]
    );
    tracer.run(Record::new(), None).unwrap();
    assert!(statuses(&tracer).iter().all(|(_, status)| status == "ok"));
    assert_eq!(
        result(&tracer)[0]["path"]["value"],
        serde_json::json!(["grey", "mask"])
    );
}

// Python: TestNamesAndReading::test_nested_subgraphs
#[test]
fn nested_subgraphs() {
    let mut tracer = tracer(&nested("nested-"));
    tracer.run(Record::new(), None).unwrap();
    assert_eq!(
        tracer.names(),
        ["prep", "prep/inner", "prep/inner/x", "prep/y"]
    );
    assert_eq!(row(&tracer, "prep/inner")["parent"], "prep");
    assert_eq!(
        row(&tracer, "prep/inner")["inner"],
        serde_json::json!(["prep/inner/x"])
    );
    assert_eq!(row(&tracer, "prep/inner/x")["parent"], "prep/inner");
    assert_eq!(row(&tracer, "prep/inner/x")["status"], "ok");
}

// Python: TestRerunInside::test_rerun_an_inner_node_recomputes_from_there_and_after_the_subgraph
#[test]
fn rerun_an_inner_node_recomputes_from_there_and_after_the_subgraph() {
    let mut tracer = tracer(&graph("rerun-inner-"));
    tracer.run(Record::new(), None).unwrap();
    tracer
        .rerun_from("prep/scaled", &[("value", Value::from(0.5))])
        .unwrap();
    assert_eq!(result_value(&tracer, "scaled"), 0.5);
    assert_eq!(generations(&tracer), [0, 1, 0, 0, 1, 1]);
    assert_eq!(counted("rerun-inner-head"), 1);
    assert_eq!(counted("rerun-inner-first"), 1); // nothing before 'scaled' ran again
    assert_eq!(row(&tracer, "prep/scaled")["params"]["value"], 0.5);
}

// Python: TestRerunInside::test_a_refused_inner_value_leaves_the_trace_untouched
#[test]
fn a_refused_inner_value_leaves_the_trace_untouched() {
    let mut tracer = tracer(&graph("refused-inner-"));
    tracer.run(Record::new(), None).unwrap();
    let before = tracer.to_json();
    assert!(tracer
        .rerun_from("prep/first", &[("label", Value::List(Vec::new()))])
        .is_err());
    assert_eq!(tracer.to_json(), before);
}

// Python: TestRerunInside::test_rerun_the_subgraph_node_reruns_its_whole_inside
#[test]
fn rerun_the_subgraph_node_reruns_its_whole_inside() {
    let mut tracer = tracer(&graph("whole-"));
    tracer.run(Record::new(), None).unwrap();
    tracer.rerun_from("prep", &[]).unwrap();
    assert_eq!((counted("whole-head"), counted("whole-first")), (1, 2));
    assert_eq!(generations(&tracer), [0, 1, 1, 1, 1, 1]);
}

// Python: TestRerunInside::test_rerun_the_subgraph_node_with_a_new_result
#[test]
fn rerun_the_subgraph_node_with_a_new_result() {
    let mut tracer = tracer(&graph("new-result-"));
    tracer.run(Record::new(), None).unwrap();
    tracer
        .rerun_from("prep", &[("result", Value::from("grey"))])
        .unwrap();
    assert_eq!(
        result(&tracer)[0]["path"]["value"],
        serde_json::json!(["grey", "mask"])
    );
    assert_eq!(tracer.names(), NAMES);
}

// Python: TestRerunInside::test_rerun_an_inner_node_never_reached
#[test]
fn rerun_an_inner_node_never_reached() {
    let refused = tracer(&graph("never-"))
        .rerun_from("prep/grey", &[])
        .unwrap_err();
    assert_eq!(
        refused.to_string(),
        "demo.yaml:prep/grey: 'prep/grey' was never reached (its status is 'not reached') — run() first"
    );
}

// Python: TestRerunInside::test_a_nested_rerun
#[test]
fn a_nested_rerun() {
    let mut tracer = tracer(&nested("nested-rerun-"));
    tracer.run(Record::new(), None).unwrap();
    tracer
        .rerun_from("prep/inner/x", &[("value", Value::from(7.0))])
        .unwrap();
    assert_eq!(result_value(&tracer, "x"), 7.0);
    assert_eq!(counted("nested-rerun-y"), 2);
    assert_eq!(generations(&tracer), [1, 1, 1, 1]);
}

// Python: TestPausingInside::test_run_until_an_inner_node_pauses_inside
#[test]
fn run_until_an_inner_node_pauses_inside() {
    let mut tracer = tracer(&graph("until-"));
    tracer.run(Record::new(), Some("prep/scaled")).unwrap();
    let json = tracer.to_json();
    assert_eq!(json["paused_at"], "prep/scaled");
    assert_eq!(json["result"], Json::Null);
    assert_eq!(
        statuses(&tracer),
        named(&[
            ("head", "ok"),
            ("prep", "paused"),
            ("prep/first", "ok"),
            ("prep/grey", "ok"),
            ("prep/scaled", "paused"),
            ("mask", "not reached"),
        ])
    );
    assert_eq!(row(&tracer, "prep/scaled")["input"]["grey"]["value"], 1.0);
}

// Python: TestPausingInside::test_pausing_in_a_nested_subgraph
#[test]
fn pausing_in_a_nested_subgraph() {
    let mut tracer = tracer(&nested("nested-until-"));
    tracer.run(Record::new(), Some("prep/inner/x")).unwrap();
    assert_eq!(tracer.to_json()["paused_at"], "prep/inner/x");
    assert_eq!(
        statuses(&tracer),
        named(&[
            ("prep", "paused"),
            ("prep/inner", "paused"),
            ("prep/inner/x", "paused"),
            ("prep/y", "not reached"),
        ])
    );
    assert_eq!(counted("nested-until-y"), 0);
}

// Python: TestPausingInside::test_a_rerun_of_an_earlier_outer_node_forgets_the_inside
#[test]
fn a_rerun_of_an_earlier_outer_node_forgets_the_inside() {
    let mut tracer = tracer(&graph("forget-"));
    tracer.run(Record::new(), Some("prep/scaled")).unwrap();
    tracer.rerun_from("head", &[]).unwrap();
    assert_eq!(tracer.to_json()["paused_at"], Json::Null);
    assert!(statuses(&tracer).iter().all(|(_, status)| status == "ok"));
}

// Python: TestErrorsAndDropsInside::test_an_inner_node_that_raises
#[test]
fn an_inner_node_that_raises() {
    let mut tracer = tracer(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        boom: {EXPLODE} {{}}\n  \
         after: {COUNT} {{label: raises-after}}\n"
    ));
    let refused = tracer.run(Record::new(), None).unwrap_err();
    assert_eq!(refused.to_string(), "boom: SgExplode was told to fail");
    assert_eq!(
        statuses(&tracer),
        named(&[
            ("prep", "error"),
            ("prep/boom", "error"),
            ("after", "not reached")
        ])
    );
    assert_eq!(
        row(&tracer, "prep")["error"],
        "ValueError: boom: SgExplode was told to fail"
    );
    tracer
        .rerun_from("prep/boom", &[("fail", Value::Bool(false))])
        .unwrap();
    assert!(statuses(&tracer).iter().all(|(_, status)| status == "ok"));
    assert_eq!(result_value(&tracer, "survived"), true);
}

// Python: TestErrorsAndDropsInside::test_an_inner_node_that_drops_the_record
#[test]
fn an_inner_node_that_drops_the_record() {
    let mut tracer = tracer(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        drop: {EXPLODE} {{fail: false, drop: true}}\n  \
         after: {COUNT} {{label: drops-after}}\n"
    ));
    tracer.run(Record::new(), None).unwrap();
    assert_eq!(
        statuses(&tracer),
        named(&[
            ("prep", "dropped"),
            ("prep/drop", "dropped"),
            ("after", "not reached")
        ])
    );
    assert_eq!(result(&tracer), serde_json::json!([]));
}

// Python: TestTheCheckLooksInside::test_a_refusal_at_a_subgraph_is_re_asked_of_its_inside
#[test]
fn a_refusal_at_a_subgraph_is_re_asked_of_its_inside() {
    let mut tracer = Tracer::new(
        Graph::load(&graph_file(
            "flow:\n  stats:\n    op: !class:recordstream.flow.subgraph.Subgraph\n      steps:\n        \
             twice: !class:tests._subgraph_ops.SgDoubled {}\n  frac: !class:tests._subgraph_ops.SgMaskFraction {}\n",
        ))
        .unwrap(),
        "late.yaml",
    );
    let mut seed = Record::new();
    seed.insert("image".into(), Value::from(1.0));
    seed.insert("mask".into(), Value::from(1.0));
    let refused = tracer.run(seed, None).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "late.yaml:stats/twice: SgDoubled needs the record entry 'fraction', which nothing before it \
         produces — the chain has image, mask at that point (an op that DOES write it must declare it in \
         `produces`)"
    );
    let check = tracer.to_json()["check"].as_array().unwrap().clone();
    let verdicts: Vec<(Json, Json)> = check
        .iter()
        .map(|row| (row["node"].clone(), row["verdict"].clone()))
        .collect();
    assert_eq!(
        verdicts,
        [
            (Json::from("stats"), Json::from("refused")),
            (Json::from("stats/twice"), Json::from("refused"))
        ]
    );
    assert!(statuses(&tracer)
        .iter()
        .all(|(_, status)| status == "not reached"));
}

// Python: TestTheCheckLooksInside::test_the_same_steps_in_the_right_order_run
#[test]
fn the_same_steps_in_the_right_order_run() {
    let mut tracer = tracer(
        "flow:\n  frac: !class:tests._subgraph_ops.SgMaskFraction {}\n  stats:\n    \
         op: !class:recordstream.flow.subgraph.Subgraph\n      steps:\n        \
         twice: !class:tests._subgraph_ops.SgDoubled {}\n",
    );
    let mut seed = Record::new();
    seed.insert("mask".into(), Value::from(1.0));
    tracer.run(seed, None).unwrap();
    assert_eq!(result_value(&tracer, "doubled"), 1.0);
}

// Python: TestRefusalsAndSnapshots::test_a_rerun_of_the_subgraph_node_with_a_refused_inside_leaves_the_trace_untouched
#[test]
fn a_rerun_of_the_subgraph_node_with_a_refused_inside_leaves_the_trace_untouched() {
    let mut tracer = tracer(&graph("refused-inside-"));
    tracer.run(Record::new(), None).unwrap();
    let before = tracer.to_json();
    let refused = tracer
        .rerun_from("prep", &[("result", Value::from("nosuch"))])
        .unwrap_err();
    assert_eq!(
        refused.to_string(),
        "prep (a subgraph): Subgraph: result 'nosuch' does not name an inner step (the steps are: \
         ['first', 'grey', 'scaled'])"
    );
    assert_eq!(tracer.to_json(), before);
    tracer.rerun_from("prep", &[]).unwrap(); // the restored subgraph still runs
    assert_eq!(
        result(&tracer)[0]["path"]["value"],
        serde_json::json!(["grey", "scaled", "mask"])
    );
}

// Python: TestARerunInsideThatNowDrops::test_nothing_after_the_subgraph_runs
#[test]
fn a_rerun_inside_that_now_drops_runs_nothing_after_the_subgraph() {
    let mut tracer = tracer(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        gate: {EXPLODE} {{fail: false}}\n  \
         after: {COUNT} {{label: now-drops-after}}\n"
    ));
    tracer.run(Record::new(), None).unwrap();
    assert_eq!(result_value(&tracer, "survived"), true);
    tracer
        .rerun_from("prep/gate", &[("drop", Value::Bool(true))])
        .unwrap();
    assert_eq!(
        statuses(&tracer),
        named(&[
            ("prep", "dropped"),
            ("prep/gate", "dropped"),
            ("after", "not reached")
        ])
    );
    assert_eq!(result(&tracer), serde_json::json!([]));
    assert_eq!(counted("now-drops-after"), 1);
}

// Python: TestARerunOfTheSubgraphKeepsItsInnerReruns::test_the_inner_edit_survives_a_rebuild_of_the_subgraph
#[test]
fn the_inner_edit_survives_a_rebuild_of_the_subgraph() {
    let mut tracer = tracer(&graph("survives-"));
    tracer.run(Record::new(), None).unwrap();
    tracer
        .rerun_from("prep/scaled", &[("value", Value::from(0.5))])
        .unwrap();
    tracer
        .rerun_from("prep", &[("result", Value::from("scaled"))])
        .unwrap();
    assert_eq!(row(&tracer, "prep/scaled")["params"]["value"], 0.5);
    assert_eq!(result_value(&tracer, "scaled"), 0.5);
}

// Python: TestARerunOfTheSubgraphKeepsItsInnerReruns::test_a_nested_inner_edit_survives_a_rebuild_of_the_outer_subgraph
#[test]
fn a_nested_inner_edit_survives_a_rebuild_of_the_outer_subgraph() {
    let mut tracer = tracer(&nested("nested-survives-"));
    tracer.run(Record::new(), None).unwrap();
    tracer
        .rerun_from("prep/inner/x", &[("value", Value::from(7.0))])
        .unwrap();
    assert_eq!(result_value(&tracer, "x"), 7.0);
    tracer
        .rerun_from("prep", &[("result", Value::from("y"))])
        .unwrap();
    assert_eq!(result_value(&tracer, "x"), 7.0);
    assert_eq!(row(&tracer, "prep/inner/x")["params"]["value"], 7.0);
}

fn bound_result() -> String {
    format!(
        "flow:\n  pick: {PUT} {{key: which, value: a}}\n  sg:\n    op: {SUBGRAPH}\n      steps:\n        \
         a: {PUT} {{key: a}}\n        b: {PUT} {{key: b}}\n    bind:\n      result: pick[which]\n"
    )
}

// Python: TestABoundResultIsTracedAsItRuns::test_the_traced_run_is_the_plain_run
#[test]
fn a_bound_result_is_traced_as_it_runs() {
    let path = graph_file(&bound_result());
    let plain = Graph::load(&path)
        .unwrap()
        .run(Record::new())
        .unwrap()
        .unwrap();
    assert_eq!(texts(&plain["path"]), ["which", "a"]);
    let mut tracer = Tracer::new(Graph::load(&path).unwrap(), "demo.yaml");
    tracer.run(Record::new(), None).unwrap();
    assert_eq!(
        result(&tracer)[0]["path"]["value"],
        serde_json::json!(["which", "a"])
    );
    assert_eq!(
        row(&tracer, "sg")["bound"],
        serde_json::json!({"result": "a"})
    );
    assert_eq!(row(&tracer, "sg/a")["status"], "ok");
}

// Python: TestABoundResultIsTracedAsItRuns::test_a_rerun_of_an_inner_node_under_the_bound_result
#[test]
fn a_rerun_of_an_inner_node_under_the_bound_result() {
    let mut tracer = tracer(&bound_result());
    tracer.run(Record::new(), None).unwrap();
    tracer
        .rerun_from("sg/a", &[("value", Value::from(5.0))])
        .unwrap();
    assert_eq!(result_value(&tracer, "a"), 5.0);
    assert_eq!(
        result(&tracer)[0]["path"]["value"],
        serde_json::json!(["which", "a"])
    );
}
