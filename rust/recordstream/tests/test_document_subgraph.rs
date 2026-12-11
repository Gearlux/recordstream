//! A subgraph is ONE node of kind `subgraph` on its level, and a model of its own inside:
//! the inner steps named `<node>/<step>`, between the boundary nodes `<node>/<in>` and
//! `<node>/<out>`.
//!
//! Each test names its Python twin in `tests/test_flow_document_subgraph_model.py`. The
//! expected answers are Python's, measured on the same documents with the Python ops these
//! test ops are registered as (`tests._subgraph_ops.*`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use confluid::configurable;
use recordstream::model::{derive, Model};
use recordstream::{Entries, Error, Op, Record, Value};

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
    #[confluid(default = 0.0)]
    pub value: f64,
}

impl Op for SgPut {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        record.insert(self.key.clone(), Value::from(self.value));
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

/// Twice `fraction`, written as `doubled`.
#[configurable(
    name = "tests._subgraph_ops.SgDoubled",
    category = "op",
    implements(recordstream::Op)
)]
#[derive(Debug)]
pub struct SgDoubled {}

impl Op for SgDoubled {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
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
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        Ok(Some(record))
    }

    fn produces(&self) -> Option<Entries> {
        Some(Entries::from([("fraction".to_owned(), "*".to_owned())]))
    }
}

const S: &str = "recordstream.flow.subgraph.Subgraph";
const P: &str = "tests._subgraph_ops.SgPut";

/// The model of `text`, written to a file of its own, and that file.
fn model(text: &str) -> (Model, PathBuf) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let folder = std::env::temp_dir().join(format!(
        "recordstream-document-subgraph-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ));
    fs::create_dir_all(&folder).unwrap();
    let path = folder.canonicalize().unwrap().join("demo.yaml");
    fs::write(&path, text).unwrap();
    (derive(&path, None).unwrap(), path)
}

fn rows(model: &Model) -> Vec<(String, String)> {
    model
        .nodes
        .iter()
        .map(|node| (node.name.clone(), node.kind.clone()))
        .collect()
}

fn wires(model: &Model) -> Vec<String> {
    model
        .wires
        .iter()
        .map(|wire| {
            format!(
                "{}.{} -> {}.{} [{}]",
                wire.source, wire.source_socket, wire.target, wire.target_socket, wire.kind
            )
        })
        .collect()
}

fn pairs(names: &[(&str, &str)]) -> Vec<(String, String)> {
    names
        .iter()
        .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
        .collect()
}

fn demo() -> String {
    format!(
        "flow:\n  prep:\n    op: !class:{S}\n      steps:\n        grey:\n          op: !class:{P} {{key: grey}}\n        \
         scaled: !class:{P} {{key: scaled}}\n      result: scaled\n  mask: !class:{P} {{key: mask}}\noutputs: mask\n"
    )
}

fn entries() -> String {
    format!(
        "flow:\n  make: !class:tests._subgraph_ops.SgMaskFraction {{}}\n  measure:\n    op: !class:{S}\n      \
         steps:\n        twice: !class:tests._subgraph_ops.SgDoubled {{}}\noutputs: measure\n"
    )
}

// Python: TestTheSubgraphNode::test_one_node_of_kind_subgraph_record_in_record_and_op_out
#[test]
fn one_node_of_kind_subgraph_record_in_record_and_op_out() {
    let (model, path) = model(&demo());
    assert_eq!(rows(&model), pairs(&[("prep", "subgraph"), ("mask", "op")]));
    let prep = model.find("prep").unwrap();
    assert_eq!(prep.class_path, S);
    assert_eq!(prep.loc, format!("{}:3:9", path.display()));
    let inputs: Vec<&str> = prep.inputs.iter().map(|s| s.name.as_str()).collect();
    let outputs: Vec<&str> = prep.outputs.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(inputs, ["record"]);
    assert_eq!(outputs, ["record", "op", "grey", "path", "scaled"]);
    assert_eq!(wires(&model), ["prep.record -> mask.record [record]"]);
    assert_eq!(model.check(), Vec::<String>::new());
}

// Python: TestTheSubgraphNode::test_result_is_its_only_parameter_and_steps_is_not_a_form_field
#[test]
fn result_is_its_only_parameter() {
    let (model, _) = model(&demo());
    let params: Vec<&str> = model
        .find("prep")
        .unwrap()
        .params
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(params, ["result"]);
}

// Python: TestTheSubgraphNode::test_the_entry_sockets_are_what_the_engine_derives_from_the_inner_ops
#[test]
fn the_entry_sockets_are_what_the_engine_derives_from_the_inner_ops() {
    let (model, _) = model(&entries());
    let measure = model.find("measure").unwrap();
    let inputs: Vec<(&str, &str, bool)> = measure
        .inputs
        .iter()
        .map(|s| (s.name.as_str(), s.entry.as_str(), s.required))
        .collect();
    assert_eq!(
        inputs,
        [("record", "", false), ("fraction", "fraction", true)]
    );
    let outputs: Vec<(&str, &str)> = measure
        .outputs
        .iter()
        .map(|s| (s.name.as_str(), s.entry.as_str()))
        .collect();
    assert_eq!(
        outputs,
        [("record", ""), ("op", ""), ("doubled", "doubled")]
    );
    assert!(wires(&model).contains(&"make.fraction -> measure.fraction [entry]".to_owned()));
}

// Python: TestTheInside::test_the_inside_is_a_nested_model_with_qualified_names_and_two_boundaries
#[test]
fn the_inside_is_a_nested_model_with_qualified_names_and_two_boundaries() {
    let (model, _) = model(&demo());
    assert_eq!(model.inside.keys().collect::<Vec<_>>(), ["prep"]);
    let inside = &model.inside["prep"];
    assert_eq!(
        rows(inside),
        pairs(&[
            ("prep/<in>", "boundary"),
            ("prep/grey", "op"),
            ("prep/scaled", "op"),
            ("prep/<out>", "boundary"),
        ])
    );
    assert_eq!(
        wires(inside),
        [
            "prep/<in>.record -> prep/grey.record [record]",
            "prep/grey.record -> prep/scaled.record [record]",
            "prep/scaled.record -> prep/<out>.record [record]",
        ]
    );
    assert!(inside.problems.is_empty() && inside.inside.is_empty());
}

// Python: TestTheInside::test_every_inner_node_carries_its_own_line
#[test]
fn every_inner_node_carries_its_own_line() {
    let (model, path) = model(&demo());
    assert_eq!(
        model.find("prep/grey").unwrap().loc,
        format!("{}:6:15", path.display())
    );
    assert_eq!(
        model.find("prep/scaled").unwrap().loc,
        format!("{}:7:17", path.display())
    );
    assert_eq!(model.find("prep/<in>").unwrap().loc, "");
    assert_eq!(model.find("prep/<out>").unwrap().loc, "");
}

// Python: TestTheInside::test_the_names_of_every_level_and_the_levels
#[test]
fn the_names_of_every_level() {
    let (model, _) = model(&demo());
    assert_eq!(
        model.all_names(),
        [
            "prep",
            "prep/<in>",
            "prep/grey",
            "prep/scaled",
            "prep/<out>",
            "mask"
        ]
    );
}

// Python: TestTheInside::test_in_carries_every_entry_the_inside_reads_from_the_record
#[test]
fn in_carries_every_entry_the_inside_reads_from_the_record() {
    let (model, _) = model(&entries());
    let inside = &model.inside["measure"];
    let boundary = inside.find("measure/<in>").unwrap();
    let outputs: Vec<(&str, &str)> = boundary
        .outputs
        .iter()
        .map(|s| (s.name.as_str(), s.entry.as_str()))
        .collect();
    assert_eq!(outputs, [("record", ""), ("fraction", "fraction")]);
    assert_eq!(
        wires(inside),
        [
            "measure/<in>.record -> measure/twice.record [record]",
            "measure/<in>.fraction -> measure/twice.fraction [entry]",
            "measure/twice.record -> measure/<out>.record [record]",
        ]
    );
}

// Python: TestTheInside::test_nested_subgraphs_nest_their_models_and_their_names
#[test]
fn nested_subgraphs_nest_their_models_and_their_names() {
    let (model, path) = model(&format!(
        "flow:\n  prep:\n    op: !class:{S}\n      steps:\n        grey:\n          op: !class:{P} {{key: grey}}\n        \
         inner:\n          op: !class:{S}\n            steps:\n              scaled:\n                \
         op: !class:{P} {{key: scaled}}\n  mask: !class:{P} {{key: mask}}\noutputs: mask\n"
    ));
    assert_eq!(model.find("prep/inner").unwrap().kind, "subgraph");
    let inner = &model.inside["prep"].inside["prep/inner"];
    assert_eq!(
        rows(inner),
        pairs(&[
            ("prep/inner/<in>", "boundary"),
            ("prep/inner/scaled", "op"),
            ("prep/inner/<out>", "boundary"),
        ])
    );
    assert_eq!(
        model.find("prep/inner/scaled").unwrap().loc,
        format!("{}:11:21", path.display())
    );
    assert_eq!(model.check(), Vec::<String>::new());
}

// Python: TestTheInside::test_a_stream_member_is_a_subgraph_node_too
#[test]
fn a_stream_member_is_a_subgraph_node_too() {
    let (model, _) = model(&format!(
        "stream: !class:recordstream.core.stream.Stream\n  ops:\n    - !class:{S}\n      steps:\n        \
         grey: !class:{P} {{key: grey}}\n    - !class:{P} {{key: mask}}\n"
    ));
    assert_eq!(
        rows(&model),
        pairs(&[
            ("stream", "engine"),
            ("stream.ops[0]", "subgraph"),
            ("stream.ops[1]", "op"),
        ])
    );
    assert_eq!(
        rows(&model.inside["stream.ops[0]"]),
        pairs(&[
            ("stream.ops[0]/<in>", "boundary"),
            ("stream.ops[0]/grey", "op"),
            ("stream.ops[0]/<out>", "boundary"),
        ])
    );
    assert!(
        wires(&model).contains(&"stream.ops[0].record -> stream.ops[1].record [record]".to_owned())
    );
}

// Python: TestTheCheck::test_a_result_naming_no_inner_step_is_one_located_problem_at_the_subgraph
#[test]
fn a_result_naming_no_inner_step_is_one_problem_at_the_subgraph() {
    let (model, _) = model(&format!(
        "flow:\n  prep:\n    op: !class:{S}\n      steps:\n        grey: !class:{P} {{key: grey}}\n      \
         result: nosuch\noutputs: prep\n"
    ));
    assert_eq!(
        model.check(),
        ["prep: Subgraph: result 'nosuch' does not name an inner step (the steps are: ['grey'])"]
    );
    assert!(!model.inside["prep"]
        .wires
        .iter()
        .any(|wire| wire.target == "prep/<out>"));
}

// Python: TestTheCheck::test_a_problem_inside_is_listed_on_the_inside_and_on_the_top
#[test]
fn a_problem_inside_is_listed_on_the_inside_and_on_the_top() {
    let (model, path) = model(&format!(
        "flow:\n  prep:\n    op: !class:{S}\n      steps:\n        grey: !class:tests.NoSuchClass {{}}\noutputs: prep\n"
    ));
    let problem = format!(
        "prep/grey: cannot resolve the class 'tests.NoSuchClass' at {}:5:15",
        path.display()
    );
    assert_eq!(
        model.inside["prep"].problems,
        std::slice::from_ref(&problem)
    );
    assert_eq!(model.check(), [problem]);
}

/// Count nothing; hand the record on: an op whose class no other node of a graph uses.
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
        Ok(Some(record))
    }
}

/// `head`, then the subgraph `prep` holding `a` and the subgraph `inner` (`x`); its result `a`.
fn settled() -> String {
    format!(
        "flow:\n  head: !class:tests._subgraph_ops.SgCount {{label: head}}\n  prep:\n    op: !class:{S}\n      \
         steps:\n        a:\n          op: !class:{P} {{key: a, value: 1.0}}\n        inner:\n          \
         op: !class:{S}\n            steps:\n              x: !class:tests._subgraph_ops.SgCount {{label: x}}\n      \
         result: a\noutputs: prep\n"
    )
}

fn nodes(described: &serde_json::Value) -> Vec<(String, Vec<String>)> {
    described["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|node| {
            (
                node["node"].as_str().unwrap().to_owned(),
                node["params"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|param| param.as_str().unwrap().to_owned())
                    .collect(),
            )
        })
        .collect()
}

fn owned(rows: &[(&str, &[&str])]) -> Vec<(String, Vec<String>)> {
    rows.iter()
        .map(|(node, params)| {
            (
                (*node).to_owned(),
                params.iter().map(|param| (*param).to_owned()).collect(),
            )
        })
        .collect()
}

// No Python twin of its own: what Python's describe_graph answers for this graph, measured —
// the inner nodes after the steps, depth first, a subgraph offering `result` alone
#[test]
fn describe_lists_the_inner_nodes_after_the_steps() {
    let (_, path) = model(&format!(
        "{}app:\n  inputs:\n    - [SgPut, value]\n",
        settled()
    ));
    let described = recordstream::session::describe_graph(&path, None).unwrap();
    assert_eq!(
        nodes(&described),
        owned(&[
            ("head", &["label"]),
            ("prep", &["result"]),
            ("prep/a", &["key", "value"]),
            ("prep/inner", &["result"]),
            ("prep/inner/x", &["label"]),
        ])
    );
    assert_eq!(
        described["settings"],
        serde_json::json!([{"key": "SgPut.value", "node": "prep/a", "param": "value"}])
    );
}

// No Python twin of its own: measured on Python — a class line reaches the inner node its class
// belongs to alone
#[test]
fn a_class_line_of_the_settings_file_reaches_an_inner_node() {
    let (_, path) = model(&format!(
        "{}app:\n  inputs:\n    - [SgPut, value]\n",
        settled()
    ));
    fs::write(
        path.with_file_name("demo.settings.yaml"),
        "SgPut.value: 7.0\n",
    )
    .unwrap();
    // the graph names its settings file in its last line
    let named = format!(
        "{}include: demo.settings.yaml\n",
        fs::read_to_string(&path).unwrap()
    );
    fs::write(&path, named).unwrap();
    let described = recordstream::session::describe_graph(&path, None).unwrap();
    assert_eq!(described["set"], serde_json::json!({"SgPut.value": 7.0}));
    let run = recordstream::session::run_graph(&path, Record::new(), &[], None, None).unwrap();
    assert_eq!(run.to_json()["result"][0]["a"]["value"], 7.0);
}

// No Python twin of its own: measured on Python — set_param on an inner node patches its marker
#[test]
fn set_param_on_an_inner_node_patches_its_marker() {
    let (_, path) = model(&settled());
    let answer =
        recordstream::session::set_param(&path, "prep/a", "value", &Value::from(5.0)).unwrap();
    assert_eq!(answer["node"], "prep/a");
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        settled().replace("{key: a, value: 1.0}", "{key: a, value: 5.0}")
    );
}

// No Python twin: Python edits a subgraph's inside (TestAddAndRemoveInside, TestRename); the Rust
// server refuses, and says what it does instead
#[test]
fn a_structural_edit_inside_a_subgraph_is_refused() {
    let (_, path) = model(&settled());
    let before = fs::read_to_string(&path).unwrap();
    let refused = recordstream::session::rename_node(&path, "prep/a", "b").unwrap_err();
    assert_eq!(
        refused.to_string(),
        "prep/a is a node inside a subgraph — the Rust server sets its parameters (set_param), and \
         adds, removes, renames and wires nothing inside a subgraph"
    );
    assert!(recordstream::session::remove_step(&path, "prep/inner/x").is_err());
    assert_eq!(fs::read_to_string(&path).unwrap(), before);
}
