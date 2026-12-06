//! `Subgraph`: a `flow:` used as one op, its inside run by the graph's own kernel.
//!
//! Each test names its Python twin in `tests/test_subgraph.py`. The ops are this file's own,
//! registered under the names of the Python tests' ops (`tests._subgraph_ops.*`), so a refusal
//! that names a class reads word for word as Python's.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use confluid::configurable;
use recordstream::{Entries, Error, Graph, Op, Record, Tracer, Value};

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
        let mut path = match record.get("path") {
            Some(Value::List(path)) => path.clone(),
            _ => Vec::new(),
        };
        path.push(Value::from(self.key.as_str()));
        record.insert("path".into(), Value::List(path));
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

/// Write `value` under `key`: the target of a `bind:`.
#[configurable(
    name = "tests._subgraph_ops.SgStamp",
    category = "op",
    implements(recordstream::Op)
)]
#[derive(Debug)]
pub struct SgStamp {
    #[confluid(default = String::from("stamp"))]
    pub key: String,
    #[confluid(default = confluid::Value::Float(0.0))]
    pub value: confluid::Value,
    #[confluid(skip)]
    bound: Option<Value>,
}

impl Op for SgStamp {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let value = self.bound.take().unwrap_or(Value::Null);
        record.insert(self.key.clone(), value);
        Ok(Some(record))
    }

    fn set_param(&mut self, name: &str, value: Value) -> Result<(), Error> {
        if name != "value" {
            return Err(Error::Attribute(format!("no parameter {name}")));
        }
        self.bound = Some(value);
        Ok(())
    }
}

/// The record's `value` as an output, `level`: what `bind: step.level` reads.
#[configurable(
    name = "tests._subgraph_ops.SgMeanLevel",
    category = "op",
    implements(recordstream::Op)
)]
#[derive(Debug)]
pub struct SgMeanLevel {
    #[confluid(skip)]
    level: Option<f64>,
}

impl Op for SgMeanLevel {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        self.level = record.get("value").and_then(Value::as_f64);
        Ok(Some(record))
    }

    fn output(&self, name: &str) -> Option<Value> {
        (name == "level").then(|| Value::from(self.level.unwrap_or_default()))
    }
}

/// Drop every record.
#[configurable(
    name = "tests._subgraph_ops.SgDrop",
    category = "op",
    implements(recordstream::Op)
)]
#[derive(Debug)]
pub struct SgDrop {}

impl Op for SgDrop {
    fn call(&mut self, _record: Record) -> Result<Option<Record>, Error> {
        Ok(None)
    }
}

/// Twice `fraction`, written as `doubled`: an op that needs an entry the subgraph may bring.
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

const SUBGRAPH: &str = "!class:recordstream.flow.subgraph.Subgraph";
const PUT: &str = "!class:tests._subgraph_ops.SgPut";

/// A folder of its own for each test's files.
fn folder() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "recordstream-subgraph-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ));
    fs::create_dir_all(&path).unwrap();
    path.canonicalize().unwrap()
}

fn write(folder: &Path, name: &str, text: &str) -> PathBuf {
    let path = folder.join(name);
    fs::write(&path, text).unwrap();
    path
}

/// `text` as a graph file of its own.
fn graph_file(text: &str) -> PathBuf {
    write(&folder(), "graph.yaml", text)
}

/// The record `{value: 0.5}` run through the graph at `path`.
fn run(path: &Path) -> Option<Record> {
    let mut record = Record::new();
    record.insert("value".into(), Value::from(0.5));
    Graph::load(path).unwrap().run(record).unwrap()
}

/// The keys the graph at `path` wrote, in the order its steps ran.
fn path_of(path: &Path) -> Vec<String> {
    match run(path).expect("no step dropped the record").get("path") {
        Some(Value::List(path)) => path
            .iter()
            .map(|key| key.as_str().unwrap().to_owned())
            .collect(),
        other => panic!("no path: {other:?}"),
    }
}

/// The refusal of loading the graph at `path`.
fn refusal(path: &Path) -> String {
    match Graph::load(path) {
        Ok(_) => panic!("{} loaded", path.display()),
        Err(error) => error.to_string(),
    }
}

/// A flow whose `prep` subgraph writes `a` then `b`, with `RESULT` for its result line, and `c`
/// after it.
fn prep(result: &str) -> String {
    format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        a:\n          op: {PUT} {{key: a}}\n        \
         b:\n          op: {PUT} {{key: b}}\n{result}  last:\n    op: {PUT} {{key: c}}\noutputs: last\n"
    )
}

// Python: TestTheOp::test_it_runs_its_steps_on_the_record_it_receives,
// TestTheDesignDocumentRuns::test_from_yaml_on_the_demo_image
#[test]
fn a_subgraph_runs_its_steps_on_the_record_it_receives() {
    let path = graph_file(&prep("      result: b\n"));
    assert_eq!(path_of(&path), ["a", "b", "c"]);
}

// Python: TestTheOp::test_a_blank_result_is_the_last_inner_step
#[test]
fn a_blank_result_is_the_last_inner_step() {
    assert_eq!(path_of(&graph_file(&prep(""))), ["a", "b", "c"]);
}

// Python: TestTheOp::test_result_may_name_an_earlier_inner_step
#[test]
fn the_result_may_name_an_earlier_inner_step() {
    assert_eq!(path_of(&graph_file(&prep("      result: a\n"))), ["a", "c"]);
}

// Python: TestTheOp::test_a_dropped_record_is_dropped
#[test]
fn a_record_dropped_inside_is_dropped() {
    let path = graph_file(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        drop: {{op: !class:tests._subgraph_ops.SgDrop {{}}}}\n"
    ));
    assert!(run(&path).is_none());
}

// Python: TestRefusedBeforeTheFirstRecord::test_a_refusal_from_a_document_is_located_at_the_subgraph
#[test]
fn a_result_naming_no_inner_step_is_refused_at_the_subgraph() {
    let path = graph_file(&prep("      result: nosuch\n"));
    assert_eq!(
        refusal(&path),
        format!(
            "flow step 'prep' (a subgraph): Subgraph: result 'nosuch' does not name an inner step \
             (the steps are: ['a', 'b']) (at {}:3:9)",
            path.display()
        )
    );
}

// Python: TestRefusedBeforeTheFirstRecord::test_an_inner_from_naming_an_outer_step
#[test]
fn an_inner_from_naming_an_outer_step_is_refused() {
    let path = graph_file(&format!(
        "flow:\n  grey: {{op: {PUT} {{key: grey}}}}\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        \
         mask: {{op: {PUT} {{key: mask}}, from: grey}}\noutputs: prep\n"
    ));
    assert!(refusal(&path).starts_with(
        "flow step 'prep' (a subgraph): Subgraph: step 'mask' reads 'grey' (from: 'grey'), which is not \
         a step inside this subgraph — a step inside a subgraph reads only the record the subgraph \
         receives and the steps before it inside (the steps are: ['mask'])"
    ));
}

// Python: TestRefusedBeforeTheFirstRecord::test_an_inner_merge_from_naming_an_outer_step
#[test]
fn an_inner_merge_from_naming_an_outer_step_is_refused() {
    let path = graph_file(&format!(
        "flow:\n  grey: {{op: {PUT} {{key: grey}}}}\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        \
         a: {{op: {PUT} {{key: a}}}}\n        b: {{merge_from: [grey]}}\noutputs: prep\n"
    ));
    assert!(refusal(&path).starts_with(
        "flow step 'prep' (a subgraph): Subgraph: step 'b' reads 'grey' (merge_from: 'grey'), which is not"
    ));
}

/// A flow whose `measure` subgraph holds the step `level`, and a step after it binding `REF`.
fn measure(reference: &str, result: &str) -> String {
    format!(
        "flow:\n  measure:\n    op: {SUBGRAPH}\n{result}      steps:\n        level: {{op: \
         !class:tests._subgraph_ops.SgMeanLevel {{}}}}\n  stamp:\n    op: \
         !class:tests._subgraph_ops.SgStamp {{key: stamp}}\n    bind: {{value: {reference}}}\noutputs: stamp\n"
    )
}

// Python: TestRefusedBeforeTheFirstRecord::test_an_inner_bind_naming_an_outer_step
#[test]
fn an_inner_bind_naming_an_outer_step_is_refused_at_the_subgraph() {
    let path = graph_file(&format!(
        "flow:\n  level: {{op: !class:tests._subgraph_ops.SgMeanLevel {{}}}}\n  finish:\n    op: {SUBGRAPH}\n      \
         steps:\n        stamp: {{op: !class:tests._subgraph_ops.SgStamp {{key: stamp}}, bind: {{value: \
         level.level}}}}\noutputs: finish\n"
    ));
    assert_eq!(
        refusal(&path),
        format!(
            "flow step 'finish' (a subgraph): Subgraph: step 'stamp' reads 'level' (bind: \
             value='level.level'), which is not a step inside this subgraph — a step inside a \
             subgraph reads only the record the subgraph receives and the steps before it inside \
             (the steps are: ['stamp']) (at {}:4:9)",
            path.display()
        )
    );
}

// Python: TestRefusedBeforeTheFirstRecord::test_an_inner_reference_to_a_later_inner_step_keeps_the_flow_message
#[test]
fn an_inner_reference_to_a_later_inner_step_keeps_the_flow_message() {
    let path = graph_file(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        a: {{from: b}}\n        b: {{op: {PUT} {{key: b}}}}\n"
    ));
    assert!(refusal(&path).starts_with(
        "flow step 'prep' (a subgraph): flow step 'a': from: 'b' does not name an EARLIER step"
    ));
}

// Python: TestRefusedBeforeTheFirstRecord::test_from_written_inside_a_bare_inner_marker
#[test]
fn from_written_inside_a_bare_inner_marker_is_refused() {
    let path = graph_file(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        grey: {PUT} {{key: grey}}\n        unit: {PUT} \
         {{key: unit}}\n        mask: {PUT} {{key: mask, from: grey}}\n      result: mask\noutputs: prep\n"
    ));
    assert!(refusal(&path).starts_with(
        "flow step 'prep' (a subgraph): Subgraph: step 'mask' carries 'from' inside its op's !class: \
         marker, where SgPut takes it as a plain attribute and the step never reads it — write the step \
         as a mapping: mask: {op: !class:tests._subgraph_ops.SgPut {...}, from: grey}"
    ));
}

// Python: TestRefusedBeforeTheFirstRecord::test_the_mapping_spelling_of_that_step_runs_right
#[test]
fn the_mapping_spelling_of_that_step_runs_right() {
    let path = graph_file(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        grey: {PUT} {{key: grey}}\n        unit: {PUT} \
         {{key: unit}}\n        mask: {{op: {PUT} {{key: mask}}, from: grey}}\n      result: mask\noutputs: prep\n"
    ));
    assert_eq!(path_of(&path), ["grey", "mask"]);
}

// Python: TestRefusedBeforeTheFirstRecord::test_merge_from_written_inside_an_inner_marker
#[test]
fn merge_from_written_inside_an_inner_marker_is_refused_at_the_subgraph() {
    let path = graph_file(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        a: !class:tests._subgraph_ops.SgStamp {{key: a, \
         value: 1.0}}\n        b: {{op: !class:tests._subgraph_ops.SgStamp {{key: b, value: 2.0, merge_from: \
         [a]}}}}\noutputs: prep\n"
    ));
    assert_eq!(
        refusal(&path),
        format!(
            "flow step 'prep' (a subgraph): Subgraph: step 'b' carries 'merge_from' inside its op's \
             !class: marker, where SgStamp takes it as a plain attribute and the step never reads it — \
             write the step as a mapping: b: {{op: !class:tests._subgraph_ops.SgStamp {{...}}, \
             merge_from: [a]}} (at {}:3:9)",
            path.display()
        )
    );
}

// Python: TestRefusedBeforeTheFirstRecord::test_empty_steps
#[test]
fn empty_steps_are_refused() {
    let path = graph_file(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps: {{}}\n"
    ));
    assert!(refusal(&path).starts_with(
        "flow step 'prep' (a subgraph): Subgraph: steps is empty — give it at least one step"
    ));
}

const NESTED: &str = "flow:
  a:
    op: !class:tests._subgraph_ops.SgPut {key: a}
  outer:
    op: !class:recordstream.flow.subgraph.Subgraph
      steps:
        b:
          op: !class:tests._subgraph_ops.SgPut {key: b}
        middle:
          op: !class:recordstream.flow.subgraph.Subgraph
            steps:
              c:
                op: !class:tests._subgraph_ops.SgPut {key: c}
              deep:
                op: !class:recordstream.flow.subgraph.Subgraph
                  steps:
                    d:
                      op: !class:tests._subgraph_ops.SgPut {key: d}
                  result: nosuch
outputs: outer
";

// Python: TestANestedRefusalPointsAtItsOwnSubgraph::test_the_location_is_the_marker_of_the_subgraph_that_refuses
#[test]
fn a_nested_refusal_points_at_its_own_subgraph() {
    let path = graph_file(NESTED);
    assert_eq!(
        refusal(&path),
        format!(
            "flow step 'outer' (a subgraph): flow step 'middle' (a subgraph): flow step 'deep' (a \
             subgraph): Subgraph: result 'nosuch' does not name an inner step (the steps are: ['d']) \
             (at {}:15:21)",
            path.display()
        )
    );
}

// Python: TestANestedRefusalPointsAtItsOwnSubgraph::test_an_inner_from_two_levels_deep_points_at_the_middle_subgraph
#[test]
fn an_inner_from_two_levels_deep_points_at_the_middle_subgraph() {
    let step_c =
        "              c:\n                op: !class:tests._subgraph_ops.SgPut {key: c}\n";
    let text = NESTED
        .replace("                  result: nosuch\n", "")
        .replace(step_c, &format!("{step_c}                from: a\n"));
    let path = graph_file(&text);
    let message = refusal(&path);
    assert!(message.starts_with(
        "flow step 'outer' (a subgraph): flow step 'middle' (a subgraph): Subgraph: step 'c' reads 'a'"
    ));
    assert!(message.ends_with(&format!("(at {}:10:15)", path.display())));
    assert_eq!(message.matches("(at ").count(), 1);
}

// Python: TestANestedRefusalPointsAtItsOwnSubgraph::test_a_refusal_of_the_outer_subgraph_itself_still_points_at_it
#[test]
fn a_refusal_of_the_outer_subgraph_itself_points_at_it() {
    let text = NESTED
        .replace("result: nosuch", "result: d")
        .replace("outputs: outer\n", "")
        + "      result: zz\n";
    let path = graph_file(&text);
    let message = refusal(&path);
    assert!(message.starts_with("flow step 'outer' (a subgraph): Subgraph: result 'zz'"));
    assert!(message.ends_with(&format!("(at {}:5:9)", path.display())));
}

// Python: TestStepNames::test_a_slash_inside_a_subgraph_is_refused_too
#[test]
fn a_slash_in_an_inner_step_name_is_refused() {
    let path = graph_file(&format!(
        "flow:\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        a/b: {{op: {PUT} {{key: a}}}}\n"
    ));
    assert!(
        refusal(&path).starts_with("flow step 'prep' (a subgraph): flow: step name 'a/b' may not")
    );
}

// Python: TestStepNames::test_an_outer_and_an_inner_step_may_share_a_name
#[test]
fn an_outer_and_an_inner_step_may_share_a_name() {
    let path = graph_file(&format!(
        "flow:\n  grey: {{op: {PUT} {{key: outer}}}}\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        grey: {{op: \
         {PUT} {{key: inner}}}}\n        mask: {{op: {PUT} {{key: mask}}, from: grey}}\n      result: mask\noutputs: \
         prep\n"
    ));
    assert_eq!(path_of(&path), ["outer", "inner", "mask"]);
}

// Python: TestAReferenceRefusalIsAPublicValueError::test_an_outer_step_reading_a_step_inside_a_subgraph
#[test]
fn an_outer_step_reading_a_step_inside_a_subgraph_is_refused() {
    for key in ["from", "merge_from"] {
        let path = graph_file(&prep("").replace(
            "outputs: last\n",
            &format!("  m: {{op: {PUT} {{key: m}}, {key}: prep/a}}\noutputs: last\n"),
        ));
        assert!(refusal(&path).starts_with(&format!(
            "flow step 'm': {key}: 'prep/a' reads the inner step 'a' of 'prep', which is a subgraph — a \
             step outside a subgraph cannot read a step inside it; move that step out of the subgraph"
        )));
    }
}

// Python: TestAnOuterBindIntoASubgraph::test_step_attr_of_an_inner_step_is_refused
#[test]
fn an_outer_bind_to_a_value_of_an_inner_step_is_refused() {
    let path = graph_file(&measure("measure.level", ""));
    assert_eq!(
        refusal(&path),
        format!(
            "flow step 'stamp': bind value='measure.level' reads 'level' of 'measure', which is a \
             subgraph — a step outside a subgraph cannot read a value of a step inside it; move that \
             step out of the subgraph (at {}:7:9)",
            path.display()
        )
    );
}

// Python: TestAnOuterBindIntoASubgraph::test_the_qualified_spelling_is_refused_the_same_way
#[test]
fn the_qualified_spelling_of_that_bind_is_refused_the_same_way() {
    let path = graph_file(&measure("measure/level.level", ""));
    assert!(refusal(&path).starts_with(
        "flow step 'stamp': bind value='measure/level.level' reads the inner step 'level' of 'measure', \
         which is a subgraph — a step outside a subgraph cannot read a value of a step inside it; move \
         that step out of the subgraph"
    ));
}

// Python: TestAnOuterBindIntoASubgraph::test_an_attribute_of_the_subgraph_itself_may_be_bound
#[test]
fn the_subgraphs_own_result_may_be_bound() {
    let path = graph_file(&measure("measure.result", "      result: level\n"));
    assert_eq!(run(&path).unwrap()["stamp"].as_str(), Some("level"));
}

// Python: TestRefusedBeforeTheFirstRecord::test_a_subgraph_in_an_ops_list_is_refused_when_the_stream_compiles
#[test]
fn a_subgraph_in_an_op_list_is_refused_naming_its_place() {
    let path = graph_file(&format!(
        "stream: !class:recordstream.core.stream.Stream\n  ops:\n    - {PUT} {{key: head}}\n    - {SUBGRAPH}\n        \
         steps:\n          a: {{op: {PUT} {{key: a}}}}\n        result: nosuch\n"
    ));
    assert_eq!(
        refusal(&path),
        "Stream.ops[1] (a subgraph): Subgraph: result 'nosuch' does not name an inner step (the steps \
         are: ['a'])"
    );
}

// Python: TestTheDesignDocumentRuns::test_a_subgraph_is_a_member_of_an_ops_list_too
#[test]
fn a_subgraph_is_a_member_of_an_op_list_too() {
    let path = graph_file(&format!(
        "stream: !class:recordstream.core.stream.Stream\n  ops:\n    - {SUBGRAPH}\n        steps:\n          a: \
         {{op: {PUT} {{key: a}}}}\n          b: {{op: {PUT} {{key: b}}}}\n    - {PUT} {{key: c}}\n"
    ));
    assert_eq!(path_of(&path), ["a", "b", "c"]);
}

// Python: TestReuse::test_one_steps_file_included_twice_gives_two_independent_insides
#[test]
fn one_steps_file_included_twice_runs_in_both_places() {
    let folder = folder();
    write(
        &folder,
        "prep.steps.yaml",
        &format!(
            "# the shared preparation\na:\n  op: {PUT} {{key: a}}\nb:\n  op: {PUT} {{key: b}}\n"
        ),
    );
    let path = write(
        &folder,
        "graph.yaml",
        &format!(
            "flow:\n  read: {{}}\n  prep:\n    op: {SUBGRAPH}\n      steps:\n        include: prep.steps.yaml\n      \
             result: b\n  mask: {{op: {PUT} {{key: c}}}}\n  prep2:\n    from: read\n    op: {SUBGRAPH}\n      \
             steps:\n        include: prep.steps.yaml\n  last:\n    from: mask\n    merge_from: [prep2]\n\
             outputs: mask\n"
        ),
    );
    assert_eq!(path_of(&path), ["a", "b", "c"]);
}

const DOUBLED: &str = "!class:tests._subgraph_ops.SgDoubled";

/// The check's refusal of the graph `text`, its records seeded with nothing, at `b.yaml`.
fn checked(text: &str) -> Result<(), String> {
    let graph = Graph::load(&graph_file(text)).unwrap();
    Tracer::new(graph, "b.yaml")
        .run(Record::new(), None)
        .map_err(|error| error.to_string())
}

// Python: TestTheBoundaryIsTheRecordTheResultReturns::
// test_an_earlier_result_does_not_produce_what_a_later_step_writes
#[test]
fn an_earlier_result_does_not_produce_what_a_later_step_writes() {
    let refused = checked(&format!(
        "flow:\n  sub:\n    op: {SUBGRAPH}\n      steps:\n        a: {PUT} {{key: x}}\n        \
         b: {PUT} {{key: fraction}}\n      result: a\n  need: {DOUBLED}\noutputs: need\n"
    ))
    .unwrap_err();
    assert!(
        refused.starts_with("b.yaml:need: SgDoubled needs the record entry 'fraction'"),
        "{refused}"
    );
}

// Python: TestTheBoundaryIsTheRecordTheResultReturns::test_a_sibling_branch_is_not_in_what_comes_back
#[test]
fn a_sibling_branch_is_not_in_what_comes_back() {
    let refused = checked(&format!(
        "flow:\n  sub:\n    op: {SUBGRAPH}\n      steps:\n        s0: {PUT} {{key: x}}\n        \
         yb: {{op: {PUT} {{key: fraction}}, from: s0}}\n        \
         zb: {{op: {PUT} {{key: z}}, from: s0}}\n      result: zb\n  need: {DOUBLED}\noutputs: need\n"
    ))
    .unwrap_err();
    assert!(
        refused.starts_with("b.yaml:need: SgDoubled needs the record entry 'fraction'"),
        "{refused}"
    );
}

// Python: TestTheBoundaryIsTheRecordTheResultReturns::test_the_result_lineage_still_produces_what_it_writes,
// TestTheDerivedDeclarations::test_names_when_every_inner_op_declares_names
#[test]
fn the_result_lineage_still_produces_what_it_writes() {
    checked(&format!(
        "flow:\n  sub:\n    op: {SUBGRAPH}\n      steps:\n        s0: {PUT} {{key: x}}\n        \
         yb: {{op: {PUT} {{key: fraction}}, from: s0}}\n        zb: {PUT} {{key: z}}\n      \
         result: zb\n  need: {DOUBLED}\noutputs: need\n"
    ))
    .unwrap();
}

// Python: TestTheBoundaryIsTheRecordTheResultReturns::test_merge_from_brings_its_branch_along
#[test]
fn merge_from_brings_its_branch_along() {
    checked(&format!(
        "flow:\n  sub:\n    op: {SUBGRAPH}\n      steps:\n        s0: {PUT} {{key: x}}\n        \
         yb: {{op: {PUT} {{key: fraction}}, from: s0}}\n        \
         zb: {{op: {PUT} {{key: z}}, from: s0, merge_from: [yb]}}\n      result: zb\n  \
         need: {DOUBLED}\noutputs: need\n"
    ))
    .unwrap();
}

// Python: TestTheDerivedDeclarations::test_names_when_every_inner_op_declares_names
#[test]
fn what_an_inner_step_produces_is_not_needed_from_outside() {
    let refused = checked(&format!(
        "flow:\n  sub:\n    op: {SUBGRAPH}\n      steps:\n        twice: {DOUBLED}\n        \
         put: {PUT} {{key: fraction}}\noutputs: sub\n"
    ))
    .unwrap_err();
    assert!(
        refused.starts_with("b.yaml:sub/twice: SgDoubled needs the record entry 'fraction'"),
        "{refused}"
    );
    checked(&format!(
        "flow:\n  sub:\n    op: {SUBGRAPH}\n      steps:\n        put: {PUT} {{key: fraction}}\n        \
         twice: {DOUBLED}\noutputs: sub\n"
    ))
    .unwrap();
}
