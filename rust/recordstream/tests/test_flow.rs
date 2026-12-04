//! The step kernel: one record through a graph of named steps.
//!
//! Each test that has a Python twin names it. The twins are in `tests/test_typed_flow.py`
//! (`TestFlowGraph`, `TestOneExecutor`); the refusals are `flow/parse.py`'s and
//! `flow/execute.py`'s, word for word.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use common::{drop_all, make_mask, mean, rename, seed, select, AddOffset, Counted};
use recordstream::{Error, Flow, FlowStep, Op, Record, Value};

fn refusal(result: Result<Flow, Error>) -> Error {
    match result {
        Err(error) => error,
        Ok(_) => panic!("the flow was accepted"),
    }
}

// ------------------------------------------------------------------------------------------------
// the grammar: from, merge_from, bind, outputs
// ------------------------------------------------------------------------------------------------

/// `TestFlowGraph::test_linear_flow`
#[test]
fn a_step_reads_the_one_before_it() {
    let mut flow = Flow::new(vec![FlowStep::op("plus", AddOffset::new(2.0))], None).unwrap();
    let out = flow.run(seed(1.0)).unwrap().unwrap();
    assert_eq!(mean(&out, "image"), 3.0);
    assert_eq!(out["label"].as_str(), Some("x"));
}

/// `TestFlowGraph::test_merge_from_union`
#[test]
fn merge_from_adds_the_entries_of_another_step() {
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("masked", make_mask).from("start"),
        FlowStep::op("mask_only", select(&["mask"])).from("masked"),
        FlowStep::op("boosted", AddOffset::new(1.0)).from("start"),
        FlowStep::new("out")
            .from("boosted")
            .merge_from(["mask_only"]),
    ];
    let mut flow = Flow::new(steps, Some("out")).unwrap();
    let out = flow.run(seed(0.75)).unwrap().unwrap();
    assert_eq!(mean(&out, "image"), 1.75); // the boosted branch's image
    assert_eq!(mean(&out, "mask"), 1.0); // the entry the other branch selected
    assert_eq!(out["label"].as_str(), Some("x"));
    let keys: Vec<&str> = out.keys().map(String::as_str).collect();
    assert_eq!(keys, ["image", "label", "mask"]);
}

/// `TestFlowGraph::test_merge_collision_last_wins`
#[test]
fn where_two_merged_steps_hold_one_key_the_last_listed_wins() {
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("a", AddOffset::new(1.0)).from("start"),
        FlowStep::op("b", AddOffset::new(5.0)).from("start"),
        FlowStep::new("out").from("a").merge_from(["b"]),
    ];
    let mut flow = Flow::new(steps, Some("out")).unwrap();
    assert_eq!(mean(&flow.run(seed(0.0)).unwrap().unwrap(), "image"), 5.0);
}

/// `TestFlowGraph::test_rename_avoids_collision`
#[test]
fn a_renamed_entry_is_merged_beside_the_one_it_would_replace() {
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("a", AddOffset::new(1.0)).from("start"),
        FlowStep::op("b_renamed", rename("image", "image_b")).from("start"),
        FlowStep::new("out").from("a").merge_from(["b_renamed"]),
    ];
    let mut flow = Flow::new(steps, Some("out")).unwrap();
    let out = flow.run(seed(0.0)).unwrap().unwrap();
    assert_eq!(mean(&out, "image"), 1.0);
    assert_eq!(mean(&out, "image_b"), 0.0);
}

/// Two branches of one step: what one does to the record the other never sees.
#[test]
fn two_branches_of_a_step_each_read_what_that_step_gave() {
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("a", AddOffset::new(1.0)).from("start"),
        FlowStep::op("b", AddOffset::new(5.0)).from("start"),
        FlowStep::op("c", rename("image", "c")).from("start"),
        FlowStep::new("out").from("c").merge_from(["a"]),
    ];
    let mut flow = Flow::new(steps, Some("out")).unwrap();
    let out = flow.run(seed(0.0)).unwrap().unwrap();
    assert_eq!(mean(&out, "c"), 0.0); // not 1.0, not 5.0
    assert_eq!(mean(&out, "image"), 1.0);
}

/// Adds the mean of the array bound to `item` to every array of the record.
struct OffsetFromItem {
    item: Option<Value>,
}

impl Op for OffsetFromItem {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        let item = self.item.as_ref().expect("item is bound before the call");
        let offset = f64::from(
            item.as_array()
                .unwrap()
                .as_float32()
                .unwrap()
                .mean()
                .unwrap(),
        );
        AddOffset::new(offset).call(record)
    }

    fn set_param(&mut self, name: &str, value: Value) -> Result<(), Error> {
        assert_eq!(name, "item");
        self.item = Some(value);
        Ok(())
    }
}

/// `TestFlowGraph::test_step_key_bind`
#[test]
fn bind_step_key_sets_a_parameter_to_one_entry_of_a_steps_record() {
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("probe", AddOffset::new(2.0)).from("start"),
        FlowStep::op("final", OffsetFromItem { item: None })
            .from("start")
            .bind("item", "probe[image]"),
    ];
    let mut flow = Flow::new(steps, Some("final")).unwrap();
    assert_eq!(mean(&flow.run(seed(0.0)).unwrap().unwrap(), "image"), 2.0); // 0.0 + mean(2.0)
}

/// Writes down the keys of the record bound to `item`.
struct CaptureWhole {
    seen: Arc<std::sync::Mutex<Vec<String>>>,
}

impl Op for CaptureWhole {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        Ok(Some(record))
    }

    fn set_param(&mut self, _name: &str, value: Value) -> Result<(), Error> {
        let whole = value
            .as_map()
            .expect("a bare step bind is the whole record");
        *self.seen.lock().unwrap() = whole.keys().cloned().collect();
        Ok(())
    }
}

/// `TestFlowGraph::test_bare_step_bind_is_whole_record`
#[test]
fn bind_step_sets_a_parameter_to_the_steps_whole_record() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("probe", make_mask).from("start"),
        FlowStep::op("final", CaptureWhole { seen: seen.clone() })
            .from("start")
            .bind("item", "probe"),
    ];
    let mut flow = Flow::new(steps, Some("final")).unwrap();
    let out = flow.run(seed(0.0)).unwrap().unwrap();
    assert_eq!(*seen.lock().unwrap(), ["image", "label", "mask"]);
    assert!(!out.contains_key("mask")); // `final` read `start`, not `probe`
}

/// Measures the mean of the record's array while it runs; answers it as the output `level`.
struct Measure {
    level: Option<f64>,
}

impl Op for Measure {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        self.level = Some(mean(&record, "image"));
        Ok(Some(record))
    }

    fn output(&self, name: &str) -> Option<Value> {
        match name {
            "level" => self.level.map(Value::from),
            _ => None,
        }
    }
}

/// `step.attr`: the value a step's op holds after it ran (Python's `@output`).
#[test]
fn bind_step_attr_sets_a_parameter_to_an_output_of_a_steps_op() {
    let steps = vec![
        FlowStep::op("measure", Measure { level: None }),
        FlowStep::op("final", AddOffset::new(0.0)).bind("offset", "measure.level"),
    ];
    let mut flow = Flow::new(steps, None).unwrap();
    assert_eq!(mean(&flow.run(seed(3.0)).unwrap().unwrap(), "image"), 6.0); // 3.0 + its own mean
    assert_eq!(mean(&flow.run(seed(1.0)).unwrap().unwrap(), "image"), 2.0); // read again per record
}

#[test]
fn outputs_names_the_step_whose_record_comes_back() {
    let steps = || {
        vec![
            FlowStep::op("a", AddOffset::new(1.0)),
            FlowStep::op("b", AddOffset::new(10.0)),
        ]
    };
    assert_eq!(
        mean(
            &Flow::new(steps(), None)
                .unwrap()
                .run(seed(0.0))
                .unwrap()
                .unwrap(),
            "image"
        ),
        11.0
    );
    assert_eq!(
        mean(
            &Flow::new(steps(), Some("a"))
                .unwrap()
                .run(seed(0.0))
                .unwrap()
                .unwrap(),
            "image"
        ),
        1.0
    );
}

// ------------------------------------------------------------------------------------------------
// one record in, one record or none out
// ------------------------------------------------------------------------------------------------

#[test]
fn a_step_that_answers_nothing_ends_the_record_and_no_later_step_runs() {
    for branchy in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let first = FlowStep::op("first", Counted(calls.clone()));
        let filter = FlowStep::op("filter", drop_all);
        let after = FlowStep::op("after", Counted(calls.clone()));
        let steps = if branchy {
            vec![first, filter.from("first"), after]
        } else {
            vec![first, filter, after]
        };
        let mut flow = Flow::new(steps, None).unwrap();
        assert!(flow.run(seed(0.0)).unwrap().is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 1, "branchy: {branchy}");
    }
}

#[test]
fn an_error_of_an_op_comes_back_unchanged() {
    fn refuse(_record: Record) -> Result<Option<Record>, Error> {
        Err(Error::Value("Probe: no burst in the window".into()))
    }
    let mut flow = Flow::new(vec![FlowStep::op("probe", refuse)], None).unwrap();
    match flow.run(seed(0.0)) {
        Err(Error::Value(message)) => assert_eq!(message, "Probe: no burst in the window"),
        other => panic!("expected the op's error, got {other:?}"),
    }
}

/// `TestOneExecutor::test_a_repeated_op_stays_two_distinct_steps`
#[test]
fn the_same_kind_of_op_twice_is_two_steps() {
    let steps = vec![
        FlowStep::op("once", AddOffset::new(1.0)),
        FlowStep::op("twice", AddOffset::new(1.0)),
    ];
    let mut flow = Flow::new(steps, None).unwrap();
    assert_eq!(flow.step_names(), ["once", "twice"]);
    assert_eq!(mean(&flow.run(seed(0.0)).unwrap().unwrap(), "image"), 2.0);
}

#[test]
fn a_flow_runs_record_after_record() {
    let mut flow = Flow::new(vec![FlowStep::op("plus", AddOffset::new(2.0))], None).unwrap();
    let means: Vec<f64> = [0.0, 1.0, 2.0]
        .into_iter()
        .map(|value| mean(&flow.run(seed(value)).unwrap().unwrap(), "image"))
        .collect();
    assert_eq!(means, [2.0, 3.0, 4.0]);
}

// ------------------------------------------------------------------------------------------------
// the straight chain and the general graph are one kernel
// ------------------------------------------------------------------------------------------------

/// `TestOneExecutor::test_a_linear_chain_takes_the_env_free_path`
#[test]
fn a_straight_chain_is_linear_and_a_named_reference_is_not() {
    let chain = vec![
        FlowStep::op("a", AddOffset::new(1.0)),
        FlowStep::op("b", AddOffset::new(2.0)),
    ];
    assert!(Flow::new(chain, None).unwrap().is_linear());

    let named = vec![
        FlowStep::op("a", AddOffset::new(1.0)),
        FlowStep::op("b", AddOffset::new(2.0)).from("a"),
    ];
    assert!(!Flow::new(named, None).unwrap().is_linear());

    let early = vec![
        FlowStep::op("a", AddOffset::new(1.0)),
        FlowStep::op("b", AddOffset::new(2.0)),
    ];
    assert!(!Flow::new(early, Some("a")).unwrap().is_linear()); // the record that comes back is not the last
}

/// `TestOneExecutor::test_stream_and_flowgraph_agree_on_the_same_linear_chain`
#[test]
fn the_straight_chain_and_the_same_chain_written_with_from_agree() {
    let chain = vec![
        FlowStep::op("a", AddOffset::new(1.0)),
        FlowStep::op("mask", make_mask),
        FlowStep::op("b", AddOffset::new(2.0)),
    ];
    let named = vec![
        FlowStep::op("a", AddOffset::new(1.0)),
        FlowStep::op("mask", make_mask).from("a"),
        FlowStep::op("b", AddOffset::new(2.0)).from("mask"),
    ];
    let straight = Flow::new(chain, None)
        .unwrap()
        .run(seed(0.25))
        .unwrap()
        .unwrap();
    let general = Flow::new(named, None)
        .unwrap()
        .run(seed(0.25))
        .unwrap()
        .unwrap();
    let keys = |record: &Record| record.keys().cloned().collect::<Vec<_>>();
    assert_eq!(keys(&straight), keys(&general));
    assert_eq!(mean(&straight, "image"), mean(&general, "image"));
    assert_eq!(mean(&straight, "mask"), mean(&general, "mask"));
    assert_eq!(mean(&straight, "image"), 3.25);
}

// ------------------------------------------------------------------------------------------------
// what is refused before the first record
// ------------------------------------------------------------------------------------------------

fn step_reference(error: Error) -> recordstream::StepReferenceError {
    match error {
        Error::StepReference(inner) => *inner,
        other => panic!("expected a step reference error, got {other:?}"),
    }
}

fn value_error(error: Error) -> String {
    match error {
        Error::Value(message) => message,
        other => panic!("expected a value error, got {other:?}"),
    }
}

/// `TestFlowGraph::test_merge_from_forward_ref_raises`
#[test]
fn merge_from_a_later_step_is_refused() {
    let steps = vec![FlowStep::new("a").merge_from(["b"]), FlowStep::new("b")];
    let error = step_reference(refusal(Flow::new(steps, None)));
    assert_eq!(
        error.to_string(),
        "flow step 'a': merge_from: 'b' does not name an EARLIER step \
         (document order is the schedule; steps so far: [])"
    );
    assert_eq!(
        (
            error.key.as_str(),
            error.reference.as_str(),
            error.target.as_str()
        ),
        ("merge_from", "b", "b")
    );
    assert_eq!(error.step, "a");
}

#[test]
fn from_a_step_that_is_not_earlier_is_refused() {
    let steps = vec![
        FlowStep::new("a"),
        FlowStep::new("b"),
        FlowStep::op("m", make_mask).from("zz"),
    ];
    let error = step_reference(refusal(Flow::new(steps, None)));
    assert_eq!(
        error.to_string(),
        "flow step 'm': from: 'zz' does not name an EARLIER step \
         (document order is the schedule; steps so far: ['a', 'b'])"
    );
    assert_eq!((error.key.as_str(), error.step.as_str()), ("from", "m"));
}

#[test]
fn a_bind_that_names_no_earlier_step_is_refused() {
    let steps = vec![
        FlowStep::new("a"),
        FlowStep::op("m", AddOffset::new(0.0)).bind("offset", "zz.level"),
    ];
    let error = step_reference(refusal(Flow::new(steps, None)));
    assert_eq!(
        error.to_string(),
        "flow: bind reference 'zz.level' does not name an earlier step (known steps at this point: ['a'])"
    );
    assert_eq!(
        (
            error.key.as_str(),
            error.reference.as_str(),
            error.target.as_str()
        ),
        ("bind", "zz.level", "zz")
    );
    assert_eq!((error.step.as_str(), error.param.as_str()), ("m", "offset"));
}

#[test]
fn a_bind_on_a_step_without_an_op_is_refused() {
    let steps = vec![FlowStep::new("a"), FlowStep::new("b").bind("offset", "a")];
    let message = value_error(refusal(Flow::new(steps, None)));
    assert_eq!(message, "flow step 'b': bind requires an op to configure");
}

#[test]
fn a_step_name_is_refused_when_it_cannot_be_referred_to() {
    let named = |name: &str| value_error(refusal(Flow::new(vec![FlowStep::new(name)], None)));
    assert_eq!(
        named("a.b"),
        "flow: step name 'a.b' may not contain '.' (reserved for @output refs)"
    );
    assert_eq!(
        named("prep/grey"),
        "flow: step name 'prep/grey' may not contain '/' (reserved for the nodes inside a subgraph: \
         'prep/grey' is the step 'grey' inside the subgraph 'prep')"
    );
    let twice = vec![FlowStep::new("a"), FlowStep::new("a")];
    assert_eq!(
        value_error(refusal(Flow::new(twice, None))),
        "flow: duplicate step name 'a'"
    );
}

#[test]
fn outputs_that_names_no_step_is_refused() {
    let steps = vec![FlowStep::new("a"), FlowStep::new("b")];
    let message = value_error(refusal(Flow::new(steps, Some("c"))));
    assert_eq!(
        message,
        "flow: outputs 'c' does not name a step (steps: ['a', 'b'])"
    );
}

#[test]
fn a_flow_without_steps_is_refused() {
    let message = value_error(refusal(Flow::new(Vec::new(), None)));
    assert_eq!(
        message,
        "flow: expected a non-empty mapping of step-name -> op"
    );
}

// ------------------------------------------------------------------------------------------------
// what is refused while a record runs
// ------------------------------------------------------------------------------------------------

#[test]
fn a_bind_to_an_output_the_op_does_not_have_is_refused_by_name() {
    let steps = vec![
        FlowStep::op("measure", Measure { level: None }),
        FlowStep::op("final", AddOffset::new(0.0)).bind("offset", "measure.nope"),
    ];
    let mut flow = Flow::new(steps, None).unwrap();
    match flow.run(seed(0.0)) {
        Err(Error::Attribute(message)) => assert_eq!(
            message,
            "flow step 'final': bind offset='measure.nope' — step 'measure' op has no @output attribute 'nope'"
        ),
        other => panic!("expected an attribute error, got {other:?}"),
    }
}

/// Python sets any attribute on any op. Here an op names the parameters it takes, so a bind to
/// another is refused, with the step and the bind in the message.
#[test]
fn a_bind_to_a_parameter_the_op_does_not_take_is_refused_by_name() {
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("final", make_mask)
            .from("start")
            .bind("gain", "start[image]"),
    ];
    let mut flow = Flow::new(steps, None).unwrap();
    match flow.run(seed(0.0)) {
        Err(Error::Attribute(message)) => {
            assert_eq!(
                message,
                "flow step 'final': bind gain='start[image]' — the op takes no parameter 'gain'"
            );
        }
        other => panic!("expected an attribute error, got {other:?}"),
    }
}

/// Python raises a bare `KeyError('imge')` here. The step and the keys are named instead.
#[test]
fn a_bind_to_an_entry_the_steps_record_lacks_is_refused_naming_the_keys() {
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("final", OffsetFromItem { item: None })
            .from("start")
            .bind("item", "start[imge]"),
    ];
    let mut flow = Flow::new(steps, None).unwrap();
    match flow.run(seed(0.0)) {
        Err(Error::Key(message)) => assert_eq!(
            message,
            "flow step 'final': bind item='start[imge]' — step 'start' gave no entry 'imge' (keys: ['image', 'label'])"
        ),
        other => panic!("expected a key error, got {other:?}"),
    }
}
