//! `box_fill` / `fill`: where a pane graph says its box goes.
//!
//! The rule is Python's (`recordstream/flow/box.py`, `tests/test_flow_box.py::TestTheGraphStatesItsBox`): the
//! graph's `app: box` names, per axis, the pair of parameters that take the box, and `fill` sets
//! them on every node holding both. Each refusal carries Python's words.

use std::cell::RefCell;
use std::collections::BTreeMap;

use confluid::parse_confluid_yaml;
use recordstream::{box_fill, fill, BoxEdges, BoxFill, BoxNode, Error, Growth};

const FILL: &str = "box: {y: [start_s, stop_s], x: [f0_hz, f1_hz]}";
const GROW: &str =
    "grow: {step: 0.05, max: 0.25, named: answer.annotation.label, refused: answer.refused}";
const BOX: BoxEdges = BoxEdges {
    y: Some((1.0, 2.0)),
    x: Some((100.0, 108.0)),
};

/// A node that holds some parameters, as an op built from a graph does.
struct Node(RefCell<BTreeMap<&'static str, f64>>);

impl Node {
    fn new(params: &[(&'static str, f64)]) -> Self {
        Node(RefCell::new(params.iter().copied().collect()))
    }

    fn get(&self, name: &str) -> f64 {
        self.0.borrow()[name]
    }
}

impl BoxNode for Node {
    fn has(&self, name: &str) -> bool {
        self.0.borrow().contains_key(name)
    }

    fn set(&self, name: &str, value: f64) -> Result<(), Error> {
        *self.0.borrow_mut().get_mut(name).expect("asked by has") = value;
        Ok(())
    }
}

fn nodes() -> Vec<Node> {
    vec![
        Node::new(&[("start_s", 0.0), ("stop_s", 0.0)]),
        Node::new(&[("f0_hz", 0.0), ("f1_hz", 0.0)]),
        Node::new(&[("f0_hz", -1.0)]),
    ]
}

fn stated(app: &str) -> Result<BoxFill, Error> {
    let text = format!("app:\n  {app}\nflow: {{}}\n");
    let document = parse_confluid_yaml(&text, Some("view_probe.yaml".into())).expect("valid YAML");
    box_fill(&document, "view_probe.yaml")
}

fn refusal(app: &str) -> String {
    match stated(app) {
        Err(Error::Value(message)) => message,
        other => panic!("{app}: expected a ValueError, got {other:?}"),
    }
}

/// The box of a graph whose contract writes `blocks`, its `app:` block holding `app`.
fn selected(blocks: &str, app: &str) -> Result<BoxFill, Error> {
    let text = format!(
        "app: {{{app}}}\nflow: {{}}\ncontract: !class:recordstream.ops.contract.GraphContract\n{blocks}"
    );
    let document = parse_confluid_yaml(&text, Some("view_probe.yaml".into())).expect("valid YAML");
    box_fill(&document, "view_probe.yaml")
}

const TAKEN: &str =
    "  takes:\n    selection:\n      y: [start_s, stop_s]\n      x: [f0_hz, f1_hz]\n";
const GROWN: &str = "      grow: {step: 0.05, max: 0.25, stop: answer.refused}\n";
const NAMED: &str = "  gives: {label: answer.annotation.label}\n";

// Python: the selection a contract takes is the box the graph states (test_flow_box.py)
#[test]
fn a_contracts_selection_is_the_box() {
    let stated_in_app = stated(&format!("{FILL}\n  {GROW}")).unwrap();
    let taken = selected(&format!("{TAKEN}{GROWN}{NAMED}"), "").unwrap();
    assert_eq!(taken.pairs, stated_in_app.pairs);
    assert_eq!(taken.grow, stated_in_app.grow);
    assert_eq!(selected(TAKEN, "").unwrap().grow, None);
}

// Python: the same refusals, word for word (recordstream/flow/box.py)
#[test]
fn a_selection_that_cannot_be_a_box_is_refused() {
    for (blocks, app, said) in [
        (
            TAKEN.to_owned(),
            FILL,
            "view_probe.yaml: the graph states its box twice, as app: box and as the selection \
             its contract takes",
        ),
        (
            format!("{TAKEN}{GROWN}"),
            "",
            "view_probe.yaml: the selection grows until the graph names something — say where \
             under gives: label",
        ),
        (
            TAKEN.replace("y:", "depth:"),
            "",
            "view_probe.yaml: graph contract: takes a selection over 'depth' — an axis of a box \
             is one of: y, x",
        ),
    ] {
        match selected(&blocks, app) {
            Err(Error::Value(message)) => assert_eq!(message, said),
            other => panic!("{blocks}: expected a ValueError, got {other:?}"),
        }
    }
}

// Python: test_the_declaration_is_read_as_written
#[test]
fn the_declaration_is_read_as_written() {
    let declared = stated(&format!("{FILL}\n  {GROW}")).unwrap();
    let pairs: Vec<_> = declared
        .pairs
        .iter()
        .map(|(axis, (low, high))| (axis.as_str(), low.as_str(), high.as_str()))
        .collect();
    assert_eq!(pairs, [("y", "start_s", "stop_s"), ("x", "f0_hz", "f1_hz")]);
    assert_eq!(
        declared.grow,
        Some(Growth {
            step: 0.05,
            max: 0.25,
            named: "answer.annotation.label".into(),
            refused: "answer.refused".into(),
        })
    );
}

#[test]
fn a_graph_stating_no_growth_has_none_and_a_refusal_path_is_optional() {
    assert_eq!(stated(FILL).unwrap().grow, None);
    let grow = stated(&format!("{FILL}\n  grow: {{step: 0, max: 1, named: a.b}}"))
        .unwrap()
        .grow
        .unwrap();
    assert_eq!((grow.step, grow.max, grow.refused.as_str()), (0.0, 1.0, ""));
}

// Python: test_every_node_holding_both_names_of_a_pair_takes_the_box_a_subgraphs_steps_too
#[test]
fn every_node_holding_both_names_of_a_pair_takes_the_box() {
    let nodes = nodes();
    fill(&nodes, &stated(FILL).unwrap(), &BOX).unwrap();
    assert_eq!(
        (nodes[0].get("start_s"), nodes[0].get("stop_s")),
        (1.0, 2.0)
    );
    assert_eq!(
        (nodes[1].get("f0_hz"), nodes[1].get("f1_hz")),
        (100.0, 108.0)
    );
    assert_eq!(
        nodes[2].get("f0_hz"),
        -1.0,
        "one name of the pair is no box node"
    );
}

// Python: test_the_fill_is_read_off_the_graph_never_off_an_attribute_name_of_its_own
#[test]
fn the_fill_is_read_off_the_graph_never_off_a_parameter_name_of_its_own() {
    let nodes = nodes();
    fill(
        &nodes,
        &stated("box: {y: [start_s, stop_s]}").unwrap(),
        &BOX,
    )
    .unwrap();
    assert_eq!(
        (nodes[1].get("f0_hz"), nodes[1].get("f1_hz")),
        (0.0, 0.0),
        "the graph names no x pair, so no band is filled"
    );
}

#[test]
fn an_axis_the_box_does_not_have_is_left_as_it_is() {
    let nodes = nodes();
    let span_only = BoxEdges {
        y: Some((1.0, 2.0)),
        x: None,
    };
    fill(&nodes, &stated(FILL).unwrap(), &span_only).unwrap();
    assert_eq!(
        (nodes[0].get("start_s"), nodes[0].get("stop_s")),
        (1.0, 2.0)
    );
    assert_eq!((nodes[1].get("f0_hz"), nodes[1].get("f1_hz")), (0.0, 0.0));
}

// Python: test_a_graph_whose_box_reaches_no_node_is_refused
#[test]
fn a_graph_whose_box_reaches_no_node_is_refused() {
    let nodes = nodes();
    let declared = stated("box: {y: [t0, t1]}").unwrap();
    let Err(Error::Value(message)) = fill(&nodes, &declared, &BOX) else {
        panic!("expected a ValueError");
    };
    assert_eq!(
        message,
        "no node of the pane takes t0 and t1 — the box's span reaches nothing"
    );
}

// Python: test_a_graph_stating_no_box_is_refused_naming_the_file
#[test]
fn a_graph_stating_no_box_is_refused_naming_the_file() {
    assert_eq!(
        refusal("note: shown"),
        "view_probe.yaml: the graph states no app: box — which of its parameters take the box's span"
    );
}

// Python: test_a_malformed_block_is_refused_where_the_pane_is_opened
#[test]
fn a_malformed_block_is_refused_in_pythons_words() {
    assert_eq!(
        refusal("box: {y: [start_s]}"),
        "view_probe.yaml: app: box: y is ['start_s'] — the two parameter names its low and high edge set"
    );
    assert_eq!(
        refusal("box: {z: [a, b]}"),
        "view_probe.yaml: app: box names the axis 'z' — a box has y, x"
    );
    assert_eq!(
        refusal("box: [start_s, stop_s]"),
        "view_probe.yaml: app: box is ['start_s', 'stop_s'] — a map of axis (y, x) to the two parameter names it fills"
    );
    assert_eq!(
        refusal(&format!("{FILL}\n  grow: {{step: 0.05}}")),
        "view_probe.yaml: app: grow is {'step': 0.05} — {step, max, named: <path of what names>, refused: <path>}"
    );
    assert_eq!(
        refusal(&format!(
            "{FILL}\n  grow: {{step: -0.1, max: 0.25, named: answer.annotation.label}}"
        )),
        "view_probe.yaml: app: grow: step is -0.1 — a number of 0 or more (0.05 is 5 %)"
    );
    assert_eq!(
        refusal(&format!("{FILL}\n  grow: {{step: 0.05, named: a.b}}")),
        "view_probe.yaml: app: grow: max is None — a number of 0 or more (0.05 is 5 %)"
    );
    assert_eq!(
        refusal(&format!(
            "{FILL}\n  grow: {{step: 0.05, max: true, named: a.b}}"
        )),
        "view_probe.yaml: app: grow: max is True — a number of 0 or more (0.05 is 5 %)"
    );
    assert_eq!(
        refusal(&format!(
            "{FILL}\n  grow: {{step: 0.05, max: 0.25, named: a.b, refused: [x]}}"
        )),
        "view_probe.yaml: app: grow: refused is ['x'] — the dotted path of a refusal in the record"
    );
}
