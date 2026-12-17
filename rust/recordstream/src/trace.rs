//! One record's run through a graph, each node's visit kept — `flow/trace.py`'s `Tracer`, for a
//! `flow:` graph: run (pausing before a node), run one node again with new parameters and what
//! follows it, and the whole trace as JSON, arrays summarised and never dumped.

use std::time::Instant;

use indexmap::IndexMap;
use serde_json::{json, Map, Value as Json};

use crate::error::{repr, Error};
use crate::flow::{Descent, Entries, Flow, Watch, Watched};
use crate::graph::{Graph, Rebuilt, Step};
use crate::subgraph::{self, Subgraph};
use crate::value::{Array, Record, Value};

/// How many values an array lists in its summary, at most.
const MAX_LISTED: usize = 8;
/// How long a value's text may be in a summary.
const MAX_REPR: usize = 120;
/// The planes a three-axis array is pictured with.
const PLANES: [usize; 3] = [1, 3, 4];

/// What became of a node.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Paused,
    Ok,
    Dropped,
    Error,
}

impl Status {
    fn word(self) -> &'static str {
        match self {
            Status::Paused => "paused",
            Status::Ok => "ok",
            Status::Dropped => "dropped",
            Status::Error => "error",
        }
    }
}

/// What one visit of a node recorded.
struct NodeTrace {
    op: Option<String>,
    generation: u64,
    params: Json,
    bound: Vec<(String, Value)>,
    input: Record,
    status: Status,
    output: Option<Record>,
    ms: Option<f64>,
    changed: Vec<String>,
    removed: Vec<String>,
    error: Option<String>,
    /// A subgraph node's inner nodes, as its inside ran; empty for any other node.
    inner: Vec<Option<NodeTrace>>,
}

/// The separator of a subgraph node's name and its inner node's: `prep/grey`.
const SEPARATOR: &str = "/";

/// One node as the trace lists it: its name (`prep/grey` inside a subgraph), its place — the
/// position of its step at each level, outermost first — and the names of its inner nodes when
/// its op is a subgraph.
struct Listed {
    name: String,
    path: Vec<usize>,
    inner: Option<Vec<String>>,
}

/// The inside of the subgraph `step` holds, when it holds one: its steps and its flow, under the
/// subgraph's lock for as long as `inside` runs.
fn with_inside<R>(step: &Step, inside: impl FnOnce(&[Step], &mut Flow) -> R) -> Option<R> {
    let subgraph = step.object.as_ref().and_then(Subgraph::of)?;
    let mut subgraph = subgraph
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let parsed = subgraph.ensure().ok()?;
    Some(inside(&parsed.built, &mut parsed.flow))
}

/// Every node of `steps` in pre-order, a subgraph's inner nodes right after it.
fn listing(steps: &[Step], prefix: &str, path: &[usize], listed: &mut Vec<Listed>) {
    for (index, step) in steps.iter().enumerate() {
        let name = format!("{prefix}{}", step.name);
        let mut at = path.to_vec();
        at.push(index);
        let row = listed.len();
        listed.push(Listed {
            name: name.clone(),
            path: at.clone(),
            inner: None,
        });
        with_inside(step, |inner, _| {
            let head = format!("{name}{SEPARATOR}");
            listed[row].inner = Some(
                inner
                    .iter()
                    .map(|step| format!("{head}{}", step.name))
                    .collect(),
            );
            listing(inner, &head, &at, listed);
        });
    }
}

/// The rest of `path` when it leads inside the node `index`.
fn inside(path: &[usize], index: usize) -> Option<&[usize]> {
    path.strip_prefix(&[index][..])
        .filter(|rest| !rest.is_empty())
}

/// The trace kept at `path` among `nodes`.
fn trace_at<'a>(nodes: &'a [Option<NodeTrace>], path: &[usize]) -> Option<&'a NodeTrace> {
    let (first, rest) = path.split_first()?;
    let trace = nodes.get(*first)?.as_ref()?;
    if rest.is_empty() {
        Some(trace)
    } else {
        trace_at(&trace.inner, rest)
    }
}

/// The recorded outputs of the steps of `flow` that a run from `start` reads, by step; refused
/// naming a step whose output is missing.
fn held_before(
    flow: &Flow,
    steps: &[Step],
    nodes: &[Option<NodeTrace>],
    start: usize,
    locate: impl Fn(&str) -> String,
) -> Result<Vec<Option<Record>>, Error> {
    let mut held: Vec<Option<Record>> = steps.iter().map(|_| None).collect();
    for earlier in flow.read_before(start) {
        let recorded = nodes
            .get(earlier)
            .and_then(Option::as_ref)
            .and_then(|trace| trace.output.clone());
        let Some(recorded) = recorded else {
            let name = &steps[earlier].name;
            return Err(Error::Value(format!(
                "{}: {} has no recorded output to continue from",
                locate(name),
                repr(name)
            )));
        };
        held[earlier] = Some(recorded);
    }
    Ok(held)
}

/// One record's run through a [`Graph`], every node's visit kept.
///
/// Each node keeps the record it got, the parameters it ran with, what it made, and what of the
/// record it changed. [`Tracer::rerun_from`] runs one node again with new parameters, and every
/// node after it; the nodes before it keep what they made. [`Tracer::to_json`] answers the trace
/// as Python's `Tracer.to_dict` does.
pub struct Tracer {
    graph: Graph,
    place: String,
    nodes: Vec<Option<NodeTrace>>,
    check: Vec<Json>,
    seed: Record,
    generation: u64,
    paused_at: Option<String>,
    result: Option<Vec<Record>>,
    total_ms: f64,
}

impl std::fmt::Debug for Tracer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tracer")
            .field("where", &self.place)
            .field("generation", &self.generation)
            .finish()
    }
}

impl Tracer {
    /// A tracer of `graph`; `place` names it in what it refuses (the graph's file).
    pub fn new(graph: Graph, place: &str) -> Self {
        let nodes = graph.steps.iter().map(|_| None).collect();
        Self {
            graph,
            place: place.to_owned(),
            nodes,
            check: Vec::new(),
            seed: Record::new(),
            generation: 0,
            paused_at: None,
            result: None,
            total_ms: 0.0,
        }
    }

    /// The names of the nodes, in the order they run: a subgraph's inner nodes right after it,
    /// named `<subgraph>/<inner>` (`prep/grey`).
    pub fn names(&self) -> Vec<String> {
        self.listing()
            .into_iter()
            .map(|listed| listed.name)
            .collect()
    }

    /// Run `seed` through every node; `until` pauses BEFORE the node it names, inside a subgraph
    /// too. A node that refuses is kept with its error, and the error is answered.
    pub fn run(&mut self, seed: Record, until: Option<&str>) -> Result<(), Error> {
        let until = until.map(|node| self.position(node)).transpose()?;
        let (rows, refusal) = self.checked(&seed);
        self.check = rows;
        if let Some(refusal) = refusal {
            return Err(refusal);
        }
        self.nodes.iter_mut().for_each(|node| *node = None);
        self.seed = seed.clone();
        self.generation = 0;
        let held = self.nodes.iter().map(|_| None).collect();
        self.drive(0, Some(seed), held, until.as_deref(), None)
    }

    /// Build `node` again with `params` written over its current values and run from it on.
    ///
    /// A value its class refuses is refused and the trace stays as it was. The nodes before it
    /// do not run again: their recorded outputs feed it. A node inside a subgraph runs again with
    /// the rest of the inside, then the nodes after the subgraph. A node never reached is
    /// refused.
    pub fn rerun_from(&mut self, node: &str, params: &[(&str, Value)]) -> Result<(), Error> {
        let path = self.position(node)?;
        if trace_at(&self.nodes, &path).is_none() {
            return Err(Error::Value(format!(
                "{}: {} was never reached (its status is 'not reached') — run() first",
                self.locate(node),
                repr(node)
            )));
        }
        if !params.is_empty() {
            self.check_params(node, &path, params)?;
            let before = self.rebuild_at(&path, params)?;
            if let Some(refusal) = self.open_at(&path, node) {
                self.restore_at(&path, before);
                return Err(refusal);
            }
            let (rows, refusal) = self.checked(&self.seed);
            if let Some(refusal) = refusal {
                self.restore_at(&path, before);
                return Err(refusal);
            }
            self.check = rows;
        }
        let index = path[0];
        let place = self.place.clone();
        let held = held_before(
            &self.graph.flow,
            &self.graph.steps,
            &self.nodes,
            index,
            |name| format!("{place}:{name}"),
        )?;
        self.generation += 1;
        // a subgraph node run again from inside keeps the inner nodes before the one rerun
        let kept = if path.len() > 1 { index + 1 } else { index };
        for later in &mut self.nodes[kept..] {
            *later = None;
        }
        let seed = (index == 0).then(|| self.seed.clone());
        let resume = (path.len() > 1).then_some(path.as_slice());
        self.drive(index, seed, held, None, resume)
    }

    /// The trace as JSON: `{where, check, nodes, paused_at, result, total_ms}`.
    ///
    /// Each node is `{node, op, status, generation, ms, params, bound, input, output, changed,
    /// removed, in_place, error}`; a node never reached carries only `node`, `op`, `status` and
    /// `generation: null`, a paused node has its `input` and no `output` yet. A subgraph node
    /// carries `inner` (its inner nodes) and is followed by their entries, each with `parent`
    /// (the subgraph node).
    pub fn to_json(&self) -> Json {
        let mut nodes = Vec::new();
        entries(&self.graph.steps, &self.nodes, "", None, &mut nodes);
        json!({
            "where": self.place,
            "check": self.check,
            "nodes": nodes,
            "paused_at": self.paused_at,
            "result": self.result.as_ref().map(|records| {
                records.iter().map(summarize_record).collect::<Vec<_>>()
            }),
            "total_ms": round(self.total_ms, 3),
        })
    }

    fn listing(&self) -> Vec<Listed> {
        let mut listed = Vec::new();
        listing(&self.graph.steps, "", &[], &mut listed);
        listed
    }

    fn position(&self, node: &str) -> Result<Vec<usize>, Error> {
        let listed = self.listing();
        listed
            .iter()
            .find(|listed| listed.name == node)
            .map(|listed| listed.path.clone())
            .ok_or_else(|| {
                Error::Key(format!(
                    "{}: no node {} — the nodes are: {}",
                    self.place,
                    repr(node),
                    listed
                        .iter()
                        .map(|listed| listed.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })
    }

    fn locate(&self, node: &str) -> String {
        format!("{}:{node}", self.place)
    }

    /// The subgraph whose inside holds the steps at `outer` (the path of its node).
    fn subgraph_at(&self, outer: &[usize]) -> Option<std::sync::Arc<std::sync::RwLock<Subgraph>>> {
        let (first, rest) = outer.split_first()?;
        let mut subgraph = self.graph.steps[*first]
            .object
            .as_ref()
            .and_then(Subgraph::of)?;
        for &index in rest {
            let next = {
                let mut held = subgraph
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let parsed = held.ensure().ok()?;
                parsed.built[index].object.as_ref().and_then(Subgraph::of)?
            };
            subgraph = next;
        }
        Some(subgraph)
    }

    /// Run `inside` on the steps and flow of the level that holds the node at `path`.
    fn at_level<R>(&mut self, path: &[usize], inside: impl FnOnce(&mut Level<'_>) -> R) -> R {
        let (outer, _) = path.split_at(path.len() - 1);
        if outer.is_empty() {
            return inside(&mut Level::Graph(&mut self.graph));
        }
        let subgraph = self.subgraph_at(outer).expect("a listed node's subgraph");
        let mut held = subgraph
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inside(&mut Level::Subgraph(&mut held))
    }

    /// Refuse `params` for the node at `path` when its step has no op or its class lacks one.
    fn check_params(
        &mut self,
        node: &str,
        path: &[usize],
        params: &[(&str, Value)],
    ) -> Result<(), Error> {
        let index = path[path.len() - 1];
        let at = self.locate(node);
        self.at_level(path, |level| {
            let (steps, flow) = level.parts()?;
            if !flow.has_op(index) {
                return Err(Error::Type(format!(
                    "{at}: {} is a fan-in step without an op — no parameters to set",
                    repr(node)
                )));
            }
            let step = &steps[index];
            if let Some((name, _)) = params
                .iter()
                .find(|(name, _)| !step.params.iter().any(|param| param == name))
            {
                return Err(Error::Type(format!(
                    "{at}: {} takes no parameter {} (its parameters are: {})",
                    step.op_name().unwrap_or_default(),
                    repr(name),
                    step.params.join(", ")
                )));
            }
            Ok(())
        })
    }

    fn rebuild_at(&mut self, path: &[usize], params: &[(&str, Value)]) -> Result<Rebuilt, Error> {
        let index = path[path.len() - 1];
        let before = self.at_level(path, |level| match level {
            Level::Graph(graph) => graph.rebuild(index, params),
            Level::Subgraph(subgraph) => subgraph.rebuild_inner(index, params),
        })?;
        self.refresh_enclosing(path);
        Ok(before)
    }

    fn restore_at(&mut self, path: &[usize], before: Rebuilt) {
        let index = path[path.len() - 1];
        self.at_level(path, |level| match level {
            Level::Graph(graph) => graph.restore(index, before),
            Level::Subgraph(subgraph) => subgraph.restore_inner(index, before),
        });
        self.refresh_enclosing(path);
    }

    /// After a node inside nested subgraphs was built again, write each enclosing subgraph's
    /// current inside into the marker its own subgraph holds it by, innermost first.
    fn refresh_enclosing(&self, path: &[usize]) {
        for depth in (2..path.len()).rev() {
            if let Some(subgraph) = self.subgraph_at(&path[..depth - 1]) {
                subgraph
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .refresh_inner(path[depth - 1]);
            }
        }
    }

    /// The refusal of the subgraph the node at `path` was built again as, when it is one and its
    /// inside is refused: `prep (a subgraph): …`.
    fn open_at(&mut self, path: &[usize], node: &str) -> Option<Error> {
        let index = path[path.len() - 1];
        self.at_level(path, |level| {
            let (steps, _) = level.parts().ok()?;
            let object = steps[index].object.clone()?;
            subgraph::open_node(&object, node).err()
        })
    }

    /// The check's rows for `seed` and the refusal of the first node whose need is unmet:
    /// [`check_rows`], the seed's entries provided.
    fn checked(&self, seed: &Record) -> (Vec<Json>, Option<Error>) {
        let provided: Vec<&str> = seed.keys().map(String::as_str).collect();
        let (rows, refusal) = check_rows(&self.graph, &provided, &self.place);
        (rows, refusal.map(Error::Value))
    }

    fn drive(
        &mut self,
        start: usize,
        seed: Option<Record>,
        held: Vec<Option<Record>>,
        until: Option<&[usize]>,
        resume: Option<&[usize]>,
    ) -> Result<(), Error> {
        self.result = None;
        self.paused_at = None;
        let started = Instant::now();
        let Tracer {
            graph,
            nodes,
            generation,
            place,
            ..
        } = self;
        let mut recorder = Recorder {
            steps: &graph.steps,
            nodes,
            generation: *generation,
            until,
            resume,
            prefix: String::new(),
            place,
            started: None,
            paused: None,
        };
        let ran = graph.flow.run_watched(start, seed, held, &mut recorder);
        let paused = recorder.paused;
        self.total_ms = started.elapsed().as_secs_f64() * 1e3;
        match ran? {
            Watched::Done(result) => self.result = Some(result.into_iter().collect()),
            Watched::Paused => {
                self.paused_at = paused.and_then(|path| {
                    self.listing()
                        .into_iter()
                        .find(|listed| listed.path == path)
                        .map(|listed| listed.name)
                });
            }
        }
        Ok(())
    }
}

/// The level of the graph a node's step sits in: the graph's own steps, or a subgraph's inside.
enum Level<'a> {
    Graph(&'a mut Graph),
    Subgraph(&'a mut Subgraph),
}

impl Level<'_> {
    fn parts(&mut self) -> Result<(&[Step], &mut Flow), Error> {
        match self {
            Level::Graph(graph) => Ok((&graph.steps, &mut graph.flow)),
            Level::Subgraph(subgraph) => {
                let parsed = subgraph.ensure().map_err(Error::from)?;
                Ok((&parsed.built, &mut parsed.flow))
            }
        }
    }
}

/// What the run tells the trace, node by node.
struct Recorder<'a> {
    steps: &'a [Step],
    nodes: &'a mut [Option<NodeTrace>],
    generation: u64,
    /// The node to pause before, by its path from this level.
    until: Option<&'a [usize]>,
    /// The node a rerun starts from inside a subgraph, by its path from this level.
    resume: Option<&'a [usize]>,
    /// What this level's node names start with: `prep/` inside the subgraph `prep`.
    prefix: String,
    place: &'a str,
    started: Option<Instant>,
    paused: Option<Vec<usize>>,
}

impl Watch for Recorder<'_> {
    fn enter(&mut self, index: usize, record: &Record, bound: &[(String, Value)]) -> bool {
        let step = &self.steps[index];
        let params: Map<String, Json> = step
            .values()
            .iter()
            .map(|(name, value)| (name.clone(), confluid_json(value)))
            .collect();
        let resumed = self
            .resume
            .is_some_and(|path| path.len() > 1 && path[0] == index);
        let inner = match self.nodes[index].take() {
            Some(trace) if resumed => trace.inner,
            _ => Vec::new(),
        };
        self.nodes[index] = Some(NodeTrace {
            op: step.op_name().map(str::to_owned),
            generation: self.generation,
            params: Json::Object(params),
            bound: bound.to_vec(),
            input: record.clone(),
            status: Status::Paused,
            output: None,
            ms: None,
            changed: Vec::new(),
            removed: Vec::new(),
            error: None,
            inner,
        });
        if self.until == Some(&[index][..]) {
            self.paused = Some(vec![index]);
            return true;
        }
        self.started = Some(Instant::now());
        false
    }

    fn leave(&mut self, index: usize, outcome: Result<Option<&Record>, &Error>) {
        let ms = self
            .started
            .take()
            .map(|started| started.elapsed().as_secs_f64() * 1e3);
        let Some(trace) = self.nodes[index].as_mut() else {
            return;
        };
        trace.ms = ms;
        match outcome {
            Err(error) => {
                trace.status = Status::Error;
                trace.error = Some(format!("{}: {}", kind(error), python_str(error)));
            }
            Ok(None) => trace.status = Status::Dropped,
            Ok(Some(result)) => {
                trace.status = Status::Ok;
                trace.changed = result
                    .iter()
                    .filter(|(key, value)| {
                        trace
                            .input
                            .get(*key)
                            .map_or(true, |before| !same(before, value))
                    })
                    .map(|(key, _)| key.clone())
                    .collect();
                trace.removed = trace
                    .input
                    .keys()
                    .filter(|key| !result.contains_key(*key))
                    .cloned()
                    .collect();
                trace.output = Some(result.clone());
            }
        }
    }

    /// A subgraph node's inside runs here, node by node, on the same kernel: each inner node is
    /// kept under the subgraph node's trace.
    fn descend(&mut self, index: usize, record: Record) -> Result<Descent, Error> {
        let step = &self.steps[index];
        let Some(subgraph) = step.object.as_ref().and_then(Subgraph::of) else {
            return Ok(Descent::Declined(record));
        };
        let mut subgraph = subgraph
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let parsed = subgraph.ensure().map_err(Error::from)?;
        let (built, flow) = (&parsed.built, &mut parsed.flow);
        let prefix = format!("{}{}{SEPARATOR}", self.prefix, step.name);
        let until = self.until.and_then(|path| inside(path, index));
        let resume = self.resume.and_then(|path| inside(path, index));
        let trace = self.nodes[index]
            .as_mut()
            .expect("a node is entered before it runs");
        if trace.inner.len() != built.len() {
            trace.inner = built.iter().map(|_| None).collect();
        }
        let (start, seed, held, resume) = match resume {
            Some(path) => {
                let start = path[0];
                let place = self.place;
                let held = held_before(flow, built, &trace.inner, start, |name| {
                    format!("{place}:{prefix}{name}")
                })?;
                let kept = if path.len() > 1 { start + 1 } else { start };
                for later in &mut trace.inner[kept..] {
                    *later = None;
                }
                let seed = (start == 0).then_some(record);
                (start, seed, held, (path.len() > 1).then_some(path))
            }
            None => {
                trace.inner.iter_mut().for_each(|node| *node = None);
                (0, Some(record), built.iter().map(|_| None).collect(), None)
            }
        };
        let mut child = Recorder {
            steps: built,
            nodes: &mut trace.inner,
            generation: self.generation,
            until,
            resume,
            prefix,
            place: self.place,
            started: None,
            paused: None,
        };
        let ran = flow.run_watched(start, seed, held, &mut child)?;
        match ran {
            Watched::Done(result) => Ok(Descent::Ran(result)),
            Watched::Paused => {
                let mut path = vec![index];
                path.extend(child.paused.unwrap_or_default());
                self.paused = Some(path);
                Ok(Descent::Paused)
            }
        }
    }
}

/// The Python exception a refusal stands for.
fn kind(error: &Error) -> &'static str {
    match error {
        Error::Value(_) => "ValueError",
        Error::Type(_) => "TypeError",
        Error::Attribute(_) => "AttributeError",
        Error::Key(_) => "KeyError",
        Error::StepReference(_) => "StepReferenceError",
    }
}

/// A refusal as Python's `str()` writes it: a `KeyError` quotes its message.
fn python_str(error: &Error) -> String {
    match error {
        Error::Key(message) => repr(message),
        other => other.to_string(),
    }
}

/// Whether an op handed `before` on unchanged: the same array or item, or an equal plain value.
fn same(before: &Value, after: &Value) -> bool {
    match (before, after) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
        (Value::Text(a), Value::Text(b)) => a == b,
        (Value::List(a), Value::List(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Map(a), Value::Map(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|((ka, va), (kb, vb))| ka == kb && same(va, vb))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.shape() == b.shape() && a.dtype() == b.dtype() && data_ptr(a) == data_ptr(b)
        }
        (Value::Item(a), Value::Item(b)) => std::sync::Arc::ptr_eq(a, b),
        _ => false,
    }
}

fn data_ptr(array: &Array) -> *const u8 {
    match array {
        Array::Float32(data) => data.as_ptr().cast(),
        Array::Float64(data) => data.as_ptr().cast(),
        Array::Complex64(data) => data.as_ptr().cast(),
        Array::Complex128(data) => data.as_ptr().cast(),
    }
}

/// The entries of the nodes of `steps` in pre-order, a subgraph's inner nodes right after it.
fn entries(
    steps: &[Step],
    traces: &[Option<NodeTrace>],
    prefix: &str,
    parent: Option<&str>,
    out: &mut Vec<Json>,
) {
    for (index, step) in steps.iter().enumerate() {
        let name = format!("{prefix}{}", step.name);
        let trace = traces.get(index).and_then(Option::as_ref);
        let mut entry = node_entry(&name, step, trace);
        if let Some(parent) = parent {
            entry["parent"] = json!(parent);
        }
        let row = out.len();
        out.push(entry);
        with_inside(step, |inner, _| {
            let head = format!("{name}{SEPARATOR}");
            out[row]["inner"] = json!(inner
                .iter()
                .map(|step| format!("{head}{}", step.name))
                .collect::<Vec<_>>());
            let traces = trace.map_or(&[][..], |trace| &trace.inner);
            entries(inner, traces, &head, Some(&name), out);
        });
    }
}

fn node_entry(name: &str, step: &Step, trace: Option<&NodeTrace>) -> Json {
    let Some(trace) = trace else {
        return json!({
            "node": name,
            "op": step.op_name(),
            "status": "not reached",
            "generation": null,
        });
    };
    let mut node = Map::new();
    node.insert("node".into(), json!(name));
    node.insert("op".into(), json!(trace.op));
    node.insert("status".into(), json!(trace.status.word()));
    node.insert("generation".into(), json!(trace.generation));
    node.insert("ms".into(), json!(trace.ms.map(|ms| round(ms, 3))));
    node.insert("params".into(), trace.params.clone());
    let bound: Map<String, Json> = trace
        .bound
        .iter()
        .map(|(name, value)| (name.clone(), jsonable(value)))
        .collect();
    node.insert("bound".into(), Json::Object(bound));
    node.insert("input".into(), summarize_record(&trace.input));
    if matches!(trace.status, Status::Ok | Status::Dropped) {
        node.insert(
            "output".into(),
            trace.output.as_ref().map_or(Json::Null, summarize_record),
        );
        node.insert("changed".into(), json!(trace.changed));
        node.insert("removed".into(), json!(trace.removed));
        // an op takes its record by value: it never edits the record the node received
        node.insert("in_place".into(), json!(false));
    }
    if let Some(error) = &trace.error {
        node.insert("error".into(), json!(error));
    }
    Json::Object(node)
}

fn round(value: f64, places: i32) -> f64 {
    let scale = 10_f64.powi(places);
    (value * scale).round() / scale
}

fn clip(text: &str) -> String {
    match text.char_indices().nth(MAX_REPR) {
        Some((cut, _)) => format!("{}…", &text[..cut]),
        None => text.to_owned(),
    }
}

/// A float as JSON: itself, or its name (`nan`, `inf`, `-inf`), which JSON has no spelling for.
fn number(value: f64) -> Json {
    if value.is_finite() {
        json!(value)
    } else if value.is_nan() {
        json!("nan")
    } else if value > 0.0 {
        json!("inf")
    } else {
        json!("-inf")
    }
}

/// A plain-JSON rendering of any value: scalars as they are, arrays summarised, an item by its
/// text (`_jsonable`).
fn jsonable(value: &Value) -> Json {
    match value {
        Value::Null => Json::Null,
        Value::Bool(flag) => json!(flag),
        Value::Int(whole) => json!(whole),
        Value::Float(real) => number(*real),
        Value::Text(text) => json!(text),
        Value::List(members) => Json::Array(members.iter().map(jsonable).collect()),
        Value::Map(record) => Json::Object(
            record
                .iter()
                .map(|(key, member)| (key.clone(), jsonable(member)))
                .collect(),
        ),
        Value::Array(array) => Json::Object(summarize_array(array)),
        Value::Item(item) => json!(clip(&format!("{item:?}"))),
    }
}

/// One of confluid's values as JSON: a parameter's value.
pub(crate) fn confluid_json(value: &confluid::Value) -> Json {
    match value {
        confluid::Value::Null => Json::Null,
        confluid::Value::Bool(flag) => json!(flag),
        confluid::Value::Int(whole) => json!(whole),
        confluid::Value::Float(real) => number(*real),
        confluid::Value::Str(text) => json!(text),
        confluid::Value::Seq(members) => Json::Array(members.iter().map(confluid_json).collect()),
        confluid::Value::Map(mapping) => Json::Object(
            mapping
                .iter()
                .map(|(key, member)| (key.to_key_string(), confluid_json(member)))
                .collect(),
        ),
        // an op held in a parameter (a subgraph's steps): Python's repr of the object, without the
        // address, which is the process's own
        confluid::Value::Target(marker) => {
            let target = marker
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .target
                .clone();
            let name = confluid::global_registry()
                .get_entry(&target, None, None)
                .ok()
                .flatten()
                .map_or(target, |entry| entry.name);
            json!(clip(&format!("<{name} object>")))
        }
        other => json!(clip(&other.short_display())),
    }
}

/// Shape, dtype and range of an array; the values themselves only when there are very few.
fn summarize_array(array: &Array) -> Map<String, Json> {
    let mut summary = Map::new();
    summary.insert("shape".into(), json!(array.shape()));
    summary.insert("dtype".into(), json!(array.dtype()));
    if array.is_empty() {
        return summary;
    }
    match array {
        Array::Float32(data) => real_range(&mut summary, data.iter().map(|&x| f64::from(x))),
        Array::Float64(data) => real_range(&mut summary, data.iter().copied()),
        Array::Complex64(data) => complex_range(
            &mut summary,
            data.iter().map(|z| f64::from(z.re).hypot(f64::from(z.im))),
        ),
        Array::Complex128(data) => {
            complex_range(&mut summary, data.iter().map(|z| z.re.hypot(z.im)))
        }
    }
    if array.len() <= MAX_LISTED {
        let shape = array.shape().to_vec();
        let flat: Vec<Json> = match array {
            Array::Float32(data) => data.iter().map(|&x| number(f64::from(x))).collect(),
            Array::Float64(data) => data.iter().map(|&x| number(x)).collect(),
            Array::Complex64(data) => data
                .iter()
                .map(|z| json!(complex_repr(f64::from(z.re), f64::from(z.im))))
                .collect(),
            Array::Complex128(data) => data
                .iter()
                .map(|z| json!(complex_repr(z.re, z.im)))
                .collect(),
        };
        summary.insert("values".into(), nested(&shape, &mut flat.into_iter()));
    }
    summary
}

fn real_range(summary: &mut Map<String, Json>, values: impl Iterator<Item = f64>) {
    let (mut low, mut high, mut finite, mut count) = (f64::INFINITY, f64::NEG_INFINITY, 0, 0);
    for value in values {
        count += 1;
        if value.is_finite() {
            finite += 1;
            low = low.min(value);
            high = high.max(value);
        }
    }
    if finite > 0 {
        summary.insert("min".into(), json!(low));
        summary.insert("max".into(), json!(high));
    }
    if finite < count {
        summary.insert("non_finite".into(), json!(count - finite));
    }
}

fn complex_range(summary: &mut Map<String, Json>, magnitudes: impl Iterator<Item = f64>) {
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for magnitude in magnitudes {
        // numpy's min and max answer nan when any element is nan
        if magnitude.is_nan() || low.is_nan() {
            low = f64::NAN;
            high = f64::NAN;
            continue;
        }
        low = low.min(magnitude);
        high = high.max(magnitude);
    }
    summary.insert("abs_min".into(), number(low));
    summary.insert("abs_max".into(), number(high));
}

/// The flat values laid out in nested lists of `shape`, as numpy's `tolist` gives them.
fn nested(shape: &[usize], flat: &mut impl Iterator<Item = Json>) -> Json {
    match shape.split_first() {
        None => flat.next().unwrap_or(Json::Null),
        Some((&count, rest)) => Json::Array((0..count).map(|_| nested(rest, flat)).collect()),
    }
}

/// The check of `graph`'s chain with the entries `provided` (`Tracer.check`): one row per node
/// in schedule order, and the refusal of the first node whose need is unmet, located
/// `<place>:<node>`. Each node is checked with [`check_chain`] over the nodes whose records reach
/// it — its lineage — and itself. The rows stop at a refused node.
pub(crate) fn check_rows(
    graph: &Graph,
    provided: &[&str],
    place: &str,
) -> (Vec<Json>, Option<String>) {
    let mut rows = Vec::new();
    let provided: Vec<String> = provided.iter().map(|entry| (*entry).to_owned()).collect();
    let refusal = check_level(
        &graph.flow,
        &graph.steps,
        Reaching {
            provided: &provided,
            raised: &[],
        },
        place,
        "",
        None,
        &mut rows,
    )
    .err();
    (rows, refusal)
}

/// What reaches a level from before it: the record's entries, and the outcomes raised.
struct Reaching<'a> {
    provided: &'a [String],
    raised: &'a [String],
}

/// [`check_rows`] for one level: the steps of a flow, or a subgraph's inside, whose node names
/// start with `prefix`. A subgraph's inner rows follow its own, checked with what reaches the
/// subgraph; a refusal inside is the one answered, since it names the node that needs the entry.
fn check_level(
    flow: &Flow,
    steps: &[Step],
    reaching: Reaching,
    place: &str,
    prefix: &str,
    parent: Option<&str>,
    rows: &mut Vec<Json>,
) -> Result<(), String> {
    let Reaching { provided, raised } = reaching;
    let provided: Vec<&str> = provided.iter().map(String::as_str).collect();
    let declared: Vec<Declared> = (0..steps.len())
        .map(|index| {
            let op = flow.op(index);
            Declared {
                name: steps[index].op_name().unwrap_or_default().to_owned(),
                consumes: op.and_then(|op| op.consumes()),
                produces: op.and_then(|op| op.produces()),
                flags: op.map(|op| op.flags()).unwrap_or_default(),
                requires: op.map(|op| op.requires()).unwrap_or_default(),
            }
        })
        .collect();
    for (index, lineage) in flow.lineages().into_iter().enumerate() {
        let step = &steps[index];
        let name = format!("{prefix}{}", step.name);
        let with_op: Vec<usize> = lineage
            .into_iter()
            .filter(|&earlier| flow.op(earlier).is_some())
            .collect();
        let mut available: Vec<String> = provided.iter().map(|entry| (*entry).to_owned()).collect();
        for &earlier in &with_op {
            for entry in declared[earlier]
                .produces
                .iter()
                .flat_map(|produces| produces.keys())
            {
                available.push(entry.clone());
            }
        }
        available.sort_unstable();
        available.dedup();
        let entries = |declared: &Option<Entries>| {
            declared
                .as_ref()
                .map_or(Json::Null, |entries| json!(entries))
        };
        let mut row = json!({
            "node": name,
            "op": step.op_name(),
            "available": available,
            "consumes": entries(&declared[index].consumes),
            "produces": entries(&declared[index].produces),
            "complete": true,
            "verdict": "ok",
        });
        if let Some(parent) = parent {
            row["parent"] = json!(parent);
        }
        let mut refusal = None;
        if flow.op(index).is_some() {
            let chain: Vec<&Declared> = with_op
                .iter()
                .chain([&index])
                .map(|&at| &declared[at])
                .collect();
            if let Err(refused) = check_chain(&chain, &provided, raised, &format!("{place}:{name}"))
            {
                row["verdict"] = json!("refused");
                row["error"] = json!(refused);
                refusal = Some(refused);
            }
        }
        let head = format!("{name}{SEPARATOR}");
        let names = with_inside(step, |inner, _| {
            inner
                .iter()
                .map(|step| format!("{head}{}", step.name))
                .collect::<Vec<_>>()
        });
        if let Some(names) = names {
            row["inner"] = json!(names);
        }
        rows.push(row);
        let before: Vec<String> = with_op
            .iter()
            .flat_map(|&earlier| &declared[earlier].flags)
            .chain(raised)
            .cloned()
            .collect();
        let inside = with_inside(step, |inner, inner_flow| {
            check_level(
                inner_flow,
                inner,
                Reaching {
                    provided: &available,
                    raised: &before,
                },
                place,
                &head,
                Some(&name),
                rows,
            )
        });
        if let Some(Err(refused)) = inside {
            return Err(refused);
        }
        if let Some(refused) = refusal {
            return Err(refused);
        }
    }
    Ok(())
}

/// One op as the chain check reads it: its name, the entries it consumes and produces, the
/// outcomes it raises and the one it hangs off.
#[derive(Default)]
pub(crate) struct Declared {
    name: String,
    consumes: Option<Entries>,
    produces: Option<Entries>,
    flags: Vec<String>,
    requires: String,
}

/// Check that a chain holds together BEFORE it runs (`check_chain`): every entry an op
/// consumes is `provided` or produced by an op before it, the outcome it hangs off is `raised`
/// before the chain or by an op before it, and no outcome is raised twice. The refusal names the
/// op and the entry, and says whether an op produces it LATER; `place` comes first in it.
pub(crate) fn check_chain(
    ops: &[&Declared],
    provided: &[&str],
    raised: &[String],
    place: &str,
) -> Result<(), String> {
    let prefix = if place.is_empty() {
        String::new()
    } else {
        format!("{place}: ")
    };
    let mut available: Vec<String> = provided.iter().map(|entry| (*entry).to_owned()).collect();
    let mut written: IndexMap<&str, &str> = IndexMap::new();
    let mut raised_by: IndexMap<&str, &str> = raised
        .iter()
        .map(|flag| (flag.as_str(), "a node before this chain"))
        .collect();
    for Declared { name, produces, .. } in ops {
        for entry in produces.iter().flat_map(|produces| produces.keys()) {
            written.entry(entry.as_str()).or_insert(name.as_str());
        }
    }
    for Declared {
        name,
        consumes,
        produces,
        flags,
        requires,
    } in ops
    {
        for entry in consumes.iter().flat_map(|consumes| consumes.keys()) {
            if available.contains(entry) {
                continue;
            }
            let from = match written.get(entry.as_str()) {
                Some(later) => {
                    format!("{later} produces it, but LATER in the chain — move it before {name}")
                }
                None => {
                    let mut sorted = available.clone();
                    sorted.sort_unstable();
                    let has = if sorted.is_empty() {
                        "nothing".to_owned()
                    } else {
                        sorted.join(", ")
                    };
                    format!(
                        "the chain has {has} at that point (an op that DOES write it must declare \
                         it in `produces`)"
                    )
                }
            };
            return Err(format!(
                "{prefix}{name} needs the record entry {}, which nothing before it produces — {from}",
                repr(entry)
            ));
        }
        if !requires.is_empty() && !raised_by.contains_key(requires.as_str()) {
            let mut known: Vec<&str> = raised_by.keys().copied().collect();
            known.sort_unstable();
            return Err(format!(
                "{prefix}{name} is gated on the flag {}, which no node before it raises — the flags \
                 available at that point are: {}",
                repr(requires),
                if known.is_empty() {
                    "none".to_owned()
                } else {
                    known.join(", ")
                }
            ));
        }
        for flag in flags {
            if let Some(other) = raised_by.insert(flag, name) {
                return Err(format!(
                    "{prefix}the flag {} is declared by both {other} and {name} — a gate naming it \
                     could not say which node decided it, so declare it once",
                    repr(flag)
                ));
            }
        }
        available.extend(
            produces
                .iter()
                .flat_map(|produces| produces.keys().cloned()),
        );
    }
    Ok(())
}

/// A complex number as Python's `repr` writes it: `(1+2j)`, `1j`, `(1.5-0j)`.
fn complex_repr(re: f64, im: f64) -> String {
    let imag = float_repr(im);
    if re == 0.0 && re.is_sign_positive() {
        return format!("{imag}j");
    }
    let sign = if !im.is_nan() && im.is_sign_negative() {
        ""
    } else {
        "+"
    };
    format!("({}{sign}{imag}j)", float_repr(re))
}

/// A float as Python's `repr` writes it without a forced `.0`, as a complex number's parts are.
fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.into();
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..16).contains(&exponent) {
        let plain = format!("{value}");
        return plain
            .strip_suffix(".0")
            .map_or(plain.clone(), str::to_owned);
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

/// One record value as JSON: its type and its payload summarised (`_summarize_value`).
fn summarize_value(value: &Value) -> Json {
    let mut summary = Map::new();
    summary.insert("type".into(), json!(value.type_name()));
    match value {
        Value::Array(array) => {
            let shape = array.shape();
            let real = matches!(array, Array::Float32(_) | Array::Float64(_));
            let raster = shape.len() == 2 || (shape.len() == 3 && PLANES.contains(&shape[2]));
            if real && !array.is_empty() && raster {
                summary.insert("picture".into(), json!(true));
            }
            summary.extend(summarize_array(array));
        }
        Value::Item(item) => {
            summary.insert("repr".into(), json!(clip(&format!("{item:?}"))));
        }
        plain => {
            summary.insert("value".into(), jsonable(plain));
        }
    }
    Json::Object(summary)
}

fn summarize_record(record: &Record) -> Json {
    Json::Object(
        record
            .iter()
            .map(|(key, value)| (key.clone(), summarize_value(value)))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // Python: repr(complex(1, 2)), repr(1j), repr(complex(1.5, -0.0)), repr(complex(-1, 1e20))
    #[test]
    fn a_complex_number_is_written_as_python_writes_it() {
        assert_eq!(complex_repr(1.0, 2.0), "(1+2j)");
        assert_eq!(complex_repr(0.0, 1.0), "1j");
        assert_eq!(complex_repr(1.5, -0.0), "(1.5-0j)");
        assert_eq!(complex_repr(-1.0, 1e20), "(-1+1e+20j)");
        assert_eq!(complex_repr(0.25, 1e-5), "(0.25+1e-05j)");
    }
}

#[cfg(test)]
mod chain_tests {
    use super::{check_chain, Declared};
    use crate::flow::Entries;

    fn entries(names: &[&str]) -> Option<Entries> {
        Some(
            names
                .iter()
                .map(|name| ((*name).to_owned(), "Any".to_owned()))
                .collect(),
        )
    }

    fn measure() -> Declared {
        Declared {
            name: "Measure".into(),
            consumes: entries(&["signal"]),
            produces: entries(&["clock"]),
            ..Declared::default()
        }
    }

    fn classify() -> Declared {
        Declared {
            name: "Classify".into(),
            consumes: entries(&["clock"]),
            ..Declared::default()
        }
    }

    // Python: tests/test_chain_contract.py::test_a_need_nothing_produces_names_the_node_and_the_key
    #[test]
    fn a_need_nothing_produces_names_the_node_and_the_key() {
        let refused = check_chain(&[&classify()], &["signal"], &[], "").unwrap_err();
        assert_eq!(
            refused,
            "Classify needs the record entry 'clock', which nothing before it produces — the chain \
             has signal at that point (an op that DOES write it must declare it in `produces`)"
        );
        assert!(check_chain(&[&measure(), &classify()], &["signal"], &[], "").is_ok());
    }

    // Python: tests/test_chain_contract.py::test_the_message_says_where_the_chain_stands
    #[test]
    fn the_message_says_where_the_chain_stands() {
        let refused = check_chain(&[&measure(), &classify()], &[], &[], "view.yaml").unwrap_err();
        assert!(refused.starts_with("view.yaml: Measure needs the record entry 'signal'"));
        assert!(refused.ends_with("the chain has nothing at that point (an op that DOES write it must declare it in `produces`)"));
    }

    // Python: tests/test_chain_contract.py::test_a_producer_further_down_the_chain_does_not_count
    #[test]
    fn a_producer_further_down_the_chain_does_not_count() {
        let refused = check_chain(&[&classify(), &measure()], &["signal"], &[], "").unwrap_err();
        assert!(refused
            .ends_with("Measure produces it, but LATER in the chain — move it before Classify"));
    }

    // Python: tests/test_chain_contract.py::test_a_gate_may_name_a_flag_raised_before_the_chain,
    // ::test_the_flags_raised_before_are_listed_when_a_gate_names_another
    #[test]
    fn a_gate_may_name_a_flag_raised_before_the_chain() {
        let gated = |flag: &str| Declared {
            name: "When".into(),
            requires: flag.to_owned(),
            ..Declared::default()
        };
        let raised = ["high".to_owned()];
        assert!(check_chain(&[&gated("high")], &[], &raised, "").is_ok());
        let refused = check_chain(&[&gated("low")], &[], &raised, "").unwrap_err();
        assert!(refused.ends_with("the flags available at that point are: high"));
    }
}
