//! One record's run through a graph, each node's visit kept — `flow/trace.py`'s `Tracer`, for a
//! `flow:` graph: run (pausing before a node), run one node again with new parameters and what
//! follows it, and the whole trace as JSON, arrays summarised and never dumped.

use std::time::Instant;

use serde_json::{json, Map, Value as Json};

use crate::error::{repr, Error};
use crate::flow::{Watch, Watched};
use crate::graph::{Graph, Step};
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

    /// The names of the nodes, in the order they run.
    pub fn names(&self) -> Vec<&str> {
        self.graph.step_names()
    }

    /// Run `seed` through every node; `until` pauses BEFORE the node it names. A node that
    /// refuses is kept with its error, and the error is answered.
    pub fn run(&mut self, seed: Record, until: Option<&str>) -> Result<(), Error> {
        let until = until.map(|node| self.position(node)).transpose()?;
        self.check = self.checked(&seed);
        self.nodes.iter_mut().for_each(|node| *node = None);
        self.seed = seed.clone();
        self.generation = 0;
        let held = self.nodes.iter().map(|_| None).collect();
        self.drive(0, Some(seed), held, until)
    }

    /// Build `node` again with `params` written over its current values and run from it on.
    ///
    /// A value its class refuses is refused and the trace stays as it was. The nodes before it
    /// do not run again: their recorded outputs feed it. A node never reached is refused.
    pub fn rerun_from(&mut self, node: &str, params: &[(&str, Value)]) -> Result<(), Error> {
        let index = self.position(node)?;
        if self.nodes[index].is_none() {
            return Err(Error::Value(format!(
                "{}: {} was never reached (its status is 'not reached') — run() first",
                self.locate(node),
                repr(node)
            )));
        }
        if !params.is_empty() {
            if !self.graph.flow.has_op(index) {
                return Err(Error::Type(format!(
                    "{}: {} is a fan-in step without an op — no parameters to set",
                    self.locate(node),
                    repr(node)
                )));
            }
            let step = &self.graph.steps[index];
            if let Some((name, _)) = params
                .iter()
                .find(|(name, _)| !step.params.iter().any(|param| param == name))
            {
                return Err(Error::Type(format!(
                    "{}: {} takes no parameter {} (its parameters are: {})",
                    self.locate(node),
                    step.op_name().unwrap_or_default(),
                    repr(name),
                    step.params.join(", ")
                )));
            }
            self.graph.rebuild(index, params)?;
            self.check = self.checked(&self.seed);
        }
        let mut held: Vec<Option<Record>> = self.nodes.iter().map(|_| None).collect();
        for earlier in self.graph.flow.read_before(index) {
            let recorded = self.nodes[earlier]
                .as_ref()
                .and_then(|trace| trace.output.clone());
            let Some(recorded) = recorded else {
                let name = &self.graph.steps[earlier].name;
                return Err(Error::Value(format!(
                    "{}: {} has no recorded output to continue from",
                    self.locate(name),
                    repr(name)
                )));
            };
            held[earlier] = Some(recorded);
        }
        self.generation += 1;
        for later in &mut self.nodes[index..] {
            *later = None;
        }
        let seed = (index == 0).then(|| self.seed.clone());
        self.drive(index, seed, held, None)
    }

    /// The trace as JSON: `{where, check, nodes, paused_at, result, total_ms}`.
    ///
    /// Each node is `{node, op, status, generation, ms, params, bound, input, output, changed,
    /// removed, in_place, error}`; a node never reached carries only `node`, `op`, `status` and
    /// `generation: null`, a paused node has its `input` and no `output` yet.
    pub fn to_json(&self) -> Json {
        let nodes: Vec<Json> = self
            .graph
            .steps
            .iter()
            .zip(&self.nodes)
            .map(|(step, trace)| node_entry(step, trace.as_ref()))
            .collect();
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

    fn position(&self, node: &str) -> Result<usize, Error> {
        self.graph
            .steps
            .iter()
            .position(|step| step.name == node)
            .ok_or_else(|| {
                Error::Key(format!(
                    "{}: no node {} — the nodes are: {}",
                    self.place,
                    repr(node),
                    self.names().join(", ")
                ))
            })
    }

    fn locate(&self, node: &str) -> String {
        format!("{}:{node}", self.place)
    }

    /// The check's rows for `seed`: a Rust op declares no entries, so each node is checked
    /// against nothing and every row is `ok`.
    fn checked(&self, seed: &Record) -> Vec<Json> {
        let mut available: Vec<&str> = seed.keys().map(String::as_str).collect();
        available.sort_unstable();
        self.graph
            .steps
            .iter()
            .map(|step| {
                json!({
                    "node": step.name,
                    "op": step.op_name(),
                    "available": available,
                    "consumes": null,
                    "produces": null,
                    "complete": true,
                    "verdict": "ok",
                })
            })
            .collect()
    }

    fn drive(
        &mut self,
        start: usize,
        seed: Option<Record>,
        held: Vec<Option<Record>>,
        until: Option<usize>,
    ) -> Result<(), Error> {
        self.result = None;
        self.paused_at = None;
        let started = Instant::now();
        let Tracer {
            graph,
            nodes,
            generation,
            ..
        } = self;
        let mut recorder = Recorder {
            steps: &graph.steps,
            nodes,
            generation: *generation,
            until,
            started: None,
            paused: None,
        };
        let ran = graph.flow.run_watched(start, seed, held, &mut recorder);
        let paused = recorder.paused;
        self.total_ms = started.elapsed().as_secs_f64() * 1e3;
        match ran? {
            Watched::Done(result) => self.result = Some(result.into_iter().collect()),
            Watched::Paused => {
                self.paused_at = paused.map(|index| self.graph.steps[index].name.clone());
            }
        }
        Ok(())
    }
}

/// What the run tells the trace, node by node.
struct Recorder<'a> {
    steps: &'a [Step],
    nodes: &'a mut [Option<NodeTrace>],
    generation: u64,
    until: Option<usize>,
    started: Option<Instant>,
    paused: Option<usize>,
}

impl Watch for Recorder<'_> {
    fn enter(&mut self, index: usize, record: &Record, bound: &[(String, Value)]) -> bool {
        let step = &self.steps[index];
        let params: Map<String, Json> = step
            .values()
            .iter()
            .map(|(name, value)| (name.clone(), confluid_json(value)))
            .collect();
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
        });
        if self.until == Some(index) {
            self.paused = Some(index);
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

fn node_entry(step: &Step, trace: Option<&NodeTrace>) -> Json {
    let Some(trace) = trace else {
        return json!({
            "node": step.name,
            "op": step.op_name(),
            "status": "not reached",
            "generation": null,
        });
    };
    let mut node = Map::new();
    node.insert("node".into(), json!(step.name));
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
