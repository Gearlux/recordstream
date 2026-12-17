//! A graph file on one record: the file and its settings loaded as one document, each step's op
//! built by confluid under the class name the file gives, and records run through the flow —
//! `flow/session.py`'s `run_graph`, word for word where it refuses.

use std::any::TypeId;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use confluid::{
    flow_value, global_registry, load_with, LoadInput, LoadOptions, MapKey, SharedObject,
    SharedTrait, Stage, TargetMarker, ValidationMode, ValueMapExt,
};

use crate::error::{repr, Error};
use crate::flow::{Flow, FlowStep, Op};
use crate::settings::{
    composed, declared_settings, field_of, graph_name, included_settings, read_settings, set_line,
    settings_path, spell, SettingNode, GATE_PARAM, WIRED_SLOTS,
};
use crate::stream::Stream;
use crate::value::{Record, Value};

/// The step-grammar keys a step may carry beside its op.
pub(crate) const RESERVED_STEP_KEYS: [&str; 4] = ["from", "merge_from", "bind", "compute"];

/// A step's step-grammar keys, each with what it reads.
type StepGrammar = Vec<(String, confluid::Value)>;

/// A graph loaded from its file, ready to run record after record.
///
/// The graph is a `flow:` document, or a document holding one `Stream` (the whole document, or
/// the object under one of its keys): its ops are the steps, named `ops[0]`, `ops[1]` … after
/// their place, and every object at the top of the document is built. Each step's `op: !class:<name>` is built through confluid's
/// registry, so a crate makes an op available to a graph by registering it under the name the
/// Python package gives the class. confluid's registry is filled when the program is linked, and
/// the linker keeps a crate's registrations only with code of that crate the program uses: a
/// host names the op crates it builds graphs with.
///
/// ```
/// use confluid::configurable;
/// use recordstream::{Error, Graph, Op, Record, Value};
///
/// /// Multiply the record's `value`.
/// #[configurable(name = "example.ops.Times", implements(recordstream::Op))]
/// #[derive(Debug)]
/// pub struct Times {
///     #[confluid(default = 2.0)]
///     pub factor: f64,
/// }
///
/// impl Op for Times {
///     fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
///         let value = record["value"].as_f64().unwrap_or(0.0);
///         record.insert("value".into(), Value::from(value * self.factor));
///         Ok(Some(record))
///     }
/// }
///
/// let folder = std::env::temp_dir().join(format!("graph-doc-{}", std::process::id()));
/// std::fs::create_dir_all(&folder).unwrap();
/// let file = folder.join("twice.yaml");
/// std::fs::write(&file, "flow:\n  times:\n    op: !class:example.ops.Times {}\n").unwrap();
///
/// let mut graph = Graph::load(&file)?;
/// assert_eq!(graph.class_of("times"), Some("example.ops.Times"));
/// graph.fill(&[("factor", Value::from(3.0))])?; // every op declaring `factor`
/// let mut record = Record::new();
/// record.insert("value".into(), Value::from(1.5));
/// assert_eq!(graph.run(record)?.unwrap()["value"].as_f64(), Some(4.5));
/// # Ok::<(), Error>(())
/// ```
pub struct Graph {
    pub(crate) flow: Flow,
    pub(crate) steps: Vec<Step>,
    /// What the file puts before the steps' names: `""` for a `flow:`, `stream.` for the ops of
    /// the stream under the key `stream`, `<stem>.` for a document that is a stream.
    pub(crate) prefix: String,
}

/// One step of a loaded graph: what it was built from and what was built.
pub(crate) struct Step {
    pub(crate) name: String,
    /// Its op's marker, as the file and its settings give it; `None` for a step without an op.
    marker: Option<TargetMarker>,
    /// Its op, as confluid built it.
    pub(crate) object: Option<SharedObject>,
    /// Its op's constructor parameters, in the order its class declares them.
    pub(crate) params: Vec<String>,
}

impl Step {
    /// Its op's marker, as it was last built.
    pub(crate) fn marker(&self) -> Option<&TargetMarker> {
        self.marker.as_ref()
    }

    /// Write the op's current parameter values into its marker, so the marker builds the op as
    /// it is now.
    pub(crate) fn refresh_marker(&mut self) {
        let values = self.values();
        if let Some(marker) = self.marker.as_mut() {
            marker.kwargs = values.into_iter().collect();
        }
    }

    /// The class the file names (its registered name).
    pub(crate) fn class(&self) -> Option<&str> {
        self.marker.as_ref().map(|marker| marker.target.as_str())
    }

    /// The op's type name, as Python's `type(op).__name__` gives it: the class name's last part.
    pub(crate) fn op_name(&self) -> Option<&str> {
        self.class()
            .map(|class| class.rsplit('.').next().unwrap_or(class))
    }

    /// The op's current parameter values, by its constructor's parameter names; one the op does
    /// not hold is left out.
    pub(crate) fn values(&self) -> Vec<(String, confluid::Value)> {
        let Some(object) = &self.object else {
            return Vec::new();
        };
        let instance = object
            .instance
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.params
            .iter()
            .filter_map(|name| Some((name.clone(), instance.get_slot_value(name)?)))
            .collect()
    }
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field("steps", &self.step_names())
            .finish()
    }
}

impl Graph {
    /// The graph at `graph`, with the settings file it names in its own `include:` line.
    pub fn load(graph: &Path) -> Result<Self, Error> {
        Self::load_with(graph, None, &[])
    }

    /// The graph at `graph` with the settings file `settings` over it (`None`: the one the graph
    /// names in its own `include:` line — a settings file it does not name is no part of it),
    /// and `params` over both: values for this load alone, each named as a line of the settings
    /// file is (`flow.<step>.op.<param>`, a bare `<param>` one node alone has). They win over the
    /// settings file and are never written.
    pub fn load_with(
        graph: &Path,
        settings: Option<&Path>,
        params: &[(&str, Value)],
    ) -> Result<Self, Error> {
        let included = match settings {
            Some(_) => None,
            None => included_settings(graph, None)?,
        };
        let named = settings.map(Path::to_path_buf).or(included);
        if params.is_empty() {
            return Self::load_texts(graph, None, named.as_deref(), None);
        }
        // values for this run alone are a held text over the file named, else over nothing, as
        // a settings file beside the graph
        let named_is_file = named.as_deref().is_some_and(Path::is_file);
        let file = named.unwrap_or_else(|| settings_path(graph));
        let mut text = if named_is_file {
            read(&file)?
        } else {
            String::new()
        };
        let declared = declared_settings(
            &read(graph)?,
            &graph.to_string_lossy(),
            &setting_nodes(graph)?,
        );
        let name = graph
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default();
        for (key, value) in params {
            let field = field_of(&declared, key, &file.to_string_lossy(), &name)?;
            text = set_line(&text, &field, &spell(value)?);
        }
        Self::load_held(graph, &file, Some(text))
    }

    /// The graph at `graph` with the settings file `file` over it, its text `held` read in place
    /// of the file when given (`None`: the file, when it is there).
    pub(crate) fn load_held(
        graph: &Path,
        file: &Path,
        held: Option<String>,
    ) -> Result<Self, Error> {
        Self::load_texts(graph, None, Some(file), held)
    }

    /// [`Graph::load_held`] with the graph's own text `text` read in place of its file when
    /// given: an edit's candidate, loaded before it is written. `file` is the settings file
    /// (`None`: the one the graph's text names in its `include:` line, else none). The graph
    /// that includes its settings file is loaded as it is — the file alone is the whole
    /// document, as plain confluid reads it; a settings file kept elsewhere, which the graph
    /// does not name, is laid over it held (`load_graph`).
    pub(crate) fn load_texts(
        graph: &Path,
        text: Option<&str>,
        file: Option<&Path>,
        held: Option<String>,
    ) -> Result<Self, Error> {
        Self::build(&Self::document(graph, text, file, held)?, graph)
    }

    /// [`Graph::load_texts`], or `None` for a document no record runs through: one of several
    /// streams (a training's `train_set` and `val_set`) or of cards alone is a graph all the same.
    pub(crate) fn load_runnable(
        graph: &Path,
        text: Option<&str>,
        held: Option<String>,
    ) -> Result<Option<Self>, Error> {
        let document = Self::document(graph, text, None, held)?;
        let runs = match &document {
            confluid::Value::Map(top) => {
                let streams = top.iter().filter(
                    |(_, value)| matches!(value, confluid::Value::Target(one) if is_stream(one)),
                );
                matches!(top.get_str("flow"), Some(confluid::Value::Map(_))) || streams.count() == 1
            }
            confluid::Value::Target(marker) => is_stream(marker),
            _ => false,
        };
        runs.then(|| Self::build(&document, graph)).transpose()
    }

    /// The settled document [`Graph::load_texts`] builds.
    fn document(
        graph: &Path,
        text: Option<&str>,
        file: Option<&Path>,
        held: Option<String>,
    ) -> Result<confluid::Value, Error> {
        let graph_text = match text {
            Some(text) => text.to_owned(),
            None => read(graph)?,
        };
        let included = included_settings(graph, Some(&graph_text))?;
        let file = file.map(Path::to_path_buf).or_else(|| included.clone());
        let held = match (held, &file) {
            (Some(text), _) => Some(text),
            (None, Some(file)) if file.is_file() => Some(read(file)?),
            (None, _) => None,
        };
        let whole = absolute(graph)?;
        let mut texts = HashMap::new();
        if let Some(text) = text {
            texts.insert(whole.clone(), text.to_owned());
        }
        Ok(match (held, file) {
            (Some(held), Some(file)) => {
                let file = absolute(&file)?;
                let refused = refused_settings(graph, text, &file, &held)?;
                if !refused.is_empty() {
                    return Err(Error::Value(refused.join("\n")));
                }
                if included.as_deref() == Some(file.as_path()) {
                    // the graph names it: the graph file is the whole document
                    texts.insert(file, held);
                    load(LoadInput::Path(whole), Some(texts))?
                } else {
                    let (wrapper, wrapper_text) = composed(&whole, &file);
                    texts.insert(wrapper.clone(), wrapper_text);
                    texts.insert(file, held);
                    load(LoadInput::Path(wrapper), Some(texts))?
                }
            }
            // the graph alone — one that includes a file not there is refused in confluid's words
            _ => load(LoadInput::Path(whole), Some(texts))?,
        })
    }

    /// What the settled `document` runs a record through, each step's op built: its `flow:`,
    /// else its one stream's ops.
    fn build(document: &confluid::Value, graph: &Path) -> Result<Self, Error> {
        let flow = document.as_map().and_then(|top| match top.get_str("flow") {
            Some(confluid::Value::Map(flow)) => Some((top, flow)),
            _ => None,
        });
        let Some((top, flow)) = flow else {
            return Self::build_stream(document, graph);
        };
        let outputs = match top.get_str("outputs") {
            Some(confluid::Value::Str(name)) if !name.is_empty() => Some(name.as_str()),
            _ => None,
        };
        let (flow, steps) = parse_steps(flow, outputs)?;
        Ok(Self {
            flow,
            steps,
            prefix: String::new(),
        })
    }

    /// The ops of the settled `document`'s one stream as the steps, every object at its top
    /// built (`_runs_through`): refused when it holds none, or several.
    fn build_stream(document: &confluid::Value, graph: &Path) -> Result<Self, Error> {
        let stem = graph
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (key, marker) = match document {
            confluid::Value::Target(marker) if is_stream(marker) => (None, marker.clone()),
            confluid::Value::Map(top) => {
                let streams: Vec<(String, confluid::SharedTarget)> = top
                    .iter()
                    .filter_map(|(key, value)| match value {
                        confluid::Value::Target(marker) if is_stream(marker) => {
                            Some((key.to_key_string(), marker.clone()))
                        }
                        _ => None,
                    })
                    .collect();
                match streams.len() {
                    1 => {
                        let (key, marker) = streams.into_iter().next().expect("one stream");
                        (Some(key), marker)
                    }
                    0 => return Err(nothing_to_run(graph)),
                    _ => {
                        let keys: Vec<&str> = streams.iter().map(|(key, _)| key.as_str()).collect();
                        return Err(Error::Value(format!(
                            "{}: several streams ({}) — a record runs through one",
                            graph.display(),
                            keys.join(", ")
                        )));
                    }
                }
            }
            _ => return Err(nothing_to_run(graph)),
        };
        let markers: Vec<TargetMarker> = match marker
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .kwargs
            .iter()
            .find(|(param, _)| param.as_str() == "ops")
        {
            Some((_, confluid::Value::Seq(ops))) => ops
                .iter()
                .filter_map(|op| match op {
                    confluid::Value::Target(op) => {
                        Some(op.read().unwrap_or_else(|e| e.into_inner()).clone())
                    }
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        let mut object = None;
        let top: Vec<(Option<String>, &confluid::Value)> = match document {
            confluid::Value::Map(top) => top
                .iter()
                .map(|(name, value)| (Some(name.to_key_string()), value))
                .collect(),
            root => vec![(None, root)],
        };
        for (name, value) in top {
            if !matches!(value, confluid::Value::Target(_)) {
                continue;
            }
            let built = flow_value(value, true).map_err(confluid_error)?;
            if let (true, confluid::Value::Object(built)) = (name == key, built) {
                object = Some(built);
            }
        }
        let stream = object
            .as_ref()
            .and_then(|object| object.concrete_arc.downcast_ref::<Arc<RwLock<Stream>>>())
            .ok_or_else(|| Error::Type(format!("{}: the stream was not built", graph.display())))?
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .ops
            .clone();
        let mut steps = Vec::with_capacity(stream.len());
        let mut built = Vec::with_capacity(stream.len());
        for (index, op) in stream.iter().enumerate() {
            crate::subgraph::open_member(op, index)?;
        }
        for (index, op) in stream.into_iter().enumerate() {
            let name = format!("ops[{index}]");
            let marker = markers.get(index).cloned();
            let params = marker
                .as_ref()
                .and_then(|marker| global_registry().input_specs(&marker.target).ok())
                .map(|specs| specs.into_iter().map(|spec| spec.name).collect())
                .unwrap_or_default();
            built.push(Step {
                name: name.clone(),
                marker,
                object: Some(op.object().clone()),
                params,
            });
            steps.push(FlowStep::op(&name, SharedOp(op)));
        }
        Ok(Self {
            flow: Flow::linear(steps)?,
            steps: built,
            prefix: format!("{}.", key.unwrap_or(stem)),
        })
    }

    /// The names of the steps, in document order.
    pub fn step_names(&self) -> Vec<&str> {
        self.steps.iter().map(|step| step.name.as_str()).collect()
    }

    /// The class the file names for the step `step` (its registered name); `None` for a step
    /// without an op, or no such step.
    pub fn class_of(&self, step: &str) -> Option<&str> {
        self.steps
            .iter()
            .find(|built| built.name == step)
            .and_then(Step::class)
    }

    /// Hand `values` to every op that declares every one of their names, as a host fills a
    /// graph by shape (a window to each op with `start_s` and `stop_s`). How many ops took them.
    /// A value the op refuses is refused naming the step and the parameter.
    pub fn fill(&mut self, values: &[(&str, Value)]) -> Result<usize, Error> {
        let mut count = 0;
        for Step {
            name: step, object, ..
        } in &self.steps
        {
            let Some(object) = object else { continue };
            let mut instance = object
                .instance
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let slots = instance.slot_names();
            if !values.iter().all(|(name, _)| slots.contains(name)) {
                continue;
            }
            for (name, value) in values {
                instance
                    .set_slot_value(name, to_confluid(value)?, ValidationMode::Strict, None)
                    .map_err(|error| {
                        Error::Type(format!("flow step {}: {}: {error}", repr(step), repr(name)))
                    })?;
            }
            count += 1;
        }
        Ok(count)
    }

    /// Run one record through the flow. `None` when a step dropped it.
    pub fn run(&mut self, record: Record) -> Result<Option<Record>, Error> {
        self.flow.run(record)
    }

    /// Build the step `index`'s op again with `params` written over its current values and run
    /// it from now on: [`rebuild_step`] on the graph's steps.
    pub(crate) fn rebuild(
        &mut self,
        index: usize,
        params: &[(&str, Value)],
    ) -> Result<Rebuilt, Error> {
        rebuild_step(&mut self.steps, &mut self.flow, index, params)
    }

    /// Put back what the step `index` ran before [`Graph::rebuild`].
    pub(crate) fn restore(&mut self, index: usize, before: Rebuilt) {
        restore_step(&mut self.steps, &mut self.flow, index, before);
    }
}

/// Build the op of `steps[index]` again with `params` written over its current values, and run
/// it in `flow` from now on; what it ran before, for [`restore_step`]. A value the class refuses
/// is refused and nothing changes.
pub(crate) fn rebuild_step(
    steps: &mut [Step],
    flow: &mut Flow,
    index: usize,
    params: &[(&str, Value)],
) -> Result<Rebuilt, Error> {
    let step = &steps[index];
    let Some(mut marker) = step.marker.clone() else {
        return Err(Error::Type(format!(
            "flow step {} has no op to build",
            repr(&step.name)
        )));
    };
    let mut kwargs = indexmap::IndexMap::new();
    for (name, value) in step.values() {
        kwargs.insert(name, value);
    }
    for (name, value) in params {
        kwargs.insert((*name).to_owned(), to_confluid(value)?);
    }
    marker.kwargs = kwargs.into_iter().collect();
    let (op, object) = build_op(marker.clone())?;
    let op = flow.replace_op(index, Box::new(op));
    let step = &mut steps[index];
    Ok(Rebuilt {
        op,
        marker: step.marker.replace(marker),
        object: step.object.replace(object),
    })
}

/// Put back what `steps[index]` ran before [`rebuild_step`].
pub(crate) fn restore_step(steps: &mut [Step], flow: &mut Flow, index: usize, before: Rebuilt) {
    if let Some(op) = before.op {
        flow.replace_op(index, op);
    }
    let step = &mut steps[index];
    step.marker = before.marker;
    step.object = before.object;
}

/// What a step ran before it was built again.
pub(crate) struct Rebuilt {
    op: Option<Box<dyn Op>>,
    marker: Option<TargetMarker>,
    object: Option<SharedObject>,
}

/// The steps of a `flow:` mapping (or a subgraph's `steps:`), each op built and each subgraph
/// among them opened (`parse_flow`): the flow, and what each step was built from. A step
/// reading a step inside a subgraph from outside it is refused naming the fix.
pub(crate) fn parse_steps(
    flow: &confluid::ValueMap,
    outputs: Option<&str>,
) -> Result<(Flow, Vec<Step>), Refused> {
    let mut steps = Vec::with_capacity(flow.len());
    let mut built: Vec<Step> = Vec::with_capacity(flow.len());
    for (key, value) in flow {
        let name = key.to_key_string();
        let (marker, reserved, live) = step_parts(&name, value)?;
        let where_ = marker
            .as_ref()
            .and_then(|marker| marker.yaml_loc.as_ref())
            .map(|loc| confluid::format_yaml_loc(Some(loc)))
            .unwrap_or_default();
        let mut step = FlowStep::new(&name);
        let mut object = None;
        if let Some(marker) = &marker {
            let (op, built_object) = build_op(marker.clone())?;
            crate::subgraph::open_step(&built_object, &name, &where_)?;
            object = Some(built_object);
            step = FlowStep::op(&name, op);
        } else if let Some(live) = live {
            let op =
                SharedTrait::<dyn Op>::from_object(live.clone(), None).map_err(confluid_error)?;
            crate::subgraph::open_step(&live, &name, "")?;
            object = Some(live);
            step = FlowStep::op(&name, SharedOp(op));
        }
        for (grammar, reference) in &reserved {
            for read in step_reads(grammar, reference) {
                refuse_reaching_in(&name, grammar, &read, &built, &where_)?;
            }
            step = match (grammar.as_str(), reference) {
                ("from", confluid::Value::Str(from)) => step.from(from),
                ("merge_from", confluid::Value::Seq(names)) => step.merge_from(
                    names
                        .iter()
                        .map(|n| n.as_str().unwrap_or_default().to_owned()),
                ),
                ("merge_from", confluid::Value::Str(one)) => step.merge_from([one]),
                ("bind", confluid::Value::Map(binds)) => {
                    for (param, reference) in binds {
                        step = step.bind(
                            &param.to_key_string(),
                            reference.as_str().unwrap_or_default(),
                        );
                    }
                    step
                }
                ("compute", _) => {
                    return Err(Error::Value(format!(
                        "flow step {}: compute: a compute track is not run by the Rust crate",
                        repr(&name)
                    ))
                    .into())
                }
                (grammar, other) => {
                    return Err(Error::Type(format!(
                        "flow step {}: {grammar}: {} is not a step reference",
                        repr(&name),
                        other.short_display()
                    ))
                    .into())
                }
            };
        }
        steps.push(step);
        let params = marker
            .as_ref()
            .and_then(|marker| global_registry().input_specs(&marker.target).ok())
            .map(|specs| specs.into_iter().map(|spec| spec.name).collect())
            .unwrap_or_default();
        built.push(Step {
            name,
            marker,
            object,
            params,
        });
    }
    Ok((Flow::new(steps, outputs)?, built))
}

/// The references one step key writes: `(the bound parameter or "", the reference)`.
fn step_reads(grammar: &str, reference: &confluid::Value) -> Vec<(String, String)> {
    match (grammar, reference) {
        ("from" | "merge_from", confluid::Value::Str(one)) => vec![(String::new(), one.clone())],
        ("merge_from", confluid::Value::Seq(names)) => names
            .iter()
            .filter_map(|name| Some((String::new(), name.as_str()?.to_owned())))
            .collect(),
        ("bind", confluid::Value::Map(binds)) => binds
            .iter()
            .filter_map(|(param, reference)| {
                Some((param.to_key_string(), reference.as_str()?.to_owned()))
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Refuse a step outside a subgraph reading a step or a value inside it
/// (`_refuse_read_into_subgraph`, `_refuse_bind_into_subgraph`): `prep/grey` by `from:` or
/// `merge_from:`, and by `bind:` `measure/level.level` or `measure.level` when `level` is no
/// value of the subgraph itself.
fn refuse_reaching_in(
    step: &str,
    grammar: &str,
    (param, reference): &(String, String),
    built: &[Step],
    where_: &str,
) -> Result<(), Error> {
    let at = if where_.is_empty() {
        String::new()
    } else {
        format!(" (at {where_})")
    };
    let subgraph = |head: &str| {
        built
            .iter()
            .rev()
            .find(|earlier| earlier.name == head)
            .and_then(|earlier| earlier.object.as_ref())
            .and_then(crate::subgraph::Subgraph::of)
    };
    if grammar != "bind" {
        let Some((head, inner)) = reference.split_once('/') else {
            return Ok(());
        };
        if subgraph(head).is_none() {
            return Ok(());
        }
        return Err(Error::Value(format!(
            "flow step {}: {grammar}: {} reads the inner step {} of {}, which is a subgraph — a step \
             outside a subgraph cannot read a step inside it; move that step out of the subgraph{at}",
            repr(step),
            repr(reference),
            repr(inner),
            repr(head)
        )));
    }
    let (target, attr) = match reference
        .strip_suffix(']')
        .and_then(|body| body.split_once('['))
    {
        Some((head, _)) if !head.contains('.') => (head, None),
        _ => match reference.split_once('.') {
            Some((head, attr)) => (head, Some(attr)),
            None => (reference.as_str(), None),
        },
    };
    let (head, inner) = match target.split_once('/') {
        Some((head, inner)) => (head, Some(inner)),
        None => (target, None),
    };
    let Some(held) = subgraph(head) else {
        return Ok(());
    };
    let what = match (inner, attr) {
        (Some(inner), _) => format!("reads the inner step {} of {}", repr(inner), repr(head)),
        (None, Some(attr))
            if held
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .output(attr)
                .is_none() =>
        {
            format!("reads {} of {}", repr(attr), repr(head))
        }
        _ => return Ok(()),
    };
    Err(Error::Value(format!(
        "flow step {}: bind {param}={} {what}, which is a subgraph — a step outside a subgraph \
         cannot read a value of a step inside it; move that step out of the subgraph{at}",
        repr(step),
        repr(reference)
    )))
}

/// A refusal on its way out of a subgraph, and where it was located: an outer level that wraps
/// it adds its step's name, and its own `(at …)` only when none is said yet (`_open_subgraph`).
#[derive(Debug)]
pub(crate) struct Refused {
    pub(crate) error: Error,
    pub(crate) located: String,
}

impl From<Error> for Refused {
    fn from(error: Error) -> Self {
        Self {
            error,
            located: String::new(),
        }
    }
}

impl From<Refused> for Error {
    fn from(refused: Refused) -> Self {
        refused.error
    }
}

/// A step's op marker and its step-grammar keys: a plain mapping (`op:` beside `from:`…), a
/// bare marker carrying the keys, or nothing.
///
/// A marker held unbuilt in a subgraph's `steps:` is built as the step's op; an op already
/// built (`Value::Object`) is the op itself, the third part.
fn step_parts(
    name: &str,
    value: &confluid::Value,
) -> Result<(Option<TargetMarker>, StepGrammar, Option<SharedObject>), Error> {
    let split = |pairs: Vec<(String, confluid::Value)>| {
        pairs
            .into_iter()
            .partition::<Vec<_>, _>(|(key, _)| RESERVED_STEP_KEYS.contains(&key.as_str()))
    };
    match value {
        confluid::Value::Null => Ok((None, Vec::new(), None)),
        confluid::Value::Object(object) => Ok((None, Vec::new(), Some(object.clone()))),
        confluid::Value::Target(marker) => {
            let marker = marker.read().unwrap_or_else(|e| e.into_inner()).clone();
            let pairs = marker.kwargs.iter().map(|(k, v)| (k.clone(), v.clone()));
            let (reserved, own) = split(pairs.collect());
            let mut stripped = marker;
            stripped.kwargs = own.into_iter().collect();
            stripped.partial = false;
            Ok((Some(stripped), reserved, None))
        }
        confluid::Value::Map(mapping) => {
            let pairs: Vec<(String, confluid::Value)> = mapping
                .iter()
                .map(|(k, v)| (k.to_key_string(), v.clone()))
                .collect();
            let unknown: Vec<&str> = pairs
                .iter()
                .map(|(key, _)| key.as_str())
                .filter(|key| *key != "op" && !RESERVED_STEP_KEYS.contains(key))
                .collect();
            if !unknown.is_empty() {
                let quoted: Vec<String> = unknown.iter().map(|key| repr(key)).collect();
                return Err(Error::Value(format!(
                    "flow step {}: unknown step key(s) [{}] — a plain-mapping step accepts only \
                     ('from', 'merge_from', 'bind', 'compute') and 'op'",
                    repr(name),
                    quoted.join(", ")
                )));
            }
            let mut live = None;
            let op = match mapping.get_str("op") {
                Some(confluid::Value::Target(marker)) => {
                    let mut marker = marker.read().unwrap_or_else(|e| e.into_inner()).clone();
                    marker.partial = false;
                    Some(marker)
                }
                Some(confluid::Value::Object(object)) => {
                    live = Some(object.clone());
                    None
                }
                Some(confluid::Value::Null) | None => None,
                Some(other) => {
                    return Err(Error::Type(format!(
                        "flow step {}: op is not callable ({})",
                        repr(name),
                        other.short_display()
                    )))
                }
            };
            let (reserved, _) = split(pairs);
            Ok((op, reserved, live))
        }
        other => Err(Error::Type(format!(
            "flow step {}: expected an op, a marker, or a mapping — got {}",
            repr(name),
            other.short_display()
        ))),
    }
}

/// The refusal of a document that holds neither a flow nor a stream.
fn nothing_to_run(graph: &Path) -> Error {
    Error::Value(format!(
        "{}: neither a flow: nor a Stream — there is nothing to run a record through",
        graph.display()
    ))
}

/// Whether the marker names [`Stream`]'s class (Python's `isinstance(built, Stream)`).
fn is_stream(marker: &confluid::SharedTarget) -> bool {
    let target = marker
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .target
        .clone();
    global_registry()
        .get_entry(&target, None, None)
        .ok()
        .flatten()
        .and_then(|entry| entry.type_id)
        == Some(TypeId::of::<Stream>())
}

/// Whether the value is a graph contract's marker: read, never built.
fn is_contract(value: &confluid::Value) -> bool {
    let confluid::Value::Target(marker) = value else {
        return false;
    };
    let marker = marker
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    marker.target.rsplit('.').next() == Some("GraphContract")
}

/// An op built by confluid, run through its shared lock.
pub(crate) struct SharedOp(pub(crate) SharedTrait<dyn Op>);

impl Op for SharedOp {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        self.0
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .call(record)
    }

    fn consumes(&self) -> Option<crate::flow::Entries> {
        self.0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .consumes()
    }

    fn produces(&self) -> Option<crate::flow::Entries> {
        self.0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .produces()
    }

    fn flags(&self) -> Vec<String> {
        self.0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .flags()
    }

    fn requires(&self) -> String {
        self.0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .requires()
    }

    fn set_param(&mut self, name: &str, value: Value) -> Result<(), Error> {
        self.0
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .set_param(name, value)
    }

    fn output(&self, name: &str) -> Option<Value> {
        self.0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .output(name)
    }
}

/// The op `marker` names, built through confluid's registry.
fn build_op(marker: TargetMarker) -> Result<(SharedOp, SharedObject), Error> {
    let loc = marker.yaml_loc.clone();
    let built = flow_value(
        &confluid::Value::Target(Arc::new(RwLock::new(marker))),
        true,
    )
    .map_err(confluid_error)?;
    let confluid::Value::Object(object) = built else {
        return Err(Error::Type(format!(
            "an op's marker built {}, not an op",
            built.short_display()
        )));
    };
    let op =
        SharedTrait::<dyn Op>::from_object(object.clone(), loc.as_ref()).map_err(confluid_error)?;
    Ok((SharedOp(op), object))
}

/// What a settings file's lines are refused for — the text `held` of the file `file` over the
/// graph, whose own text `text` is read in place of its file when given —, one per line.
pub(crate) fn refused_settings(
    graph: &Path,
    text: Option<&str>,
    file: &Path,
    held: &str,
) -> Result<Vec<String>, Error> {
    let graph_text = match text {
        Some(text) => text.to_owned(),
        None => read(graph)?,
    };
    let declared = declared_settings(
        &graph_text,
        &graph.to_string_lossy(),
        &setting_nodes_in(graph, text, Some((file.to_path_buf(), held.to_owned())))?,
    );
    let name = graph_name(file);
    Ok(read_settings(held, &file.to_string_lossy(), &declared, &name).1)
}

/// The nodes of the graph at `graph`, each with its class and the parameters a value is typed
/// into (`setting_nodes`): the objects beside its flow, the steps, the nodes inside its
/// subgraphs. Nothing is built.
pub(crate) fn setting_nodes(graph: &Path) -> Result<Vec<SettingNode>, Error> {
    setting_nodes_in(graph, None, None)
}

/// [`setting_nodes`] of the graph's text `text`, read in place of its file when given.
pub(crate) fn setting_nodes_in(
    graph: &Path,
    text: Option<&str>,
    settings: Option<(PathBuf, String)>,
) -> Result<Vec<SettingNode>, Error> {
    let mut options = LoadOptions::default().until(Stage::Document);
    let mut texts = HashMap::new();
    if let Some(text) = text {
        texts.insert(absolute(graph)?, text.to_owned());
    }
    texts.extend(settings);
    if !texts.is_empty() {
        options.texts = Some(texts);
    }
    let document =
        load_with(LoadInput::Path(absolute(graph)?), &options).map_err(confluid_error)?;
    let mut nodes = crate::document::card_nodes(graph, text)?;
    let Some(confluid::Value::Map(flow)) = document.as_map().and_then(|top| top.get_str("flow"))
    else {
        nodes.extend(crate::document::inner_nodes(graph, text)?);
        return Ok(nodes);
    };
    for (key, value) in flow {
        let name = key.to_key_string();
        let Ok((Some(marker), _, _)) = step_parts(&name, value) else {
            continue;
        };
        let subgraph = marker.target == "recordstream.flow.subgraph.Subgraph";
        let params = global_registry()
            .input_specs(&marker.target)
            .map(|specs| {
                specs
                    .into_iter()
                    .map(|spec| spec.name)
                    .filter(|param| param != GATE_PARAM && !WIRED_SLOTS.contains(&param.as_str()))
                    .filter(|param| !(subgraph && param == "steps"))
                    .collect()
            })
            .unwrap_or_default();
        nodes.push(SettingNode {
            name,
            class_path: marker.target,
            params,
        });
    }
    // the steps inside the subgraphs come after the flow's, as Python lists them
    nodes.extend(crate::document::inner_nodes(graph, text)?);
    Ok(nodes)
}

/// confluid's load of `input` up to its settled document, with `texts` read in place of files.
///
/// An object the document holds beside its flow (a host's `contract:`) is read, never settled:
/// no Rust class need stand behind it. A document without a flow keeps its objects, a contract
/// apart: they are built with its stream.
fn load(
    input: LoadInput,
    texts: Option<HashMap<PathBuf, String>>,
) -> Result<confluid::Value, Error> {
    let mut options = LoadOptions::default().until(Stage::Document);
    options.texts = texts;
    let mut document = load_with(input, &options).map_err(confluid_error)?;
    let flowing = document
        .as_map()
        .is_some_and(|top| matches!(top.get_str("flow"), Some(confluid::Value::Map(_))));
    if let Some(top) = document.as_map_mut() {
        top.retain(|key, value| match flowing {
            true => key.as_str() == Some("flow") || !matches!(value, confluid::Value::Target(_)),
            false => !is_contract(value),
        });
    }
    let settle = LoadOptions::default().until(Stage::Settled);
    load_with(LoadInput::Data(document), &settle).map_err(confluid_error)
}

fn confluid_error(error: confluid::ConfluidError) -> Error {
    Error::Value(error.to_string())
}

fn read(path: &Path) -> Result<String, Error> {
    std::fs::read_to_string(path)
        .map_err(|error| Error::Value(format!("{}: {error}", path.display())))
}

/// `path` made absolute, its folder's links resolved (Python's `Path.resolve()`); the file
/// itself need not be there.
pub(crate) fn absolute(path: &Path) -> Result<PathBuf, Error> {
    let name = path.file_name().unwrap_or_default();
    let folder = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let folder = folder
        .canonicalize()
        .map_err(|error| Error::Value(format!("{}: {error}", folder.display())))?;
    Ok(folder.join(name))
}

/// A record's value as confluid holds it.
fn to_confluid(value: &Value) -> Result<confluid::Value, Error> {
    Ok(match value {
        Value::Null => confluid::Value::Null,
        Value::Bool(flag) => confluid::Value::Bool(*flag),
        Value::Int(number) => confluid::Value::Int(*number),
        Value::Float(number) => confluid::Value::Float(*number),
        Value::Text(text) => confluid::Value::Str(text.clone()),
        Value::List(members) => {
            confluid::Value::Seq(members.iter().map(to_confluid).collect::<Result<_, _>>()?)
        }
        Value::Map(record) => confluid::Value::Map(
            record
                .iter()
                .map(|(key, member)| Ok((MapKey::Str(key.clone()), to_confluid(member)?)))
                .collect::<Result<_, Error>>()?,
        ),
        other => {
            return Err(Error::Type(format!(
                "a {} is not a value a parameter is filled with",
                other.type_name()
            )))
        }
    })
}
