//! The step kernel: one record through a graph of named steps.
//!
//! A step reads the step before it, or the one `from` names. `merge_from` adds the entries of
//! other steps. `bind` sets a parameter of the step's op for this record: to a step's whole
//! record (`step`), one entry of it (`step[key]`), or an output of that step's op (`step.attr`).
//! Document order is the schedule: a reference names an EARLIER step.

use indexmap::IndexMap;

use crate::error::{repr, repr_list, Error, StepReferenceError};
use crate::value::{Record, Value};

/// Record entries by name, each with the type of its value (`{"image": "Image"}`; `"Any"` for
/// present, of any type) — what an op declares it reads or writes.
pub type Entries = IndexMap<String, String>;

/// One operation on a record.
///
/// A function `Record -> Result<Option<Record>, Error>` is an op. A type that takes bound
/// parameters, answers outputs or declares the entries it reads and writes implements the
/// trait.
pub trait Op: Send + Sync {
    /// The record this op makes of `record`; `None` drops the record.
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error>;

    /// Set the parameter `name` for the next call (a step's `bind`). An op names the parameters
    /// it takes; any other is refused.
    fn set_param(&mut self, name: &str, value: Value) -> Result<(), Error> {
        let _ = value;
        Err(Error::Attribute(format!(
            "the op takes no parameter {}",
            repr(name)
        )))
    }

    /// The value the op holds under `name` after it ran (what a `step.attr` bind reads).
    fn output(&self, name: &str) -> Option<Value> {
        let _ = name;
        None
    }

    /// The record entries the op reads (Python's `consumes`). A trace checks, before the first
    /// record, that an earlier step writes each or the record brings it. `None` declares
    /// nothing, and nothing is checked of the op.
    fn consumes(&self) -> Option<Entries> {
        None
    }

    /// The record entries the op writes (Python's `produces`), for the steps after it to read.
    /// `None` declares nothing.
    fn produces(&self) -> Option<Entries> {
        None
    }

    /// The outcomes the op raises (Python's `flags`): record entries it writes as booleans, one of
    /// which a later op may hang off ([`Op::requires`]).
    fn flags(&self) -> Vec<String> {
        Vec::new()
    }

    /// The outcome the op runs on (Python's `requires`): empty for an op that always runs. The op
    /// reads the entry itself; a trace checks, before the first record, that an earlier step
    /// raises it.
    fn requires(&self) -> String {
        String::new()
    }
}

impl<F> Op for F
where
    F: FnMut(Record) -> Result<Option<Record>, Error> + Send + Sync,
{
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        self(record)
    }
}

/// One step of a flow: its name, its op and what it reads.
pub struct FlowStep {
    name: String,
    op: Option<Box<dyn Op>>,
    from: Option<String>,
    merge_from: Vec<String>,
    bind: IndexMap<String, String>,
}

impl FlowStep {
    /// A step without an op: it hands its record on, and is where branches start or join.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            op: None,
            from: None,
            merge_from: Vec::new(),
            bind: IndexMap::new(),
        }
    }

    /// A step that runs `op`.
    pub fn op(name: &str, op: impl Op + 'static) -> Self {
        Self {
            op: Some(Box::new(op)),
            ..Self::new(name)
        }
    }

    /// Read the record of the earlier step `step` instead of the step before this one.
    pub fn from(mut self, step: &str) -> Self {
        self.from = Some(step.to_owned());
        self
    }

    /// Add the entries of the earlier steps `steps` to the record, in the order listed: where
    /// two hold one key, the last listed wins.
    pub fn merge_from<S: AsRef<str>>(mut self, steps: impl IntoIterator<Item = S>) -> Self {
        self.merge_from
            .extend(steps.into_iter().map(|step| step.as_ref().to_owned()));
        self
    }

    /// Set the op's parameter `param` per record from `reference`: `step`, `step[key]` or
    /// `step.attr`.
    pub fn bind(mut self, param: &str, reference: &str) -> Self {
        self.bind.insert(param.to_owned(), reference.to_owned());
        self
    }
}

/// What a `bind` reference reads.
enum BindSource {
    /// `step`: the step's whole record.
    Record,
    /// `step[key]`: one entry of the step's record.
    Entry(String),
    /// `step.attr`: an output of the step's op.
    Output(String),
}

struct Bind {
    param: String,
    reference: String,
    step: usize,
    source: BindSource,
}

/// The references of one step, as places in the step list.
struct Reads {
    from: Option<usize>,
    merge_from: Vec<usize>,
    bind: Vec<Bind>,
}

/// A bind reference split into its step and what it reads of it.
fn split_bind(reference: &str) -> (&str, BindSource) {
    if let Some(body) = reference.strip_suffix(']') {
        if let Some((head, inner)) = body.split_once('[') {
            if !head.is_empty() && !inner.is_empty() && !head.contains('.') {
                return (head, BindSource::Entry(inner.to_owned()));
            }
        }
    }
    match reference.split_once('.') {
        Some((head, attr)) => (head, BindSource::Output(attr.to_owned())),
        None => (reference, BindSource::Record),
    }
}

/// The refusal of one bind: the step, the bind as written, then `what` went wrong.
fn told(step: &str, bound: &Bind, what: String) -> String {
    format!(
        "flow step {}: bind {}={} — {what}",
        repr(step),
        bound.param,
        repr(&bound.reference)
    )
}

/// A graph of steps, checked and ready to run record after record.
pub struct Flow {
    steps: Vec<FlowStep>,
    reads: Vec<Reads>,
    outputs: usize,
    linear: bool,
}

impl Flow {
    /// The chain of `steps`, each reading the one before it, giving back the last one's record
    /// (Python's `linear_steps`, an `ops:` list's): with no step, the record handed in.
    pub fn linear(steps: Vec<FlowStep>) -> Result<Self, Error> {
        if steps.is_empty() {
            return Ok(Self {
                steps,
                reads: Vec::new(),
                outputs: 0,
                linear: true,
            });
        }
        Self::new(steps, None)
    }

    /// The flow of `steps`, giving back the record of the step `outputs` (the last step when
    /// `None`). Every reference is checked here, before the first record.
    pub fn new(steps: Vec<FlowStep>, outputs: Option<&str>) -> Result<Self, Error> {
        if steps.is_empty() {
            return Err(Error::Value(
                "flow: expected a non-empty mapping of step-name -> op".into(),
            ));
        }
        let mut seen: Vec<&str> = Vec::with_capacity(steps.len());
        let mut reads: Vec<Reads> = Vec::with_capacity(steps.len());
        let place = |seen: &[&str], name: &str| seen.iter().position(|known| *known == name);
        for step in &steps {
            let name = step.name.as_str();
            if name.contains('.') {
                return Err(Error::Value(format!(
                    "flow: step name {} may not contain '.' (reserved for @output refs)",
                    repr(name)
                )));
            }
            if name.contains('/') {
                return Err(Error::Value(format!(
                    "flow: step name {} may not contain '/' (reserved for the nodes inside a subgraph: \
                     'prep/grey' is the step 'grey' inside the subgraph 'prep')",
                    repr(name)
                )));
            }
            if seen.contains(&name) {
                return Err(Error::Value(format!(
                    "flow: duplicate step name {}",
                    repr(name)
                )));
            }
            let not_earlier = |key: &str, reference: &str| StepReferenceError {
                message: format!(
                    "flow step {}: {key}: {} does not name an EARLIER step \
                     (document order is the schedule; steps so far: {})",
                    repr(name),
                    repr(reference),
                    repr_list(seen.iter().copied())
                ),
                key: key.to_owned(),
                reference: reference.to_owned(),
                target: reference.to_owned(),
                step: name.to_owned(),
                param: String::new(),
            };
            let from = match &step.from {
                Some(reference) => {
                    Some(place(&seen, reference).ok_or_else(|| not_earlier("from", reference))?)
                }
                None => None,
            };
            let mut merge_from = Vec::with_capacity(step.merge_from.len());
            for reference in &step.merge_from {
                merge_from.push(
                    place(&seen, reference).ok_or_else(|| not_earlier("merge_from", reference))?,
                );
            }
            let mut bind = Vec::with_capacity(step.bind.len());
            for (param, reference) in &step.bind {
                let (target, source) = split_bind(reference);
                let Some(producer) = place(&seen, target) else {
                    return Err(StepReferenceError {
                        message: format!(
                            "flow: bind reference {} does not name an earlier step \
                             (known steps at this point: {})",
                            repr(reference),
                            repr_list(seen.iter().copied())
                        ),
                        key: "bind".to_owned(),
                        reference: reference.clone(),
                        target: target.to_owned(),
                        step: name.to_owned(),
                        param: param.clone(),
                    }
                    .into());
                };
                bind.push(Bind {
                    param: param.clone(),
                    reference: reference.clone(),
                    step: producer,
                    source,
                });
            }
            if !bind.is_empty() && step.op.is_none() {
                return Err(Error::Value(format!(
                    "flow step {}: bind requires an op to configure",
                    repr(name)
                )));
            }
            reads.push(Reads {
                from,
                merge_from,
                bind,
            });
            seen.push(name);
        }

        let outputs = match outputs {
            None => steps.len() - 1,
            Some(name) => place(&seen, name).ok_or_else(|| {
                Error::Value(format!(
                    "flow: outputs {} does not name a step (steps: {})",
                    repr(name),
                    repr_list(seen.iter().copied())
                ))
            })?,
        };

        let linear = outputs == steps.len() - 1
            && reads.iter().all(|read| {
                read.from.is_none() && read.merge_from.is_empty() && read.bind.is_empty()
            });

        Ok(Self {
            steps,
            reads,
            outputs,
            linear,
        })
    }

    /// The names of the steps, in document order.
    pub fn step_names(&self) -> Vec<&str> {
        self.steps.iter().map(|step| step.name.as_str()).collect()
    }

    /// Whether the graph is a straight chain: every step reads the one before it, nothing binds
    /// or merges, and the record that comes back is the last step's. Such a graph keeps no
    /// record but the one it is working on.
    pub fn is_linear(&self) -> bool {
        self.linear
    }

    /// Run one record through the steps. `None` when a step dropped it.
    pub fn run(&mut self, record: Record) -> Result<Option<Record>, Error> {
        if self.linear {
            self.run_linear(record)
        } else {
            self.run_general(record)
        }
    }

    fn run_linear(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        for step in &mut self.steps {
            let Some(op) = step.op.as_mut() else { continue };
            match op.call(record)? {
                Some(result) => record = result,
                None => return Ok(None),
            }
        }
        Ok(Some(record))
    }

    fn run_general(&mut self, seed: Record) -> Result<Option<Record>, Error> {
        let held = self.steps.iter().map(|_| None).collect();
        match self.run_watched(0, Some(seed), held, &mut Unwatched)? {
            Watched::Done(result) => Ok(result),
            Watched::Paused => unreachable!("an unwatched run never pauses"),
        }
    }

    /// The step whose record comes back.
    pub(crate) fn outputs(&self) -> usize {
        self.outputs
    }

    /// The step `index`'s op, when it has one.
    pub(crate) fn has_op(&self, index: usize) -> bool {
        self.steps[index].op.is_some()
    }

    /// The step `index`'s op, when it has one.
    pub(crate) fn op(&self, index: usize) -> Option<&dyn Op> {
        self.steps[index].op.as_deref()
    }

    /// Run the op `op` at the step `index` from now on; the op it ran before.
    pub(crate) fn replace_op(&mut self, index: usize, op: Box<dyn Op>) -> Option<Box<dyn Op>> {
        self.steps[index].op.replace(op)
    }

    /// Each step's lineage: the earlier steps whose RECORDS reach it, in schedule order — its
    /// `from` step (or the step before it) with that step's lineage, and every `merge_from` step
    /// with theirs (`_lineage`). A `bind` hands one value to a parameter, not a record: its step
    /// is not in it.
    pub(crate) fn lineages(&self) -> Vec<Vec<usize>> {
        let mut lineages: Vec<Vec<usize>> = Vec::with_capacity(self.steps.len());
        for (index, read) in self.reads.iter().enumerate() {
            let mut names: Vec<usize> = Vec::new();
            let source = read.from.or(index.checked_sub(1));
            for head in source.into_iter().chain(read.merge_from.iter().copied()) {
                for step in lineages[head].iter().copied().chain([head]) {
                    if !names.contains(&step) {
                        names.push(step);
                    }
                }
            }
            names.sort_unstable();
            lineages.push(names);
        }
        lineages
    }

    /// The earlier steps whose records the steps from `start` on read (the trace hands them in).
    pub(crate) fn read_before(&self, start: usize) -> Vec<usize> {
        let remaining = self.remaining_from(start);
        (0..start).filter(|&step| remaining[step] > 0).collect()
    }

    /// How many times each step's record is read by the steps from `start` on, and as the result.
    fn remaining_from(&self, start: usize) -> Vec<usize> {
        let mut remaining = vec![0_usize; self.steps.len()];
        for (index, read) in self.reads.iter().enumerate().skip(start) {
            if let Some(source) = read.from.or(index.checked_sub(1)) {
                remaining[source] += 1;
            }
            for &source in &read.merge_from {
                remaining[source] += 1;
            }
            for bound in &read.bind {
                if !matches!(bound.source, BindSource::Output(_)) {
                    remaining[bound.step] += 1;
                }
            }
        }
        remaining[self.outputs] += 1;
        remaining
    }

    /// Run the steps from `start` on, `watch` told of each: the step `start` reads `seed` when it
    /// is the first step, else the records `held` holds for the earlier steps it reads (a trace
    /// re-entering the run at one step). Every step runs on the general schedule, a straight
    /// chain too, so the watch sees each.
    pub(crate) fn run_watched(
        &mut self,
        start: usize,
        seed: Option<Record>,
        held: Vec<Option<Record>>,
        watch: &mut dyn Watch,
    ) -> Result<Watched, Error> {
        if self.steps.is_empty() {
            return Ok(Watched::Done(seed));
        }
        let mut results = held;
        let mut remaining = self.remaining_from(start);
        // The last reader of a step's record takes it; an earlier one takes a copy (which shares
        // the arrays and the items, so a fan-out copies no payload).
        let mut read = |results: &mut Vec<Option<Record>>, step: usize| -> Record {
            remaining[step] -= 1;
            let held = if remaining[step] == 0 {
                results[step].take()
            } else {
                results[step].clone()
            };
            held.expect("a step's record is held until its last reader")
        };

        let mut seed = seed;
        for index in start..self.steps.len() {
            let reads = &self.reads[index];
            let mut record = match reads.from.or(index.checked_sub(1)) {
                Some(source) => read(&mut results, source),
                None => seed
                    .take()
                    .expect("only the first step reads the record that came in"),
            };
            for &source in &reads.merge_from {
                record.extend(read(&mut results, source));
            }

            let mut set = Vec::with_capacity(reads.bind.len());
            for bound in &reads.bind {
                let step = self.steps[index].name.as_str();
                let producer = &self.steps[bound.step];
                let value = match &bound.source {
                    BindSource::Output(attr) => producer
                        .op
                        .as_ref()
                        .and_then(|op| op.output(attr))
                        .ok_or_else(|| {
                            Error::Attribute(told(
                                step,
                                bound,
                                format!(
                                    "step {} op has no @output attribute {}",
                                    repr(&producer.name),
                                    repr(attr)
                                ),
                            ))
                        })?,
                    BindSource::Record => Value::Map(read(&mut results, bound.step)),
                    BindSource::Entry(key) => {
                        let mut whole = read(&mut results, bound.step);
                        match whole.swap_remove(key) {
                            Some(value) => value,
                            None => {
                                return Err(Error::Key(told(
                                    step,
                                    bound,
                                    format!(
                                        "step {} gave no entry {} (keys: {})",
                                        repr(&producer.name),
                                        repr(key),
                                        repr_list(whole.keys().map(String::as_str))
                                    ),
                                )))
                            }
                        }
                    }
                };
                let op = self.steps[index]
                    .op
                    .as_mut()
                    .expect("a bind is refused on a step without an op");
                set.push((bound.param.clone(), value.clone()));
                if let Err(error) = op.set_param(&bound.param, value) {
                    return Err(match error {
                        Error::Attribute(what) => {
                            Error::Attribute(told(&self.steps[index].name, bound, what))
                        }
                        other => other,
                    });
                }
            }

            if watch.enter(index, &record, &set) {
                return Ok(Watched::Paused);
            }
            let called = match watch.descend(index, record) {
                Ok(Descent::Declined(record)) => match self.steps[index].op.as_mut() {
                    Some(op) => op.call(record),
                    None => Ok(Some(record)),
                },
                Ok(Descent::Ran(result)) => Ok(result),
                Ok(Descent::Paused) => return Ok(Watched::Paused),
                Err(error) => Err(error),
            };
            match called {
                Ok(Some(result)) => record = result,
                Ok(None) => {
                    watch.leave(index, Ok(None));
                    return Ok(Watched::Done(None));
                }
                Err(error) => {
                    watch.leave(index, Err(&error));
                    return Err(error);
                }
            }
            watch.leave(index, Ok(Some(&record)));
            results[index] = Some(record);
        }
        Ok(Watched::Done(results[self.outputs].take()))
    }
}

/// What a watched run ended with.
pub(crate) enum Watched {
    /// The record the run gave back; `None` when a step dropped it.
    Done(Option<Record>),
    /// The watch paused the run before a step.
    Paused,
}

/// What a trace is told of each step a watched run reaches.
pub(crate) trait Watch {
    /// The step `index` is about to run on `record`, its binds `bound` set; `true` pauses the
    /// run before it.
    fn enter(&mut self, index: usize, record: &Record, bound: &[(String, Value)]) -> bool;
    /// The step `index` ran: the record it made (`None`: it dropped the record), or its refusal.
    fn leave(&mut self, index: usize, outcome: Result<Option<&Record>, &Error>);
    /// Run the step `index` on `record` in place of the kernel — a trace runs a subgraph's inside
    /// itself, node by node. [`Descent::Declined`] hands the record back to the kernel.
    fn descend(&mut self, _index: usize, record: Record) -> Result<Descent, Error> {
        Ok(Descent::Declined(record))
    }
}

/// What a watch made of a step it was offered to run ([`Watch::descend`]).
pub(crate) enum Descent {
    /// Not the watch's to run: the kernel calls the step's op on the record.
    Declined(Record),
    /// The watch ran it: the record it made, `None` when it dropped the record.
    Ran(Option<Record>),
    /// The watch paused inside it.
    Paused,
}

/// The watch of a run nobody traces.
struct Unwatched;

impl Watch for Unwatched {
    fn enter(&mut self, _: usize, _: &Record, _: &[(String, Value)]) -> bool {
        false
    }

    fn leave(&mut self, _: usize, _: Result<Option<&Record>, &Error>) {}
}
