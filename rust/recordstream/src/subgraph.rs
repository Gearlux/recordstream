//! `Subgraph`: a `flow:` mapping used as ONE op, written in the step that uses it — Python's
//! `recordstream.flow.subgraph.Subgraph`.
//!
//! Its `steps:` are the flow grammar, parsed by the graph's own step parser and run by the same
//! kernel a graph runs: there is no second executor. confluid holds the markers under `steps:`
//! unbuilt (the slot is `partial`), so each inner step builds its op as an outer step does. What
//! a subgraph cannot hold is refused before the first record, when the graph that holds it is
//! loaded: a `result:` naming no inner step, an inner reference to a step outside, a step key
//! written inside an inner op's `!class:` marker. Its inner nodes are named `prep/grey`, so a step
//! name holds no `/`.

use std::sync::{Arc, RwLock};

use confluid::{configurable, SharedObject, SharedTrait};

use crate::error::{repr, repr_list, Error};
use crate::flow::{Entries, Flow, Op};
use crate::graph::{
    parse_steps, rebuild_step, restore_step, Rebuilt, Refused, Step, RESERVED_STEP_KEYS,
};
use crate::value::{Record, Value};

/// A flow used as ONE op: its inner steps run on the engine's kernel against the record it
/// receives.
///
/// The inner steps are the flow grammar — a step is a `!class:` marker, or a mapping
/// `{op, from, merge_from, bind}` — and they read only the record the subgraph receives and each
/// other. `consumes` / `produces` are DERIVED from the inner ops.
#[configurable(
    name = "recordstream.flow.subgraph.Subgraph",
    category = "op",
    group = "compose",
    implements(crate::Op)
)]
pub struct Subgraph {
    /// The inner steps, step name -> op (the same grammar as a flow: mapping); an included steps
    /// file works.
    #[confluid(partial, default = confluid::Value::Null)]
    pub steps: confluid::Value,
    /// The inner step whose record the subgraph returns. Blank (the default) = the last inner
    /// step.
    #[confluid(default = String::new())]
    pub result: String,
    /// The inside, parsed on first use: kept with the `steps` and `result` it was parsed from.
    #[confluid(skip)]
    parsed: Option<Parsed>,
}

/// A subgraph's parsed inside.
pub(crate) struct Parsed {
    steps: confluid::Value,
    result: String,
    pub(crate) flow: Flow,
    pub(crate) built: Vec<Step>,
}

impl std::fmt::Debug for Subgraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Subgraph")
            .field("steps", &self.steps.short_display())
            .field("result", &self.result)
            .finish()
    }
}

impl Subgraph {
    /// The subgraph `object` holds, when it is one.
    pub(crate) fn of(object: &SharedObject) -> Option<Arc<RwLock<Subgraph>>> {
        object
            .concrete_arc
            .downcast_ref::<Arc<RwLock<Subgraph>>>()
            .cloned()
    }

    /// The parsed inside — parsed again when `steps` or `result` changed since.
    pub(crate) fn ensure(&mut self) -> Result<&mut Parsed, Refused> {
        let fresh = self
            .parsed
            .as_ref()
            .is_some_and(|parsed| parsed.steps == self.steps && parsed.result == self.result);
        if !fresh {
            let (flow, built) = self.parse()?;
            self.parsed = Some(Parsed {
                steps: self.steps.clone(),
                result: self.result.clone(),
                flow,
                built,
            });
        }
        Ok(self.parsed.as_mut().expect("parsed above"))
    }

    /// Parse `steps` with the flow grammar and refuse what a subgraph cannot hold.
    fn parse(&self) -> Result<(Flow, Vec<Step>), Refused> {
        let empty = match &self.steps {
            confluid::Value::Null => true,
            confluid::Value::Map(steps) => steps.is_empty(),
            confluid::Value::Seq(steps) => steps.is_empty(),
            confluid::Value::Str(steps) => steps.is_empty(),
            _ => false,
        };
        if empty {
            return Err(Error::Value(
                "Subgraph: steps is empty — give it at least one step".to_owned(),
            )
            .into());
        }
        let confluid::Value::Map(steps) = &self.steps else {
            return Err(Error::Value(format!(
                "Subgraph: steps must be a mapping of step name -> op, got {}",
                type_name(&self.steps)
            ))
            .into());
        };
        let names: Vec<String> = steps.keys().map(|name| name.to_key_string()).collect();
        if !self.result.is_empty() && !names.contains(&self.result) {
            return Err(Error::Value(format!(
                "Subgraph: result {} does not name an inner step (the steps are: {})",
                repr(&self.result),
                repr_list(names.iter().map(String::as_str))
            ))
            .into());
        }
        for (name, value) in steps {
            refuse_swallowed_keys(&name.to_key_string(), value)?;
        }
        let result = (!self.result.is_empty()).then_some(self.result.as_str());
        parse_steps(steps, result).map_err(|refused| match refused.error {
            Error::StepReference(missing) if !names.contains(&missing.target) => {
                let how = if missing.key == "bind" {
                    format!("bind: {}={}", missing.param, repr(&missing.reference))
                } else {
                    format!("{}: {}", missing.key, repr(&missing.reference))
                };
                Error::Value(format!(
                    "Subgraph: step {} reads {} ({how}), which is not a step inside this subgraph — \
                     a step inside a subgraph reads only the record the subgraph receives and the \
                     steps before it inside (the steps are: {})",
                    repr(&missing.step),
                    repr(&missing.target),
                    repr_list(names.iter().map(String::as_str))
                ))
                .into()
            }
            error => Refused {
                error,
                located: refused.located,
            },
        })
    }

    /// Build the inner step `index` again with `params` written over its current values
    /// ([`rebuild_step`]), and write its new marker into `steps`: a later rebuild of the subgraph
    /// keeps the edit.
    pub(crate) fn rebuild_inner(
        &mut self,
        index: usize,
        params: &[(&str, Value)],
    ) -> Result<Rebuilt, Error> {
        self.ensure().map_err(Error::from)?;
        let parsed = self.parsed.as_mut().expect("ensured above");
        let before = rebuild_step(&mut parsed.built, &mut parsed.flow, index, params)?;
        self.write_back(index);
        Ok(before)
    }

    /// Write the current values of the inner step `index` into its marker and into `steps`: an
    /// inner subgraph whose own inside was edited keeps the edit when this one is built again.
    pub(crate) fn refresh_inner(&mut self, index: usize) {
        if self.ensure().is_err() {
            return;
        }
        if let Some(parsed) = self.parsed.as_mut() {
            parsed.built[index].refresh_marker();
        }
        self.write_back(index);
    }

    /// Put back what the inner step `index` ran before [`Subgraph::rebuild_inner`].
    pub(crate) fn restore_inner(&mut self, index: usize, before: Rebuilt) {
        let Some(parsed) = self.parsed.as_mut() else {
            return;
        };
        restore_step(&mut parsed.built, &mut parsed.flow, index, before);
        self.write_back(index);
    }

    /// Write the marker the inner step `index` was last built from into `steps`, and into the
    /// copy the inside was parsed from, so the inside is not parsed again for it.
    fn write_back(&mut self, index: usize) {
        let Some(parsed) = self.parsed.as_mut() else {
            return;
        };
        let step = &parsed.built[index];
        let Some(marker) = step.marker().cloned() else {
            return;
        };
        replace_marker(&mut self.steps, &step.name, &marker);
        replace_marker(&mut parsed.steps, &step.name, &marker);
    }

    /// What the inside needs from the record it receives and what it adds, read off the inner
    /// ops by name (`_boundary`): `consumes` is what an inner op needs that no earlier inner step
    /// produces, `produces` what the steps on the result's lineage write.
    fn boundary(&self) -> Option<(Entries, Entries)> {
        let parsed = self.parsed.as_ref()?;
        let flow = &parsed.flow;
        let output = flow.outputs();
        let mut returned = flow.lineages().swap_remove(output);
        returned.push(output);
        let mut consumes = Entries::new();
        let mut produces = Entries::new();
        let mut available: Vec<String> = Vec::new();
        for index in 0..parsed.built.len() {
            let Some(op) = flow.op(index) else { continue };
            for (entry, kind) in op.consumes().unwrap_or_default() {
                if !available.contains(&entry) && !consumes.contains_key(&entry) {
                    consumes.insert(entry, kind);
                }
            }
            for (entry, kind) in op.produces().unwrap_or_default() {
                available.push(entry.clone());
                if returned.contains(&index) {
                    produces.insert(entry, kind);
                }
            }
        }
        Some((consumes, produces))
    }

    /// Per inner step with an op, the outcomes it raises and the one it hangs off, with whether its
    /// record reaches the subgraph's result.
    fn outcomes(&self) -> Vec<(Vec<String>, String, bool)> {
        let Some(parsed) = &self.parsed else {
            return Vec::new();
        };
        let flow = &parsed.flow;
        let output = flow.outputs();
        let mut returned = flow.lineages().swap_remove(output);
        returned.push(output);
        (0..parsed.built.len())
            .filter_map(|index| {
                let op = flow.op(index)?;
                Some((op.flags(), op.requires(), returned.contains(&index)))
            })
            .collect()
    }
}

impl Op for Subgraph {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        self.ensure().map_err(Error::from)?.flow.run(record)
    }

    fn set_param(&mut self, name: &str, value: Value) -> Result<(), Error> {
        match (name, value) {
            ("result", Value::Text(result)) => {
                self.result = result;
                Ok(())
            }
            (name, _) => Err(Error::Attribute(format!(
                "the op takes no parameter {}",
                repr(name)
            ))),
        }
    }

    fn output(&self, name: &str) -> Option<Value> {
        (name == "result").then(|| Value::from(self.result.as_str()))
    }

    fn consumes(&self) -> Option<Entries> {
        self.boundary().map(|(consumes, _)| consumes)
    }

    fn produces(&self) -> Option<Entries> {
        self.boundary().map(|(_, produces)| produces)
    }

    /// The outcomes the steps on the result's lineage raise, so a step after the subgraph may hang
    /// off one; a sibling branch's never come back.
    fn flags(&self) -> Vec<String> {
        let mut raised: Vec<String> = Vec::new();
        for (flags, _, returned) in self.outcomes() {
            for flag in flags {
                if returned && !raised.contains(&flag) {
                    raised.push(flag);
                }
            }
        }
        raised
    }
}

/// Put `marker` in the place of the op marker of the step `name` of `steps`: the step itself, or
/// its `op:`.
fn replace_marker(steps: &mut confluid::Value, name: &str, marker: &confluid::TargetMarker) {
    let confluid::Value::Map(steps) = steps else {
        return;
    };
    let Some(step) = steps.get_mut(&confluid::MapKey::from(name)) else {
        return;
    };
    let slot = match step {
        confluid::Value::Map(step) => match step.get_mut(&confluid::MapKey::from("op")) {
            Some(op) => op,
            None => return,
        },
        step => step,
    };
    if matches!(slot, confluid::Value::Target(_)) {
        *slot = confluid::Value::Target(Arc::new(RwLock::new(marker.clone())));
    }
}

/// Python's `type(steps).__name__` for a `steps:` that is no mapping.
fn type_name(value: &confluid::Value) -> String {
    match value {
        confluid::Value::Seq(_) => "list".to_owned(),
        confluid::Value::Str(_) => "str".to_owned(),
        confluid::Value::Int(_) => "int".to_owned(),
        confluid::Value::Float(_) => "float".to_owned(),
        confluid::Value::Bool(_) => "bool".to_owned(),
        confluid::Value::Target(marker) => {
            let target = marker
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .target
                .clone();
            target.rsplit('.').next().unwrap_or(&target).to_owned()
        }
        other => other.short_display(),
    }
}

/// Refuse a reserved step key (`from:` …) written INSIDE an inner op's `!class:` marker
/// (`_refuse_swallowed_keys`): the op would take it as a parameter and the step would never see
/// it. The key goes beside the op, in a mapping.
fn refuse_swallowed_keys(name: &str, value: &confluid::Value) -> Result<(), Error> {
    let marker = match value {
        confluid::Value::Target(marker) => marker.clone(),
        confluid::Value::Map(step) => match step.get(&confluid::MapKey::from("op")) {
            Some(confluid::Value::Target(marker)) => marker.clone(),
            _ => return Ok(()),
        },
        _ => return Ok(()),
    };
    let marker = marker
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some((key, written)) = RESERVED_STEP_KEYS.iter().find_map(|key| {
        marker
            .kwargs
            .iter()
            .find(|(param, _)| param.as_str() == *key)
            .map(|(_, written)| (*key, written))
    }) else {
        return Ok(());
    };
    let path = marker.target.as_str();
    let class = path.rsplit('.').next().unwrap_or(path);
    Err(Error::Value(format!(
        "Subgraph: step {} carries {} inside its op's !class: marker, where {class} takes it as a \
         plain attribute and the step never reads it — write the step as a mapping: {name}: \
         {{op: !class:{path} {{...}}, {key}: {}}}",
        repr(name),
        repr(key),
        as_yaml(written)
    )))
}

/// A reserved key's value spelled as it is written in a flow document (`_as_yaml`).
fn as_yaml(value: &confluid::Value) -> String {
    match value {
        confluid::Value::Seq(items) => {
            format!(
                "[{}]",
                items.iter().map(as_yaml).collect::<Vec<_>>().join(", ")
            )
        }
        confluid::Value::Str(text) => text.clone(),
        other => other.short_display(),
    }
}

/// Open the subgraph a step built, when it is one, so a mistake inside is refused before the
/// first record (`_open_subgraph`): `flow step 'prep' (a subgraph): <inner refusal>`, with
/// `(at file:line:col)` when `where_` says where its marker is written and no inner level said
/// it already.
pub(crate) fn open_step(object: &SharedObject, name: &str, where_: &str) -> Result<(), Refused> {
    open(object, &format!("flow step {}", repr(name)), where_)
}

/// [`open_step`] for the member `index` of a stream's ops: `Stream.ops[1] (a subgraph): …`.
pub(crate) fn open_member(op: &SharedTrait<dyn Op>, index: usize) -> Result<(), Error> {
    open(op.object(), &format!("Stream.ops[{index}]"), "").map_err(Error::from)
}

/// [`open_step`] for a node a trace built again: `prep (a subgraph): …`.
pub(crate) fn open_node(object: &SharedObject, node: &str) -> Result<(), Error> {
    open(object, node, "").map_err(Error::from)
}

fn open(object: &SharedObject, label: &str, where_: &str) -> Result<(), Refused> {
    let Some(subgraph) = Subgraph::of(object) else {
        return Ok(());
    };
    let mut subgraph = subgraph
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Err(refused) = subgraph.ensure() else {
        return Ok(());
    };
    let at = if !where_.is_empty() && refused.located.is_empty() {
        format!(" (at {where_})")
    } else {
        String::new()
    };
    let message = format!("{label} (a subgraph): {}{at}", refused.error);
    let error = match refused.error {
        Error::Type(_) => Error::Type(message),
        _ => Error::Value(message),
    };
    let located = if refused.located.is_empty() {
        where_.to_owned()
    } else {
        refused.located
    };
    Err(Refused { error, located })
}
