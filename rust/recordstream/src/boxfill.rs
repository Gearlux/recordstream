//! Where a pane graph says its box goes (`recordstream/flow/box.py`: `box_fill`, `fill`).
//!
//! A pane graph reads one box of a record: its time span and its band. Which of the graph's
//! parameters take the box is the GRAPH's, written in its `app:` block:
//!
//! ```yaml
//! app:
//!   box: {y: [start_s, stop_s], x: [f0_hz, f1_hz]}
//!   grow: {step: 0.05, max: 0.25, named: cell.annotation.label, refused: cell.refused}
//! ```
//!
//! A graph whose contract says it takes a `selection` states the same there and has no `app: box`:
//! `selection: {y: [start_s, stop_s], x: [f0_hz, f1_hz], grow: {step: 0.05, max: 0.25, stop: cell.refused}}`,
//! an axis by any word registered for it ([`register_axis`](crate::register_axis)).
//!
//! `box` names, per axis of the box (`y`, `x`), the PAIR of parameter names that take it: every
//! node holding both names of a pair is set. The names are the graph's: this crate names no
//! domain's parameter. `grow` is read as written ([`Growth`]); running a box wider until it
//! names something is Python's `over_box`, which this crate does not hold. Each refusal carries
//! Python's words.

use confluid::{SharedObject, ValidationMode, Value as Fluid};
use indexmap::IndexMap;

use crate::contract::Sides;
use crate::error::{fluid_repr, key_repr, Error};
use crate::sides::axis_words;

/// The axes of a box, in the order a refusal lists them.
const AXES: [&str; 2] = ["y", "x"];

/// How an identifying pane grows a box that named nothing, as the graph states it.
#[derive(Debug, Clone, PartialEq)]
pub struct Growth {
    /// The share of the box's width it grows by per try.
    pub step: f64,
    /// The most it ever grows, as a share of the box's width.
    pub max: f64,
    /// The dotted path, in the run's record, of what names: growth stops when it holds something.
    pub named: String,
    /// The dotted path of a refusal in the record; empty when the graph states none.
    pub refused: String,
}

/// A pane graph's statement of its box: per axis the pair of parameter names that take it, and
/// its growth.
#[derive(Debug, Clone, PartialEq)]
pub struct BoxFill {
    /// Per axis (`y`, `x`), in the graph's order: the parameters its low and high edge set.
    pub pairs: IndexMap<String, (String, String)>,
    /// The growth the graph states, `None` when it states none.
    pub grow: Option<Growth>,
}

/// One box of a record: per axis its low and high edge, `None` for an axis the box does not have.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxEdges {
    /// The time span (`y0`, `y1`).
    pub y: Option<(f64, f64)>,
    /// The band (`x0`, `x1`).
    pub x: Option<(f64, f64)>,
}

/// A node of a pane's chain, as [`fill`] reads and sets it (Python's `hasattr` / `setattr`).
pub trait BoxNode {
    /// Whether the node takes the parameter `name`.
    fn has(&self, name: &str) -> bool;
    /// `name` set to `value`.
    ///
    /// # Errors
    /// The node's own refusal of the value.
    fn set(&self, name: &str, value: f64) -> Result<(), Error>;
}

impl BoxNode for SharedObject {
    fn has(&self, name: &str) -> bool {
        self.instance
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .slot_names()
            .contains(&name)
    }

    fn set(&self, name: &str, value: f64) -> Result<(), Error> {
        self.instance
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .set_slot_value(name, Fluid::Float(value), ValidationMode::Strict, None)
            .map(|_| ())
            .map_err(|error| Error::Type(format!("{name}: {error}")))
    }
}

fn entry<'a>(value: Option<&'a Fluid>, key: &str) -> Option<&'a Fluid> {
    match value {
        Some(Fluid::Map(entries)) => entries
            .get(&confluid::MapKey::from(key))
            .filter(|inner| !matches!(inner, Fluid::Null)),
        _ => None,
    }
}

fn number(value: Option<&Fluid>, what: &str, place: &str) -> Result<f64, Error> {
    let found = match value {
        Some(Fluid::Int(number)) if *number >= 0 => Some(*number as f64),
        Some(Fluid::Float(number)) if *number >= 0.0 => Some(*number),
        _ => None,
    };
    found.ok_or_else(|| {
        Error::Value(format!(
            "{place}: app: grow: {what} is {} — a number of 0 or more (0.05 is 5 %)",
            value.map_or_else(|| "None".to_owned(), fluid_repr)
        ))
    })
}

/// The selection a contract takes, as a box's fill (`_of_selection`); `None` for one that takes
/// none. Only the selection's own declaration is checked: the entry types beside it are the host's.
fn of_selection(contract: &Sides, place: &str) -> Result<Option<BoxFill>, Error> {
    let Some(selection) = &contract.taken.selection else {
        return Ok(None);
    };
    let refused = |why: String| Error::Value(format!("{place}: {why}"));
    contract.check_selection().map_err(refused)?;
    let words = axis_words();
    let pairs = selection
        .axes
        .iter()
        .filter_map(|(word, pair)| {
            let (_, axis) = words.iter().find(|(known, _)| known == word)?;
            Some((axis.clone(), pair.clone()))
        })
        .collect();
    let Some(grow) = &selection.grow else {
        return Ok(Some(BoxFill { pairs, grow: None }));
    };
    if contract.given.label.is_empty() {
        return Err(refused(
            "the selection grows until the graph names something — say where under gives: label"
                .to_owned(),
        ));
    }
    Ok(Some(BoxFill {
        pairs,
        grow: Some(Growth {
            step: grow.step,
            max: grow.max,
            named: contract.given.label.clone(),
            refused: grow.stop.clone(),
        }),
    }))
}

/// The box a graph document states: its contract's `selection`, else its `app: box` /
/// `app: grow`; `place` names the graph in a refusal.
///
/// # Errors
/// [`Error::Value`]: the graph states no box, states it twice, or in a block that is not as the
/// module says.
pub fn box_fill(document: &Fluid, place: &str) -> Result<BoxFill, Error> {
    let app = entry(Some(document), "app");
    let selected = match Sides::of_document(document, place).map_err(Error::Value)? {
        Some(contract) => of_selection(&contract, place)?,
        None => None,
    };
    if let Some(selected) = selected {
        if entry(app, "box").is_some() {
            return Err(Error::Value(format!(
                "{place}: the graph states its box twice, as app: box and as the selection its \
                 contract takes"
            )));
        }
        return Ok(selected);
    }
    let Some(stated) = entry(app, "box") else {
        return Err(Error::Value(format!(
            "{place}: the graph states no app: box — which of its parameters take the box's span"
        )));
    };
    let axes = match stated {
        Fluid::Map(axes) if !axes.is_empty() => axes,
        other => {
            return Err(Error::Value(format!(
            "{place}: app: box is {} — a map of axis (y, x) to the two parameter names it fills",
            fluid_repr(other)
        )))
        }
    };
    let mut pairs = IndexMap::new();
    for (axis, names) in axes {
        let Some(axis) = axis.as_str().filter(|axis| AXES.contains(axis)) else {
            return Err(Error::Value(format!(
                "{place}: app: box names the axis {} — a box has {}",
                key_repr(axis),
                AXES.join(", ")
            )));
        };
        let pair = match names {
            Fluid::Seq(names) => match names.as_slice() {
                [Fluid::Str(low), Fluid::Str(high)] => Some((low.clone(), high.clone())),
                _ => None,
            },
            _ => None,
        };
        let Some(pair) = pair else {
            return Err(Error::Value(format!(
                "{place}: app: box: {axis} is {} — the two parameter names its low and high edge set",
                fluid_repr(names)
            )));
        };
        pairs.insert(axis.to_owned(), pair);
    }
    let Some(grow) = entry(app, "grow") else {
        return Ok(BoxFill { pairs, grow: None });
    };
    let named = match entry(Some(grow), "named") {
        Some(Fluid::Str(named)) if !named.is_empty() => named.clone(),
        _ => {
            return Err(Error::Value(format!(
                "{place}: app: grow is {} — {{step, max, named: <path of what names>, refused: <path>}}",
                fluid_repr(grow)
            )))
        }
    };
    let refused = match entry(Some(grow), "refused") {
        None => String::new(),
        Some(Fluid::Str(refused)) => refused.clone(),
        Some(Fluid::Bool(false)) => String::new(),
        Some(other) => {
            return Err(Error::Value(format!(
                "{place}: app: grow: refused is {} — the dotted path of a refusal in the record",
                fluid_repr(other)
            )))
        }
    };
    Ok(BoxFill {
        pairs,
        grow: Some(Growth {
            step: number(entry(Some(grow), "step"), "step", place)?,
            max: number(entry(Some(grow), "max"), "max", place)?,
            named,
            refused,
        }),
    })
}

/// `edges` into every node holding both names of a pair the graph states for an axis the box has.
///
/// # Errors
/// [`Error::Value`]: no node takes the box's time span (`y`), so the graph would read some other
/// window. A node's own refusal of a value.
pub fn fill<N: BoxNode>(nodes: &[N], declared: &BoxFill, edges: &BoxEdges) -> Result<(), Error> {
    for (axis, (low, high)) in &declared.pairs {
        let edge = if axis == "y" { edges.y } else { edges.x };
        let Some((first, last)) = edge else {
            continue;
        };
        let taken: Vec<&N> = nodes
            .iter()
            .filter(|node| node.has(low) && node.has(high))
            .collect();
        if axis == "y" && taken.is_empty() {
            return Err(Error::Value(format!(
                "no node of the pane takes {low} and {high} — the box's span reaches nothing"
            )));
        }
        for node in taken {
            node.set(low, first)?;
            node.set(high, last)?;
        }
    }
    Ok(())
}
