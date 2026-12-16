//! What a graph takes from the app that runs it and what it gives back, read from the two blocks
//! of its contract — `recordstream/sides.py`, word for word.
//!
//! `takes` is what a person picks or does in the app: a dataset, a model, a method, a parameter,
//! the box drawn on the open record. `gives` is what the app shows or keeps. What a block points
//! at is a NAME (`from: stream`), never a `!ref:`. A block that cannot be read is refused naming
//! the place and what may stand there.

use std::sync::Mutex;

use confluid::{MapKey, Value as Fluid, ValueMap};
use indexmap::IndexMap;

use crate::error::{fluid_repr, repr};

/// "Any type", as a declaration holds it (`ANY_TYPE`); a block writes it `Any`.
pub(crate) const ANY_TYPE: &str = "*";
/// The slot a taken dataset is handed in under when a graph takes one.
pub(crate) const TAKEN_DATASET: &str = "records";
/// The slot a given dataset is handed back under.
pub(crate) const GIVEN_DATASET: &str = "stream";

/// The words registered for the axes of a box beside its own, `y` and `x` (`_AXIS_WORDS`).
static AXIS_WORDS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

/// Let a contract's `selection` call `axis` of a box (`y` or `x`) by `word` (`register_axis`).
///
/// # Errors
/// `axis` is neither, or the word already names the other one.
///
/// ```
/// use recordstream::register_axis;
///
/// register_axis("time", "y").unwrap();
/// assert_eq!(
///     register_axis("time", "x").unwrap_err().to_string(),
///     "'time' already names the axis y of a box"
/// );
/// ```
pub fn register_axis(word: &str, axis: &str) -> Result<(), crate::Error> {
    if axis != "y" && axis != "x" {
        return Err(crate::Error::Value(format!(
            "a box has the axes y and x, not {}",
            repr(axis)
        )));
    }
    if let Some((_, named)) = axis_words().into_iter().find(|(known, _)| known == word) {
        if named != axis {
            return Err(crate::Error::Value(format!(
                "{} already names the axis {named} of a box",
                repr(word)
            )));
        }
        return Ok(());
    }
    AXIS_WORDS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push((word.to_owned(), axis.to_owned()));
    Ok(())
}

/// `(word, axis)` of every word a selection may be written in (`axis_words`).
pub(crate) fn axis_words() -> Vec<(String, String)> {
    let own = ["y", "x"].map(|axis| (axis.to_owned(), axis.to_owned()));
    own.into_iter()
        .chain(
            AXIS_WORDS
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .iter()
                .cloned(),
        )
        .collect()
}

/// The entries of a record, as a block declares them: those every record carries, those one may
/// lack, and the key of those kept under another name in the graph's records.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Entries {
    pub(crate) required: IndexMap<String, String>,
    pub(crate) optional: IndexMap<String, String>,
    pub(crate) read_from: IndexMap<String, String>,
}

impl Entries {
    /// Every entry with its type, the required ones first.
    pub(crate) fn types(&self) -> impl Iterator<Item = (&String, &String)> {
        self.required.iter().chain(self.optional.iter())
    }

    pub(crate) fn holds(&self, entry: &str) -> bool {
        self.required.contains_key(entry) || self.optional.contains_key(entry)
    }
}

/// A dataset a graph takes: what its records carry, the parts it must have, and the key its
/// folder is put in. What reads such a folder is checked and not kept: no Rust caller opens one.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct TakenDataset {
    pub(crate) record: Entries,
    pub(crate) parts: Vec<String>,
    pub(crate) to: String,
}

/// How far a selection that names nothing is widened.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SelectionGrowth {
    pub(crate) step: f64,
    pub(crate) max: f64,
    pub(crate) stop: String,
}

/// The box drawn on the open record: the pair of parameters each axis fills, and how it grows.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Selection {
    pub(crate) axes: IndexMap<String, (String, String)>,
    pub(crate) grow: Option<SelectionGrowth>,
}

/// One thing a graph gives beside its records: its kind, whether the app can do without it, and
/// the name of the object it is read from — or the class names typed in place.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Slot {
    pub(crate) kind: String,
    pub(crate) optional: bool,
    pub(crate) read_from: String,
    pub(crate) typed: Option<Vec<String>>,
}

/// A contract's `takes` block. Its model, methods and parameters are checked here and read as
/// settings from the text (`settings.rs`).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Taken {
    pub(crate) datasets: IndexMap<String, TakenDataset>,
    pub(crate) record: Entries,
    pub(crate) selection: Option<Selection>,
    pub(crate) values: IndexMap<String, String>,
}

impl Taken {
    /// The name of everything the app hands in when it runs the graph (`inputs`).
    pub(crate) fn inputs(&self) -> Vec<&str> {
        self.datasets
            .keys()
            .chain(self.record.types().map(|(entry, _)| entry))
            .chain(self.values.keys())
            .map(String::as_str)
            .collect()
    }
}

/// A contract's `gives` block.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Given {
    /// The name of the stream the records are read from, blank while none is wired; `None` for a
    /// graph that gives no dataset.
    pub(crate) dataset: Option<String>,
    pub(crate) record: Entries,
    pub(crate) plots: Vec<String>,
    /// The dotted path, in the answered record, of the label the graph names.
    pub(crate) label: String,
    pub(crate) boxes: Entries,
    pub(crate) slots: IndexMap<String, Slot>,
}

// ---------------------------------------------------------------------------- reading the blocks

type Read<T> = Result<T, String>;

/// `(type name, optional)` of a written type (`_typed`).
fn typed(value: Option<&Fluid>, place: &str) -> Read<(String, bool)> {
    let shown = |value: Option<&Fluid>| value.map_or_else(|| "None".to_owned(), fluid_repr);
    let spelled = match value {
        Some(Fluid::Str(text)) if !text.trim().is_empty() => text.trim(),
        _ => {
            return Err(format!(
                "{place} is {} — write its type: Image, Any, Optional[Boxes]",
                shown(value)
            ))
        }
    };
    let inner = spelled
        .strip_prefix("Optional[")
        .and_then(|rest| rest.strip_suffix(']'))
        .filter(|inner| !inner.is_empty());
    let name = inner.map_or(spelled, str::trim);
    if name == ANY_TYPE {
        return Err(format!(
            "{place} is {} — any type is written Any",
            shown(value)
        ));
    }
    let name = if name == "Any" { ANY_TYPE } else { name };
    Ok((name.to_owned(), inner.is_some()))
}

/// A block of names (`_map`): a mapping whose keys are all texts.
fn map<'a>(value: &'a Fluid, place: &str) -> Read<&'a ValueMap> {
    match value {
        Fluid::Map(block) if block.keys().all(|key| key.as_str().is_some()) => Ok(block),
        _ => Err(format!(
            "{place} is {} — it is a block of names",
            fluid_repr(value)
        )),
    }
}

/// The pairs of a block [`map`] has read.
fn pairs(block: &ValueMap) -> impl Iterator<Item = (&str, &Fluid)> {
    block
        .iter()
        .filter_map(|(key, value)| Some((key.as_str()?, value)))
}

fn get<'a>(block: &'a ValueMap, key: &str) -> Option<&'a Fluid> {
    block.get(&MapKey::from(key))
}

fn known(block: &ValueMap, keys: &[&str], place: &str) -> Read<()> {
    match pairs(block).find(|(key, _)| !keys.contains(key)) {
        Some((key, _)) => Err(format!(
            "{place} has no {} — it may say: {}",
            repr(key),
            keys.join(", ")
        )),
        None => Ok(()),
    }
}

fn name(value: Option<&Fluid>, place: &str, example: &str) -> Read<String> {
    match value {
        Some(Fluid::Str(text)) if !text.trim().is_empty() => Ok(text.trim().to_owned()),
        _ => Err(format!(
            "{place} is {} — write a name, like {example}",
            value.map_or_else(|| "None".to_owned(), fluid_repr)
        )),
    }
}

fn names(value: &Fluid, place: &str, example: &str) -> Read<Vec<String>> {
    match value {
        Fluid::Seq(members) => members
            .iter()
            .map(|one| name(Some(one), &format!("one of {place}"), example))
            .collect(),
        _ => Err(format!(
            "{place} is {} — write a list, like [{example}]",
            fluid_repr(value)
        )),
    }
}

/// `key` of `block` as a name, blank when the block does not say it.
fn named(block: &ValueMap, key: &str, place: &str, example: &str) -> Read<String> {
    match get(block, key) {
        Some(value) => name(Some(value), &format!("{place}: {key}"), example),
        None => Ok(String::new()),
    }
}

/// `key` of `block` as a list of names, empty when the block does not say it.
fn listed(block: &ValueMap, key: &str, place: &str, example: &str) -> Read<Vec<String>> {
    match get(block, key) {
        Some(value) => names(value, &format!("{place}: {key}"), example),
        None => Ok(Vec::new()),
    }
}

/// A `record:` block (`_entries`); with `wired`, an entry may say the key it is read from,
/// `{type: Label, from: class}`.
fn entries(value: &Fluid, place: &str, wired: bool) -> Read<Entries> {
    let mut found = Entries::default();
    for (entry, written) in pairs(map(value, place)?) {
        let at = format!("{place}: {entry}");
        let mut type_ = Some(written);
        if let (Fluid::Map(_), true) = (written, wired) {
            let said = map(written, &at)?;
            known(said, &["type", "from"], &at)?;
            if let Some(from) = get(said, "from") {
                found.read_from.insert(
                    entry.to_owned(),
                    name(Some(from), &format!("{at}: from"), "image")?,
                );
            }
            type_ = get(said, "type");
        }
        let (kind, may_lack) = typed(type_, &at)?;
        let side = if may_lack {
            &mut found.optional
        } else {
            &mut found.required
        };
        side.insert(entry.to_owned(), kind);
    }
    Ok(found)
}

/// `key` of `block` as a record's entries, none when the block does not say it.
fn record(block: &ValueMap, key: &str, place: &str, wired: bool) -> Read<Entries> {
    match get(block, key) {
        Some(value) => entries(value, &format!("{place}: {key}"), wired),
        None => Ok(Entries::default()),
    }
}

fn dataset(value: &Fluid, place: &str) -> Read<TakenDataset> {
    let block = map(value, place)?;
    known(
        block,
        &["record", "parts", "to", "read_by", "written_as"],
        place,
    )?;
    let found = TakenDataset {
        record: record(block, "record", place, false)?,
        parts: listed(block, "parts", place, "train, val")?,
        to: named(block, "to", place, "dataset_dir")?,
    };
    match get(block, "read_by") {
        None => {}
        Some(one @ Fluid::Str(_)) => {
            name(
                Some(one),
                &format!("one of {place}: read_by"),
                "my_package.BoxFolder",
            )?;
        }
        Some(several) => {
            names(
                several,
                &format!("{place}: read_by"),
                "my_package.BoxFolder",
            )?;
        }
    }
    named(block, "written_as", place, "a folder of boxes")?;
    Ok(found)
}

fn number(value: Option<&Fluid>, place: &str) -> Read<f64> {
    match value {
        Some(Fluid::Int(number)) if *number >= 0 => Ok(*number as f64),
        Some(Fluid::Float(number)) if *number >= 0.0 => Ok(*number),
        _ => Err(format!(
            "{place} is {} — a number of 0 or more (0.05 is 5 %)",
            value.map_or_else(|| "None".to_owned(), fluid_repr)
        )),
    }
}

fn selection(value: &Fluid, place: &str) -> Read<Selection> {
    let block = map(value, place)?;
    let mut axes = IndexMap::new();
    for (word, pair) in pairs(block) {
        if word == "grow" || word == "range" {
            continue;
        }
        let edges = names(pair, &format!("{place}: {word}"), "low, high")?;
        let [low, high] = edges.as_slice() else {
            return Err(format!(
                "{place}: {word} is {} — the two parameters its low and its high edge fill",
                fluid_repr(pair)
            ));
        };
        axes.insert(word.to_owned(), (low.clone(), high.clone()));
    }
    if axes.is_empty() {
        return Err(format!(
            "{place} names no axis — say which parameters the drawn box fills, like y: [top, bottom]"
        ));
    }
    let grow = match get(block, "grow") {
        Some(value) => {
            let at = format!("{place}: grow");
            let said = map(value, &at)?;
            known(said, &["step", "max", "stop"], &at)?;
            Some(SelectionGrowth {
                step: number(get(said, "step"), &format!("{at}: step"))?,
                max: number(get(said, "max"), &format!("{at}: max"))?,
                stop: named(said, "stop", &at, "cell.refused")?,
            })
        }
        None => None,
    };
    named(block, "range", place, "band")?;
    Ok(Selection { axes, grow })
}

const TAKES: [&str; 8] = [
    "dataset",
    "datasets",
    "record",
    "model",
    "methods",
    "parameters",
    "selection",
    "values",
];

/// The `takes` block `value` of the contract `label`; `None` and null take nothing
/// (`read_taken`).
///
/// # Errors
/// A block that cannot be read, naming the place and what may stand there.
pub(crate) fn read_taken(value: Option<&Fluid>, label: &str) -> Read<Taken> {
    let value = match value {
        None | Some(Fluid::Null) => return Ok(Taken::default()),
        Some(value) => value,
    };
    let place = &format!("{label}: takes");
    let block = map(value, place)?;
    known(block, &TAKES, place)?;
    let mut datasets = IndexMap::new();
    match (get(block, "dataset"), get(block, "datasets")) {
        (Some(_), Some(_)) => {
            return Err(format!(
                "{place} has both dataset and datasets — one dataset, or several by name"
            ))
        }
        (Some(one), None) => {
            datasets.insert(
                TAKEN_DATASET.to_owned(),
                dataset(one, &format!("{place}: dataset"))?,
            );
        }
        (None, Some(several)) => {
            let at = format!("{place}: datasets");
            for (slot, one) in pairs(map(several, &at)?) {
                datasets.insert(slot.to_owned(), dataset(one, &format!("{at}: {slot}"))?);
            }
        }
        (None, None) => {}
    }
    if let Some(methods) = get(block, "methods") {
        for (method, said) in pairs(map(methods, &format!("{place}: methods"))?) {
            let at = format!("{place}: methods: {method}");
            let said = map(said, &at)?;
            known(said, &["pick", "parameters"], &at)?;
            name(
                get(said, "pick"),
                &format!("{at}: pick"),
                "FlagOutliers.method",
            )?;
            listed(said, "parameters", &at, "FlagOutliers.contamination")?;
        }
    }
    let mut values = IndexMap::new();
    if let Some(said) = get(block, "values") {
        let at = format!("{place}: values");
        for (slot, written) in pairs(map(said, &at)?) {
            let (kind, _) = typed(Some(written), &format!("{at}: {slot}"))?;
            values.insert(slot.to_owned(), kind);
        }
    }
    let record = record(block, "record", place, false)?;
    named(block, "model", place, "runnable.model")?;
    listed(block, "parameters", place, "batch_size")?;
    let selection = match get(block, "selection") {
        Some(value) => Some(selection(value, &format!("{place}: selection"))?),
        None => None,
    };
    let taken = Taken {
        datasets,
        record,
        selection,
        values,
    };
    let handed = taken.inputs();
    if let Some((_, twice)) = handed
        .iter()
        .enumerate()
        .find(|(at, name)| handed[..*at].contains(*name))
    {
        return Err(format!(
            "{place} names {} twice — one name for each thing the app hands in",
            repr(twice)
        ));
    }
    Ok(taken)
}

/// `(slot, kind, whether the app can do without it when nothing is said)` (`_SLOTS`).
const SLOTS: [(&str, &str, bool); 3] = [
    ("sink", "Sink", false),
    ("classes", "List[str]", false),
    ("view", "View", true),
];
const OF_ONE_RECORD: [&str; 4] = ["record", "plot", "label", "boxes"];
const GIVES: [&str; 10] = [
    "dataset", "record", "plot", "label", "boxes", "sink", "classes", "view", "model", "metrics",
];

/// The names of the slots a graph gives from an object of its own.
pub(crate) fn slot_names() -> impl Iterator<Item = &'static str> {
    SLOTS.iter().map(|(slot, _, _)| *slot)
}

fn slot(which: &(&str, &str, bool), written: &Fluid, place: &str) -> Read<Slot> {
    let (slot, kind, mut optional) = *which;
    let mut written = Some(written);
    if let Some(Fluid::Map(_)) = written {
        let said = map(written.expect("matched"), place)?;
        known(said, &["type", "from"], place)?;
        if let Some(type_) = get(said, "type") {
            let (found, may_lack) = typed(Some(type_), &format!("{place}: type"))?;
            optional = may_lack;
            if found != kind {
                return Err(format!(
                    "{place} is a {found} — a graph's {slot} is a {kind}"
                ));
            }
        }
        written = get(said, "from");
    }
    let mut found = Slot {
        kind: kind.to_owned(),
        optional,
        read_from: String::new(),
        typed: None,
    };
    match written {
        None | Some(Fluid::Null) => {}
        Some(Fluid::Seq(members)) if slot == "classes" => {
            found.typed = Some(
                members
                    .iter()
                    .map(|one| match one {
                        Fluid::Str(text) => text.clone(),
                        other => fluid_repr(other),
                    })
                    .collect(),
            );
        }
        written => found.read_from = name(written, place, "the object's name in the graph")?,
    }
    Ok(found)
}

/// The `gives` block `value` of the contract `label`; `None` and null give nothing
/// (`read_given`).
///
/// # Errors
/// A block that cannot be read, naming the place and what may stand there.
pub(crate) fn read_given(value: Option<&Fluid>, label: &str) -> Read<Given> {
    let value = match value {
        None | Some(Fluid::Null) => return Ok(Given::default()),
        Some(value) => value,
    };
    let place = &format!("{label}: gives");
    let block = map(value, place)?;
    known(block, &GIVES, place)?;
    let mut given = Given::default();
    if let Some(said) = get(block, "dataset") {
        if let Some(beside) = OF_ONE_RECORD.iter().find(|key| get(block, key).is_some()) {
            return Err(format!(
                "{place} has both dataset and {beside} — a graph gives one or the other"
            ));
        }
        let at = format!("{place}: dataset");
        let said = map(said, &at)?;
        known(said, &["from", "record"], &at)?;
        given.dataset = Some(match get(said, "from") {
            None | Some(Fluid::Null) => String::new(),
            from => name(from, &format!("{at}: from"), "stream")?,
        });
        given.record = record(said, "record", &at, true)?;
    } else {
        given.record = record(block, "record", place, false)?;
    }
    given.boxes = record(block, "boxes", place, false)?;
    if let Some((twice, _)) = given
        .record
        .types()
        .find(|(entry, _)| given.boxes.holds(entry))
    {
        return Err(format!(
            "{place} names {} as an entry and as boxes — give it one place",
            repr(twice)
        ));
    }
    given.plots = match get(block, "plot") {
        Some(one @ Fluid::Str(_)) => {
            vec![name(Some(one), &format!("one of {place}: plot"), "psd")?]
        }
        _ => listed(block, "plot", place, "psd")?,
    };
    given.label = named(block, "label", place, "cell.annotation.label")?;
    for which in &SLOTS {
        if let Some(written) = get(block, which.0) {
            given.slots.insert(
                which.0.to_owned(),
                slot(which, written, &format!("{place}: {}", which.0))?,
            );
        }
    }
    named(block, "model", place, "checkpoints/model.safetensors")?;
    listed(block, "metrics", place, "val/map_50")?;
    Ok(given)
}

#[cfg(test)]
mod tests {
    use confluid::parse_confluid_yaml;

    use super::{read_given, read_taken};

    fn block(text: &str) -> confluid::Value {
        parse_confluid_yaml(text, None).expect("valid YAML")
    }

    fn taken(text: &str) -> Result<super::Taken, String> {
        read_taken(Some(&block(text)), "g")
    }

    fn given(text: &str) -> Result<super::Given, String> {
        read_given(Some(&block(text)), "g")
    }

    // Python: tests/test_graph_sides.py — every refusal says the place and what may stand there
    #[test]
    fn a_block_that_cannot_be_read_is_refused_in_pythons_words() {
        for (text, refused) in [
            ("mask", "g: takes is 'mask' — it is a block of names"),
            ("[a]", "g: takes is ['a'] — it is a block of names"),
            (
                "{stream: x}",
                "g: takes has no 'stream' — it may say: dataset, datasets, record, model, methods, \
                 parameters, selection, values",
            ),
            (
                "{dataset: {}, datasets: {}}",
                "g: takes has both dataset and datasets — one dataset, or several by name",
            ),
            (
                "{record: {a: '*'}}",
                "g: takes: record: a is '*' — any type is written Any",
            ),
            (
                "{record: {a: 3}}",
                "g: takes: record: a is 3 — write its type: Image, Any, Optional[Boxes]",
            ),
            (
                "{selection: {y: [a]}}",
                "g: takes: selection: y is ['a'] — the two parameters its low and its high edge fill",
            ),
            (
                "{selection: {}}",
                "g: takes: selection names no axis — say which parameters the drawn box fills, \
                 like y: [top, bottom]",
            ),
            (
                "{selection: {y: [a, b], grow: {step: -1, max: 1}}}",
                "g: takes: selection: grow: step is -1 — a number of 0 or more (0.05 is 5 %)",
            ),
            (
                "{methods: {m: {}}}",
                "g: takes: methods: m: pick is None — write a name, like FlagOutliers.method",
            ),
            (
                "{parameters: x}",
                "g: takes: parameters is 'x' — write a list, like [batch_size]",
            ),
            (
                "{record: {a: Any}, values: {a: int}}",
                "g: takes names 'a' twice — one name for each thing the app hands in",
            ),
        ] {
            assert_eq!(taken(text).unwrap_err(), refused, "{text}");
        }
        for (text, refused) in [
            (
                "{classes: 3}",
                "g: gives: classes is 3 — write a name, like the object's name in the graph",
            ),
            (
                "{sink: {type: Image}}",
                "g: gives: sink is a Image — a graph's sink is a Sink",
            ),
            (
                "{dataset: {}, plot: psd}",
                "g: gives has both dataset and plot — a graph gives one or the other",
            ),
            (
                "{record: {a: Any}, boxes: {a: Any}}",
                "g: gives names 'a' as an entry and as boxes — give it one place",
            ),
        ] {
            assert_eq!(given(text).unwrap_err(), refused, "{text}");
        }
    }
}
