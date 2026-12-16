//! A graph's contract — `ops/contract.py`'s `GraphContract`, read and checked: what a graph takes
//! from the app that runs it and what it gives back, in the two blocks [`sides`](crate::sides)
//! reads.
//!
//! The Rust server never builds a contract: it reads the blocks off the document
//! ([`Sides::read`]), draws its two cards from them (`model.rs`) and refuses what it declares in
//! Python's words ([`Sides::check_declaration`], [`Sides::check_names`]).

use confluid::{configurable, Value as Fluid};
use indexmap::IndexMap;

use crate::error::repr;
use crate::sides::{axis_words, read_given, read_taken, Given, Taken, ANY_TYPE, GIVEN_DATASET};
use crate::value::item_type_names;

/// The kinds a slot may declare besides the registered item types (`GRAPH_SLOT_KINDS`).
pub const GRAPH_SLOT_KINDS: [&str; 11] = [
    "Stream",
    "Source",
    "Sink",
    "Op",
    "Record",
    "View",
    "List[str]",
    "str",
    "int",
    "float",
    "bool",
];

/// The plain types a record entry may declare (`PLAIN_TYPES`).
const PLAIN_TYPES: [&str; 4] = ["str", "bool", "int", "float"];

/// What a graph takes from the app that runs it and what it gives back, as a document writes it.
#[configurable(
    name = "recordstream.ops.contract.GraphContract",
    category = "contract"
)]
#[derive(Debug)]
pub struct GraphContract {
    /// The graph's name, the refusals' label.
    #[confluid(default = String::new())]
    pub name: String,
    /// What the app hands the graph: a block of names.
    #[confluid(default = Fluid::Null, no_broadcast)]
    pub takes: Fluid,
    /// What the app gets back: a block of names.
    #[confluid(default = Fluid::Null, no_broadcast)]
    pub gives: Fluid,
}

/// A contract as its two blocks say it.
#[derive(Debug, Clone, Default)]
pub(crate) struct Sides {
    /// The refusals' label: the contract's name, else `graph contract`.
    label: String,
    pub(crate) taken: Taken,
    pub(crate) given: Given,
}

impl Sides {
    /// The contract a marker's `kwargs` write (`_read_sides`).
    ///
    /// # Errors
    /// A key that is none of its parameters, or a block that cannot be read.
    pub(crate) fn read(kwargs: &IndexMap<String, Fluid>) -> Result<Self, String> {
        if let Some(unknown) = kwargs
            .keys()
            .find(|key| !matches!(key.as_str(), "name" | "takes" | "gives"))
        {
            return Err(format!(
                "a GraphContract has no {} — it says what the graph takes: and what it gives:",
                repr(unknown)
            ));
        }
        let label = match kwargs.get("name") {
            Some(Fluid::Str(name)) if !name.is_empty() => name.clone(),
            _ => "graph contract".to_owned(),
        };
        Ok(Self {
            taken: read_taken(kwargs.get("takes"), &label)?,
            given: read_given(kwargs.get("gives"), &label)?,
            label,
        })
    }

    /// The one contract of the graph `document`, found by its class whatever its key
    /// (`contract_in`); `None` for a graph that has none. `graph` names it in a refusal.
    ///
    /// # Errors
    /// The graph has several, the contract says nothing, it cannot be read, or it names
    /// something the graph does not hold.
    pub(crate) fn of_document(document: &Fluid, graph: &str) -> Result<Option<Self>, String> {
        let kwargs_of = |value: &Fluid| match value {
            Fluid::Target(marker) => {
                let marker = marker
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let class = marker.target.rsplit('.').next();
                (class == Some("GraphContract")).then(|| marker.kwargs.clone())
            }
            _ => None,
        };
        let mut found = Vec::new();
        let mut top = Vec::new();
        match document {
            Fluid::Map(entries) => {
                for (key, value) in entries {
                    match kwargs_of(value) {
                        Some(kwargs) => found.push(kwargs),
                        None => top.push(key.to_key_string()),
                    }
                }
            }
            other => found.extend(kwargs_of(other)),
        }
        if found.len() > 1 {
            return Err(format!(
                "{graph}: the graph has {} contracts — it says what it takes and gives in one",
                found.len()
            ));
        }
        let Some(kwargs) = found.pop() else {
            return Ok(None);
        };
        let contract = Self::read(&kwargs)?;
        let says = |side: &str| !matches!(kwargs.get(side), None | Some(Fluid::Null));
        if !says("takes") && !says("gives") {
            return Err(format!(
                "{graph}: its GraphContract says neither what the graph takes nor what it gives — \
                 write the blocks takes: and gives: under it"
            ));
        }
        contract.check_names(&top)?;
        Ok(Some(contract))
    }

    /// Whether the graph gives a slot of this name: its dataset, a sink, class names, a view, or
    /// boxes a record may lack (`outputs` and `optional`).
    fn gives_slot(&self, name: &str) -> bool {
        (self.given.dataset.is_some() && name == GIVEN_DATASET)
            || self.given.slots.contains_key(name)
            || self.given.boxes.optional.contains_key(name)
    }

    /// Refuse a declaration that cannot work (`check_declaration`), in Python's order: a type
    /// nothing registers, a record entry named like a slot of the graph, an axis of the selection
    /// that is none.
    pub(crate) fn check_declaration(&self) -> Result<(), String> {
        let label = &self.label;
        let items = item_type_names();
        let datasets = self.taken.datasets.values().map(|dataset| &dataset.record);
        let sides = std::iter::once(("takes", &self.taken.record))
            .chain(datasets.map(|record| ("takes", record)))
            .chain([("gives", &self.given.record), ("gives", &self.given.boxes)]);
        for (side, entries) in sides {
            for (entry, kind) in entries.types() {
                let kind = kind.as_str();
                if kind != ANY_TYPE && !PLAIN_TYPES.contains(&kind) && !items.contains(&kind) {
                    return Err(format!(
                        "{label}: {side} {} of type {}, which is neither a plain type ({}), Any, \
                         nor a registered item type",
                        repr(entry),
                        repr(kind),
                        PLAIN_TYPES.join(", ")
                    ));
                }
            }
        }
        for (slot, kind) in &self.taken.values {
            if !GRAPH_SLOT_KINDS.contains(&kind.as_str()) && !items.contains(&kind.as_str()) {
                return Err(format!(
                    "{label}: takes {} of type {}, which is neither a graph slot type ({}) nor a \
                     registered item type",
                    repr(slot),
                    repr(kind),
                    GRAPH_SLOT_KINDS.join(", ")
                ));
            }
        }
        for (entry, _) in self.given.record.types() {
            if self.gives_slot(entry) {
                return Err(format!(
                    "{label}: {} is declared both as an output and as a record entry — give them \
                     different names",
                    repr(entry)
                ));
            }
        }
        self.check_selection()
    }

    /// Refuse an axis of the selection that is none, or one named twice
    /// ([`Sides::check_declaration`]'s last rule).
    pub(crate) fn check_selection(&self) -> Result<(), String> {
        let label = &self.label;
        let words = axis_words();
        let mut named: IndexMap<&str, &str> = IndexMap::new();
        for word in self
            .taken
            .selection
            .iter()
            .flat_map(|selection| selection.axes.keys())
        {
            let Some((_, axis)) = words.iter().find(|(known, _)| known == word) else {
                let known: Vec<&str> = words.iter().map(|(word, _)| word.as_str()).collect();
                return Err(format!(
                    "{label}: takes a selection over {} — an axis of a box is one of: {}",
                    repr(word),
                    known.join(", ")
                ));
            };
            if let Some(first) = named.insert(axis, word) {
                return Err(format!(
                    "{label}: {first} and {word} are the same axis of the selection — name it once"
                ));
            }
        }
        Ok(())
    }

    /// Refuse a name the blocks write that is nothing at the top of the graph, whose other keys
    /// are `top` (`bound`).
    pub(crate) fn check_names(&self, top: &[String]) -> Result<(), String> {
        let label = &self.label;
        let there = if top.is_empty() {
            "nothing".to_owned()
        } else {
            top.join(", ")
        };
        let dataset = self.given.dataset.iter().map(|name| (GIVEN_DATASET, name));
        let slots = self
            .given
            .slots
            .iter()
            .map(|(slot, one)| (slot.as_str(), &one.read_from));
        for (slot, name) in dataset.chain(slots) {
            if !name.is_empty() && !top.contains(name) {
                return Err(format!(
                    "{label}: gives {slot} is read from {}, which is nothing at the top of the \
                     graph (it holds: {there})",
                    repr(name)
                ));
            }
        }
        for dataset in self.taken.datasets.values() {
            let head = dataset.to.split('.').next().unwrap_or_default();
            if !dataset.to.is_empty() && !top.iter().any(|key| key == head) {
                return Err(format!(
                    "{label}: the taken dataset is put in {}, which is nothing at the top of the \
                     graph (it holds: {there})",
                    repr(&dataset.to)
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use confluid::parse_confluid_yaml;

    use super::Sides;
    use crate::value::{register_item, Item};

    #[derive(Debug)]
    struct Image;

    impl Item for Image {
        const NAME: &'static str = "Image";
    }

    /// The contract `text` writes under the key `contract`, its declaration checked.
    fn checked(text: &str) -> Result<(), String> {
        let written = format!(
            "stream: {{}}\ncontract: !class:recordstream.ops.contract.GraphContract\n  name: g\n{text}"
        );
        let document = parse_confluid_yaml(&written, None).expect("valid YAML");
        let contract = Sides::of_document(&document, "the graph")?.expect("a contract");
        contract.check_declaration()
    }

    // Python: tests/test_graph_contract.py::TestDeclaration::test_zero_arg_construction_declares_nothing_and_checks_clean
    #[test]
    fn a_contract_that_declares_nothing_checks_clean() {
        assert_eq!(Sides::default().check_declaration(), Ok(()));
        assert_eq!(
            checked("").unwrap_err(),
            "the graph: its GraphContract says neither what the graph takes nor what it gives — \
             write the blocks takes: and gives: under it"
        );
    }

    // Python: tests/test_graph_contract.py::TestDeclaration, tests/test_graph_sides.py
    #[test]
    fn a_type_nothing_registers_is_refused() {
        register_item::<Image>();
        assert_eq!(checked("  gives: {record: {picture: Image}}"), Ok(()));
        assert_eq!(
            checked("  gives: {record: {x: Widget}}").unwrap_err(),
            "g: gives 'x' of type 'Widget', which is neither a plain type (str, bool, int, \
             float), Any, nor a registered item type"
        );
        assert_eq!(
            checked("  takes: {values: {files: Paths}}").unwrap_err(),
            "g: takes 'files' of type 'Paths', which is neither a graph slot type (Stream, \
             Source, Sink, Op, Record, View, List[str], str, int, float, bool) nor a registered \
             item type"
        );
    }

    // Python: tests/test_graph_contract.py::TestARecordEntryWiredIntoTheRoot::test_a_record_entry_named_like_an_output_is_refused
    #[test]
    fn a_record_entry_named_like_an_output_is_refused() {
        assert_eq!(
            checked("  gives: {dataset: {record: {stream: Any}}}").unwrap_err(),
            "g: 'stream' is declared both as an output and as a record entry — give them \
             different names"
        );
    }

    // Python: tests/test_graph_sides.py — the axes of a selection
    #[test]
    fn an_axis_that_is_none_or_named_twice_is_refused() {
        crate::register_axis("depth", "y").unwrap();
        let refused = checked("  takes: {selection: {q: [a, b]}}").unwrap_err();
        assert!(
            refused.starts_with("g: takes a selection over 'q' — an axis of a box is one of: y, x"),
            "{refused}"
        );
        assert_eq!(
            checked("  takes: {selection: {y: [a, b], depth: [c, d]}}").unwrap_err(),
            "g: y and depth are the same axis of the selection — name it once"
        );
    }

    // Python: tests/test_graph_contract.py — a name that is nothing of the graph, a key it has not
    #[test]
    fn a_name_that_is_nothing_at_the_top_is_refused() {
        assert_eq!(checked("  gives: {dataset: {from: stream}}"), Ok(()));
        assert_eq!(
            checked("  gives: {sink: kept}").unwrap_err(),
            "g: gives sink is read from 'kept', which is nothing at the top of the graph (it \
             holds: stream)"
        );
        assert_eq!(
            checked("  takes: {dataset: {to: folder}}").unwrap_err(),
            "g: the taken dataset is put in 'folder', which is nothing at the top of the graph \
             (it holds: stream)"
        );
        assert_eq!(
            checked("  outputs: {stream: Stream}").unwrap_err(),
            "a GraphContract has no 'outputs' — it says what the graph takes: and what it gives:"
        );
    }
}
