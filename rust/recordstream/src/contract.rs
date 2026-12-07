//! A graph's contract — `ops/contract.py`'s `GraphContract`, its declaration: the slots a host
//! hands the graph and takes from it, each with a kind.
//!
//! The Rust server reads a contract and checks what it declares ([`GraphContract::check_declaration`]),
//! and a slot named like a parameter of an object delivered into it
//! ([`GraphContract::check_delivered`], over the graph's wires).

use confluid::configurable;
use indexmap::IndexMap;

use crate::error::repr;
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

/// What a graph takes from its host and gives it, each slot with its kind.
#[configurable(
    name = "recordstream.ops.contract.GraphContract",
    category = "contract"
)]
#[derive(Debug, Default)]
pub struct GraphContract {
    /// The graph's name, the refusals' label.
    #[confluid(default = String::new())]
    pub name: String,
    /// The entries the host hands in.
    #[confluid(default = IndexMap::new())]
    pub inputs: IndexMap<String, String>,
    /// The slots the graph must deliver.
    #[confluid(default = IndexMap::new())]
    pub outputs: IndexMap<String, String>,
    /// The record entries the graph's records carry.
    #[confluid(default = IndexMap::new())]
    pub records: IndexMap<String, String>,
    /// The slots the graph may deliver.
    #[confluid(default = IndexMap::new())]
    pub optional: IndexMap<String, String>,
    /// The record entries a record may lack.
    #[confluid(default = IndexMap::new())]
    pub optional_records: IndexMap<String, String>,
}

/// A kind a slot may declare: a graph slot kind or a registered item type (`_slot_kind_known`).
fn kind_known(kind: &str) -> bool {
    GRAPH_SLOT_KINDS.contains(&kind) || item_type_names().contains(&kind)
}

impl GraphContract {
    /// The refusals' label: the name, else `graph contract`.
    fn label(&self) -> &str {
        if self.name.is_empty() {
            "graph contract"
        } else {
            &self.name
        }
    }

    /// Refuse a declaration that cannot work (`check_declaration`), in Python's order: a kind
    /// outside the vocabulary, a slot both an output and optional, a record entry named like a
    /// slot, an entry both a record and an optional one.
    pub fn check_declaration(&self) -> Result<(), String> {
        let label = self.label();
        for (side, slots) in [
            ("input", &self.inputs),
            ("output", &self.outputs),
            ("optional", &self.optional),
        ] {
            for (slot, kind) in slots {
                if !kind_known(kind) {
                    return Err(format!(
                        "{label}: {side} {} declares the type {}, which is neither a graph slot \
                         type ({}) nor a registered item type",
                        repr(slot),
                        repr(kind),
                        GRAPH_SLOT_KINDS.join(", ")
                    ));
                }
            }
        }
        for slot in self.optional.keys() {
            if self.outputs.contains_key(slot) {
                return Err(format!(
                    "{label}: {} is declared both as an output and as an optional slot — give \
                     it one place",
                    repr(slot)
                ));
            }
        }
        for entry in self.records.keys().chain(self.optional_records.keys()) {
            if self.outputs.contains_key(entry) || self.optional.contains_key(entry) {
                return Err(format!(
                    "{label}: {} is declared both as an output and as a record entry — they are \
                     wired into the same place, so give them different names",
                    repr(entry)
                ));
            }
        }
        for entry in self.optional_records.keys() {
            if self.records.contains_key(entry) {
                return Err(format!(
                    "{label}: {} is declared both as a record entry and as an optional one — a \
                     record must carry it or may lack it, so give it one place",
                    repr(entry)
                ));
            }
        }
        Ok(())
    }

    /// Refuse a wired slot named like a constructor parameter of an object delivered into the
    /// contract (`check_declaration`'s last rule): confluid would push the slot's value into
    /// that parameter. `delivered` holds, per object, the slot it is delivered as, its class's
    /// short name and its parameters.
    pub fn check_delivered(
        &self,
        delivered: &[(String, String, Vec<String>)],
    ) -> Result<(), String> {
        let label = self.label();
        let wired = self
            .outputs
            .keys()
            .map(|slot| ("output", slot))
            .chain(self.optional.keys().map(|slot| ("optional", slot)))
            .chain(
                self.records
                    .keys()
                    .chain(self.optional_records.keys())
                    .map(|entry| ("record entry", entry)),
            );
        for (side, slot) in wired {
            for (delivered_as, class_name, names) in delivered {
                if names.contains(slot) {
                    let hint = if slot == "class_names" {
                        format!(" (the class vocabulary slot is {})", repr("classes"))
                    } else {
                        String::new()
                    };
                    return Err(format!(
                        "{label}: {side} {} shares its name with a parameter of {class_name} \
                         (delivered as {}); confluid would push the slot's value into that \
                         parameter — rename the slot{hint}",
                        repr(slot),
                        repr(delivered_as)
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use indexmap::IndexMap;

    use super::GraphContract;
    use crate::value::{register_item, Item};

    fn slots(pairs: &[(&str, &str)]) -> IndexMap<String, String> {
        pairs
            .iter()
            .map(|(slot, kind)| ((*slot).to_owned(), (*kind).to_owned()))
            .collect()
    }

    #[derive(Debug)]
    struct Image;

    impl Item for Image {
        const NAME: &'static str = "Image";
    }

    // Python: tests/test_graph_contract.py::TestDeclaration::test_zero_arg_construction_declares_nothing_and_checks_clean
    #[test]
    fn a_contract_that_declares_nothing_checks_clean() {
        assert_eq!(GraphContract::default().check_declaration(), Ok(()));
    }

    // Python: tests/test_graph_contract.py::TestDeclaration::test_the_slot_vocabulary_is_a_closed_set_plus_the_item_registry
    #[test]
    fn a_kind_outside_the_vocabulary_is_refused() {
        let contract = GraphContract {
            outputs: slots(&[("x", "Widget")]),
            ..GraphContract::default()
        };
        assert_eq!(
            contract.check_declaration(),
            Err(
                "graph contract: output 'x' declares the type 'Widget', which is neither a graph \
                 slot type (Stream, Source, Sink, Op, Record, View, List[str], str, int, float, \
                 bool) \
                 nor a registered item type"
                    .to_owned()
            )
        );
    }

    // Python: tests/test_graph_contract.py::TestDeclaration::test_an_item_type_is_a_legal_slot_kind
    #[test]
    fn an_item_type_is_a_legal_slot_kind() {
        register_item::<Image>();
        let contract = GraphContract {
            outputs: slots(&[("picture", "Image")]),
            ..GraphContract::default()
        };
        assert_eq!(contract.check_declaration(), Ok(()));
    }

    // Python: tests/test_graph_contract.py::TestHostInputs::test_an_unknown_input_kind_is_refused_like_an_output
    #[test]
    fn an_unknown_input_kind_is_refused_like_an_output() {
        let contract = GraphContract {
            inputs: slots(&[("files", "Paths")]),
            ..GraphContract::default()
        };
        let refused = contract.check_declaration().unwrap_err();
        assert!(
            refused.contains("input 'files' declares the type 'Paths'"),
            "{refused}"
        );
    }

    // Python: tests/test_graph_contract.py::TestAnOptionalSlot::test_a_slot_declared_both_required_and_optional_is_refused
    #[test]
    fn a_slot_declared_both_required_and_optional_is_refused() {
        let contract = GraphContract {
            name: "g".to_owned(),
            outputs: slots(&[("classes", "List[str]")]),
            optional: slots(&[("classes", "List[str]")]),
            ..GraphContract::default()
        };
        assert_eq!(
            contract.check_declaration(),
            Err(
                "g: 'classes' is declared both as an output and as an optional slot — give it \
                 one place"
                    .to_owned()
            )
        );
    }

    // Python: tests/test_graph_contract.py::TestARecordEntryWiredIntoTheRoot::test_a_record_entry_named_like_an_output_is_refused
    #[test]
    fn a_record_entry_named_like_an_output_is_refused() {
        let contract = GraphContract {
            name: "g".to_owned(),
            outputs: slots(&[("stream", "Stream")]),
            records: slots(&[("stream", "Image")]),
            ..GraphContract::default()
        };
        assert_eq!(
            contract.check_declaration(),
            Err(
                "g: 'stream' is declared both as an output and as a record entry — they are \
                 wired into the same place, so give them different names"
                    .to_owned()
            )
        );
    }

    // Python: tests/test_graph_contract.py::TestAnOptionalRecordEntry::test_an_entry_declared_both_required_and_optional_is_refused
    #[test]
    fn an_entry_declared_both_required_and_optional_is_refused() {
        let contract = GraphContract {
            name: "g".to_owned(),
            records: slots(&[("label", "str")]),
            optional_records: slots(&[("label", "str")]),
            ..GraphContract::default()
        };
        assert_eq!(
            contract.check_declaration(),
            Err(
                "g: 'label' is declared both as a record entry and as an optional one — a record \
                 must carry it or may lack it, so give it one place"
                    .to_owned()
            )
        );
    }
}
