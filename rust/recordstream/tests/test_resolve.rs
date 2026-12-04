//! `resolve_item` / `resolve_entry`: the entry an op reads.
//!
//! One rule, the Python one (`recordstream/items.py::resolve_entry`): a named field must exist
//! and hold the type; a blank field takes the first value of the type in record order. Each
//! refusal carries Python's words, so a message reads the same whichever side ran the graph.

mod common;

use recordstream::{
    find_entry, find_item, resolve_entry, resolve_item, Error, Item, Record, Resolve, Value,
};

#[derive(Debug, PartialEq)]
struct Tone {
    hz: f64,
}

impl Item for Tone {
    const NAME: &'static str = "Tone";
}

#[derive(Debug, PartialEq)]
struct Burst {
    start_s: f64,
}

impl Item for Burst {
    const NAME: &'static str = "Burst";
}

/// `label` (text), `low` and `high` (two tones, in that order), `burst`.
fn record() -> Record {
    let mut record = Record::new();
    record.insert("label".into(), Value::from("x"));
    record.insert("low".into(), Value::item(Tone { hz: 100.0 }));
    record.insert("high".into(), Value::item(Tone { hz: 900.0 }));
    record.insert("burst".into(), Value::item(Burst { start_s: 0.5 }));
    record
}

fn value_error(result: Result<&Tone, Error>) -> String {
    match result {
        Err(Error::Value(message)) => message,
        other => panic!("expected a value error, got {other:?}"),
    }
}

#[test]
fn a_named_field_is_the_entry_under_that_key() {
    let record = record();
    let tone: &Tone = resolve_item(&record, "high", &Resolve::owner("Probe")).unwrap();
    assert_eq!(tone.hz, 900.0);
}

#[test]
fn a_blank_field_is_the_first_value_of_the_type_in_record_order() {
    let record = record();
    let (key, tone): (&str, &Tone) = resolve_entry(&record, "", &Resolve::owner("Probe")).unwrap();
    assert_eq!((key, tone.hz), ("low", 100.0));
    let (key, burst): (&str, &Burst) =
        resolve_entry(&record, "", &Resolve::owner("Probe")).unwrap();
    assert_eq!((key, burst.start_s), ("burst", 0.5));
}

#[test]
fn a_named_field_the_record_lacks_is_refused_naming_the_keys() {
    let record = record();
    let message = value_error(resolve_item::<Tone>(
        &record,
        "tone",
        &Resolve::owner("Probe"),
    ));
    assert_eq!(
        message,
        "Probe: field 'tone' not in record (keys: ['label', 'low', 'high', 'burst'])"
    );
}

#[test]
fn a_named_field_of_another_type_is_refused_naming_both_types() {
    let record = record();
    let message = value_error(resolve_item::<Tone>(
        &record,
        "label",
        &Resolve::owner("Probe"),
    ));
    assert_eq!(message, "Probe: field 'label' is str, expected Tone");
    let message = value_error(resolve_item::<Tone>(
        &record,
        "burst",
        &Resolve::owner("Probe"),
    ));
    assert_eq!(message, "Probe: field 'burst' is Burst, expected Tone");
}

#[test]
fn a_record_without_the_type_is_refused_naming_the_keys() {
    let record = common::seed(0.0);
    let message = value_error(resolve_item::<Tone>(&record, "", &Resolve::owner("Probe")));
    assert_eq!(
        message,
        "Probe: no Tone entry in record (keys: ['image', 'label'])"
    );
}

#[test]
fn the_refusal_names_the_parameter_the_op_calls_it() {
    let record = record();
    let how = Resolve::owner("SaveTone").param("tone_field");
    let message = value_error(resolve_item::<Tone>(&record, "tone", &how));
    assert_eq!(
        message,
        "SaveTone: tone_field 'tone' not in record (keys: ['label', 'low', 'high', 'burst'])"
    );
}

#[test]
fn without_the_fallback_a_blank_field_is_a_missing_key() {
    let record = record();
    let how = Resolve::owner("Probe").no_fallback();
    let message = value_error(resolve_item::<Tone>(&record, "", &how));
    assert_eq!(
        message,
        "Probe: field '' not in record (keys: ['label', 'low', 'high', 'burst'])"
    );
}

#[test]
fn the_probe_form_answers_nothing_where_the_other_refuses() {
    // Python's `required=False`: "use it if the record has one".
    let record = record();
    let how = Resolve::owner("Probe");
    assert_eq!(
        find_item::<Tone>(&record, "high", &how).map(|tone| tone.hz),
        Some(900.0)
    );
    assert_eq!(
        find_entry::<Tone>(&record, "", &how).map(|(key, _)| key),
        Some("low")
    );
    assert!(find_item::<Tone>(&record, "tone", &how).is_none()); // no such key
    assert!(find_item::<Tone>(&record, "label", &how).is_none()); // another type
    assert!(find_item::<Tone>(&common::seed(0.0), "", &how).is_none()); // none of the type
    assert!(find_item::<Tone>(&record, "", &how.no_fallback()).is_none()); // blank, no fallback
}
