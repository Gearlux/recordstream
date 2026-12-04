//! A record: an ordered map from a key to a typed value.
//!
//! The Python record is a plain `dict`; its values are numbers, text, lists, mappings, arrays
//! and typed items. The type of a value is asked of the value, never of a field beside it.

mod common;

use ndarray::{ArrayD, IxDyn};
use num_complex::Complex;
use recordstream::{Array, Item, Record, Value};

#[derive(Debug, PartialEq)]
struct Tone {
    hz: f64,
}

impl Item for Tone {
    const NAME: &'static str = "Tone";
}

#[test]
fn a_record_keeps_the_order_its_entries_were_added_in() {
    let mut record = Record::new();
    record.insert("zeta".into(), Value::from(1_i64));
    record.insert("alpha".into(), Value::from(2.5));
    record.insert("mid".into(), Value::from("text"));
    let keys: Vec<&str> = record.keys().map(String::as_str).collect();
    assert_eq!(keys, ["zeta", "alpha", "mid"]);
}

#[test]
fn a_plain_value_is_read_back_as_what_it_is() {
    assert_eq!(Value::from(true).as_bool(), Some(true));
    assert_eq!(Value::from(3_i64).as_i64(), Some(3));
    assert_eq!(Value::from(2.5).as_f64(), Some(2.5));
    assert_eq!(Value::from("x").as_str(), Some("x"));
    assert!(Value::Null.is_null());
    // a whole number is a number: Python's float(3) reads it too
    assert_eq!(Value::from(3_i64).as_f64(), Some(3.0));
    // and nothing is read as a type it is not
    assert_eq!(Value::from("x").as_f64(), None);
    assert_eq!(Value::from(2.5).as_i64(), None);
}

#[test]
fn a_value_names_its_type_as_python_does() {
    let list = Value::List(vec![Value::from(1_i64)]);
    let map = Value::Map(common::seed(0.0));
    let names = [
        Value::Null.type_name(),
        Value::from(true).type_name(),
        Value::from(3_i64).type_name(),
        Value::from(2.5).type_name(),
        Value::from("x").type_name(),
        list.type_name(),
        map.type_name(),
        common::filled(0.0).type_name(),
        Value::item(Tone { hz: 1.0 }).type_name(),
    ];
    assert_eq!(
        names,
        ["NoneType", "bool", "int", "float", "str", "list", "dict", "ndarray", "Tone"]
    );
}

#[test]
fn an_array_knows_its_element_type_and_shape() {
    let shape = IxDyn(&[2, 4]);
    let arrays = [
        Array::from(ArrayD::<f32>::zeros(shape.clone())),
        Array::from(ArrayD::<f64>::zeros(shape.clone())),
        Array::from(ArrayD::<Complex<f32>>::zeros(shape.clone())),
        Array::from(ArrayD::<Complex<f64>>::zeros(shape)),
    ];
    let dtypes: Vec<&str> = arrays.iter().map(Array::dtype).collect();
    assert_eq!(dtypes, ["float32", "float64", "complex64", "complex128"]);
    for array in &arrays {
        assert_eq!(array.shape(), [2, 4]);
        assert_eq!(array.len(), 8);
    }
    // an array is read as its own element type only
    assert!(arrays[2].as_complex64().is_some());
    assert!(arrays[2].as_float32().is_none());
    assert!(arrays[3].as_complex128().is_some());
    assert!(arrays[1].as_float64().is_some());
}

#[test]
fn a_copied_record_shares_its_arrays() {
    // A fan-out hands the same record to two branches. A copy must cost no samples: a capture
    // of a second is millions of them.
    let record = common::seed(1.0);
    let copy = record.clone();
    let first = record["image"]
        .as_array()
        .unwrap()
        .as_float32()
        .unwrap()
        .as_ptr();
    let second = copy["image"]
        .as_array()
        .unwrap()
        .as_float32()
        .unwrap()
        .as_ptr();
    assert_eq!(first, second);
}

#[test]
fn a_change_in_a_copy_leaves_the_record_it_was_copied_from() {
    let record = common::seed(1.0);
    let mut copy = record.clone();
    copy.insert("image".into(), common::filled(9.0));
    copy.insert("extra".into(), Value::from(1_i64));
    assert_eq!(common::mean(&record, "image"), 1.0);
    assert!(!record.contains_key("extra"));
}

#[test]
fn an_item_is_read_back_as_its_own_type() {
    #[derive(Debug)]
    struct Other;
    impl Item for Other {
        const NAME: &'static str = "Other";
    }

    let value = Value::item(Tone { hz: 440.0 });
    assert_eq!(value.downcast_ref::<Tone>(), Some(&Tone { hz: 440.0 }));
    assert!(value.downcast_ref::<Other>().is_none());
    assert!(Value::from("x").downcast_ref::<Tone>().is_none());
    // a copy of the value is the same item, not a second one
    let copy = value.clone();
    assert!(std::ptr::eq(
        value.downcast_ref::<Tone>().unwrap(),
        copy.downcast_ref::<Tone>().unwrap()
    ));
}
