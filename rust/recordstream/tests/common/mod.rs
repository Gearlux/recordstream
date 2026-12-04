//! The records and ops the integration tests share.
//!
//! The ops mirror the ones `tests/test_typed_flow.py` defines for the Python kernel, so the
//! same graph is asked the same question on both sides.

#![allow(dead_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ndarray::{ArrayD, IxDyn};
use recordstream::{Array, Error, Op, Record, Value};

/// A record of one `[2, 3, 3]` float32 array filled with `value`, and a text label.
pub fn seed(value: f32) -> Record {
    let mut record = Record::new();
    record.insert("image".into(), filled(value));
    record.insert("label".into(), Value::from("x"));
    record
}

/// A `[2, 3, 3]` float32 array value filled with `value`.
pub fn filled(value: f32) -> Value {
    Value::from(Array::from(ArrayD::from_elem(IxDyn(&[2, 3, 3]), value)))
}

/// The mean of the float32 array under `key`.
pub fn mean(record: &Record, key: &str) -> f64 {
    let array = record[key].as_array().expect("an array");
    f64::from(
        array
            .as_float32()
            .expect("float32")
            .mean()
            .expect("not empty"),
    )
}

/// Adds `offset` to every float32 array, or to the one under `field`. `offset` can be bound.
pub struct AddOffset {
    pub offset: f64,
    pub field: Option<String>,
}

impl AddOffset {
    pub fn new(offset: f64) -> Self {
        Self {
            offset,
            field: None,
        }
    }
}

impl Op for AddOffset {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        let mut out = record.clone();
        for (key, value) in &record {
            let wanted = match &self.field {
                Some(field) => field == key,
                None => true,
            };
            let Some(data) = value.as_array().and_then(Array::as_float32) else {
                continue;
            };
            if wanted {
                let offset = self.offset as f32;
                out.insert(
                    key.clone(),
                    Value::from(Array::from(data.mapv(|x| x + offset))),
                );
            }
        }
        Ok(Some(out))
    }

    fn set_param(&mut self, name: &str, value: Value) -> Result<(), Error> {
        match name {
            "offset" => {
                self.offset = value
                    .as_f64()
                    .ok_or_else(|| Error::Type("offset: expected a number".into()))?;
                Ok(())
            }
            other => Err(Error::Attribute(format!(
                "AddOffset has no parameter '{other}'"
            ))),
        }
    }
}

/// Adds the entry `mask` (1.0 where the first array is above 0.5), keeping the rest.
pub fn make_mask(record: Record) -> Result<Option<Record>, Error> {
    let image = record
        .values()
        .find_map(|v| v.as_array().and_then(Array::as_float32))
        .expect("an array");
    let mask = image.mapv(|x| if x > 0.5 { 1.0_f32 } else { 0.0 });
    let mut out = record.clone();
    out.insert("mask".into(), Value::from(Array::from(mask)));
    Ok(Some(out))
}

/// Keeps only the entries named in `keys`.
pub fn select(
    keys: &'static [&'static str],
) -> impl FnMut(Record) -> Result<Option<Record>, Error> + Send {
    move |record: Record| {
        Ok(Some(
            record
                .into_iter()
                .filter(|(key, _)| keys.contains(&key.as_str()))
                .collect(),
        ))
    }
}

/// Moves the entry `src` to the key `dst`.
pub fn rename(
    src: &'static str,
    dst: &'static str,
) -> impl FnMut(Record) -> Result<Option<Record>, Error> + Send {
    move |mut record: Record| {
        if let Some(value) = record.shift_remove(src) {
            record.insert(dst.into(), value);
        }
        Ok(Some(record))
    }
}

/// Counts its calls and hands the record on unchanged.
pub struct Counted(pub Arc<AtomicUsize>);

impl Op for Counted {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(Some(record))
    }
}

/// Drops every record.
pub fn drop_all(_record: Record) -> Result<Option<Record>, Error> {
    Ok(None)
}
