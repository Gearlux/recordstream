//! What this crate refuses, and the words it refuses in.
//!
//! The variants stand for the Python builtins the Python package raises (`ValueError`,
//! `TypeError`, `AttributeError`, `KeyError`), so a caller on either side sorts a refusal the
//! same way. A message is Python's, word for word, wherever Python has one.

use std::fmt::Write as _;

/// A refusal of this crate, or of an op run by it.
#[derive(Debug, Clone, thiserror::Error)]
pub enum Error {
    /// A value that cannot be used as given (Python's `ValueError`).
    #[error("{0}")]
    Value(String),
    /// A value of the wrong type (Python's `TypeError`).
    #[error("{0}")]
    Type(String),
    /// A parameter or an output an op does not have (Python's `AttributeError`).
    #[error("{0}")]
    Attribute(String),
    /// An entry a record does not hold (Python's `KeyError`).
    #[error("{0}")]
    Key(String),
    /// A step reference that names no earlier step. Boxed: it carries six texts, and an error
    /// that large would make every `Result` of this crate that large.
    #[error(transparent)]
    StepReference(Box<StepReferenceError>),
}

impl From<StepReferenceError> for Error {
    fn from(error: StepReferenceError) -> Self {
        Error::StepReference(Box::new(error))
    }
}

/// A step reference (`from` / `merge_from` / `bind`) naming no EARLIER step.
///
/// The fields let a caller say something more useful than the message alone.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}")]
pub struct StepReferenceError {
    /// The whole message.
    pub message: String,
    /// The step key the reference was written under: `from`, `merge_from` or `bind`.
    pub key: String,
    /// The reference as written (`probe`, `probe.level`, `probe[image]`).
    pub reference: String,
    /// The step the reference names.
    pub target: String,
    /// The step that wrote the reference.
    pub step: String,
    /// For a `bind`: the parameter it binds. Empty otherwise.
    pub param: String,
}

/// `text` as Python's `repr()` writes a string: `'text'`.
pub(crate) fn repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `names` as Python's `repr()` writes a list of strings: `['a', 'b']`.
pub(crate) fn repr_list<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
    let mut out = String::from("[");
    for (place, name) in names.into_iter().enumerate() {
        if place > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{}", repr(name));
    }
    out.push(']');
    out
}

/// `value` as Python's `repr()` writes the JSON value it stands for: `5.0`, `'x'`, `[1, 'a']`,
/// `{'k': None}`, `True`.
pub(crate) fn value_repr(value: &crate::value::Value) -> String {
    use crate::value::Value;
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Int(number) => number.to_string(),
        Value::Float(number) if number.is_nan() => "nan".to_owned(),
        Value::Float(number) if number.is_infinite() => {
            if *number > 0.0 { "inf" } else { "-inf" }.to_owned()
        }
        Value::Float(number) => format!("{number:?}"),
        Value::Text(text) => repr(text),
        Value::List(members) => format!(
            "[{}]",
            members
                .iter()
                .map(value_repr)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Map(record) => format!(
            "{{{}}}",
            record
                .iter()
                .map(|(key, member)| format!("{}: {}", repr(key), value_repr(member)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => format!("<{}>", other.type_name()),
    }
}

/// A document value as Python's `repr()` writes the value it stands for.
pub(crate) fn fluid_repr(value: &confluid::Value) -> String {
    use confluid::Value as Fluid;
    match value {
        Fluid::Null => "None".to_owned(),
        Fluid::Bool(true) => "True".to_owned(),
        Fluid::Bool(false) => "False".to_owned(),
        Fluid::Int(number) => number.to_string(),
        Fluid::Float(number) => format!("{number:?}"),
        Fluid::Str(text) => repr(text),
        Fluid::Seq(members) => format!(
            "[{}]",
            members
                .iter()
                .map(fluid_repr)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Fluid::Map(entries) => format!(
            "{{{}}}",
            entries
                .iter()
                .map(|(key, inner)| format!("{}: {}", key_repr(key), fluid_repr(inner)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Fluid::Target(marker) => {
            let marker = marker
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let kind = if marker.partial {
                "PartialClass"
            } else {
                "Target"
            };
            let kwargs: Vec<String> = marker
                .kwargs
                .iter()
                .map(|(key, inner)| format!("{}: {}", repr(key), fluid_repr(inner)))
                .collect();
            format!("{kind}({}, {{{}}})", marker.target, kwargs.join(", "))
        }
        Fluid::Reference(reference) => format!("Reference({}, {{}})", reference.path),
        other => format!("{other:?}"),
    }
}

pub(crate) fn key_repr(key: &confluid::MapKey) -> String {
    key.as_str().map_or_else(|| key.to_key_string(), repr)
}

#[cfg(test)]
mod tests {
    use super::{repr, repr_list};

    #[test]
    fn a_string_is_written_as_python_writes_it() {
        assert_eq!(repr("image"), "'image'");
        assert_eq!(repr(""), "''");
        assert_eq!(repr("it's"), "\"it's\"");
        assert_eq!(repr("a\\b"), "'a\\\\b'");
        assert_eq!(repr_list(["a", "b"]), "['a', 'b']");
        assert_eq!(repr_list([]), "[]");
    }
}
