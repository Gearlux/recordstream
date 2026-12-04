//! The entry an op reads: by its key, or the first of its type.
//!
//! One rule for every op that takes a `field`: a named field must exist and hold the type; a
//! blank field takes the first value of the type in record order.

use crate::error::{repr, repr_list, Error};
use crate::value::{Item, Record};

/// Who asks, and how: the names a refusal leads with, and whether a blank field falls back.
#[derive(Clone, Copy, Debug)]
pub struct Resolve<'a> {
    owner: &'a str,
    param: &'a str,
    fallback: bool,
}

impl<'a> Resolve<'a> {
    /// Asked by `owner`, the op's name. The parameter is called `field` and a blank field takes
    /// the first value of the type.
    pub fn owner(owner: &'a str) -> Self {
        Self {
            owner,
            param: "field",
            fallback: true,
        }
    }

    /// The name the op gives the parameter, for the refusal (`image_field`).
    pub fn param(mut self, param: &'a str) -> Self {
        self.param = param;
        self
    }

    /// A blank field is a missing key like any other: for an op whose key must be configured.
    pub fn no_fallback(mut self) -> Self {
        self.fallback = false;
        self
    }
}

/// The `(key, value)` entry of type `T` an op reads from `record`.
///
/// A named `field` must exist and hold a `T`; a blank `field` is the first `T` in record order.
/// Each miss is an [`Error::Value`] naming the owner, the parameter and the record's keys.
pub fn resolve_entry<'r, T: Item>(
    record: &'r Record,
    field: &str,
    how: &Resolve<'_>,
) -> Result<(&'r str, &'r T), Error> {
    let Resolve {
        owner,
        param,
        fallback,
    } = *how;
    let keys = || repr_list(record.keys().map(String::as_str));
    if !field.is_empty() || !fallback {
        let Some((key, value)) = record.get_key_value(field) else {
            return Err(Error::Value(format!(
                "{owner}: {param} {} not in record (keys: {})",
                repr(field),
                keys()
            )));
        };
        return match value.downcast_ref::<T>() {
            Some(item) => Ok((key.as_str(), item)),
            None => Err(Error::Value(format!(
                "{owner}: {param} {} is {}, expected {}",
                repr(field),
                value.type_name(),
                T::NAME
            ))),
        };
    }
    record
        .iter()
        .find_map(|(key, value)| value.downcast_ref::<T>().map(|item| (key.as_str(), item)))
        .ok_or_else(|| {
            Error::Value(format!(
                "{owner}: no {} entry in record (keys: {})",
                T::NAME,
                keys()
            ))
        })
}

/// The value half of [`resolve_entry`]: the common case when the key is not needed.
pub fn resolve_item<'r, T: Item>(
    record: &'r Record,
    field: &str,
    how: &Resolve<'_>,
) -> Result<&'r T, Error> {
    resolve_entry(record, field, how).map(|(_, item)| item)
}

/// [`resolve_entry`] that answers nothing where the other refuses: "use it if the record has one".
pub fn find_entry<'r, T: Item>(
    record: &'r Record,
    field: &str,
    how: &Resolve<'_>,
) -> Option<(&'r str, &'r T)> {
    resolve_entry(record, field, how).ok()
}

/// The value half of [`find_entry`].
pub fn find_item<'r, T: Item>(record: &'r Record, field: &str, how: &Resolve<'_>) -> Option<&'r T> {
    find_entry(record, field, how).map(|(_, item)| item)
}
