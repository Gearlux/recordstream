//! A record and the values it holds.
//!
//! A record is an ordered map from a key to a typed value: key names carry meaning, a value's
//! type is the value's own. There is no container around it and no type field beside it.

use std::any::Any;
use std::collections::BTreeSet;
use std::fmt::Debug;
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use ndarray::{ArcArray, ArrayD, IxDyn};
use num_complex::Complex;

/// One record: its entries in the order they were added.
pub type Record = IndexMap<String, Value>;

/// A typed value a domain defines (a signal, a set of regions).
///
/// ```
/// use recordstream::{Item, Value};
///
/// #[derive(Debug)]
/// struct Tone {
///     hz: f64,
/// }
///
/// impl Item for Tone {
///     const NAME: &'static str = "Tone";
/// }
///
/// let value = Value::item(Tone { hz: 440.0 });
/// assert_eq!(value.type_name(), "Tone");
/// assert_eq!(value.downcast_ref::<Tone>().unwrap().hz, 440.0);
/// ```
pub trait Item: Any + Debug + Send + Sync {
    /// The type's name, as the Python class of the same item is called.
    const NAME: &'static str;
}

/// An [`Item`] held without knowing its type. Implemented for every `Item`; never by hand.
pub trait DynItem: Any + Debug + Send + Sync {
    /// The item type's name ([`Item::NAME`]).
    fn type_name(&self) -> &'static str;
    /// The item as [`Any`], to read it back as its own type.
    fn as_any(&self) -> &dyn Any;
}

impl<T: Item> DynItem for T {
    fn type_name(&self) -> &'static str {
        T::NAME
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The registered item type names (`items._ITEM_TYPES`).
static ITEM_TYPES: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());

/// Register `T` as an item type (`register_item`): its name becomes a kind a graph contract may
/// declare for a slot.
///
/// ```
/// use recordstream::{item_type_names, register_item, Item};
///
/// #[derive(Debug)]
/// struct Tone;
///
/// impl Item for Tone {
///     const NAME: &'static str = "Tone";
/// }
///
/// register_item::<Tone>();
/// assert!(item_type_names().contains(&"Tone"));
/// ```
pub fn register_item<T: Item>() {
    ITEM_TYPES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(T::NAME);
}

/// The registered item type names, sorted (`item_type_names`).
pub fn item_type_names() -> Vec<&'static str> {
    ITEM_TYPES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .iter()
        .copied()
        .collect()
}

/// An array of any shape. A copy shares its elements.
#[derive(Clone, Debug)]
pub enum Array {
    /// 32-bit real elements (numpy `float32`).
    Float32(ArcArray<f32, IxDyn>),
    /// 64-bit real elements (numpy `float64`).
    Float64(ArcArray<f64, IxDyn>),
    /// Complex elements of two 32-bit parts (numpy `complex64`).
    Complex64(ArcArray<Complex<f32>, IxDyn>),
    /// Complex elements of two 64-bit parts (numpy `complex128`).
    Complex128(ArcArray<Complex<f64>, IxDyn>),
}

impl Array {
    /// The element type, by its numpy name.
    pub fn dtype(&self) -> &'static str {
        match self {
            Array::Float32(_) => "float32",
            Array::Float64(_) => "float64",
            Array::Complex64(_) => "complex64",
            Array::Complex128(_) => "complex128",
        }
    }

    /// The length of each axis.
    pub fn shape(&self) -> &[usize] {
        match self {
            Array::Float32(data) => data.shape(),
            Array::Float64(data) => data.shape(),
            Array::Complex64(data) => data.shape(),
            Array::Complex128(data) => data.shape(),
        }
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.shape().iter().product()
    }

    /// Whether the array holds no element.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The elements, when they are `float32`.
    pub fn as_float32(&self) -> Option<&ArcArray<f32, IxDyn>> {
        match self {
            Array::Float32(data) => Some(data),
            _ => None,
        }
    }

    /// The elements, when they are `float64`.
    pub fn as_float64(&self) -> Option<&ArcArray<f64, IxDyn>> {
        match self {
            Array::Float64(data) => Some(data),
            _ => None,
        }
    }

    /// The elements, when they are `complex64`.
    pub fn as_complex64(&self) -> Option<&ArcArray<Complex<f32>, IxDyn>> {
        match self {
            Array::Complex64(data) => Some(data),
            _ => None,
        }
    }

    /// The elements, when they are `complex128`.
    pub fn as_complex128(&self) -> Option<&ArcArray<Complex<f64>, IxDyn>> {
        match self {
            Array::Complex128(data) => Some(data),
            _ => None,
        }
    }
}

macro_rules! array_from {
    ($element:ty, $variant:ident) => {
        impl From<ArrayD<$element>> for Array {
            fn from(data: ArrayD<$element>) -> Self {
                Array::$variant(data.into_shared())
            }
        }

        impl From<ArcArray<$element, IxDyn>> for Array {
            fn from(data: ArcArray<$element, IxDyn>) -> Self {
                Array::$variant(data)
            }
        }
    };
}

array_from!(f32, Float32);
array_from!(f64, Float64);
array_from!(Complex<f32>, Complex64);
array_from!(Complex<f64>, Complex128);

/// One value of a record. A copy shares arrays and items; it copies no payload.
#[derive(Clone, Debug)]
pub enum Value {
    /// Nothing (Python's `None`).
    Null,
    /// A truth value.
    Bool(bool),
    /// A whole number.
    Int(i64),
    /// A real number.
    Float(f64),
    /// A text.
    Text(String),
    /// A list of values.
    List(Vec<Value>),
    /// A mapping of values, a whole record included.
    Map(Record),
    /// An array.
    Array(Array),
    /// A typed item.
    Item(Arc<dyn DynItem>),
}

impl Value {
    /// A typed item as a value.
    pub fn item<T: Item>(item: T) -> Self {
        Value::Item(Arc::new(item))
    }

    /// The name of the value's type, as Python names it (`str`, `float`, `dict`, `ndarray`), or
    /// the item's own name.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Text(_) => "str",
            Value::List(_) => "list",
            Value::Map(_) => "dict",
            Value::Array(_) => "ndarray",
            Value::Item(item) => item.type_name(),
        }
    }

    /// Whether the value is nothing.
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// The truth value, when it is one.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// The whole number, when it is one.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(value) => Some(*value),
            _ => None,
        }
    }

    /// The number, real or whole.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(value) => Some(*value),
            Value::Int(value) => Some(*value as f64),
            _ => None,
        }
    }

    /// The text, when it is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Text(value) => Some(value),
            _ => None,
        }
    }

    /// The list, when it is one.
    pub fn as_list(&self) -> Option<&[Value]> {
        match self {
            Value::List(values) => Some(values),
            _ => None,
        }
    }

    /// The mapping, when it is one.
    pub fn as_map(&self) -> Option<&Record> {
        match self {
            Value::Map(values) => Some(values),
            _ => None,
        }
    }

    /// The array, when it is one.
    pub fn as_array(&self) -> Option<&Array> {
        match self {
            Value::Array(array) => Some(array),
            _ => None,
        }
    }

    /// The item as the type `T`, when it is an item of that type.
    pub fn downcast_ref<T: Item>(&self) -> Option<&T> {
        match self {
            Value::Item(item) => item.as_any().downcast_ref::<T>(),
            _ => None,
        }
    }
}

impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Value::Bool(value)
    }
}

impl From<i64> for Value {
    fn from(value: i64) -> Self {
        Value::Int(value)
    }
}

impl From<f64> for Value {
    fn from(value: f64) -> Self {
        Value::Float(value)
    }
}

impl From<&str> for Value {
    fn from(value: &str) -> Self {
        Value::Text(value.to_owned())
    }
}

impl From<String> for Value {
    fn from(value: String) -> Self {
        Value::Text(value)
    }
}

impl From<Vec<Value>> for Value {
    fn from(values: Vec<Value>) -> Self {
        Value::List(values)
    }
}

impl From<Record> for Value {
    fn from(values: Record) -> Self {
        Value::Map(values)
    }
}

impl From<Array> for Value {
    fn from(array: Array) -> Self {
        Value::Array(array)
    }
}
