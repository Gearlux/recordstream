//! The dataset engine: records of typed values, run through a per-record step graph.
//!
//! A record is an ordered map from a key to a typed value ([`Record`], [`Value`]). An [`Op`]
//! makes a record of a record. A [`Flow`] runs one record through named steps that read each
//! other by name. A [`Graph`] is a graph file, with its settings, whose ops confluid's registry
//! builds under the class names the file gives.
//!
//! ```
//! use recordstream::{Error, Flow, FlowStep, Record, Value};
//!
//! fn double(mut record: Record) -> Result<Option<Record>, Error> {
//!     let number = record["number"].as_f64().unwrap_or(0.0);
//!     record.insert("number".into(), Value::from(number * 2.0));
//!     Ok(Some(record))
//! }
//!
//! let mut flow = Flow::new(vec![FlowStep::op("double", double), FlowStep::op("again", double)], None)?;
//! let mut record = Record::new();
//! record.insert("number".into(), Value::from(1.5));
//! let out = flow.run(record)?.expect("no step dropped the record");
//! assert_eq!(out["number"].as_f64(), Some(6.0));
//! # Ok::<(), Error>(())
//! ```

mod boxfill;
mod contract;
mod document;
mod error;
mod flow;
mod graph;
pub mod mcp;
pub mod model;
mod resolve;
pub mod session;
mod settings;
mod side_cards;
mod sides;
mod stream;
mod subgraph;
mod trace;
mod value;
mod wiring;
mod yamltext;

pub use boxfill::{box_fill, fill, BoxEdges, BoxFill, BoxNode, Growth};
pub use contract::GraphContract;
pub use error::{Error, StepReferenceError};
pub use flow::{Entries, Flow, FlowStep, Op};
pub use graph::Graph;
pub use resolve::{find_entry, find_item, resolve_entry, resolve_item, Resolve};
pub use sides::register_axis;
pub use stream::{Source, Stream, StreamRecords};
pub use subgraph::Subgraph;
pub use trace::Tracer;
pub use value::{item_type_names, register_item, Array, DynItem, Item, Record, Value};
