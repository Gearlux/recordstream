//! A source and the stream that runs its records through ops — `core/stream.py`'s `Stream`, read
//! from a graph file: a source's records, each run through the ops in order.

use confluid::{configurable, SharedTrait};

use crate::error::Error;
use crate::flow::{Entries, Flow, FlowStep};
use crate::graph::SharedOp;
use crate::value::Record;
use crate::Op;

/// What yields records: a dataset, a folder of files, a generator.
///
/// A source registered with `#[configurable(name = …, implements(recordstream::Source))]` is
/// built by confluid wherever a graph file names it, a stream's `source:` included.
pub trait Source: Send + Sync {
    /// Its records, one after the other; each is read when it is asked for.
    fn records(&mut self) -> Result<Box<dyn Iterator<Item = Result<Record, Error>> + Send>, Error>;

    /// The record entries every record carries (Python's `produces`); `None` declares nothing.
    fn produces(&self) -> Option<Entries> {
        None
    }
}

/// A source's records, each run through `ops` in order; an op that drops a record drops it.
///
/// A stream is a source too, as Python's is (its `source` is any iterable): wired into another
/// stream's `source:`, it hands on the records its ops made.
#[configurable(
    name = "recordstream.core.stream.Stream",
    category = "engine",
    implements(Source)
)]
#[derive(Debug, Default)]
pub struct Stream {
    /// Where the records come from.
    #[confluid(default = None)]
    pub source: Option<SharedTrait<dyn Source>>,
    /// The ops each record runs through, in order.
    #[confluid(default = Vec::new())]
    pub ops: Vec<SharedTrait<dyn Op>>,
    /// How many records a worker takes at a time; 0 hands them one by one.
    #[confluid(default = Some(0))]
    pub chunk_size: Option<i64>,
    /// The names of the classes the records' labels count.
    #[confluid(default = None)]
    pub class_names: Option<Vec<String>>,
}

impl Stream {
    /// Every record of the source, run through the ops: lazily, one record at a time.
    pub fn records(&self) -> Result<StreamRecords, Error> {
        let Some(source) = &self.source else {
            return Err(Error::Value(
                "the stream has no source to read records from".to_owned(),
            ));
        };
        for (index, op) in self.ops.iter().enumerate() {
            crate::subgraph::open_member(op, index)?;
        }
        let read = source
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .records()?;
        let steps = self
            .ops
            .iter()
            .enumerate()
            .map(|(index, op)| FlowStep::op(&format!("ops[{index}]"), SharedOp(op.clone())))
            .collect();
        Ok(StreamRecords {
            read,
            flow: Flow::linear(steps)?,
        })
    }
}

impl Source for Stream {
    fn records(&mut self) -> Result<Box<dyn Iterator<Item = Result<Record, Error>> + Send>, Error> {
        Ok(Box::new(Stream::records(self)?))
    }
}

/// The records of a [`Stream`], each run through its ops when it is asked for.
pub struct StreamRecords {
    read: Box<dyn Iterator<Item = Result<Record, Error>> + Send>,
    flow: Flow,
}

impl std::fmt::Debug for StreamRecords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamRecords").finish_non_exhaustive()
    }
}

impl Iterator for StreamRecords {
    type Item = Result<Record, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let record = match self.read.next()? {
                Ok(record) => record,
                Err(error) => return Some(Err(error)),
            };
            match self.flow.run(record) {
                Ok(Some(made)) => return Some(Ok(made)),
                Ok(None) => continue,
                Err(error) => return Some(Err(error)),
            }
        }
    }
}
