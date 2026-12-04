//! One record through a graph with a branch: measure the level of a signal on one branch,
//! then scale the signal by it on the other.
//!
//! ```text
//! cargo run --example flow
//! ```

use ndarray::{ArrayD, IxDyn};
use recordstream::{Array, Error, Flow, FlowStep, Op, Record, Value};

/// Measures the largest magnitude of the array under `samples`; answers it as the output `peak`.
struct Peak {
    peak: Option<f64>,
}

impl Op for Peak {
    fn call(&mut self, record: Record) -> Result<Option<Record>, Error> {
        let samples = samples(&record)?;
        self.peak = Some(samples.iter().fold(0.0_f64, |peak, x| peak.max(x.abs())));
        Ok(Some(record))
    }

    fn output(&self, name: &str) -> Option<Value> {
        match name {
            "peak" => self.peak.map(Value::from),
            _ => None,
        }
    }
}

/// Divides the array under `samples` by `by`, a parameter a step can bind.
struct Divide {
    by: f64,
}

impl Op for Divide {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let by = self.by;
        let scaled = samples(&record)?.mapv(|x| x / by);
        record.insert("samples".into(), Value::from(Array::from(scaled)));
        Ok(Some(record))
    }

    fn set_param(&mut self, name: &str, value: Value) -> Result<(), Error> {
        match (name, value.as_f64()) {
            ("by", Some(by)) => {
                self.by = by;
                Ok(())
            }
            ("by", None) => Err(Error::Type(format!(
                "Divide: by is {}, expected a number",
                value.type_name()
            ))),
            _ => Err(Error::Attribute(format!(
                "Divide takes no parameter '{name}'"
            ))),
        }
    }
}

fn samples(record: &Record) -> Result<&ndarray::ArcArray<f64, IxDyn>, Error> {
    record
        .get("samples")
        .and_then(Value::as_array)
        .and_then(Array::as_float64)
        .ok_or_else(|| Error::Value("no float64 array under 'samples'".into()))
}

fn main() -> Result<(), Error> {
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("level", Peak { peak: None }).from("start"),
        FlowStep::op("normalized", Divide { by: 1.0 })
            .from("start")
            .bind("by", "level.peak"),
    ];
    let mut flow = Flow::new(steps, None)?;
    println!(
        "steps: {:?}, a straight chain: {}",
        flow.step_names(),
        flow.is_linear()
    );

    for scale in [0.5, 4.0] {
        let data = ArrayD::from_shape_fn(IxDyn(&[8]), |index| scale * (index[0] as f64 - 3.0));
        let mut record = Record::new();
        record.insert("samples".into(), Value::from(Array::from(data)));
        record.insert("name".into(), Value::from("capture"));

        let out = flow.run(record)?.expect("no step drops the record");
        let peak = samples(&out)?
            .iter()
            .fold(0.0_f64, |peak, x| peak.max(x.abs()));
        println!("scale {scale}: the peak after the flow is {peak}");
    }

    // A reference to a step that is not earlier is refused before any record runs.
    let wrong = vec![FlowStep::op("normalized", Divide { by: 1.0 }).bind("by", "level.peak")];
    if let Err(refused) = Flow::new(wrong, None) {
        println!("refused: {refused}");
    }
    Ok(())
}
