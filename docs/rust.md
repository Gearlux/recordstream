# The Rust crate

`rust/recordstream` is the record model and the per-record step kernel in Rust. A graph of steps
means the same on both sides: the same grammar, the same refusals in the same words. The crate
imports no Python and is not used by the Python package.

It is the first part of a Rust implementation. What it holds today:

| Python | Rust |
|---|---|
| a record, a plain `dict` | `Record`, an ordered map from a key to a `Value` |
| a value: `None`, `bool`, `int`, `float`, `str`, `list`, `dict` | `Value::Null`, `Bool`, `Int`, `Float`, `Text`, `List`, `Map` |
| a numpy array | `Array`: `float32`, `float64`, `complex64` or `complex128`, any shape |
| a typed item (a registered class) | a type that implements `Item` |
| `resolve_item`, `resolve_entry` | `resolve_item`, `resolve_entry` |
| the same with `required=False` | `find_item`, `find_entry` |
| an op, a callable on a record | `Op`; a function `Record -> Result<Option<Record>, Error>` is one |
| `FlowStep`, `parse_flow`, `run_steps` | `FlowStep`, `Flow::new`, `Flow::run` |
| `ValueError`, `TypeError`, `AttributeError`, `KeyError` | `Error::Value`, `Type`, `Attribute`, `Key` |
| `StepReferenceError` | `Error::StepReference` |
| `run_graph` on a `flow:` document, `load_graph` with its settings | `Graph::load_with`, `Graph::run` |

## A graph of steps

```rust
use recordstream::{Error, Flow, FlowStep, Record, Value};

fn double(mut record: Record) -> Result<Option<Record>, Error> {
    let number = record["number"].as_f64().unwrap_or(0.0);
    record.insert("number".into(), Value::from(number * 2.0));
    Ok(Some(record))
}

fn main() -> Result<(), Error> {
    let steps = vec![
        FlowStep::new("start"),
        FlowStep::op("twice", double).from("start"),
        FlowStep::op("four", double).from("twice"),
        FlowStep::new("out").from("start").merge_from(["four"]),
    ];
    let mut flow = Flow::new(steps, None)?;

    let mut record = Record::new();
    record.insert("number".into(), Value::from(1.5));
    let out = flow.run(record)?.expect("no step dropped the record");
    assert_eq!(out["number"].as_f64(), Some(6.0));
    Ok(())
}
```

- A step reads the step before it, or the one `from` names.
- `merge_from` adds the entries of other steps. Where two hold one key, the last listed wins.
- `bind` sets a parameter of the step's op for each record. `step` is that step's whole record,
  `step[key]` one entry of it, `step.attr` an output of that step's op.
- A reference names an earlier step. `Flow::new` checks every reference before the first record.
- A step whose op answers `None` ends the record: no later step runs, and `run` answers `None`.

`rust/recordstream/examples/flow.rs` runs a graph with a branch and a `step.attr` bind.

## A graph file

`Graph` reads a `flow:` document, the file Python reads, with its settings file over it. Each
step's `op: !class:<name>` is built through confluid's registry: a crate offers an op to graphs by
registering it under the Python class's dotted name.

```rust
use confluid::configurable;
use recordstream::{Error, Graph, Op, Record, Value};

/// Multiply the record's `value`.
#[configurable(name = "example.ops.Times", implements(recordstream::Op))]
#[derive(Debug)]
pub struct Times {
    #[confluid(default = 2.0)]
    pub factor: f64,
}

impl Op for Times {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let value = record["value"].as_f64().unwrap_or(0.0);
        record.insert("value".into(), Value::from(value * self.factor));
        Ok(Some(record))
    }
}

fn main() -> Result<(), Error> {
    // twice.yaml:
    //   flow:
    //     times:
    //       op: !class:example.ops.Times {}
    let mut graph = Graph::load("twice.yaml".as_ref())?;
    graph.fill(&[("factor", Value::from(3.0))])?;
    let mut record = Record::new();
    record.insert("value".into(), Value::from(1.5));
    assert_eq!(graph.run(record)?.unwrap()["value"].as_f64(), Some(4.5));
    Ok(())
}
```

- `Graph::load(graph)` applies `<graph>.settings.yaml` when it is beside the graph.
  `Graph::load_with(graph, settings, params)` names another settings file, and values for this
  load alone. A value is named as a line of the settings file is (`flow.<step>.op.<param>`, or a
  bare `<param>` one node alone has), wins over the file, and is never written.
- A settings line that names none of the graph's settings is refused at its `file:line:col`, in
  Python's words.
- `fill(values)` hands the values to every op that declares all their names, as a host fills a
  pane: the window to each op with `start_s` and `stop_s`. It answers how many ops took them.
- `step_names()` and `class_of(step)` read the steps and the class each names.
- A `contract:` beside the flow is read and never built.
- confluid's registry is filled when a program is linked. The linker keeps a crate's
  registrations only with code of that crate the program uses, so a host names the op crates it
  builds graphs with.

## An op with parameters and outputs

A function is enough for an op that takes nothing per record. An op that a step binds a parameter
of, or whose output another step reads, implements `Op`:

```rust
use recordstream::{Error, Op, Record, Value};

struct Gain {
    by: f64,
    last: Option<f64>,
}

impl Op for Gain {
    fn call(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        let number = record["number"].as_f64().unwrap_or(0.0) * self.by;
        self.last = Some(number);
        record.insert("number".into(), Value::from(number));
        Ok(Some(record))
    }

    fn set_param(&mut self, name: &str, value: Value) -> Result<(), Error> {
        match (name, value.as_f64()) {
            ("by", Some(by)) => {
                self.by = by;
                Ok(())
            }
            _ => Err(Error::Attribute(format!("Gain takes no parameter '{name}'"))),
        }
    }

    fn output(&self, name: &str) -> Option<Value> {
        match name {
            "last" => self.last.map(Value::from),
            _ => None,
        }
    }
}
```

## The entry an op reads

```rust
use recordstream::{resolve_item, Error, Item, Record, Resolve};

#[derive(Debug)]
struct Tone {
    hz: f64,
}

impl Item for Tone {
    const NAME: &'static str = "Tone";
}

fn read(record: &Record, field: &str) -> Result<f64, Error> {
    let tone: &Tone = resolve_item(record, field, &Resolve::owner("Probe"))?;
    Ok(tone.hz)
}
```

A named `field` must exist and hold the type. A blank `field` is the first value of the type in
record order. A miss is refused in Python's words: `Probe: field 'label' is str, expected Tone`.

## Where it differs from Python

| | Python | Rust |
|---|---|---|
| a `bind` to a parameter the op does not have | sets the attribute | refused, naming the step and the bind |
| a `bind` to an entry the step's record lacks | a bare `KeyError` | refused, naming the step and the record's keys |
| a branch reading a step a second time | a deep copy of the record | a copy that shares the arrays and the items |
| a flow without steps | refused by `parse_flow`; an empty `ops:` list is the identity | refused |
| a graph file | a `flow:` document, a `Stream`, subgraphs, `compute:` tracks | a `flow:` document only; a `compute:` key is refused |
| a graph's nodes (`setting_nodes`) | every `!class:` marker, nested ones and the included files' too | the flow's steps |
| an object beside the flow (`contract:`) | built | read, never built |
| a host fills the window and the band | sets the built ops' attributes | `Graph::fill`, through confluid's slots |
| a value for one run (`params`) | dumped by PyYAML into the line | spelled by the crate; the same value, maybe other text |
| a class no crate registered | `Cannot resolve class: tests.Nowhere at <file>:3:9` | confluid quotes the name, `'tests.Nowhere'`, and puts a `{}` marker at the column after its mapping |

## What is not there yet

The tracer, subgraphs, a `Stream` document, steps that make several records of one, workers,
compute tracks, sources and storage.

## Checks

From `rust/`:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo run --example flow
```
