# Recordstream (Rust)

The record model and the per-record step kernel of
[`recordstream`](https://github.com/Gearlux/recordstream), in Rust. A graph of steps means the
same on both sides: the same grammar, the same refusals in the same words.

## Quick start

```rust
use recordstream::{Error, Flow, FlowStep, Record, Value};

fn double(mut record: Record) -> Result<Option<Record>, Error> {
    let number = record["number"].as_f64().unwrap_or(0.0);
    record.insert("number".into(), Value::from(number * 2.0));
    Ok(Some(record))
}

fn main() -> Result<(), Error> {
    let mut flow = Flow::new(vec![FlowStep::op("double", double), FlowStep::op("again", double)], None)?;
    let mut record = Record::new();
    record.insert("number".into(), Value::from(1.5));
    let out = flow.run(record)?.expect("no step dropped the record");
    assert_eq!(out["number"].as_f64(), Some(6.0));
    Ok(())
}
```

## What is here

| name | what it is |
|---|---|
| `Record` | an ordered map from a key to a `Value` |
| `Value` | nothing, a truth value, a number, a text, a list, a mapping, an `Array` or a typed item |
| `Array` | an array of any shape: `float32`, `float64`, `complex64` or `complex128`; a copy shares its elements |
| `Item` | a typed value a domain defines, named as its Python class is |
| `register_item`, `item_type_names` | the item types a contract's slots may declare |
| `GraphContract` | what a graph takes from its host and gives it; `check_declaration` refuses a declaration that cannot work |
| `resolve_item`, `resolve_entry` | the entry an op reads: a named field, else the first of the type |
| `find_item`, `find_entry` | the same, answering nothing where the others refuse |
| `Op` | one operation on a record; a function `Record -> Result<Option<Record>, Error>` is one; `consumes` / `produces` declare the entries it reads and writes |
| `FlowStep`, `Flow` | named steps with `from`, `merge_from` and `bind`, checked once and run record after record |
| `Graph` | a `flow:` or `Stream` file with its settings file over it, each op built by confluid's registry under its Python class name |
| `Subgraph` | a `flow:` used as one op, written in the step that uses it: its `steps:` run on the same kernel, `result` names the inner step it returns |
| `Source`, `Stream` | what yields records, and a source's records run through ops: `Stream::records()`; a stream is a source too |
| `Tracer` | one record's run through a `Graph`, each node's visit kept, a subgraph's inner nodes too (`prep/grey`); one node run again with new parameters |
| `session` | `describe_graph`, `run_graph`, `rerun_node`, `set_setting`, `set_param`, `add_step`, `remove_step`, `add_node`, `add_wire`, `remove_wire`, `move_member`, `rename_node`: a graph file described, run, set and edited |
| `model` | a graph's nodes, typed sockets and wires, and the problems they show, as Python derives them |
| `mcp` | those as MCP tools over stdio, `mcp::serve()`, answering as `recordstream-mcp` does |
| `Error` | a refusal, sorted as Python sorts it: value, type, attribute, key, step reference |

A step reads the step before it, or the one `from` names. `merge_from` adds the entries of other
steps; where two hold one key, the last listed wins. `bind` sets a parameter of the step's op for
each record: `step` is that step's whole record, `step[key]` one entry of it, `step.attr` an
output of that step's op. A reference names an earlier step, and every reference is checked
before the first record.

`cargo run --example flow` runs a graph with a branch and a bind.

`Graph::load(path)` reads the graph file Python reads, with `<graph>.settings.yaml` over it. A
crate offers an op to a graph by registering it under the Python class's dotted name,
`#[configurable(name = "<module>.<Class>", category = "op", implements(recordstream::Op))]`, and a host names the op
crates it builds graphs with: the linker keeps a crate's registrations only with code of it the
program uses. `fill(values)` hands values to every op declaring all their names.

`mcp::serve()` is the server of a program a domain crate ships: the program names its op crates,
then serves the graph tools to an AI client over stdio.

## Where it differs from Python

- An op names the parameters it takes (`Op::set_param`). A `bind` to any other parameter is
  refused, naming the step and the bind.
- A `bind` to an entry a step's record lacks is refused naming the step and the record's keys.
- A copy of a record shares its arrays and items, so a branch copies no payload.
- `Graph` reads a `flow:` document or a `Stream`. Beside a flow it builds only the steps: a
  `contract:` there is read, never built; beside a stream every object is built, a contract apart.
- A node's kind is its class's confluid `category`, and its sockets come from its slots' Rust
  types: a `SharedTrait<dyn Source>` field is a `Source` socket. A class without a category is an
  op in a flow step or an op list, else a value.
- A trace checks the entries an op declares (`Op::consumes`, `Op::produces`); the kernel has no
  gates or reports to check. `in_place` is always `false`, and `changed` compares values. The MCP
  server reads no file as a record.

## What is not here yet

Steps that make several records of one, ops that take the whole stream (one that joins records, one that runs them on
workers), compute tracks, the sources a dataset is read from, and storage.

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
