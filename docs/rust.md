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
| `register_item`, `item_type_names` | `register_item::<T>()`, `item_type_names()` |
| `resolve_item`, `resolve_entry` | `resolve_item`, `resolve_entry` |
| the same with `required=False` | `find_item`, `find_entry` |
| an op, a callable on a record | `Op`; a function `Record -> Result<Option<Record>, Error>` is one |
| an op's `consumes`, `produces` | `Op::consumes`, `Op::produces` |
| an op's `flags` (the outcomes it raises) and `requires` (the one it runs on) | `Op::flags`, `Op::requires` |
| `check_chain`, `Tracer.check` | the check a `Tracer` runs before the first node |
| `GraphContract`, its `check_declaration` | `GraphContract`; its blocks are read off the document and checked with every edit |
| `recordstream.sides.register_axis` | `register_axis` |
| `FlowStep`, `parse_flow`, `run_steps` | `FlowStep`, `Flow::new`, `Flow::run` |
| `ValueError`, `TypeError`, `AttributeError`, `KeyError` | `Error::Value`, `Type`, `Attribute`, `Key` |
| `StepReferenceError` | `Error::StepReference` |
| `run_graph` on a `flow:` document, `load_graph` with its settings | `Graph::load_with`, `Graph::run` |
| `Tracer`: `run`, `rerun_from`, `to_dict` | `Tracer`: `run`, `rerun_from`, `to_json` |
| `flow/session.py`: `describe_graph`, `run_graph`, `rerun_node`, `set_setting`, `set_param`, `add_step`, `remove_step`, `add_node`, `add_wire`, `remove_wire`, `move_member`, `rename_node` | `session::` the same names |
| `Graph.move_members`, `Graph.remove_steps`, `Graph.set_settings`: several nodes or settings as one edit, all or none | `session::` the same names |
| `Subgraph`: a `flow:` used as one op | `Subgraph`, registered as `recordstream.flow.subgraph.Subgraph` |
| `recordstream-mcp`, its tools | `mcp::serve`, started by a domain crate's program |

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

`Graph` reads a `flow:` document or a `Stream`, the file Python reads, with its settings file over
it. Each step's `op: !class:<name>` is built through confluid's registry: a crate offers an op to
graphs by registering it under the Python class's dotted name.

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

- A graph names its settings file in its own last line, confluid's `include:
  <graph>.settings.yaml`, so the graph file alone is the whole document. `Graph::load(graph)`
  applies the settings file the graph includes; a settings file beside a graph that does not
  include it is not read. `Graph::load_with(graph, settings, params)` names a settings file kept
  elsewhere, laid over the graph, and values for this load alone. The session's functions, given
  no settings file, read only the one the graph includes; `<graph>.settings.yaml` beside it is
  where a first setting goes, never read while the graph does not name it. A setting written beside the graph (`set_setting`, `set_param`) adds the
  `include:` line when the graph has none; a node added goes above it. A value is named as a line of the settings file is (`flow.<step>.op.<param>`, or a
  bare `<param>` one node alone has), wins over the file, and is never written.
- A settings line that names none of the graph's settings is refused at its `file:line:col`, in
  Python's words.
- `fill(values)` hands the values to every op that declares all their names, as a host fills a
  pane: the window to each op with `start_s` and `stop_s`. It answers how many ops took them.
- `step_names()` and `class_of(step)` read the steps and the class each names.
- A document holding one `Stream` (the whole document, or the object under one of its keys) runs a
  record through the stream's ops. They are the steps `ops[0]`, `ops[1]` …; the tools name them as
  the graph does, `stream.ops[0]`. Every object at the top of the document is built, a contract
  apart, so `source: !ref:counting` is the object under `counting`. A source implements `Source`
  and registers with `implements(recordstream::Source)`; `Stream::records()` runs its records
  through the ops. A `Stream` is a `Source` too, so one stream can be another's `source:`.
- A `contract:` beside the flow is read and never built. What it declares is checked when a graph
  is edited: each slot's kind is a graph slot kind or a registered item type, and no name has two
  places. A domain crate registers its item types with `register_item::<T>()`.
- confluid's registry is filled when a program is linked. The linker keeps a crate's
  registrations only with code of that crate the program uses, so a host names the op crates it
  builds graphs with.

## The graph tools over MCP

`mcp::serve()` serves `recordstream-mcp`'s tools over stdio: `describe_graph`, `run_graph`,
`rerun_node`, `set_setting`, `set_param`, `add_step`, `remove_step`, `add_node`, `add_wire`,
`remove_wire` and `rename_node`. They take the same arguments and give the same answers, refusals included, in-band as `{"error": "..."}`. A run is
kept by its id; the last 8 are kept.

The crate ships no program that serves. confluid's registry is filled when a program is linked,
so the program is a domain crate's: it names its op crates, then serves.

```rust
// src/bin/<name>-mcp.rs of a domain crate
fn main() -> std::io::Result<()> {
    let _ = (my_ops::Times::default(),); // one type of each op crate links its ops
    recordstream::mcp::serve()
}
```

A client starts that program as it starts `recordstream-mcp`:

```json
{"mcpServers": {"graphs": {"command": "/path/to/<name>-mcp"}}}
```

- `run_graph` answers the trace, as Python's `Tracer.to_dict` writes it: per node its status,
  generation, time, parameters, bound values, what it got and made (summarised), and what of the
  record it changed. `until` pauses before a node; `rerun_node` carries on from it.
- `rerun_node` builds the node's op again through confluid, its current values with the new ones
  over them, and runs it and every node after it. The nodes before it do not run again.
- `set_param` sets one parameter of one node. A setting the graph's `app:` block declares goes to
  the settings file the graph names (a first one with the line naming it); any other parameter is patched in the graph's own file, on the node's line, or
  inserted under the node when the file left it at its default. Every other byte of the file
  stays. The edited graph is loaded before anything is written: a value the class refuses writes
  nothing.
- `add_step`, `remove_step` and `rename_node` change the flow's steps. A new step goes after
  `after`, and the step that read `after` reads it; a removed step's readers read what it read;
  a renamed step's `from:`, `merge_from:`, `bind:`, `!ref:` and `outputs:` follow. `outputs:`
  moves with the last step. Each is loaded before it is written, like `set_param`.
- A subgraph's inner nodes are nodes of the graph: `prep/a`, `prep/inner/x`. `describe_graph`
  lists them after the steps, depth first, a subgraph offering `result` alone. A settings line
  reaches one by its class (`SgPut.value: 7.0`) while that class is the inner node's alone;
  `set_param` patches its marker in place. The model draws a subgraph with its inside: the inner
  nodes, the `<in>` and `<out>` boundary nodes, and the problems found inside.
- `Server::call_tool(name, arguments)` answers one tool without the protocol, for a host or a test.

`rust/recordstream/tests/test_mcp.rs` replays what the Python server answered to the same calls,
kept in `tests/references/mcp_answers.json` (written by the package's
`tests/mcp_rust_references.py`), and holds every answer equal, times left out.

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
| a step refusing a record of a dataset run | the run's account of the record notes it, and that branch alone ends ([runnable.md](runnable.md#what-a-run-leaves-out)) | none: the crate runs one record, and the refusal is its answer |
| a branch reading a step a second time | a deep copy of the record | a copy that shares the arrays and the items |
| a graph file | a `flow:` document, a `Stream`, subgraphs, `compute:` tracks | a `flow:` document or a `Stream`, subgraphs in either; a `compute:` key is refused |
| a pipeline file used as one op (`PipelineFile`) | read on first use, its settings put where a `!ref:` names them | none: the crate registers no `PipelineFile` |
| an op that finds its entries by what the record holds (`match_entries`, an algorithm's inputs found by type) | drawn and checked with the entries it finds | none: an op declares the names it reads |
| a subgraph's `consumes` / `produces` | names, or types when an inner op declares types; `flags` the inner flags on the result's lineage | names: an op declares names; `flags` as Python's |
| a subgraph in a trace | a child tracer per subgraph node | one tracer: a subgraph node keeps its inner nodes' visits, run by the same kernel; there is no `step` or `resume` to go on from a pause |
| a graph's nodes (`describe_graph`, the edits) | every `!class:` marker, nested ones and the included files' too | every `!class:` marker of the file, nested ones too, but a flow step is one node, its op's markers none |
| an object at the top of the document | built | built beside a `Stream`, a contract apart; beside a `flow:` read, never built |
| a stream without a source, iterated | Python's `TypeError` | refused: `the stream has no source to read records from` |
| a graph renamed together with its settings file | `included_renamed` points its include line at the new name | none: nothing in the crate copies or renames a graph |
| a pane over one box (`flow/box.py`) | `box_fill` and `fill`, and `over_box` growing the band until the run names something | `box_fill` and `fill` (`boxfill.rs`), the nodes handed over as `BoxNode`s; nothing grows a box, the `grow` block is read only |
| a graph's edits | also the editor's: `convert_to_subgraph`, copy and paste, `extract_steps` / `include_steps` / `insert_steps`, `replace_text`, `reset_settings`, `set_map`, `set_slot` | the eight the graph tools serve, and `move_members`, `remove_steps` and `set_settings` |
| a contract's classes | `RecordContract` runs as an op; `ClassNamesOutput`, `ClassNamesScan`, `WiredEntries`, `flag_producers` | none: a contract is read and checked, never built or run |
| a `Stream`'s methods | `batch`, `joint`, `project`, `parallel`, `to_sink`, `from_source`, `from_ops_yaml`, `iter_noting`, `len` and an index | none: a `Stream` is a graph file's ops and source, run one record at a time |
| a trace read by a program | `Tracer.report`, `Tracer.snapshot` | `to_json` |
| a host fills the window and the band | sets the built ops' attributes | `Graph::fill`, through confluid's slots |
| a value for one run (`params`) or one set (`set_param`) | dumped by PyYAML into the line | a text spelled as PyYAML spells it, a line break double-quoted on one line; a number spelled by the crate |
| a trace's check | the entries an op declares, its gate (`requires`, `flags`), its `reports`, an op declaring types | the entries an op declares (`Op::consumes`, `Op::produces`) and its gate (`Op::requires`, `Op::flags`); the kernel has no reports, and an op declares names |
| a node's `changed` entries | an entry whose object is not the one before (`is`) | an entry whose value differs, or whose array or item is another |
| a node's `in_place` | whether the op edited the record it got | always `false`: an op takes its record by value |
| a typed item in a trace | its declared attributes and its array summarised | its type and its `Debug` text, clipped |
| an op held in a parameter, in a trace (a subgraph's `steps`) | its `repr`: `<twins.Times object at 0x…>` | `<twins.Times object>`: the address is the process's own |
| a rerun with a parameter the class lacks | the constructor's refusal | `<graph>:<node>: <Op> takes no parameter '<name>' (its parameters are: …)` |
| a value the class refuses (`set_setting`, `set_param`, `rerun_node`) | pydantic's words | Rust confluid's words |
| a class that cannot be found (`add_step`) | the derived model's problem | Rust confluid's words |
| a step edit (`add_step`, `remove_step`, `rename_node`) | a step of any level, a member of an op list, a card | a step of the flow, a member of an op list, an object at the top of the document; removing a node written inside another that is no member of an op list is refused: `<node> is a member of an object, not a flow step — the Rust server does not add or remove one` |
| an edit inside a subgraph | every edit, as at the top level | `set_param` alone; `add_step`, `remove_step`, `remove_steps`, `add_wire`, `remove_wire`, `move_member`, `move_members` and `rename_node` naming an inner node are refused: `<node> is a node inside a subgraph — the Rust server sets its parameters (set_param), and adds, removes, renames and wires nothing inside a subgraph` |
| an edit's check (`set_param`, the step edits) | the edited graph's model derived and checked; refused when it gains a problem | the edited graph loaded, its model derived and checked (`model.rs`), and its chain checked from what the contract takes — without a contract the host provides every entry, so only an outcome is refused; refused when it gains a problem |
| a node's kind | its `node_kind`, its category or role, else its shape | its confluid category or role; a class with neither is an op in a flow step or an op list, else a value — `add_step` adds it as an op, `add_node` as a card |
| a node's sockets | the engine grammar's slots, the class's `sockets`, else its annotations | the engine grammar's slots, else the slot's Rust type: a shared trait object (`SharedTrait<dyn Source>`) is a socket of the trait's name |
| an `@output`'s socket type | the class's `sockets`, else its annotation | its Rust type: a float a number, an integer an integer, a string a string, a bool a boolean, anything else an object |
| an item type into its base | meets (`issubclass`) | meets its own name only: Rust items name no base |
| what the model draws | every wire | no stream box's feed wires, no `values` card of a top-level mapping, no alias of an object written twice |
| a parameter confluid hands a top-level key by its name (`set_param`) | refused, naming the key | not checked |
| `run_graph` with `file` | the file read by a registered format | refused: the crate reads no format |
| the MCP protocol | the SDK's: the `initialize` handshake and the stateless one | the `initialize` handshake (2024-11-05 to 2025-11-25) |

## Following the Python package

`rust/parity.toml` lists which Rust file follows which Python module or name, and which Python modules have no Rust
file. `aisland parity` reads it and says what changed on either side since the pairs were last accepted: a Python
signature, default or public name, a changed body with its commits, or the Rust file. After bringing a pair together
again, record it with `aisland parity --accept --pair <rust file>` and commit `rust/parity.lock.json` with the
change. A new Rust file gets its pair in the ledger in the same change.

## What is not there yet

Steps that make several records of one, ops that take the whole stream (a `JoinTransform`, which makes one record of
several, and `Parallel`), workers, compute tracks, sources and storage.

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
