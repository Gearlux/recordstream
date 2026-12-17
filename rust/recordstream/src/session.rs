//! A graph run on ONE record with its settings, and changed by one call — no app, no server:
//! `flow/session.py`'s `describe_graph`, `run_graph`, `rerun_node` and `set_setting`, for a
//! `flow:` graph, word for word where they refuse.
//!
//! A graph is a file; the values a person changed sit in its settings file beside it; a record
//! is handed in. A run is a [`Tracer`]'s: the same kernel, each node's visit kept.

use std::path::{Path, PathBuf};

use confluid::{load_with, LoadInput, LoadOptions, Stage, ValueMapExt};
use serde_json::{json, Map, Value as Json};

use crate::document;
use crate::error::{repr, Error};
use crate::graph::{setting_nodes, Graph};
use crate::settings::{
    declared_settings, field_of, included_settings, read_settings, set_line, settings_path, spell,
    write_settings, Declared,
};
use crate::trace::{confluid_json, Tracer};
use crate::value::{Record, Value};
use crate::wiring;

/// One record's run through a graph: the tracer that ran it, under the graph's node names.
#[derive(Debug)]
pub struct GraphRun {
    graph: PathBuf,
    tracer: Tracer,
    /// What the graph puts before the tracer's node names: `""` for a `flow:`, `stream.` for the
    /// ops of the stream under the key `stream`.
    prefix: String,
}

impl GraphRun {
    /// Every node of the run, as the graph names it.
    pub fn names(&self) -> Vec<String> {
        self.tracer
            .names()
            .into_iter()
            .map(|name| format!("{}{name}", self.prefix))
            .collect()
    }

    /// The tracer's name of the node the graph calls `node`; refused naming the nodes there are.
    fn engine_name<'a>(&self, node: &'a str) -> Result<&'a str, Error> {
        match node.strip_prefix(self.prefix.as_str()) {
            Some(local) if self.tracer.names().iter().any(|name| name == local) => Ok(local),
            _ => Err(Error::Key(format!(
                "{}: no node {} — the nodes are: {}",
                self.graph.display(),
                repr(node),
                self.names().join(", ")
            ))),
        }
    }

    /// The run as JSON: [`Tracer::to_json`], every node under the graph's name for it.
    pub fn to_json(&self) -> Json {
        let mut answer = self.tracer.to_json();
        if self.prefix.is_empty() {
            return answer;
        }
        let named = |name: &mut Json| {
            if let Json::String(text) = name {
                *text = format!("{}{text}", self.prefix);
            }
        };
        for list in ["nodes", "check"] {
            for row in answer[list].as_array_mut().into_iter().flatten() {
                for key in ["node", "parent"] {
                    if let Some(name) = row.get_mut(key) {
                        named(name);
                    }
                }
                for name in row
                    .get_mut("inner")
                    .and_then(Json::as_array_mut)
                    .into_iter()
                    .flatten()
                {
                    named(name);
                }
            }
        }
        if let Some(paused) = answer.get_mut("paused_at") {
            named(paused);
        }
        answer
    }
}

/// The graph's name: its file's stem.
fn stem(graph: &Path) -> String {
    graph
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The settings file (`_files`): the one named, else the one the graph's `include:` line
/// names, else `<graph>.settings.yaml` beside it (where a first setting puts one, and the line
/// naming it).
fn settings_file(graph: &Path, settings: Option<&Path>) -> Result<PathBuf, Error> {
    Ok(match settings {
        Some(settings) => settings.to_path_buf(),
        None => included_settings(graph, None)?.unwrap_or_else(|| settings_path(graph)),
    })
}

/// Whether the graph's settings file is READ (`_applied`): one named here, or the one the
/// graph's `include:` line names — never a file beside the graph that it does not name
/// ([`settings_file`] answers that path only as where a first setting goes).
fn applied(graph: &Path, settings: Option<&Path>) -> Result<bool, Error> {
    Ok(settings.is_some() || included_settings(graph, None)?.is_some())
}

/// A file's text, refused as Python's `read_text` refuses.
pub(crate) fn read_text(path: &Path) -> Result<String, Error> {
    std::fs::read_to_string(path).map_err(|error| {
        let what = match error.kind() {
            std::io::ErrorKind::NotFound => "[Errno 2] No such file or directory".to_owned(),
            _ => error.to_string(),
        };
        Error::Value(format!("{what}: {}", repr(&path.to_string_lossy())))
    })
}

fn declared(graph: &Path) -> Result<Declared, Error> {
    let text = read_text(graph)?;
    Ok(declared_settings(
        &text,
        &graph.to_string_lossy(),
        &setting_nodes(graph)?,
    ))
}

/// What a graph is made of, as JSON: `{graph, file, settings_file, mode, nodes, settings, set,
/// problems}`.
///
/// `nodes` are `{node, class, params}`, the objects at the top of the document first, `settings`
/// the `{key, node, param}` its contract's `takes` or its `app:` block declares, `set` the values its settings file sets, by key, and `problems` the entries of the
/// block that name nothing. Nothing is built. A settings line that names no setting is refused
/// at its line. `settings` is a settings file kept elsewhere; `None` is the one the graph's
/// `include:` line names (none: no setting is read, and `settings_file` is where a first one
/// goes).
pub fn describe_graph(graph: &Path, settings: Option<&Path>) -> Result<Json, Error> {
    let file = settings_file(graph, settings)?;
    let declared = declared(graph)?;
    let mut set = Map::new();
    if applied(graph, settings)? && file.is_file() {
        let text = read_text(&file)?;
        let (entries, refused) =
            read_settings(&text, &file.to_string_lossy(), &declared, &stem(graph));
        if !refused.is_empty() {
            return Err(Error::Value(refused.join("\n")));
        }
        let options = LoadOptions::default().until(Stage::Raw);
        let lines = load_with(LoadInput::Path(file.clone()), &options)
            .map_err(|error| Error::Value(error.to_string()))?;
        for (field, keys) in entries {
            let mut value = Some(&lines);
            for key in &keys {
                value = value.and_then(|held| held.as_map()?.get_str(key));
            }
            set.insert(field.key, value.map_or(Json::Null, confluid_json));
        }
    }
    let nodes: Vec<Json> = setting_nodes(graph)?
        .into_iter()
        .map(|node| json!({"node": node.name, "class": node.class_path, "params": node.params}))
        .collect();
    let fields: Vec<Json> = declared
        .fields
        .iter()
        .map(|field| json!({"key": field.key, "node": field.node, "param": field.param}))
        .collect();
    Ok(json!({
        "graph": stem(graph),
        "file": graph.to_string_lossy(),
        "settings_file": file.to_string_lossy(),
        "mode": declared.mode,
        "nodes": nodes,
        "settings": fields,
        "set": set,
        "problems": declared.problems,
    }))
}

/// Run ONE record through the graph, its settings applied, and keep the run.
///
/// `params` are values for this run alone, each named as a line of the settings file is
/// (`flow.<step>.op.<param>`, a bare `<param>` one node alone has); they win over the settings
/// file and are never written. `settings` is a settings file kept elsewhere; `None` is the one
/// the graph's `include:` line names. `until` names a node to pause BEFORE.
pub fn run_graph(
    graph: &Path,
    record: Record,
    params: &[(&str, Value)],
    settings: Option<&Path>,
    until: Option<&str>,
) -> Result<GraphRun, Error> {
    // a file named here, else the one the graph includes; a run's values over a held "" else
    let loaded = Graph::load_with(graph, settings, params)?;
    let prefix = loaded.prefix.clone();
    let place = match prefix.strip_suffix('.') {
        Some(key) => format!("{}:{key}", graph.display()),
        None => graph.to_string_lossy().into_owned(),
    };
    let mut run = GraphRun {
        graph: graph.to_path_buf(),
        tracer: Tracer::new(loaded, &place),
        prefix,
    };
    let until = until.map(|node| run.engine_name(node)).transpose()?;
    run.tracer.run(record, until)?;
    Ok(run)
}

/// Run `node` of `run` again with `params` over its current values, and everything after it;
/// the nodes before it keep what they made. Nothing is written. A value the node's class
/// refuses is refused and the run stays as it was.
pub fn rerun_node(run: &mut GraphRun, node: &str, params: &[(&str, Value)]) -> Result<(), Error> {
    let node = run.engine_name(node)?;
    run.tracer.rerun_from(node, params)
}

/// Set one setting of the graph in its settings file — its line replaced where it is, else
/// appended — and answer the file. The graph's own file is written only to name its settings
/// file in its last line (`include:`, `write_settings`), and only for the file it keeps beside
/// it: a settings file named here, kept elsewhere, is written alone.
///
/// The graph is loaded with the new line before the file is written: a name that is none of
/// the graph's settings and a value the node's class refuses change nothing.
pub fn set_setting(
    graph: &Path,
    key: &str,
    value: &Value,
    settings: Option<&Path>,
) -> Result<PathBuf, Error> {
    let file = settings_file(graph, settings)?;
    let text = if file.is_file() {
        read_text(&file)?
    } else {
        String::new()
    };
    let field = field_of(
        &declared(graph)?,
        key,
        &file.to_string_lossy(),
        &stem(graph),
    )?;
    let text = set_line(&text, &field, &spell(value)?);
    Graph::load_held(graph, &file, Some(text.clone()))?;
    if settings.is_none() {
        write_settings(graph, &text, Some(&file))?;
    } else {
        std::fs::write(&file, text)
            .map_err(|error| Error::Value(format!("{}: {error}", file.display())))?;
    }
    Ok(file)
}

/// Set one parameter of one node and write it — a parameter the graph declares as a setting
/// goes to the settings file the graph names (and a first one gets the line naming it), any other is patched in the graph's own file —
/// and answer `{node, files}`: the node and the files written.
///
/// The edited graph is loaded before anything is written: a parameter the class does not have,
/// and a value it refuses, change nothing.
pub fn set_param(graph: &Path, node: &str, param: &str, value: &Value) -> Result<Json, Error> {
    let written = document::set_param(graph, node, param, value)?;
    Ok(json!({"node": node, "files": files(&written)}))
}

/// The files an edit wrote, as JSON.
fn files(written: &[PathBuf]) -> Vec<String> {
    written
        .iter()
        .map(|file| file.to_string_lossy().into_owned())
        .collect()
}

/// Add a step of `class_path` after the step `after` and write it; what read `after` reads the
/// new step, and the output moves to it when `after` was the last. Answers `{node, files}`: the
/// name it got and the files written. `params` are its constructor parameters; the ones left out
/// keep the class's defaults.
pub fn add_step(
    graph: &Path,
    name: &str,
    after: &str,
    class_path: &str,
    params: &[(&str, Value)],
) -> Result<Json, Error> {
    document::refuse_inside(graph, &[after])?;
    let (node, written) = document::add_step(graph, name, after, class_path, params)?;
    Ok(json!({"node": node, "files": files(&written)}))
}

/// Remove the step `name` and write it; what read it reads the step before it. Answers
/// `{node, files}`.
pub fn remove_step(graph: &Path, name: &str) -> Result<Json, Error> {
    document::refuse_inside(graph, &[name])?;
    let written = document::remove_step(graph, name)?;
    Ok(json!({"node": name, "files": files(&written)}))
}

/// Add `class_path` — a class that is not an op — as a card of its own at the top of the graph
/// and write it. Answers `{node, files}`: the key it got, after its class.
pub fn add_node(graph: &Path, class_path: &str, params: &[(&str, Value)]) -> Result<Json, Error> {
    let (node, written) = wiring::add_node(graph, class_path, params)?;
    Ok(json!({"node": node, "files": files(&written)}))
}

/// Save the wire `[source, source_socket, target, target_socket]` as a reference in the slot it
/// enters and write it. Answers `{node, files}`: the name the source has.
pub fn add_wire(graph: &Path, ends: [&str; 4]) -> Result<Json, Error> {
    document::refuse_inside(graph, &[ends[0], ends[2]])?;
    let (node, written) = wiring::add_wire(graph, ends[0], ends[1], ends[2], ends[3])?;
    Ok(json!({"node": node, "files": files(&written)}))
}

/// Take the wire `[source, source_socket, target, target_socket]` out and write it; the nodes
/// stay. Answers `{files}`.
pub fn remove_wire(graph: &Path, ends: [&str; 4]) -> Result<Json, Error> {
    document::refuse_inside(graph, &[ends[0], ends[2]])?;
    let written = wiring::remove_wire(graph, ends[0], ends[1], ends[2], ends[3])?;
    Ok(json!({"files": files(&written)}))
}

/// Move the member `node` of an op list to place `index` of its list and write it; its lines move
/// with the comment written above it. Answers `{node, files}`: its new name, and no file when it
/// stays where it is.
pub fn move_member(graph: &Path, node: &str, index: i64) -> Result<Json, Error> {
    document::refuse_inside(graph, &[node])?;
    let (moved, written) = wiring::move_member(graph, node, index)?;
    Ok(json!({"node": moved, "files": files(&written)}))
}

/// Move several members of ONE op list together and write it: in their list order and side by side,
/// the first of them at place `index` of the list they make. Answers `{nodes, files}`: their new
/// names, and no file when they stay where they are.
pub fn move_members(graph: &Path, nodes: &[&str], index: i64) -> Result<Json, Error> {
    document::refuse_inside(graph, nodes)?;
    let (moved, written) = wiring::move_members(graph, nodes, index)?;
    Ok(json!({"nodes": moved, "files": files(&written)}))
}

/// Remove several nodes as one edit — all of them, or none when one is refused — and write it.
/// Answers `{files}`.
pub fn remove_steps(graph: &Path, names: &[&str]) -> Result<Json, Error> {
    let written = document::remove_steps(graph, names)?;
    Ok(json!({"files": files(&written)}))
}

/// Set several settings of the graph, each by its key, as one edit: the graph is checked once with
/// all of them, so two that hold only together can be set. Answers `{files}`.
pub fn set_settings(graph: &Path, values: &[(&str, Value)]) -> Result<Json, Error> {
    let written = document::set_settings(graph, values)?;
    Ok(json!({"files": files(&written)}))
}

/// Rename the step `old` to `new` and write it; every step reference and output that names it
/// follows. Refused while a line of the settings file names the old step. Answers
/// `{node, files}`.
pub fn rename_node(graph: &Path, old: &str, new: &str) -> Result<Json, Error> {
    document::refuse_inside(graph, &[old])?;
    let written = document::rename_node(graph, old, new)?;
    Ok(json!({"node": new, "files": files(&written)}))
}
