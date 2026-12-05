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
    declared_settings, field_of, read_settings, set_line, settings_path, spell, Declared,
};
use crate::trace::{confluid_json, Tracer};
use crate::value::{Record, Value};

/// One record's run through a graph: the tracer that ran it, under the graph's node names.
#[derive(Debug)]
pub struct GraphRun {
    tracer: Tracer,
}

impl GraphRun {
    /// Every node of the run, as the graph names it.
    pub fn names(&self) -> Vec<&str> {
        self.tracer.names()
    }

    /// The run as JSON: [`Tracer::to_json`].
    pub fn to_json(&self) -> Json {
        self.tracer.to_json()
    }
}

/// The graph's name: its file's stem.
fn stem(graph: &Path) -> String {
    graph
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The settings file: the one named, else the one beside the graph.
fn settings_file(graph: &Path, settings: Option<&Path>) -> PathBuf {
    settings.map_or_else(|| settings_path(graph), Path::to_path_buf)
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
/// `nodes` are `{node, class, params}`, the objects at the top of the document first, `settings` the `{key, node, param}` its `app:` block
/// declares, `set` the values its settings file sets, by key, and `problems` the entries of the
/// block that name nothing. Nothing is built. A settings line that names no setting is refused
/// at its line.
pub fn describe_graph(graph: &Path, settings: Option<&Path>) -> Result<Json, Error> {
    let file = settings_file(graph, settings);
    let declared = declared(graph)?;
    let mut set = Map::new();
    if file.is_file() {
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
    let nodes: Vec<Json> = document::card_nodes(graph)?
        .into_iter()
        .chain(setting_nodes(graph)?)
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
/// file and are never written. `until` names a node to pause BEFORE.
pub fn run_graph(
    graph: &Path,
    record: Record,
    params: &[(&str, Value)],
    settings: Option<&Path>,
    until: Option<&str>,
) -> Result<GraphRun, Error> {
    let loaded = Graph::load_with(graph, settings, params)?;
    let mut run = GraphRun {
        tracer: Tracer::new(loaded, &graph.to_string_lossy()),
    };
    run.tracer.run(record, until)?;
    Ok(run)
}

/// Run `node` of `run` again with `params` over its current values, and everything after it;
/// the nodes before it keep what they made. Nothing is written. A value the node's class
/// refuses is refused and the run stays as it was.
pub fn rerun_node(run: &mut GraphRun, node: &str, params: &[(&str, Value)]) -> Result<(), Error> {
    run.tracer.rerun_from(node, params)
}

/// Set one setting of the graph in its settings file — its line replaced where it is, else
/// appended — and answer the file. The graph itself is never written.
///
/// The graph is loaded with the new line before the file is written: a name that is none of
/// the graph's settings and a value the node's class refuses change nothing.
pub fn set_setting(
    graph: &Path,
    key: &str,
    value: &Value,
    settings: Option<&Path>,
) -> Result<PathBuf, Error> {
    let file = settings_file(graph, settings);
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
    std::fs::write(&file, text)
        .map_err(|error| Error::Value(format!("{}: {error}", file.display())))?;
    Ok(file)
}

/// Set one parameter of one node and write it — a parameter the graph declares as a setting
/// goes to the settings file beside the graph, any other is patched in the graph's own file —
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
    let (node, written) = document::add_step(graph, name, after, class_path, params)?;
    Ok(json!({"node": node, "files": files(&written)}))
}

/// Remove the step `name` and write it; what read it reads the step before it. Answers
/// `{node, files}`.
pub fn remove_step(graph: &Path, name: &str) -> Result<Json, Error> {
    let written = document::remove_step(graph, name)?;
    Ok(json!({"node": name, "files": files(&written)}))
}

/// Rename the step `old` to `new` and write it; every step reference and output that names it
/// follows. Refused while a line of the settings file names the old step. Answers
/// `{node, files}`.
pub fn rename_node(graph: &Path, old: &str, new: &str) -> Result<Json, Error> {
    let written = document::rename_node(graph, old, new)?;
    Ok(json!({"node": new, "files": files(&written)}))
}
