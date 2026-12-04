//! A graph's edits — `flow/document.py`'s `Graph` edits for a `flow:` graph: the text patched
//! where it changes (`yamltext`), the candidate loaded before anything is written, and written
//! only when it loads.
//!
//! Python checks a candidate by deriving its model and refusing an edit that gains a problem
//! (`Graph._commit`). Here the candidate must LOAD as [`Graph`] loads any graph — its settings
//! read, every op built by confluid's registry; a graph that did not load before the edit may
//! keep the same refusal, never gain another.

use std::path::{Path, PathBuf};

use confluid::global_registry;

use crate::error::{repr, repr_list, value_repr, Error};
use crate::graph::{absolute, setting_nodes, Graph};
use crate::session::read_text;
use crate::settings::{declared_settings, set_line, settings_path, spell, LOCKED, SETTINGS_ONLY};
use crate::value::Value;
use crate::yamltext::{compose, located, marker_start, pair, set_kwarg, Node};

/// The graph's name: its file's stem.
fn stem(graph: &Path) -> String {
    graph
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `message` with every location taken out (`_where_free`): what stays the same when an edit
/// only moves lines.
fn where_free(message: &str) -> String {
    message
        .split(' ')
        .map(|word| {
            let parts: Vec<&str> = word.split(':').collect();
            let located = parts.windows(2).position(|pair| {
                pair.iter()
                    .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
            });
            match located {
                Some(at) if at > 0 => match &parts[at + 2..] {
                    [] => "<loc>".to_owned(),
                    tail => format!("<loc>:{}", tail.join(":")),
                },
                _ => word.to_owned(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Load the candidate — the graph's text `text` (`None`: its file) with the settings text
/// `held` (`None`: its file) — and refuse it, naming `what` at `loc`, when it does not load and
/// the graph as it is did, or did with another refusal.
fn check(
    graph: &Path,
    text: Option<&str>,
    held: Option<String>,
    what: &str,
    loc: &str,
) -> Result<(), Error> {
    let file = settings_path(graph);
    let Err(refused) = Graph::load_texts(graph, text, &file, held) else {
        return Ok(());
    };
    if let Err(before) = Graph::load(graph) {
        if where_free(&before.to_string()) == where_free(&refused.to_string()) {
            return Ok(());
        }
    }
    let at = if loc.is_empty() {
        String::new()
    } else {
        format!(" at {loc}")
    };
    Err(Error::Value(format!("{what} refused{at}: {refused}")))
}

/// Write `text` to `file` unless the disk holds it already; the file when it was written.
fn written(file: &Path, text: &str) -> Result<Option<PathBuf>, Error> {
    if std::fs::read_to_string(file).ok().as_deref() == Some(text) {
        return Ok(None);
    }
    std::fs::write(file, text)
        .map_err(|error| Error::Value(format!("{}: {error}", file.display())))?;
    Ok(Some(file.to_path_buf()))
}

/// The class a step's op marker names: its `!class:` tag, else its `_target_`.
fn class_of(op: &Node) -> Option<String> {
    if let Some(class) = op
        .tag
        .as_deref()
        .and_then(|tag| tag.strip_prefix("!class:"))
    {
        return Some(class.to_owned());
    }
    op.get("_target_").and_then(Node::scalar).map(str::to_owned)
}

/// Set the parameter `param` of the node `node` to `value` and write it (`Graph.set_param`):
/// a SETTING (a field the graph's `app:` block names) goes to the settings file, its line there
/// replaced or appended; any other parameter is patched on the node's line in the graph's own
/// file, or inserted under the node when the file left it at its default. Answers the files
/// written.
pub(crate) fn set_param(
    graph: &Path,
    node: &str,
    param: &str,
    value: &Value,
) -> Result<Vec<PathBuf>, Error> {
    let file = graph.to_string_lossy();
    let text = read_text(graph)?;
    let root = compose(&text).map_err(|error| Error::Value(format!("{file}: {error}")))?;
    let steps: Vec<(&Node, &Node)> = root
        .as_ref()
        .and_then(|root| root.get("flow"))
        .and_then(Node::pairs)
        .map(|pairs| pairs.iter().map(|(name, step)| (name, step)).collect())
        .unwrap_or_default();
    let names: Vec<&str> = steps.iter().filter_map(|(name, _)| name.scalar()).collect();
    let Some((_, step)) = steps.iter().find(|(name, _)| name.scalar() == Some(node)) else {
        return Err(Error::Key(format!(
            "no node {} (the nodes are: {})",
            repr(node),
            repr_list(names)
        )));
    };
    let op = pair(step, "op");
    let params: Vec<String> = op
        .and_then(|(_, op)| class_of(op))
        .and_then(|class| global_registry().input_specs(&class).ok())
        .map(|specs| specs.into_iter().map(|spec| spec.name).collect())
        .unwrap_or_default();
    if !params.iter().any(|name| name == param) {
        return Err(Error::Value(format!(
            "{node} has no parameter {} (its parameters are: {})",
            repr(param),
            repr_list(params.iter().map(String::as_str))
        )));
    }
    let (op_key, op) = op.expect("a node with parameters has an op");
    let knob = pair(op, param)
        .and_then(|(_, held)| held.tag.as_deref())
        .and_then(|tag| tag.strip_prefix("!ref:"));
    if let Some(knob) = knob {
        let place = match knob.split_once('.') {
            Some((card, entry)) => format!("set {entry} on the {card} card"),
            None => format!("change {knob} in the text tab"),
        };
        return Err(Error::Value(format!(
            "{node}.{param} is the value of the top-level key {knob} (!ref:{knob}) — {place}"
        )));
    }
    let whole = absolute(graph)?;
    let loc = located(
        &whole.to_string_lossy(),
        &text,
        marker_start(&text, op_key, op),
    );
    let what = format!("{node}.{param} = {}", value_repr(value));
    let declared = declared_settings(&text, &file, &setting_nodes(graph)?);
    if let Some(field) = declared
        .fields
        .iter()
        .find(|field| field.node == node && field.param == param)
    {
        let settings = settings_path(graph);
        let current = if settings.is_file() {
            read_text(&settings)?
        } else {
            String::new()
        };
        let changed = set_line(&current, field, &spell(value)?);
        check(graph, None, Some(changed.clone()), &what, &loc)?;
        return Ok(written(&settings, &changed)?.into_iter().collect());
    }
    if let Some(why) = declared
        .unaddressable
        .get(&(node.to_owned(), param.to_owned()))
    {
        return Err(Error::Value(format!("{node}.{param} cannot be set: {why}")));
    }
    if declared.mode == SETTINGS_ONLY {
        return Err(Error::Value(LOCKED.replace("{name}", &stem(graph))));
    }
    let patched = set_kwarg(&text, op_key, op, param, &spell(value)?).map_err(Error::Value)?;
    check(graph, Some(&patched), None, &what, &loc)?;
    Ok(written(graph, &patched)?.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::where_free;

    // Python: tests/test_flow_document_document.py — `_where_free` takes a location out of a
    // problem's message, so a problem an edit only moved is not gained.
    #[test]
    fn a_location_is_taken_out_of_a_message() {
        assert_eq!(
            where_free("/x/g.yaml:10:9: keep: refused"),
            "<loc>: keep: refused"
        );
        assert_eq!(where_free("no node 'a'"), "no node 'a'");
    }
}
