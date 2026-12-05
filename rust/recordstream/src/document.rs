//! A graph's edits — `flow/document.py`'s `Graph` edits for a `flow:` graph: the text patched
//! where it changes (`yamltext`), the candidate loaded before anything is written, and written
//! only when it loads.
//!
//! Python checks a candidate by deriving its model and refusing an edit that gains a problem
//! (`Graph._commit`). Here the candidate must LOAD as [`Graph`] loads any graph — its settings
//! read, every op built by confluid's registry — and, in a graph with a contract, its chain must
//! hold (`check_chain` over each step's lineage, the contract's inputs provided). A graph that
//! had a problem before the edit may keep it, never gain another.

use std::path::{Path, PathBuf};

use confluid::global_registry;

use crate::error::{repr, repr_list, value_repr, Error};
use crate::graph::{absolute, setting_nodes, Graph};
use crate::session::read_text;
use crate::settings::{declared_settings, set_line, settings_path, spell, LOCKED, SETTINGS_ONLY};
use crate::trace::check_rows;
use crate::value::Value;
use crate::yamltext::{
    apply, compose, drop_pair_edit, insert_lines_edit, located, marker_start, one_line, pair,
    pair_stop_line, remove_pair_edit, rename, replace_scalar_edit, set_kwarg, Edit, Node,
};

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

/// The entries a graph's contract declares the host hands in (its `inputs:`), or `None` for a
/// graph without a contract — whose host provides whatever its steps read, so its chain is never
/// refused for an entry (`_Builder.provided`).
fn contract_inputs(text: &str) -> Option<Vec<String>> {
    let root = compose(text).ok()??;
    let contract = root.pairs()?.iter().map(|(_, value)| value).find(|value| {
        class_of(value).is_some_and(|class| class.rsplit('.').next() == Some("GraphContract"))
    })?;
    Some(
        contract
            .get("inputs")
            .and_then(Node::pairs)
            .map(|pairs| {
                pairs
                    .iter()
                    .filter_map(|(key, _)| key.scalar().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default(),
    )
}

/// The problem of the graph — its text `text` (`None`: its file) with the settings text `held`
/// (`None`: its file): its refusal to load, else the chain's refusal when it has a contract.
fn problem(
    graph: &Path,
    text: Option<&str>,
    held: Option<String>,
) -> Result<Option<String>, Error> {
    let loaded = match Graph::load_texts(graph, text, &settings_path(graph), held) {
        Ok(loaded) => loaded,
        Err(refused) => return Ok(Some(refused.to_string())),
    };
    let text = match text {
        Some(text) => text.to_owned(),
        None => read_text(graph)?,
    };
    let Some(provided) = contract_inputs(&text) else {
        return Ok(None);
    };
    let provided: Vec<&str> = provided.iter().map(String::as_str).collect();
    Ok(check_rows(&loaded, &provided, &graph.to_string_lossy()).1)
}

/// Check the candidate — the graph's text `text` (`None`: its file) with the settings text
/// `held` (`None`: its file) — and refuse it, naming `what` at `loc`, when it gains a problem
/// the graph as it is does not have (`_commit`): it does not load, or its chain is refused.
fn check(
    graph: &Path,
    text: Option<&str>,
    held: Option<String>,
    what: &str,
    loc: &str,
) -> Result<(), Error> {
    let Some(after) = problem(graph, text, held)? else {
        return Ok(());
    };
    if let Some(before) = problem(graph, None, None)? {
        if where_free(&before) == where_free(&after) {
            return Ok(());
        }
    }
    let at = if loc.is_empty() {
        String::new()
    } else {
        format!(" at {loc}")
    };
    Err(Error::Value(format!("{what} refused{at}: {after}")))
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
    let root = composed(graph, &text)?;
    let steps = steps_of(root.as_ref());
    let (_, step) = find(&steps, node)?;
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

/// The text's tree, refused at the file when it does not parse.
fn composed(graph: &Path, text: &str) -> Result<Option<Node>, Error> {
    compose(text).map_err(|error| Error::Value(format!("{}: {error}", graph.display())))
}

/// The steps of the `flow:` mapping: each step's key node and value node, in document order.
fn steps_of(root: Option<&Node>) -> Vec<(&Node, &Node)> {
    root.and_then(|root| root.get("flow"))
        .and_then(Node::pairs)
        .map(|pairs| pairs.iter().map(|(name, step)| (name, step)).collect())
        .unwrap_or_default()
}

/// The names of the steps.
fn names<'a>(steps: &[(&'a Node, &'a Node)]) -> Vec<&'a str> {
    steps.iter().filter_map(|(name, _)| name.scalar()).collect()
}

/// The step `node`, refused naming the nodes there are (`Model.node`).
fn find<'a>(steps: &[(&'a Node, &'a Node)], node: &str) -> Result<(&'a Node, &'a Node), Error> {
    steps
        .iter()
        .find(|(name, _)| name.scalar() == Some(node))
        .copied()
        .ok_or_else(|| {
            Error::Key(format!(
                "no node {} (the nodes are: {})",
                repr(node),
                repr_list(names(steps))
            ))
        })
}

/// Where the step is located, as its node is: its op's marker, else its own mapping.
fn step_loc(graph: &Path, text: &str, step: &Node) -> Result<String, Error> {
    let at = match pair(step, "op") {
        Some((key, op)) => marker_start(text, key, op),
        None => step.tag_at.unwrap_or(step.start),
    };
    Ok(located(&absolute(graph)?.to_string_lossy(), text, at))
}

/// Refuse every change of a graph that offers its settings only (`_structural`) — before any
/// check of the change's own.
fn refuse_locked(graph: &Path, text: &str) -> Result<(), Error> {
    let declared = declared_settings(text, &graph.to_string_lossy(), &setting_nodes(graph)?);
    if declared.mode == SETTINGS_ONLY {
        return Err(Error::Value(LOCKED.replace("{name}", &stem(graph))));
    }
    Ok(())
}

/// Refuse a change of steps written on one line (`_refuse_one_line`).
fn refuse_one_line(graph: &Path, text: &str, root: &Node, what: &str) -> Result<(), Error> {
    let Some(flow) = root.get("flow") else {
        return Ok(());
    };
    if !one_line(text, flow) {
        return Ok(());
    }
    let at = located(&absolute(graph)?.to_string_lossy(), text, flow.start);
    Err(Error::Value(format!(
        "{at}: the steps of the flow are written on one line ({{…}}) — spell them as a block \
         mapping, one step per line, to {what}"
    )))
}

/// The edit re-pointing the spelled `outputs:` from `old` to `new` (`_result_edit`).
fn outputs_edit(root: &Node, old: &str, new: &str) -> Option<Edit> {
    root.get("outputs")
        .filter(|outputs| outputs.scalar() == Some(old))
        .map(|outputs| replace_scalar_edit(outputs, new))
}

/// `values` as one flow mapping, `{a: 1, b: x}` (`spell_mapping`).
fn spell_mapping(values: &[(&str, Value)]) -> Result<String, Error> {
    let spelled: Result<Vec<String>, Error> = values
        .iter()
        .map(|(key, value)| Ok(format!("{key}: {}", spell(value)?)))
        .collect();
    Ok(format!("{{{}}}", spelled?.join(", ")))
}

/// Add a step of `class_path` named `name` after the step `after` and write it
/// (`Graph.add_step`): the step that read `after` now reads the new one, and `outputs:` moves to
/// it when `after` was the tail. Answers the new step's name and the files written.
pub(crate) fn add_step(
    graph: &Path,
    name: &str,
    after: &str,
    class_path: &str,
    params: &[(&str, Value)],
) -> Result<(String, Vec<PathBuf>), Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let root = composed(graph, &text)?;
    let steps = steps_of(root.as_ref());
    let (anchor_key, anchor) = find(&steps, after)?;
    if name.is_empty() {
        return Err(Error::Value(format!(
            "a new flow step needs a name — after {}, it has none",
            repr(after)
        )));
    }
    let local = match name.rsplit_once('/') {
        None => name,
        Some(("", tail)) => tail,
        Some((_, tail)) => {
            return Err(Error::Value(format!(
                "{} is not a name on the level of {} — name it {}",
                repr(name),
                repr(after),
                repr(tail)
            )))
        }
    };
    if names(&steps).contains(&local) {
        return Err(Error::Value(format!(
            "{} is already a node (the nodes are: {})",
            repr(local),
            repr_list(names(&steps))
        )));
    }
    let root = root.as_ref().expect("a graph with a step has a root");
    refuse_one_line(graph, &text, root, "add a step")?;
    let indent = " ".repeat(anchor_key.col - 1);
    let lines = vec![
        format!("{indent}{local}:"),
        format!(
            "{indent}  op: !class:{class_path} {}",
            spell_mapping(params)?
        ),
        format!("{indent}  from: {after}"),
    ];
    let mut edits = vec![insert_lines_edit(
        &text,
        pair_stop_line(&text, anchor_key, anchor),
        &lines,
    )];
    let position = steps
        .iter()
        .position(|(key, _)| key.scalar() == Some(after))
        .unwrap_or_default();
    match steps.get(position + 1) {
        Some((_, following)) => {
            if let Some(reads) = following
                .get("from")
                .filter(|reads| reads.scalar() == Some(after))
            {
                edits.push(replace_scalar_edit(reads, local));
            }
        }
        None => edits.extend(outputs_edit(root, after, local)),
    }
    let patched = apply(&text, &edits);
    let what = format!("add_step {} after {}", repr(local), repr(after));
    check(
        graph,
        Some(&patched),
        None,
        &what,
        &step_loc(graph, &text, anchor)?,
    )?;
    Ok((
        local.to_owned(),
        written(graph, &patched)?.into_iter().collect(),
    ))
}

/// Remove the step `name` and write it (`Graph.remove_step`): what read it now reads what it
/// read from, and `outputs:` moves to that step when the removed one was the output.
pub(crate) fn remove_step(graph: &Path, name: &str) -> Result<Vec<PathBuf>, Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let root = composed(graph, &text)?;
    let steps = steps_of(root.as_ref());
    let (key, step) = find(&steps, name)?;
    let root = root.as_ref().expect("a graph with a step has a root");
    refuse_one_line(graph, &text, root, "remove a step")?;
    let position = steps
        .iter()
        .position(|(other, _)| other.scalar() == Some(name))
        .unwrap_or_default();
    let upstream = match step.get("from") {
        Some(reads) => reads.scalar().map(str::to_owned),
        None if position > 0 => steps[position - 1].0.scalar().map(str::to_owned),
        None => None,
    };
    let mut edits = vec![remove_pair_edit(&text, key, step)];
    for (other, value) in &steps {
        if other.scalar() == Some(name) || value.pairs().is_none() {
            continue;
        }
        if let Some(reads) = value
            .get("from")
            .filter(|reads| reads.scalar() == Some(name))
        {
            match &upstream {
                Some(upstream) => edits.push(replace_scalar_edit(reads, upstream)),
                None => edits.extend(drop_pair_edit(&text, value, "from")),
            }
        }
    }
    let output = match root.get("outputs").and_then(Node::scalar) {
        Some(spelled) if !spelled.is_empty() => spelled,
        _ => names(&steps).last().copied().unwrap_or_default(),
    };
    if output == name {
        let Some(upstream) = &upstream else {
            return Err(Error::Value(format!(
                "{} is the only step of the flow — nothing would be left to output",
                repr(name)
            )));
        };
        edits.extend(outputs_edit(root, name, upstream));
    }
    let patched = apply(&text, &edits);
    let what = format!("remove_step {}", repr(name));
    check(
        graph,
        Some(&patched),
        None,
        &what,
        &step_loc(graph, &text, step)?,
    )?;
    Ok(written(graph, &patched)?.into_iter().collect())
}

/// Rename the step `old` to `new` and write it (`Graph.rename_node`): its key, and every
/// `from:` / `merge_from:` / `bind:` / `!ref:` / `outputs:` that names it. A settings line
/// naming the old step is not rewritten: the rename is refused while one does.
pub(crate) fn rename_node(graph: &Path, old: &str, new: &str) -> Result<Vec<PathBuf>, Error> {
    let text = read_text(graph)?;
    refuse_locked(graph, &text)?;
    let root = composed(graph, &text)?;
    let steps = steps_of(root.as_ref());
    let (_, step) = find(&steps, old)?;
    let loc = step_loc(graph, &text, step)?;
    let local = match new.rsplit_once('/') {
        None => new,
        Some(("", tail)) => tail,
        Some(_) => {
            return Err(Error::Value(format!(
                "{loc}: {old} can only be renamed on its own level — a name without '/', not {}",
                repr(new)
            )))
        }
    };
    if names(&steps).contains(&local) {
        return Err(Error::Value(format!(
            "{} is already a node (the nodes are: {})",
            repr(local),
            repr_list(names(&steps))
        )));
    }
    if old.contains('[') {
        return Err(Error::Value(format!(
            "{old} is a list member, named by its position — move it instead"
        )));
    }
    if old.contains('.') {
        return Err(Error::Value(format!(
            "{old} is nested and named by the slot it fills — rename the slot's owner instead"
        )));
    }
    let root = root.as_ref().expect("a graph with a step has a root");
    let patched = rename(&text, root, old, local);
    let what = format!("rename {} to {}", repr(old), repr(local));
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
