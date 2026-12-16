//! The two cards of a contract — `flow/side_cards.py`: what each one lists, and the text edits a
//! wire drawn into the `gives` card is saved as. `model.rs` draws and wires them; this module
//! knows the blocks and the text, no graph.

use crate::settings::spell;
use crate::sides::{Entries, Given, Taken, ANY_TYPE, GIVEN_DATASET, TAKEN_DATASET};
use crate::value::Value;
use crate::yamltext::{
    append_pair_edit, cut_pair_edit, flow_style, pair, replace_value_edit, spell_text, Edit, Node,
};

/// The section of a card a line stands under, as far as a wire asks for it (`Line.section`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Section {
    Dataset,
    Record,
    Selection,
    Values,
    Plot,
    Label,
    Boxes,
    Slot,
}

/// One socket of a contract's two cards, as the blocks declare it (`side_cards.Line`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Line {
    /// The socket's name, one of its kind on the card.
    pub(crate) name: String,
    /// The declared type: an item type, a graph slot kind, `*`.
    pub(crate) kind: String,
    pub(crate) section: Section,
    /// The section's title, which names a second line of one name apart (`label: psd`).
    title: String,
    /// The record entry it is, blank for what is none.
    pub(crate) entry: String,
    pub(crate) optional: bool,
    /// What `gives` says it is read from: an object's name, or the key of a record entry.
    pub(crate) read_from: String,
    /// The names it fills: the two parameters of an axis, the key a dataset's folder is put in.
    pub(crate) fills: Vec<String>,
}

impl Line {
    fn new(name: &str, kind: &str, section: Section, title: &str) -> Self {
        Self {
            name: name.to_owned(),
            kind: kind.to_owned(),
            section,
            title: title.to_owned(),
            entry: String::new(),
            optional: false,
            read_from: String::new(),
            fills: Vec::new(),
        }
    }
}

/// The entries of a record; with `under` (one of several datasets) each is named
/// `<under>.<entry>` and is no entry of the record the steps read.
fn entry_lines(entries: &Entries, section: Section, title: &str, under: &str) -> Vec<Line> {
    entries
        .types()
        .map(|(entry, kind)| {
            let shown = if under.is_empty() {
                entry.clone()
            } else {
                format!("{under}.{entry}")
            };
            Line {
                entry: if under.is_empty() {
                    entry.clone()
                } else {
                    String::new()
                },
                optional: entries.optional.contains_key(entry),
                read_from: entries.read_from.get(entry).cloned().unwrap_or_default(),
                ..Line::new(&shown, kind, section, title)
            }
        })
        .collect()
}

/// The lines with every name once: a second one of a name is called by its section too.
fn named_apart(lines: Vec<Line>) -> Vec<Line> {
    let mut found: Vec<Line> = Vec::new();
    for mut line in lines {
        if found.iter().any(|one| one.name == line.name) {
            line.name = format!("{}: {}", line.title, line.name);
        }
        found.push(line);
    }
    found
}

/// The sockets of the `takes` card (`taken_lines`): each dataset with its records' entries, the
/// open record's, the other values, and the axes of the selection.
pub(crate) fn taken_lines(taken: &Taken) -> Vec<Line> {
    let mut lines = Vec::new();
    let several = taken.datasets.len() > 1 || !taken.datasets.contains_key(TAKEN_DATASET);
    for (slot, dataset) in &taken.datasets {
        let mut title = if several {
            format!("dataset {slot}")
        } else {
            "dataset".to_owned()
        };
        if !dataset.parts.is_empty() {
            title = format!("{title} · {}", dataset.parts.join(", "));
        }
        let put = !dataset.to.is_empty();
        lines.push(Line {
            fills: put.then(|| dataset.to.clone()).into_iter().collect(),
            ..Line::new(
                if put { &dataset.to } else { slot },
                if put { "str" } else { "Stream" },
                Section::Dataset,
                &title,
            )
        });
        let under = if several { slot.as_str() } else { "" };
        lines.extend(entry_lines(
            &dataset.record,
            Section::Dataset,
            &title,
            under,
        ));
    }
    lines.extend(entry_lines(&taken.record, Section::Record, "record", ""));
    lines.extend(
        taken
            .values
            .iter()
            .map(|(name, kind)| Line::new(name, kind, Section::Values, "values")),
    );
    if let Some(selection) = &taken.selection {
        lines.extend(selection.axes.iter().map(|(word, (low, high))| Line {
            fills: vec![low.clone(), high.clone()],
            ..Line::new(word, "number", Section::Selection, "selection")
        }));
    }
    named_apart(lines)
}

/// The sockets of the `gives` card (`given_lines`): the dataset with its records' entries — or
/// the one record's, its plots, its label and its boxes — then the sink, the class names and the
/// view.
pub(crate) fn given_lines(given: &Given) -> Vec<Line> {
    let mut lines = Vec::new();
    if let Some(stream) = &given.dataset {
        lines.push(Line {
            read_from: stream.clone(),
            ..Line::new(GIVEN_DATASET, "Stream", Section::Dataset, "dataset")
        });
    }
    let (section, title) = match given.dataset {
        Some(_) => (Section::Dataset, "dataset"),
        None => (Section::Record, "record"),
    };
    for mut line in entry_lines(&given.record, section, title, "") {
        if given.plots.contains(&line.name) {
            line.section = Section::Plot;
            line.title = "plot".to_owned();
        }
        lines.push(line);
    }
    for plot in given.plots.iter().filter(|plot| !given.record.holds(plot)) {
        lines.push(Line {
            entry: plot.clone(),
            ..Line::new(plot, ANY_TYPE, Section::Plot, "plot")
        });
    }
    if !given.label.is_empty() {
        let entry = given.label.split('.').next().unwrap_or_default();
        lines.push(Line {
            entry: entry.to_owned(),
            ..Line::new(&given.label, ANY_TYPE, Section::Label, "label")
        });
    }
    lines.extend(entry_lines(&given.boxes, Section::Boxes, "boxes", ""));
    for (slot, one) in &given.slots {
        let title = if slot == "classes" {
            "class names"
        } else {
            slot
        };
        lines.push(Line {
            optional: one.optional,
            read_from: one.read_from.clone(),
            ..Line::new(slot, &one.kind, Section::Slot, title)
        });
    }
    named_apart(lines)
}

// ------------------------------------------------------------------------ the text of a wire

/// `key: <spelled>` in `mapping`, above its other keys where it is new: `from` reads before
/// `record` (`_set`).
fn set(text: &str, mapping: &Node, key: &str, spelled: &str) -> Result<Edit, String> {
    if let Some((name, held)) = pair(mapping, key) {
        return Ok(replace_value_edit(text, name, held, spelled));
    }
    let Some((first, _)) = mapping.pairs().and_then(<[_]>::first) else {
        return append_pair_edit(text, mapping, key, spelled);
    };
    let follows = if flow_style(text, mapping) {
        ", ".to_owned()
    } else {
        format!("\n{}", " ".repeat(first.col - 1))
    };
    Ok((
        first.start,
        first.start,
        format!("{key}: {spelled}{follows}"),
    ))
}

/// The contract's `gives` block, and the pair `key` in `mapping`, each refused when it is not
/// there.
fn gives(contract: &Node) -> Result<&Node, String> {
    contract
        .get("gives")
        .ok_or_else(|| "the graph's contract has no gives block".to_owned())
}

fn held<'a>(mapping: &'a Node, key: &str) -> Result<(&'a Node, &'a Node), String> {
    pair(mapping, key).ok_or_else(|| format!("the contract's gives block says no {key}"))
}

/// The edits reading the `gives` card's `socket` (its dataset, its sink, …) from the object
/// `name` (`wire_edits`).
pub(crate) fn wire_edits(
    text: &str,
    contract: &Node,
    socket: &str,
    name: &str,
) -> Result<Vec<Edit>, String> {
    let gives = gives(contract)?;
    let spelled = spell_text(name, false);
    let slot = if socket == GIVEN_DATASET {
        "dataset"
    } else {
        socket
    };
    let (key, value) = held(gives, slot)?;
    Ok(vec![if value.pairs().is_some() {
        set(text, value, "from", &spelled)?
    } else {
        replace_value_edit(text, key, value, &spelled)
    }])
}

/// The edits after which `socket` is read from nothing (`unwire_edits`): the dataset loses its
/// `from`, a slot its name.
pub(crate) fn unwire_edits(text: &str, contract: &Node, socket: &str) -> Result<Vec<Edit>, String> {
    let dataset = socket == GIVEN_DATASET;
    let (key, value) = held(gives(contract)?, if dataset { "dataset" } else { socket })?;
    let Some(said) = value.pairs() else {
        return Ok(vec![(
            value.tag_at.unwrap_or(value.start),
            value.end,
            String::new(),
        )]);
    };
    if pair(value, "from").is_none() {
        return Ok(Vec::new());
    }
    if said.len() == 1 {
        let left = if dataset { "{}" } else { "" };
        return Ok(vec![replace_value_edit(text, key, value, left)]);
    }
    Ok(cut_pair_edit(text, value, "from").into_iter().collect())
}

/// The edits reading the given dataset's `entry` from the record key `key` (`entry_edits`):
/// `{type: Label, from: class}` — or, with `None` or the entry's own name, its plain type.
pub(crate) fn entry_edits(
    text: &str,
    contract: &Node,
    entry: &str,
    key: Option<&str>,
) -> Result<Vec<Edit>, String> {
    let (_, dataset) = held(gives(contract)?, "dataset")?;
    let (_, record) = held(dataset, "record")?;
    let (name, value) = held(record, entry)?;
    let typed = match value.pairs() {
        Some(_) => value.get("type"),
        None => Some(value),
    };
    let kind = typed.and_then(Node::scalar).unwrap_or("Any");
    let spelled = match key.filter(|key| *key != entry) {
        Some(key) => {
            let mut said = crate::value::Record::new();
            said.insert("type".to_owned(), Value::from(kind));
            said.insert("from".to_owned(), Value::from(key));
            spell(&Value::Map(said)).map_err(|error| error.to_string())?
        }
        None => spell_text(kind, false),
    };
    Ok(vec![replace_value_edit(text, name, value, &spelled)])
}

#[cfg(test)]
mod tests {
    use confluid::parse_confluid_yaml;

    use super::{entry_edits, given_lines, taken_lines, unwire_edits, wire_edits};
    use crate::sides::{read_given, read_taken, Given, Taken};
    use crate::yamltext::{apply, compose, Edit, Node};

    fn taken(text: &str) -> Result<Taken, String> {
        read_taken(Some(&parse_confluid_yaml(text, None).unwrap()), "g")
    }

    fn given(text: &str) -> Result<Given, String> {
        read_given(Some(&parse_confluid_yaml(text, None).unwrap()), "g")
    }

    fn edited(gives: &str, edit: impl Fn(&str, &Node) -> Result<Vec<Edit>, String>) -> String {
        let text = format!("gives:\n{gives}");
        let root = compose(&text).unwrap().unwrap();
        let out = apply(&text, &edit(&text, &root).unwrap());
        out["gives:\n".len()..].to_owned()
    }

    // Python: tests/test_graph_sides.py — a wire is saved as a name, and taken out again
    #[test]
    fn a_wire_is_written_as_a_name() {
        let stream = |text: &str, root: &Node| wire_edits(text, root, "stream", "kept");
        assert_eq!(
            edited("  dataset: {}\n", stream),
            "  dataset: {from: kept}\n"
        );
        assert_eq!(
            edited("  dataset:\n    record: {a: Any}\n", stream),
            "  dataset:\n    from: kept\n    record: {a: Any}\n"
        );
        assert_eq!(
            edited(
                "  dataset: {from: kept, record: {a: Any}}\n",
                |text, root| { unwire_edits(text, root, "stream") }
            ),
            "  dataset: {record: {a: Any}}\n"
        );
        assert_eq!(
            edited("  sink: here\n", |text, root| wire_edits(
                text, root, "sink", "kept"
            )),
            "  sink: kept\n"
        );
    }

    #[test]
    fn a_record_entry_says_the_key_it_is_read_from() {
        let entry = |key| move |text: &str, root: &Node| entry_edits(text, root, "a", key);
        let open = "  dataset: {record: {a: Any}}\n";
        let wired = "  dataset: {record: {a: {type: Any, from: b}}}\n";
        assert_eq!(edited(open, entry(Some("b"))), wired);
        assert_eq!(edited(wired, entry(None)), open);
        assert_eq!(edited(wired, entry(Some("a"))), open);
    }

    // Python: tests/test_graph_sides.py — the lines of the two cards
    #[test]
    fn the_cards_list_what_the_blocks_say() {
        let lines = taken_lines(
            &taken("{dataset: {to: folder, record: {a: Any}}, values: {files: 'List[str]'}, selection: {y: [p, q]}}")
                .unwrap(),
        );
        let shown: Vec<_> = lines
            .iter()
            .map(|line| (line.name.as_str(), line.kind.as_str(), line.fills.join(",")))
            .collect();
        assert_eq!(
            shown,
            [
                ("folder", "str", "folder".to_owned()),
                ("a", "*", String::new()),
                ("files", "List[str]", String::new()),
                ("y", "number", "p,q".to_owned()),
            ]
        );
        let lines = given_lines(&given("{plot: psd, label: psd, classes: [cat]}").unwrap());
        let shown: Vec<_> = lines
            .iter()
            .map(|line| (line.name.as_str(), line.entry.as_str()))
            .collect();
        assert_eq!(
            shown,
            [("psd", "psd"), ("label: psd", "psd"), ("classes", "")]
        );
    }
}
