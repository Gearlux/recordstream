//! A YAML text read as a tree of nodes that know where they are written — the reading
//! `flow/yamltext.py` gets from PyYAML's `compose` — and a marker's parameter set by patching
//! the one place that changes (`YamlText.set_kwarg`), never by writing the document again.

use saphyr_parser::{Event, Parser, ScalarStyle, Span};

/// What one node of the tree is.
pub(crate) enum Yaml {
    /// A scalar, as its text (quotes taken off).
    Scalar(String),
    /// A mapping's pairs, in the order written.
    Map(Vec<(Node, Node)>),
    /// A sequence's members.
    Seq(Vec<Node>),
}

/// One node and the span of the text it was read from.
pub(crate) struct Node {
    pub(crate) yaml: Yaml,
    /// Its tag as written (`!class:x.Y`, `!ref:card`), `None` when it has none.
    pub(crate) tag: Option<String>,
    /// The byte its tag starts at: where PyYAML's start mark of a tagged node lies.
    pub(crate) tag_at: Option<usize>,
    /// 1-based line of its first character.
    pub(crate) line: usize,
    /// 1-based column of its first character.
    pub(crate) col: usize,
    /// Its first and one-past-last byte in the text.
    pub(crate) start: usize,
    pub(crate) end: usize,
}

impl Node {
    /// The scalar's text, or `None` for a mapping or a sequence.
    pub(crate) fn scalar(&self) -> Option<&str> {
        match &self.yaml {
            Yaml::Scalar(text) => Some(text),
            _ => None,
        }
    }

    /// The pairs of a mapping.
    pub(crate) fn pairs(&self) -> Option<&[(Node, Node)]> {
        match &self.yaml {
            Yaml::Map(pairs) => Some(pairs),
            _ => None,
        }
    }

    /// The value under the scalar key `key` of a mapping.
    pub(crate) fn get(&self, key: &str) -> Option<&Node> {
        self.pairs()?
            .iter()
            .find(|(name, _)| name.scalar() == Some(key))
            .map(|(_, value)| value)
    }

    /// `file:line:col` of the node, as Python's `_at` writes it.
    pub(crate) fn at(&self, file: &str) -> String {
        format!("{file}:{}:{}", self.line, self.col)
    }
}

/// The root node of `text`; `Ok(None)` for a text holding no document (empty, or comments
/// only); `Err` when the text does not parse.
pub(crate) fn compose(text: &str) -> Result<Option<Node>, String> {
    let bytes: Vec<usize> = text
        .char_indices()
        .map(|(byte, _)| byte)
        .chain(std::iter::once(text.len()))
        .collect();
    let mut events = Vec::new();
    for event in Parser::new_from_str(text) {
        let (event, span) = event.map_err(|error| error.to_string())?;
        events.push((event, span));
    }
    let mut place = 0;
    while place < events.len() {
        match events[place].0 {
            Event::StreamStart | Event::DocumentStart(_) | Event::Nothing => place += 1,
            Event::StreamEnd | Event::DocumentEnd => return Ok(None),
            _ => break,
        }
    }
    if place >= events.len() {
        return Ok(None);
    }
    Ok(Some(node(&events, &mut place, &bytes, text)))
}

fn byte(bytes: &[usize], index: usize) -> usize {
    bytes[index.min(bytes.len() - 1)]
}

/// The end of a flow-style collection (`{…}`, `[…]`): its closing bracket, where the end event
/// at `place` is; `None` for a block collection, whose end event lies at the next token.
fn closed(
    events: &[(Event<'_>, Span)],
    place: usize,
    bytes: &[usize],
    text: &str,
    start: usize,
) -> Option<usize> {
    if !matches!(text.as_bytes().get(start), Some(b'{' | b'[')) {
        return None;
    }
    events
        .get(place)
        .map(|(_, span)| byte(bytes, span.end.index()))
}

fn node(events: &[(Event<'_>, Span)], place: &mut usize, bytes: &[usize], text: &str) -> Node {
    let (event, span) = &events[*place];
    let before = match *place {
        0 => 0,
        at => byte(bytes, events[at - 1].1.end.index()),
    };
    *place += 1;
    let start = byte(bytes, span.start.index());
    let tag = match event {
        Event::Scalar(_, _, _, tag)
        | Event::MappingStart(_, tag)
        | Event::SequenceStart(_, tag) => tag
            .as_ref()
            .map(|tag| format!("{}{}", tag.handle, tag.suffix)),
        _ => None,
    };
    let (yaml, end) = match event {
        Event::MappingStart(..) => {
            let mut pairs = Vec::new();
            while *place < events.len() && !matches!(events[*place].0, Event::MappingEnd) {
                let key = node(events, place, bytes, text);
                let value = node(events, place, bytes, text);
                pairs.push((key, value));
            }
            let end = closed(events, *place, bytes, text, start)
                .unwrap_or_else(|| pairs.last().map_or(start, |(_, value)| value.end));
            *place += 1;
            (Yaml::Map(pairs), end)
        }
        Event::SequenceStart(..) => {
            let mut members = Vec::new();
            while *place < events.len() && !matches!(events[*place].0, Event::SequenceEnd) {
                members.push(node(events, place, bytes, text));
            }
            let end = closed(events, *place, bytes, text, start)
                .unwrap_or_else(|| members.last().map_or(start, |member| member.end));
            *place += 1;
            (Yaml::Seq(members), end)
        }
        Event::Scalar(value, style, ..) => {
            let mut end = byte(bytes, span.end.index());
            if matches!(style, ScalarStyle::Plain) {
                end = start + text[start..end].trim_end().len();
            }
            (Yaml::Scalar(value.to_string()), end)
        }
        _ => (Yaml::Scalar(String::new()), byte(bytes, span.end.index())),
    };
    let tag_at = tag.as_deref().and_then(|tag| {
        let from = before.min(start);
        text[from..start.max(from)].find(tag).map(|at| from + at)
    });
    Node {
        yaml,
        tag,
        tag_at,
        line: span.start.line(),
        col: span.start.col() + 1,
        start,
        end,
    }
}

/// The pair of `key` in the mapping `node`: its key node and its value node.
pub(crate) fn pair<'a>(node: &'a Node, key: &str) -> Option<(&'a Node, &'a Node)> {
    node.pairs()?
        .iter()
        .find(|(name, _)| name.scalar() == Some(key))
        .map(|(name, value)| (name, value))
}

/// The byte where the 0-based `line` starts; the text's length past its last line.
fn line_start(text: &str, line: usize) -> usize {
    if line == 0 {
        return 0;
    }
    text.match_indices('\n')
        .nth(line - 1)
        .map_or(text.len(), |(at, _)| at + 1)
}

/// The 0-based line of the byte `at`.
fn line_of(text: &str, at: usize) -> usize {
    text[..at.min(text.len())].matches('\n').count()
}

/// The next token at or after `at`: blanks, line ends and comments skipped — where PyYAML ends a
/// block value (its end mark), so that the comment lines below a value go with it.
fn next_token(text: &str, mut at: usize) -> usize {
    let bytes = text.as_bytes();
    while at < bytes.len() {
        match bytes[at] {
            b' ' | b'\t' | b'\n' | b'\r' => at += 1,
            b'#' => at = text[at..].find('\n').map_or(bytes.len(), |end| at + end),
            _ => break,
        }
    }
    at
}

/// Where the marker `value` of the pair whose key is `key` starts in `text`: its tag when it has
/// one, else its first character — the place confluid locates a marker at.
pub(crate) fn marker_start(text: &str, key: &Node, value: &Node) -> usize {
    if let Some(at) = value.tag_at {
        return at;
    }
    if value.tag.is_some() {
        let colon = text[key.end..]
            .find(':')
            .map_or(key.end, |at| key.end + at + 1);
        return colon + (text[colon..].len() - text[colon..].trim_start_matches([' ', '\t']).len());
    }
    value.start
}

/// `file:line:col` (1-based) of the byte `at` in `text`.
pub(crate) fn located(file: &str, text: &str, at: usize) -> String {
    let line = line_of(text, at);
    let col = text[line_start(text, line)..at].chars().count();
    format!("{file}:{}:{}", line + 1, col + 1)
}

/// A collection written in flow style (`{…}`, `[…]`).
fn flow_style(text: &str, node: &Node) -> bool {
    matches!(node.yaml, Yaml::Map(_) | Yaml::Seq(_))
        && matches!(text.as_bytes().get(node.start), Some(b'{' | b'['))
}

/// `text` with `key: spelled` set on the marker `value` (the value of the pair whose key is
/// `key_node`), `set_kwarg`'s rule.
///
/// A key the marker spells is rewritten in place (block or flow form; a multi-line block value
/// becomes one flow-style line). A key it does not spell is inserted: under the marker's head
/// line in block form, inside the braces of a one-line flow mapping, or as `{key: value}` after
/// a bare tag.
pub(crate) fn set_kwarg(
    text: &str,
    key_node: &Node,
    value: &Node,
    key: &str,
    spelled: &str,
) -> Result<String, String> {
    let start = marker_start(text, key_node, value);
    let edit = match &value.yaml {
        Yaml::Map(pairs) => match pair(value, key) {
            Some((name, held)) => {
                let one_line = !(matches!(held.yaml, Yaml::Map(_) | Yaml::Seq(_))
                    && !flow_style(text, held))
                    && line_of(text, held.start) == line_of(text, held.end);
                if one_line {
                    (held.start, held.end, spelled.to_owned())
                } else {
                    let after = next_token(text, held.end);
                    let stop = if after >= text.len() {
                        text.len()
                    } else {
                        line_start(text, line_of(text, after))
                    };
                    (name.end, stop, format!(": {spelled}\n"))
                }
            }
            None if flow_style(text, value) => {
                let place = located("", text, value.start);
                if line_of(text, value.start) != line_of(text, value.end) {
                    return Err(format!(
                        "the flow mapping at {} spans several lines — spell it in block form",
                        &place[1..]
                    ));
                }
                let close = value.end - 1;
                if text.as_bytes()[close] != b'}' {
                    return Err(format!(
                        "the flow mapping at {} does not end in '}}'",
                        &place[1..]
                    ));
                }
                let insertion = if pairs.is_empty() {
                    format!("{key}: {spelled}")
                } else {
                    format!(", {key}: {spelled}")
                };
                (close, close, insertion)
            }
            None => {
                let (first_key, first_value) = &pairs[0];
                let indent = " ".repeat(first_key.col - 1);
                let insert_line = if line_of(text, first_key.start) > line_of(text, start) {
                    line_of(text, first_key.start)
                } else {
                    let after = next_token(text, first_value.end);
                    if after >= text.len() {
                        text.lines().count()
                    } else if line_of(text, after) > line_of(text, first_key.start) {
                        line_of(text, after)
                    } else {
                        line_of(text, first_key.start) + 1
                    }
                };
                let at = line_start(text, insert_line);
                (at, at, format!("{indent}{key}: {spelled}\n"))
            }
        },
        Yaml::Scalar(held) if value.tag.is_some() && held.is_empty() => {
            let tag = value.tag.as_deref().unwrap_or_default();
            let at = start + tag.len();
            (at, at, format!(" {{{key}: {spelled}}}"))
        }
        _ => {
            let place = located("", text, start);
            let kind = match value.yaml {
                Yaml::Scalar(_) => "ScalarNode",
                Yaml::Seq(_) => "SequenceNode",
                Yaml::Map(_) => "MappingNode",
            };
            return Err(format!(
                "the node at {} is a {kind}, not a marker mapping",
                &place[1..]
            ));
        }
    };
    let (from, to, replacement) = edit;
    Ok(format!("{}{replacement}{}", &text[..from], &text[to..]))
}

/// One text edit: `text[start..stop]` replaced by the replacement.
pub(crate) type Edit = (usize, usize, String);

/// `text` with every edit applied — bottom-up, so the spans stay valid (`apply`); an edit of a
/// span already edited is dropped (`_dedupe`).
pub(crate) fn apply(text: &str, edits: &[Edit]) -> String {
    let mut unique: Vec<&Edit> = Vec::new();
    for edit in edits {
        if !unique
            .iter()
            .any(|seen| (seen.0, seen.1) == (edit.0, edit.1))
        {
            unique.push(edit);
        }
    }
    unique.sort_by_key(|edit| std::cmp::Reverse(edit.0));
    let mut out = text.to_owned();
    for (start, stop, replacement) in unique {
        out.replace_range(*start..*stop, replacement);
    }
    out
}

/// The 0-based line where a node starts: at its tag when it has one.
fn first_line(text: &str, node: &Node) -> usize {
    line_of(text, node.tag_at.unwrap_or(node.start))
}

/// The first 0-based line AFTER a mapping pair — where the next sibling begins
/// (`pair_stop_line`): a comment below a block value travels with it, a one-line value is its
/// key's line.
pub(crate) fn pair_stop_line(text: &str, key: &Node, value: &Node) -> usize {
    let after = next_token(text, value.end);
    if after >= text.len() {
        return text.lines().count();
    }
    let block = matches!(value.yaml, Yaml::Map(_) | Yaml::Seq(_)) && !flow_style(text, value);
    let end_line = if block {
        line_of(text, after)
    } else {
        line_of(text, value.end)
    };
    if end_line > first_line(text, key) {
        end_line
    } else {
        first_line(text, key) + 1
    }
}

/// The edit removing a mapping pair's lines: its key line through the end of its value.
pub(crate) fn remove_pair_edit(text: &str, key: &Node, value: &Node) -> Edit {
    (
        line_start(text, first_line(text, key)),
        line_start(text, pair_stop_line(text, key, value)),
        String::new(),
    )
}

/// The edit removing the pair `key` of `mapping` in either spelling: its lines in block form, its
/// text and ONE separating comma in a one-line flow mapping (`drop_pair_edit`).
pub(crate) fn drop_pair_edit(text: &str, mapping: &Node, key: &str) -> Option<Edit> {
    let pairs = mapping.pairs()?;
    let index = pairs
        .iter()
        .position(|(name, _)| name.scalar() == Some(key))?;
    let (name, value) = &pairs[index];
    if !flow_style(text, mapping) {
        return Some(remove_pair_edit(text, name, value));
    }
    Some(if index > 0 {
        (pairs[index - 1].1.end, value.end, String::new())
    } else if pairs.len() > 1 {
        (name.start, pairs[1].0.start, String::new())
    } else {
        (name.start, value.end, String::new())
    })
}

/// The edit inserting `lines` BEFORE the 0-based `line`.
pub(crate) fn insert_lines_edit(text: &str, line: usize, lines: &[String]) -> Edit {
    let at = line_start(text, line);
    let mut inserted = String::new();
    if at == text.len() && !text.is_empty() && !text.ends_with('\n') {
        inserted.push('\n');
    }
    for piece in lines {
        inserted.push_str(piece);
        inserted.push('\n');
    }
    (at, at, inserted)
}

/// The edit replacing a scalar's text.
pub(crate) fn replace_scalar_edit(node: &Node, replacement: &str) -> Edit {
    (node.start, node.end, replacement.to_owned())
}

/// Whether the steps mapping `node` is written on one line (`{…}`).
pub(crate) fn one_line(text: &str, node: &Node) -> bool {
    flow_style(text, node)
}

/// A `!class:…Subgraph` marker, told by the class's short name in its tag (`is_subgraph_marker`).
fn subgraph_marker(node: &Node) -> bool {
    node.tag
        .as_deref()
        .and_then(|tag| tag.strip_prefix("!class:"))
        .is_some_and(|class| class.rsplit('.').next() == Some("Subgraph"))
}

/// Every node of the tree, parents before children, in document order; with `scoped`, never
/// the `steps:` value of a subgraph marker, a flow of its own (`_walk`).
fn walk<'a>(node: &'a Node, scoped: bool, out: &mut Vec<&'a Node>) {
    out.push(node);
    match &node.yaml {
        Yaml::Map(pairs) => {
            let inner = scoped && subgraph_marker(node);
            for (key, value) in pairs {
                walk(key, scoped, out);
                if inner && key.scalar() == Some("steps") {
                    continue;
                }
                walk(value, scoped, out);
            }
        }
        Yaml::Seq(members) => {
            for member in members {
                walk(member, scoped, out);
            }
        }
        Yaml::Scalar(_) => {}
    }
}

/// The scalar `node`, or the scalar members of the sequence `node`.
fn scalars_of(node: &Node) -> Vec<&Node> {
    match &node.yaml {
        Yaml::Scalar(_) => vec![node],
        Yaml::Seq(members) => members
            .iter()
            .filter(|member| matches!(member.yaml, Yaml::Scalar(_)))
            .collect(),
        Yaml::Map(_) => Vec::new(),
    }
}

/// The step half of a `bind:` reference — `step`, `step.attr` or `step[key]`.
fn bind_step(reference: &str) -> &str {
    if reference.ends_with(']') {
        if let Some(open) = reference.find('[') {
            let head = &reference[..open];
            if !head.contains('.') {
                return head;
            }
        }
    }
    reference.split('.').next().unwrap_or(reference)
}

/// The `from:` / `merge_from:` / `bind:` values among `nodes` that name the step `old`.
fn step_reference_edits(nodes: &[&Node], old: &str, new: &str) -> Vec<Edit> {
    let mut edits = Vec::new();
    for node in nodes {
        for (key, value) in node.pairs().unwrap_or_default() {
            match key.scalar() {
                Some("from" | "merge_from") => edits.extend(
                    scalars_of(value)
                        .into_iter()
                        .filter(|scalar| scalar.scalar() == Some(old))
                        .map(|scalar| replace_scalar_edit(scalar, new)),
                ),
                Some("bind") => {
                    for (_, reference) in value.pairs().unwrap_or_default() {
                        if let Some(spelled) = reference.scalar() {
                            if bind_step(spelled) == old {
                                let renamed = format!("{new}{}", &spelled[old.len()..]);
                                edits.push(replace_scalar_edit(reference, &renamed));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    edits
}

/// `text` with the node `old` renamed `new` across it (`YamlText.rename`): its key under
/// `flow:` or at the top, the root `outputs:`, every `!ref:old` and `!ref:old.<key>` tag, every
/// `${old.<key>}` inside a value, every `_ref_: old`, and every `from:` / `merge_from:` /
/// `bind:` that names it — never inside a subgraph's `steps:`, which name its own steps.
pub(crate) fn rename(text: &str, root: &Node, old: &str, new: &str) -> String {
    let mut edits = Vec::new();
    for container in [root.get("flow"), Some(root)].into_iter().flatten() {
        if let Some((key, _)) = pair(container, old) {
            edits.push(replace_scalar_edit(key, new));
        }
    }
    if let Some(outputs) = root.get("outputs") {
        if outputs.scalar() == Some(old) {
            edits.push(replace_scalar_edit(outputs, new));
        }
    }
    let tag = format!("!ref:{old}");
    let interpolation = format!("${{{old}.");
    let mut nodes = Vec::new();
    walk(root, false, &mut nodes);
    for node in &nodes {
        if let (Some(spelled), Some(at)) = (node.tag.as_deref(), node.tag_at) {
            let dotted = spelled.starts_with(&format!("{tag}."));
            if (spelled == tag || dotted) && text[at..].starts_with(&tag) {
                edits.push((at, at + tag.len(), format!("!ref:{new}")));
            }
        }
        if let (Yaml::Scalar(value), None) = (&node.yaml, &node.tag) {
            if value.contains(&interpolation) {
                let spelled = &text[node.start..node.end];
                for (at, _) in spelled.match_indices(&interpolation) {
                    let from = node.start + at + 2;
                    edits.push((from, from + old.len(), new.to_owned()));
                }
            }
        }
        for (key, value) in node.pairs().unwrap_or_default() {
            if key.scalar() == Some("_ref_") {
                edits.extend(
                    scalars_of(value)
                        .into_iter()
                        .filter(|scalar| scalar.scalar() == Some(old))
                        .map(|scalar| replace_scalar_edit(scalar, new)),
                );
            }
        }
    }
    let mut scoped = Vec::new();
    walk(root, true, &mut scoped);
    edits.extend(step_reference_edits(&scoped, old, new));
    apply(text, &edits)
}

#[cfg(test)]
mod tests {
    use super::{compose, pair, rename, set_kwarg};

    // Python: tests/test_flow_document_subgraph_edits.py::
    // test_a_top_level_rename_follows_a_ref_inside_a_subgraph_but_no_inner_from
    #[test]
    fn a_top_level_rename_follows_a_ref_inside_a_subgraph_but_no_inner_from() {
        let text = "thr: !class:X {}\n\
                    flow:\n  thr2:\n    op: !class:recordstream.flow.subgraph.Subgraph\n      steps:\n\
                    \x20       thr:\n          op: !ref:thr\n          from: thr\n\
                    \x20       use: {op: !class:X {}, bind: {v: thr.level}}\n\
                    \x20       ref: {_ref_: thr}\n\
                    outputs: thr2\n";
        let root = compose(text).unwrap().unwrap();
        assert_eq!(
            rename(text, &root, "thr", "gate"),
            "gate: !class:X {}\n\
             flow:\n  thr2:\n    op: !class:recordstream.flow.subgraph.Subgraph\n      steps:\n\
             \x20       thr:\n          op: !ref:gate\n          from: thr\n\
             \x20       use: {op: !class:X {}, bind: {v: thr.level}}\n\
             \x20       ref: {_ref_: gate}\n\
             outputs: thr2\n"
        );
    }

    // Python: tests/test_flow_document_document.py::test_rename_moves_every_ref_to_a_top_level_node,
    // test_rename_moves_the_output_step — and a step's readers and a value's `${old.key}`
    #[test]
    fn a_rename_moves_every_reference_and_the_output() {
        let text = "names: !class:X {}\n\
                    flow:\n  mask:\n    op: !class:Y\n      classes: !ref:names\n      label: \"${names.title}\"\n\
                    \x20 next:\n    op: !class:Y {}\n    from: mask\n    merge_from: [mask]\n\
                    \x20   bind:\n      v: mask[level]\n\
                    outputs: mask\n";
        let root = compose(text).unwrap().unwrap();
        let renamed = rename(text, &root, "names", "vocabulary");
        assert!(
            renamed.starts_with("vocabulary: !class:X {}\n"),
            "{renamed}"
        );
        assert!(
            renamed.contains("      classes: !ref:vocabulary\n"),
            "{renamed}"
        );
        assert!(renamed.contains("\"${vocabulary.title}\""), "{renamed}");
        let root = compose(text).unwrap().unwrap();
        let renamed = rename(text, &root, "mask", "masked");
        assert!(renamed.contains("  masked:\n"), "{renamed}");
        assert!(
            renamed.contains("    from: masked\n    merge_from: [masked]\n"),
            "{renamed}"
        );
        assert!(renamed.contains("      v: masked[level]\n"), "{renamed}");
        assert!(renamed.ends_with("\noutputs: masked\n"), "{renamed}");
    }

    /// `text` with `key: spelled` set on the marker under the key path `keys`.
    fn set(text: &str, keys: &[&str], key: &str, spelled: &str) -> String {
        let root = compose(text).unwrap().unwrap();
        let (last, path) = keys.split_last().unwrap();
        let owner = path.iter().fold(&root, |node, key| node.get(key).unwrap());
        let (name, marker) = pair(owner, last).unwrap();
        set_kwarg(text, name, marker, key, spelled).unwrap()
    }

    // Python: tests/test_flow_document_document.py::TestPatcher::test_it_replaces_a_multi_line_block_value_with_one_line
    #[test]
    fn it_replaces_a_multi_line_block_value_with_one_line() {
        let text = "a: !class:x.Y\n  keys:\n    - one\n    - two\n  other: 1\n";
        assert_eq!(
            set(text, &["a"], "keys", "[three]"),
            "a: !class:x.Y\n  keys: [three]\n  other: 1\n"
        );
    }

    // Python: tests/test_flow_document_document.py::TestPatcher::test_it_appends_to_a_bare_tag
    #[test]
    fn it_appends_to_a_bare_tag() {
        let text = "flow:\n  w:\n    op: !class:x.Y   # bare\n    from: a\n";
        assert_eq!(
            set(text, &["flow", "w", "op"], "gain", "2"),
            "flow:\n  w:\n    op: !class:x.Y {gain: 2}   # bare\n    from: a\n"
        );
    }

    // Python: tests/test_flow_document_document.py::test_a_param_the_file_left_at_its_default_is_inserted_under_the_node
    // — and the other forms a marker is written in: a block key replaced with its comment kept, a
    // one-line flow mapping replaced in and appended to, an empty one.
    #[test]
    fn a_parameter_is_set_in_each_form_a_marker_is_written_in() {
        let text = "flow:\n  b:\n    op: !class:x.B\n      n: 2.0  # kept\n    from: a\n  c:\n    op: !class:x.C {n: 1.0}\n  d:\n    op: !class:x.D {}\n";
        let op = |step| ["flow", step, "op"];
        assert!(set(text, &op("b"), "n", "4.0").contains("      n: 4.0  # kept\n"));
        assert!(
            set(text, &op("b"), "m", "1").contains("    op: !class:x.B\n      m: 1\n      n: 2.0")
        );
        assert!(set(text, &op("c"), "n", "5.0").contains("{n: 5.0}"));
        assert!(set(text, &op("c"), "m", "1").contains("{n: 1.0, m: 1}"));
        assert!(set(text, &op("d"), "m", "1").contains("{m: 1}"));
    }
}
