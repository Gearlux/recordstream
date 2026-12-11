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
    /// Whether it is a scalar written plain: neither quoted nor a block scalar.
    pub(crate) plain: bool,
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

    /// Whether it reads as null: an untagged plain scalar `null`, `~` or nothing (PyYAML's
    /// resolver); a quoted `'null'` is a text.
    pub(crate) fn is_null(&self) -> bool {
        self.plain
            && self.tag.is_none()
            && matches!(self.scalar(), Some("" | "~" | "null" | "Null" | "NULL"))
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
    let plain = matches!(event, Event::Scalar(_, ScalarStyle::Plain, ..));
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
        plain,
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
pub(crate) fn line_start(text: &str, line: usize) -> usize {
    if line == 0 {
        return 0;
    }
    text.match_indices('\n')
        .nth(line - 1)
        .map_or(text.len(), |(at, _)| at + 1)
}

/// The 0-based line of the byte `at`.
pub(crate) fn line_of(text: &str, at: usize) -> usize {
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
pub(crate) fn flow_style(text: &str, node: &Node) -> bool {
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
pub(crate) fn first_line(text: &str, node: &Node) -> usize {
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

/// The edit taking item `index` out of `sequence` (`_drop_item_edit`): its lines in a block
/// list (from its `-`), its text and ONE separating comma in a flow list.
pub(crate) fn drop_item_edit(text: &str, sequence: &Node, index: usize) -> Option<Edit> {
    let Yaml::Seq(items) = &sequence.yaml else {
        return None;
    };
    let item = items.get(index)?;
    let start = |node: &Node| node.tag_at.unwrap_or(node.start);
    if !flow_style(text, sequence) {
        let stop = match items.get(index + 1) {
            Some(next) => first_line(text, next),
            None => pair_stop_line(text, item, item),
        };
        return Some((
            line_start(text, dash_line(text, item)),
            line_start(text, stop),
            String::new(),
        ));
    }
    Some(if index > 0 {
        (items[index - 1].end, item.end, String::new())
    } else if items.len() > 1 {
        (start(item), start(&items[1]), String::new())
    } else {
        (start(item), item.end, String::new())
    })
}

/// The 0-based line of a block list item's `-` (`_dash_line`): the item's own line, or the line
/// above when the `-` stands alone there.
pub(crate) fn dash_line(text: &str, item: &Node) -> usize {
    let line = first_line(text, item);
    let lines: Vec<&str> = text.lines().collect();
    let own = lines
        .get(line)
        .is_some_and(|own| own.trim_start().starts_with('-'));
    if line > 0 && !own && lines.get(line - 1).is_some_and(|above| above.trim() == "-") {
        line - 1
    } else {
        line
    }
}

/// The byte past a node's own content: an empty scalar written as a tag alone (`!ref:card`) ends
/// with its tag — the parser's span of it runs on to the next token.
fn content_end(node: &Node) -> usize {
    match (&node.yaml, node.tag_at, &node.tag) {
        (Yaml::Scalar(held), Some(at), Some(tag)) if held.is_empty() => at + tag.len(),
        _ => node.end,
    }
}

/// The 0-based line of the last character a value's own content occupies (`_last_content_line`):
/// a block collection's last child, a scalar's or a flow collection's own last line.
pub(crate) fn last_content_line(text: &str, node: &Node) -> usize {
    let mut node = node;
    loop {
        match &node.yaml {
            Yaml::Map(pairs) if !flow_style(text, node) && !pairs.is_empty() => {
                node = &pairs[pairs.len() - 1].1;
            }
            Yaml::Seq(members) if !flow_style(text, node) && !members.is_empty() => {
                node = &members[members.len() - 1];
            }
            _ => break,
        }
    }
    let end = content_end(node);
    let line = line_of(text, end);
    if line > 0 && end == line_start(text, line) {
        line - 1
    } else {
        line
    }
}

/// Where the 0-based line after `line` starts (`_after_line`).
fn after_line(text: &str, line: usize) -> usize {
    line_start(text, line + 1)
}

/// The line end a text inserted at `at` needs first (`_lead`).
fn lead(text: &str, at: usize) -> &'static str {
    if at == 0 || text.as_bytes()[at - 1] == b'\n' {
        ""
    } else {
        "\n"
    }
}

/// Whether `spelled` is a tag alone (`_BARE_TAG`: `!ref:card`).
fn bare_tag(spelled: &str) -> bool {
    spelled.starts_with('!')
        && !spelled
            .chars()
            .any(|ch| ch.is_whitespace() || matches!(ch, '{' | '}' | '[' | ']' | ','))
}

/// `" "` when `spelled` is a bare tag and the text at `at` ends or separates a flow collection
/// (`_gap`): `{thing: !ref:card}` would read the tag `!ref:card}`.
fn gap(text: &str, spelled: &str, at: usize) -> &'static str {
    if bare_tag(spelled) && matches!(text.as_bytes().get(at), Some(b',' | b']' | b'}')) {
        " "
    } else {
        ""
    }
}

/// `line:col` (1-based) where a node starts, at its tag when it has one.
fn place(text: &str, node: &Node) -> String {
    located("", text, node.tag_at.unwrap_or(node.start))[1..].to_owned()
}

/// The edit replacing what a mapping pair holds by `spelled` (`replace_value_edit`): an empty
/// value gets it after the colon, a one-line value is replaced in place, a block value through
/// its last line of content.
pub(crate) fn replace_value_edit(text: &str, key: &Node, value: &Node, spelled: &str) -> Edit {
    let start = value.tag_at.unwrap_or(value.start);
    if value.tag.is_none() && value.scalar() == Some("") && value.start == value.end {
        let colon = text[key.end..].find(':').map_or(key.end, |at| key.end + at);
        return (
            colon + 1,
            colon + 1,
            format!(" {spelled}{}", gap(text, spelled, colon + 1)),
        );
    }
    let end = content_end(value);
    if line_of(text, start) == line_of(text, end) {
        return (start, end, format!("{spelled}{}", gap(text, spelled, end)));
    }
    let stop = line_start(text, last_content_line(text, value) + 1);
    (key.end, stop, format!(": {spelled}\n"))
}

/// The edit adding `key: spelled` as the LAST pair of `mapping` (`append_pair_edit`): inside the
/// braces of a one-line flow mapping, else on a line of its own after the last pair's content.
pub(crate) fn append_pair_edit(
    text: &str,
    mapping: &Node,
    key: &str,
    spelled: &str,
) -> Result<Edit, String> {
    let pairs = mapping.pairs().unwrap_or_default();
    if flow_style(text, mapping) {
        let at = format!("{}:{}", line_of(text, mapping.start) + 1, mapping.col);
        if line_of(text, mapping.start) != line_of(text, mapping.end) {
            return Err(format!(
                "the flow mapping at {at} spans several lines — spell it in block form"
            ));
        }
        let close = mapping.end - 1;
        if text.as_bytes()[close] != b'}' {
            return Err(format!("the flow mapping at {at} does not end in '}}'"));
        }
        let insertion = if pairs.is_empty() {
            format!("{key}: {spelled}")
        } else {
            format!(", {key}: {spelled}")
        };
        let space = if bare_tag(spelled) { " " } else { "" };
        return Ok((close, close, format!("{insertion}{space}")));
    }
    let indent = " ".repeat(pairs[0].0.col - 1);
    let at = after_line(text, last_content_line(text, &pairs[pairs.len() - 1].1));
    Ok((
        at,
        at,
        format!("{}{indent}{key}: {spelled}\n", lead(text, at)),
    ))
}

/// The edit inserting `key: spelled` into a marker that does not spell `key`
/// (`_insert_pair_edit`): inside a flow mapping's braces, under a block marker's head line, or as
/// `{key: spelled}` after a bare tag.
fn insert_pair_edit(text: &str, node: &Node, key: &str, spelled: &str) -> Result<Edit, String> {
    match &node.yaml {
        Yaml::Map(_) if flow_style(text, node) => append_pair_edit(text, node, key, spelled),
        Yaml::Map(pairs) if !pairs.is_empty() => {
            let (first_key, first_value) = &pairs[0];
            let indent = " ".repeat(first_key.col - 1);
            let line = if first_line(text, first_key) > first_line(text, node) {
                first_line(text, first_key)
            } else {
                pair_stop_line(text, first_key, first_value)
            };
            let at = line_start(text, line);
            Ok((at, at, format!("{indent}{key}: {spelled}\n")))
        }
        Yaml::Scalar(held) if node.tag.is_some() && held.is_empty() => {
            let at = content_end(node);
            let space = if bare_tag(spelled) { " " } else { "" };
            Ok((at, at, format!(" {{{key}: {spelled}{space}}}")))
        }
        _ => {
            let kind = match node.yaml {
                Yaml::Scalar(_) => "ScalarNode",
                Yaml::Seq(_) => "SequenceNode",
                Yaml::Map(_) => "MappingNode",
            };
            Err(format!(
                "the node at {} is a {kind}, not a marker mapping",
                place(text, node)
            ))
        }
    }
}

/// The edit setting `key: spelled` on the marker `marker` (`set_marker_edit`): what the key
/// holds is replaced, a key the marker does not spell is inserted.
pub(crate) fn set_marker_edit(
    text: &str,
    marker: &Node,
    key: &str,
    spelled: &str,
) -> Result<Edit, String> {
    match pair(marker, key) {
        Some((name, held)) => Ok(replace_value_edit(text, name, held, spelled)),
        None => insert_pair_edit(text, marker, key, spelled),
    }
}

/// The edits setting `entry: spelled` in the mapping the marker holds under `mapping_key` (a
/// root's `delivered:`, `set_entry_edits`): replaced when spelled, else appended; a mapping the
/// marker does not spell yet is added as its last pair, in the marker's own form.
pub(crate) fn set_entry_edits(
    text: &str,
    marker: &Node,
    mapping_key: &str,
    entry: &str,
    spelled: &str,
) -> Result<Vec<Edit>, String> {
    if let Yaml::Map(pairs) = &marker.yaml {
        if let Some((key, value)) = pair(marker, mapping_key) {
            if let Yaml::Map(entries) = &value.yaml {
                if let Some((name, held)) = pair(value, entry) {
                    return Ok(vec![replace_value_edit(text, name, held, spelled)]);
                }
                if flow_style(text, value) || !entries.is_empty() {
                    return Ok(vec![append_pair_edit(text, value, entry, spelled)?]);
                }
            }
            if value.tag.is_none() && value.scalar() == Some("") && value.start == value.end {
                if flow_style(text, marker) {
                    return Ok(vec![replace_value_edit(
                        text,
                        key,
                        value,
                        &format!("{{{entry}: {spelled}}}"),
                    )]);
                }
                let at = after_line(text, first_line(text, key));
                let indent = " ".repeat(key.col + 1);
                return Ok(vec![(at, at, format!("{indent}{entry}: {spelled}\n"))]);
            }
            let kind = match value.yaml {
                Yaml::Scalar(_) => "ScalarNode",
                Yaml::Seq(_) => "SequenceNode",
                Yaml::Map(_) => "MappingNode",
            };
            return Err(format!(
                "{}: {mapping_key} holds a {kind} — it must be a mapping to take '{entry}'",
                place(text, marker)
            ));
        }
        if !flow_style(text, marker) && !pairs.is_empty() {
            let indent = " ".repeat(pairs[0].0.col - 1);
            let at = after_line(text, last_content_line(text, &pairs[pairs.len() - 1].1));
            return Ok(vec![(
                at,
                at,
                format!(
                    "{}{indent}{mapping_key}:\n{indent}  {entry}: {spelled}\n",
                    lead(text, at)
                ),
            )]);
        }
    }
    let space = if bare_tag(spelled) { " " } else { "" };
    Ok(vec![insert_pair_edit(
        text,
        marker,
        mapping_key,
        &format!("{{{entry}: {spelled}{space}}}"),
    )?])
}

/// The edit taking the pair `key` out of `mapping` (`cut_pair_edit`): in block form its key line
/// through the last line of its value's content, in a one-line flow mapping its text and one
/// separating comma.
pub(crate) fn cut_pair_edit(text: &str, mapping: &Node, key: &str) -> Option<Edit> {
    if flow_style(text, mapping) {
        return drop_pair_edit(text, mapping, key);
    }
    let (name, value) = pair(mapping, key)?;
    Some((
        line_start(text, first_line(text, name)),
        after_line(text, last_content_line(text, value)),
        String::new(),
    ))
}

/// The edit taking `entry` out of the mapping the marker holds under `mapping_key`
/// (`cut_entry_edit`): the whole pair when `entry` was its only entry.
pub(crate) fn cut_entry_edit(
    text: &str,
    marker: &Node,
    mapping_key: &str,
    entry: &str,
) -> Result<Edit, String> {
    let refused = || {
        format!(
            "{}: the marker spells no {mapping_key}.{entry}",
            place(text, marker)
        )
    };
    let (_, held) = pair(marker, mapping_key).ok_or_else(refused)?;
    let entries = held.pairs().ok_or_else(refused)?;
    pair(held, entry).ok_or_else(refused)?;
    if entries.len() == 1 {
        return cut_pair_edit(text, marker, mapping_key).ok_or_else(refused);
    }
    cut_pair_edit(text, held, entry).ok_or_else(refused)
}

/// The 0-based line a new top-level key goes on to stand directly ABOVE the top-level key `key`
/// (`top_key_line`): above the comment lines at the left edge directly over it, unless it is the
/// first key. `last`: above the LAST of several `key` (`include:` may be written more than
/// once, each pasted where it stands).
pub(crate) fn top_key_line(text: &str, root: &Node, key: &str, last: bool) -> Option<usize> {
    let pairs = root.pairs()?;
    let mut places = pairs
        .iter()
        .enumerate()
        .filter(|(_, (name, _))| name.scalar() == Some(key))
        .map(|(at, _)| at);
    let found = if last {
        places.next_back()?
    } else {
        places.next()?
    };
    let mut line = first_line(text, &pairs[found].0);
    if found == 0 {
        return Some(line);
    }
    let lines: Vec<&str> = text.lines().collect();
    while line > 0
        && lines
            .get(line - 1)
            .is_some_and(|above| above.starts_with('#'))
    {
        line -= 1;
    }
    Some(line)
}

/// `block` with up to `by` leading spaces taken off every line (`dedent`): a line indented less
/// loses what it has, so the rest keep their relative indentation.
fn dedent(block: &str, by: usize) -> String {
    block
        .split_inclusive('\n')
        .map(|line| {
            let spaces = line.len() - line.trim_start_matches(' ').len();
            &line[spaces.min(by)..]
        })
        .collect()
}

/// The edits moving what `mapping` holds under `slot` — a card written inside another card's
/// slot — out to a top-level key `new_key` inserted at the 0-based line `above`
/// (`hoist_edits`): its text kept whole, the lines after its first dedented by the slot's column.
/// The slot then reads `!ref:<new_key>` (`keep_slot`) or is taken out.
pub(crate) fn hoist_edits(
    text: &str,
    mapping: &Node,
    slot: &str,
    new_key: &str,
    above: usize,
    keep_slot: bool,
) -> Option<Vec<Edit>> {
    let (key, value) = pair(mapping, slot)?;
    let start = value.tag_at.unwrap_or(value.start);
    let stop = if line_of(text, start) == line_of(text, content_end(value)) {
        content_end(value)
    } else {
        let stop = after_line(text, last_content_line(text, value));
        if text[..stop].ends_with('\n') {
            stop - 1
        } else {
            stop
        }
    };
    let moved = match text[start..stop].split_once('\n') {
        Some((first, rest)) => format!("{new_key}: {first}\n{}\n", dedent(rest, key.col - 1)),
        None => format!("{new_key}: {}\n", &text[start..stop]),
    };
    let at = line_start(text, above);
    let mut edits = vec![(at, at, moved)];
    if keep_slot {
        edits.push(replace_value_edit(
            text,
            key,
            value,
            &format!("!ref:{new_key}"),
        ));
    } else {
        edits.push(cut_pair_edit(text, mapping, slot)?);
    }
    Some(edits)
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

/// One-line YAML for a text (`spell`, PyYAML's choice of style): bare when it reads back as the
/// same text, else single-quoted, else double-quoted with PyYAML's escapes. `flow` is a text
/// inside a flow collection, where `,[]{}` and `:` / `?` anywhere refuse the bare style. A text
/// with a line break is written double-quoted on one line.
pub(crate) fn spell_text(text: &str, flow: bool) -> String {
    let analysis = analyze(text);
    let bare = if flow {
        analysis.flow_plain
    } else {
        analysis.block_plain
    };
    if bare && !resolves_implicitly(text) {
        return text.to_owned();
    }
    if analysis.single_quoted {
        return format!("'{}'", text.replace('\'', "''"));
    }
    double_quoted(text)
}

/// What a text allows (PyYAML's `analyze_scalar`).
struct Analysis {
    flow_plain: bool,
    block_plain: bool,
    single_quoted: bool,
}

fn is_break(ch: char) -> bool {
    matches!(ch, '\n' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn is_blank(ch: Option<char>) -> bool {
    ch.map_or(true, |ch| {
        matches!(ch, '\0' | ' ' | '\t' | '\r') || is_break(ch)
    })
}

fn analyze(text: &str) -> Analysis {
    if text.is_empty() {
        return Analysis {
            flow_plain: false,
            block_plain: true,
            single_quoted: true,
        };
    }
    let chars: Vec<char> = text.chars().collect();
    let last = chars.len() - 1;
    let (mut flow_indicators, mut block_indicators) = (false, false);
    if text.starts_with("---") || text.starts_with("...") {
        (flow_indicators, block_indicators) = (true, true);
    }
    let (mut line_breaks, mut special) = (false, false);
    let (mut leading, mut trailing, mut break_space, mut space_break) =
        (false, false, false, false);
    let (mut previous_space, mut previous_break) = (false, false);
    let mut preceded_by_blank = true;
    for (index, &ch) in chars.iter().enumerate() {
        let followed_by_blank = is_blank(chars.get(index + 1).copied());
        if index == 0 {
            if "#,[]{}&*!|>'\"%@`".contains(ch) {
                (flow_indicators, block_indicators) = (true, true);
            }
            if ch == '?' || ch == ':' {
                flow_indicators = true;
                block_indicators |= followed_by_blank;
            }
            if ch == '-' && followed_by_blank {
                (flow_indicators, block_indicators) = (true, true);
            }
        } else {
            if ",?[]{}".contains(ch) {
                flow_indicators = true;
            }
            if ch == ':' {
                flow_indicators = true;
                block_indicators |= followed_by_blank;
            }
            if ch == '#' && preceded_by_blank {
                (flow_indicators, block_indicators) = (true, true);
            }
        }
        line_breaks |= is_break(ch);
        special |= !(ch == '\n' || (' '..='~').contains(&ch));
        if ch == ' ' {
            leading |= index == 0;
            trailing |= index == last;
            break_space |= previous_break;
            (previous_space, previous_break) = (true, false);
        } else if is_break(ch) {
            leading |= index == 0;
            trailing |= index == last;
            space_break |= previous_space;
            (previous_space, previous_break) = (false, true);
        } else {
            (previous_space, previous_break) = (false, false);
        }
        preceded_by_blank = is_blank(Some(ch));
    }
    let plain = !(leading || trailing || break_space || space_break || special || line_breaks);
    Analysis {
        flow_plain: plain && !flow_indicators,
        block_plain: plain && !block_indicators,
        single_quoted: !(break_space || space_break || special || line_breaks),
    }
}

/// `text` double-quoted with PyYAML's escapes (`write_double_quoted`, unicode not allowed).
fn double_quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for ch in text.chars() {
        let escaped = match ch {
            '\0' => "0",
            '\u{7}' => "a",
            '\u{8}' => "b",
            '\t' => "t",
            '\n' => "n",
            '\u{b}' => "v",
            '\u{c}' => "f",
            '\r' => "r",
            '\u{1b}' => "e",
            '"' => "\"",
            '\\' => "\\",
            '\u{85}' => "N",
            '\u{a0}' => "_",
            '\u{2028}' => "L",
            '\u{2029}' => "P",
            ' '..='~' => {
                out.push(ch);
                continue;
            }
            _ => {
                let code = u32::from(ch);
                out.push_str(&match code {
                    0..=0xFF => format!("\\x{code:02X}"),
                    0x100..=0xFFFF => format!("\\u{code:04X}"),
                    _ => format!("\\U{code:08X}"),
                });
                continue;
            }
        };
        out.push('\\');
        out.push_str(escaped);
    }
    out.push('"');
    out
}

/// Whether a bare `text` reads back as something else than a text — a bool, a number, null, a
/// date, `<<` or `=` (PyYAML's implicit resolvers).
fn resolves_implicitly(text: &str) -> bool {
    matches!(
        text,
        "" | "~"
            | "null"
            | "Null"
            | "NULL"
            | "<<"
            | "="
            | "yes"
            | "Yes"
            | "YES"
            | "no"
            | "No"
            | "NO"
            | "true"
            | "True"
            | "TRUE"
            | "false"
            | "False"
            | "FALSE"
            | "on"
            | "On"
            | "ON"
            | "off"
            | "Off"
            | "OFF"
    ) || is_int(text.as_bytes())
        || is_float(text.as_bytes())
        || is_timestamp(text.as_bytes())
}

/// The index after the run of bytes from `at` that `allowed` takes.
fn run(bytes: &[u8], at: usize, allowed: fn(u8) -> bool) -> usize {
    at + bytes[at.min(bytes.len())..]
        .iter()
        .take_while(|&&byte| allowed(byte))
        .count()
}

fn digit(byte: u8) -> bool {
    byte.is_ascii_digit()
}

fn digit_or_underscore(byte: u8) -> bool {
    byte.is_ascii_digit() || byte == b'_'
}

/// `[-+]?` skipped.
fn unsigned(bytes: &[u8]) -> &[u8] {
    match bytes.first() {
        Some(b'-' | b'+') => &bytes[1..],
        _ => bytes,
    }
}

/// The index after `(?::[0-5]?[0-9])+` from `at`, or `None` when no group is there.
fn sexagesimal(bytes: &[u8], mut at: usize) -> Option<usize> {
    let start = at;
    while bytes.get(at) == Some(&b':') {
        match (bytes.get(at + 1), bytes.get(at + 2)) {
            (Some(b'0'..=b'5'), Some(second)) if second.is_ascii_digit() => at += 3,
            (Some(first), _) if first.is_ascii_digit() => at += 2,
            _ => break,
        }
    }
    (at > start).then_some(at)
}

fn is_int(bytes: &[u8]) -> bool {
    let body = unsigned(bytes);
    let all = |from: usize, allowed: fn(u8) -> bool| {
        body.len() > from && body[from..].iter().all(|&byte| allowed(byte))
    };
    match body {
        [b'0', b'b', ..] => all(2, |byte| matches!(byte, b'0' | b'1' | b'_')),
        [b'0', b'x', ..] => all(2, |byte| byte.is_ascii_hexdigit() || byte == b'_'),
        [b'0'] => true,
        [b'0', ..] => all(1, |byte| matches!(byte, b'0'..=b'7' | b'_')),
        [b'1'..=b'9', ..] => {
            let head = run(body, 1, digit_or_underscore);
            head == body.len() || sexagesimal(body, head) == Some(body.len())
        }
        _ => false,
    }
}

/// The index after `[eE][-+][0-9]+` from `at`, or `at` when no exponent is there.
fn exponent(bytes: &[u8], at: usize) -> usize {
    match (bytes.get(at), bytes.get(at + 1)) {
        (Some(b'e' | b'E'), Some(b'-' | b'+')) => {
            let end = run(bytes, at + 2, digit);
            if end > at + 2 {
                end
            } else {
                at
            }
        }
        _ => at,
    }
}

fn is_float(bytes: &[u8]) -> bool {
    if matches!(bytes, b".nan" | b".NaN" | b".NAN") {
        return true;
    }
    if let [b'.', b'0'..=b'9', ..] = bytes {
        let end = run(bytes, 2, digit_or_underscore);
        return exponent(bytes, end) == bytes.len();
    }
    let body = unsigned(bytes);
    if matches!(body, b".inf" | b".Inf" | b".INF") {
        return true;
    }
    if !body.first().is_some_and(u8::is_ascii_digit) {
        return false;
    }
    let head = run(body, 1, digit_or_underscore);
    let point = match body.get(head) {
        Some(b'.') => head,
        Some(b':') => match sexagesimal(body, head) {
            Some(at) if body.get(at) == Some(&b'.') => {
                return run(body, at + 1, digit_or_underscore) == body.len();
            }
            _ => return false,
        },
        _ => return false,
    };
    let end = run(body, point + 1, digit_or_underscore);
    exponent(body, end) == body.len()
}

fn is_timestamp(bytes: &[u8]) -> bool {
    let fixed = |at: usize, count: usize| {
        bytes.len() >= at + count && bytes[at..at + count].iter().all(u8::is_ascii_digit)
    };
    // `[0-9][0-9]?` from `at`: the index after it.
    let one_or_two = |at: usize| -> Option<usize> {
        fixed(at, 1).then(|| if fixed(at + 1, 1) { at + 2 } else { at + 1 })
    };
    if bytes.len() == 10
        && fixed(0, 4)
        && bytes[4] == b'-'
        && fixed(5, 2)
        && bytes[7] == b'-'
        && fixed(8, 2)
    {
        return true;
    }
    let date = || -> Option<usize> {
        if !(fixed(0, 4) && bytes.get(4) == Some(&b'-')) {
            return None;
        }
        let month = one_or_two(5)?;
        (bytes.get(month) == Some(&b'-')).then_some(())?;
        one_or_two(month + 1)
    };
    let Some(mut at) = date() else {
        return false;
    };
    match bytes.get(at) {
        Some(b'T' | b't') => at += 1,
        Some(b' ' | b'\t') => at = run(bytes, at, |byte| byte == b' ' || byte == b'\t'),
        _ => return false,
    }
    let Some(hour) = one_or_two(at) else {
        return false;
    };
    at = hour;
    for _ in 0..2 {
        if bytes.get(at) != Some(&b':') || !fixed(at + 1, 2) {
            return false;
        }
        at += 3;
    }
    if bytes.get(at) == Some(&b'.') {
        at = run(bytes, at + 1, digit);
    }
    if at == bytes.len() {
        return true;
    }
    at = run(bytes, at, |byte| byte == b' ' || byte == b'\t');
    match bytes.get(at) {
        Some(b'Z') => at + 1 == bytes.len(),
        Some(b'-' | b'+') => {
            let Some(zone) = one_or_two(at + 1) else {
                return false;
            };
            zone == bytes.len()
                || (bytes.get(zone) == Some(&b':') && fixed(zone + 1, 2) && zone + 3 == bytes.len())
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {

    // Python: recordstream/flow/yamltext.py::spell — PyYAML's own dump decides; each pair is what
    // it answered, alone (block) and as a member of a list (flow).
    #[test]
    fn a_text_is_spelled_bare_when_it_reads_back_as_itself() {
        for (text, spelled) in [
            ("other", "other"),
            ("1.0", "'1.0'"),
            ("1", "'1'"),
            ("yes", "'yes'"),
            ("No", "'No'"),
            ("on", "'on'"),
            ("null", "'null'"),
            ("~", "'~'"),
            ("", "''"),
            ("a b", "a b"),
            (" a", "' a'"),
            ("a ", "'a '"),
            ("$DATA_ROOT/x", "$DATA_ROOT/x"),
            ("a: b", "'a: b'"),
            ("a:b", "a:b"),
            ("a #b", "'a #b'"),
            ("a#b", "a#b"),
            ("#a", "'#a'"),
            ("-a", "-a"),
            ("- a", "'- a'"),
            ("?a", "?a"),
            ("? a", "'? a'"),
            ("[x]", "'[x]'"),
            ("x,y", "x,y"),
            ("{x}", "'{x}'"),
            ("x}", "x}"),
            ("'q'", "'''q'''"),
            ("\"q\"", "'\"q\"'"),
            ("it's", "it's"),
            ("é", "\"\\xE9\""),
            ("tab\tin", "\"tab\\tin\""),
            ("---", "'---'"),
            ("...x", "'...x'"),
            ("a...", "a..."),
            ("@x", "'@x'"),
            ("!x", "'!x'"),
            ("2026-12-05", "'2026-12-05'"),
            ("0x1F", "'0x1F'"),
            ("1e3", "1e3"),
            ("1_000", "'1_000'"),
            (".inf", "'.inf'"),
            (".nan", "'.nan'"),
            ("<<", "'<<'"),
            ("=", "'='"),
            ("List[str]", "List[str]"),
            ("y", "y"),
            ("true", "'true'"),
            ("-1", "'-1'"),
            ("+1", "'+1'"),
            ("0o7", "0o7"),
            ("1:20", "'1:20'"),
            ("x:", "'x:'"),
            ("x?", "x?"),
            ("\\x", "\\x"),
            ("☃", "\"\\u2603\""),
            ("ab", "\"a\\Nb\""),
            ("\u{7}", "\"\\a\""),
        ] {
            assert_eq!(super::spell_text(text, false), spelled, "{text:?}");
        }
        for (text, spelled) in [
            ("x,y", "'x,y'"),
            ("x}", "'x}'"),
            ("a:b", "'a:b'"),
            ("x?", "'x?'"),
            ("?a", "'?a'"),
            ("-a", "-a"),
            ("a#b", "a#b"),
            ("a b", "a b"),
            ("a:", "'a:'"),
            ("1e3", "1e3"),
            ("it's", "it's"),
            ("x]", "'x]'"),
            ("List[str]", "'List[str]'"),
            ("str", "str"),
        ] {
            assert_eq!(
                super::spell_text(text, true),
                spelled,
                "{text:?} in a flow collection"
            );
        }
    }

    // A line break is written double-quoted on one line, where PyYAML folds it over lines.
    #[test]
    fn a_text_with_a_line_break_stays_on_one_line() {
        assert_eq!(super::spell_text("line\nbreak", false), "\"line\\nbreak\"");
    }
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
