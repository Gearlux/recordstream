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
    Node {
        yaml,
        tag,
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

#[cfg(test)]
mod tests {
    use super::{compose, pair, set_kwarg};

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
