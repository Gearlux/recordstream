//! A YAML text read as a tree of nodes that know where they are written — the reading
//! `flow/yamltext.py` gets from PyYAML's `compose`, enough for a settings file's lines.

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
        line: span.start.line(),
        col: span.start.col() + 1,
        start,
        end,
    }
}
