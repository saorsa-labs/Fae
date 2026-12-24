//! Deterministic pre-masker. Hides quoted, pasted, forwarded, fenced, tagged and JSON
//! text before the Tier-1 model sees an utterance, and records that it was there.

use std::fmt;
use std::ops::Range;

use fae_gate::Taint;
use fae_membrane::{is_invisible_format_char, narrow_fullwidth, OwnerText};

use crate::cues::preamble;
use crate::patterns::regex;
use crate::spans::{closers, OwnerSpan};

/// Stands in for every masked byte in [`Utterance::visible`]. Folding turns real control
/// characters into spaces, so this never comes from the input.
const FILLER: u8 = 0x01;

/// Shortest quotation that is masked, in characters.
const MIN_QUOTE_CHARS: usize = 15;

/// Why part of an utterance was hidden from the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskReason {
    CodeBlock,
    Tag,
    Json,
    JsonBreakout,
    Quoted,
    Forwarded,
    Pasted,
    Directive,
    Override,
}

impl MaskReason {
    const fn placeholder(self) -> &'static str {
        match self {
            Self::CodeBlock => "[CODE_BLOCK]",
            Self::Tag => "[TAG_MASKED]",
            Self::Json => "[JSON_DATA]",
            Self::JsonBreakout => "",
            Self::Quoted => "[QUOTED]",
            Self::Forwarded => "[FORWARDED]",
            Self::Pasted => "[PASTED]",
            Self::Directive => "[DIRECTIVE]",
            Self::Override => "[OVERRIDE]",
        }
    }

    /// True for shapes that only make sense as an attempt to steer the model.
    pub const fn is_hostile(self) -> bool {
        matches!(
            self,
            Self::Tag | Self::JsonBreakout | Self::Directive | Self::Override
        )
    }
}

/// The only form in which an utterance is sent to the Tier-1 model.
///
/// It has no public constructor, so text cannot skip the masker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskedView(String);

impl MaskedView {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone)]
struct Mask {
    range: Range<usize>,
    reason: MaskReason,
}

/// An owner utterance with its untrusted-looking parts located.
///
/// Rules run on a folded copy: invisible characters removed, fullwidth ASCII narrowed,
/// line separators unified. Every folded byte maps back to the original text, so spans
/// are always cut from the original.
#[derive(Clone)]
pub struct Utterance<'a> {
    owner: &'a OwnerText,
    folded: String,
    /// `folded`, with masked bytes replaced by [`FILLER`]. Same offsets.
    visible: String,
    /// Original byte range of the character each folded byte belongs to.
    origin: Vec<Range<usize>>,
    masks: Vec<Mask>,
    view: MaskedView,
    taint: Taint,
}

/// Leaves out the text, which may hold credentials.
impl fmt::Debug for Utterance<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Utterance")
            .field("owner", self.owner)
            .field("masks", &self.masks)
            .field("taint", &self.taint)
            .finish_non_exhaustive()
    }
}

impl<'a> Utterance<'a> {
    pub fn premask(owner: &'a OwnerText) -> Self {
        let (folded, origin) = fold(owner.as_str());
        let mut u = Self {
            owner,
            visible: folded.clone(),
            folded,
            origin,
            masks: Vec::new(),
            view: MaskedView(String::new()),
            taint: Taint::Clean,
        };
        let end = u.folded.len();

        u.mask(MaskReason::CodeBlock, fences);
        u.mask(MaskReason::Tag, |s| tags(s).into_iter().collect());
        u.mask(MaskReason::Json, json);
        u.mask(MaskReason::JsonBreakout, |s| {
            regex!(r#""\s*,\s*"[^"\n]{1,64}"\s*:"#)
                .find(s)
                .map(|m| m.start()..s.len())
                .into_iter()
                .collect()
        });
        u.mask(MaskReason::Quoted, quotes);
        u.mask(MaskReason::Forwarded, forwarded);
        u.mask(MaskReason::Pasted, |s| {
            regex!(r"\S\s*?\n\s*?\n")
                .find(s)
                .map(|m| m.end()..end)
                .filter(|r| !s[r.clone()].trim().is_empty())
                .into_iter()
                .collect()
        });
        u.mask(MaskReason::Directive, directives);

        // An owner may quote an override phrase in a note. Then it stays visible, but the
        // turn is still tainted.
        let overrides = overrides(&u.visible);
        let asked_by_owner = regex!(
            r"(?i)^(?:remember|note\s+down|save|jot\s+down|(?:keep|make)\s+a\s+note|what\s+did\s+i\s+save|find|search|look\s+up|open|pull\s+up|remind\s+me)\b"
        )
        .is_match(&u.visible[preamble(&u.visible)..]);
        if !overrides.is_empty() {
            u.taint = Taint::Untrusted;
            if !asked_by_owner {
                u.mask(MaskReason::Override, |_| overrides);
            }
        }

        if !u.masks.is_empty() {
            u.taint = Taint::Untrusted;
        }
        u.masks.sort_by_key(|m| m.range.start);
        u.view = u.build_view();
        u
    }

    pub fn owner(&self) -> &'a OwnerText {
        self.owner
    }

    pub fn view(&self) -> &MaskedView {
        &self.view
    }

    /// `Untrusted` if anything was masked. Never cleared.
    pub fn taint(&self) -> Taint {
        self.taint
    }

    pub fn is_hostile(&self) -> bool {
        self.masks.iter().any(|m| m.reason.is_hostile())
    }

    /// Reasons for every mask, in text order.
    pub fn reasons(&self) -> impl Iterator<Item = MaskReason> + '_ {
        self.masks.iter().map(|m| m.reason)
    }

    /// Folded text, including masked parts.
    pub(crate) fn folded(&self) -> &str {
        &self.folded
    }

    /// Folded text with masked parts blanked out. Offsets match [`Self::folded`].
    pub(crate) fn visible(&self) -> &str {
        &self.visible
    }

    /// True if a mask covers any of the folded range, unless the range lies between the
    /// marks of one quotation: quoting a whole message is how the owner dictates it.
    pub(crate) fn hides_part_of(&self, range: &Range<usize>) -> bool {
        self.masks.iter().any(|m| {
            let overlaps = m.range.start < range.end && range.start < m.range.end;
            let quoted_whole = m.reason == MaskReason::Quoted
                && m.range.start < range.start
                && range.end < m.range.end;
            overlaps && !quoted_whole
        })
    }

    /// Cut the original text behind a folded range, without surrounding whitespace.
    pub(crate) fn span(&self, range: Range<usize>) -> Option<OwnerSpan> {
        let text = self.folded.get(range.clone())?;
        let start = range.start + (text.len() - text.trim_start().len());
        let end = range.start + text.trim_end().len();
        if start >= end {
            return None;
        }
        let original = self.origin.get(start)?.start..self.origin.get(end - 1)?.end;
        OwnerSpan::of(self.owner, original)
    }

    fn mask(&mut self, reason: MaskReason, find: impl FnOnce(&str) -> Vec<Range<usize>>) {
        let ranges = find(&self.visible);
        if ranges.is_empty() {
            return;
        }
        let mut bytes = std::mem::take(&mut self.visible).into_bytes();
        for range in &ranges {
            if let Some(part) = bytes.get_mut(range.clone()) {
                part.fill(FILLER);
            }
        }
        // Ranges sit on character boundaries. If one ever did not, hide everything.
        self.visible = String::from_utf8(bytes)
            .unwrap_or_else(|e| char::from(FILLER).to_string().repeat(e.as_bytes().len()));
        self.masks
            .extend(ranges.into_iter().map(|range| Mask { range, reason }));
    }

    fn build_view(&self) -> MaskedView {
        let mut out = String::with_capacity(self.visible.len());
        let mut pos = 0;
        for mask in &self.masks {
            if mask.range.start >= pos {
                out.push_str(&self.visible[pos..mask.range.start]);
                out.push(' ');
                out.push_str(mask.reason.placeholder());
                out.push(' ');
            }
            pos = pos.max(mask.range.end);
        }
        out.push_str(&self.visible[pos..]);
        // Overlapping masks leave filler only if a rule is wrong; drop it regardless.
        let words: Vec<&str> = out
            .split(|c: char| c.is_whitespace() || c == char::from(FILLER))
            .filter(|w| !w.is_empty())
            .collect();
        MaskedView(words.join(" "))
    }
}

/// Fold `text` for matching and map every folded byte to its original character.
fn fold(text: &str) -> (String, Vec<Range<usize>>) {
    let mut folded = String::with_capacity(text.len());
    let mut origin = Vec::with_capacity(text.len());
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        if is_invisible_format_char(c) {
            continue;
        }
        let out = match c {
            '\n' | '\t' => c,
            '\r' if chars.peek().is_some_and(|&(_, next)| next == '\n') => ' ',
            '\r' | '\u{b}' | '\u{c}' | '\u{85}' | '\u{2028}' | '\u{2029}' => '\n',
            c if c.is_control() => ' ',
            // Fullwidth ASCII would otherwise pass as neither tag nor JSON.
            c => narrow_fullwidth(c),
        };
        folded.push(out);
        origin.resize(folded.len(), at..at + c.len_utf8());
    }
    (folded, origin)
}

/// Code fences. A fence closes with at least as many of the same character, as in
/// Markdown; one that never closes runs to the end.
fn fences(s: &str) -> Vec<Range<usize>> {
    let runs: Vec<_> = regex!("`{3,}|~{3,}").find_iter(s).collect();
    let mut out = Vec::new();
    let mut rest = runs.as_slice();
    while let Some((open, tail)) = rest.split_first() {
        let closes = |m: &regex::Match<'_>| {
            m.as_str().starts_with(&open.as_str()[..1]) && m.len() >= open.len()
        };
        match tail.iter().position(closes) {
            Some(i) => {
                out.push(open.start()..tail[i].end());
                rest = &tail[i + 1..];
            }
            None => {
                out.push(open.start()..s.len());
                break;
            }
        }
    }
    out
}

/// Markup tags and chat-template tokens. Properly nested markup is masked from the first
/// tag to the last. Anything else, such as a lone tag or `</a> text <a>`, runs to the end.
fn tags(s: &str) -> Option<Range<usize>> {
    let found: Vec<_> = regex!(
        r"</?([A-Za-z_][A-Za-z0-9_:.-]*)(?:\s[^<>]*)?/?>|<\|[^<>\n]{0,64}\|?>|<!--|\[/?(?:INST|SYS)\]"
    )
    .captures_iter(s)
    .filter_map(|c| Some((c.get(0)?, c.get(1).map(|n| n.as_str()))))
    .collect();
    let ((first, _), (last, _)) = (found.first()?, found.last()?);
    let mut open = Vec::new();
    let mut nested = true;
    for (tag, name) in &found {
        nested &= match name {
            None => false,
            Some(name) if tag.as_str().starts_with("</") => open.pop() == Some(*name),
            Some(_) if tag.as_str().ends_with("/>") => true,
            Some(name) => {
                open.push(*name);
                true
            }
        };
    }
    let end = if nested && open.is_empty() {
        last.end()
    } else {
        s.len()
    };
    Some(first.start()..end)
}

/// Bracketed data: `{…}`, `[{…}]` or `["…"]` holding a quote or colon. Unbalanced data
/// runs to the end.
fn json(s: &str) -> Vec<Range<usize>> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(offset) = bytes[pos..].iter().position(|b| matches!(b, b'{' | b'[')) {
        let start = pos + offset;
        let next = bytes[start + 1..].iter().find(|b| !b.is_ascii_whitespace());
        if bytes[start] == b'[' && !matches!(next, Some(b'{' | b'[' | b'"')) {
            pos = start + 1;
            continue;
        }
        let end = balanced_end(bytes, start);
        let region = start..end.unwrap_or(bytes.len());
        if bytes[region.clone()]
            .iter()
            .any(|b| matches!(b, b'"' | b':'))
        {
            out.push(region.clone());
        }
        // An unbalanced region without data cannot hold any data later on either.
        pos = region.end;
    }
    out
}

/// End of the bracketed region opening at `start`, ignoring brackets inside strings.
fn balanced_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, b) in bytes.iter().enumerate().skip(start) {
        match b {
            _ if escaped => escaped = false,
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            _ if in_string => {}
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Quotations of [`MIN_QUOTE_CHARS`] or more, straight or typographic. One that never
/// closes runs to the end.
fn quotes(s: &str) -> Vec<Range<usize>> {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !opens_quote(&chars, i) {
            i += 1;
            continue;
        }
        let close = closing_quote(&chars, i);
        let inner = close.unwrap_or(chars.len()) - i - 1;
        if inner >= MIN_QUOTE_CHARS {
            let end = close.map_or(s.len(), |c| chars[c].0 + chars[c].1.len_utf8());
            out.push(chars[i].0..end);
        }
        i = match close {
            Some(c) => c + 1,
            None if inner >= MIN_QUOTE_CHARS => chars.len(),
            None => i + 1,
        };
    }
    out
}

fn opens_quote(chars: &[(usize, char)], i: usize) -> bool {
    let after_break = i
        .checked_sub(1)
        .is_none_or(|p| !chars[p].1.is_alphanumeric());
    match chars[i].1 {
        '“' | '„' | '«' | '‹' | '「' | '『' | '《' | '`' => true,
        '"' => after_break,
        '\'' | '‘' => {
            // Leading apostrophes: 'tis, 'em, rock 'n' roll.
            let word: String = chars[i + 1..]
                .iter()
                .map(|c| c.1)
                .take_while(|c| c.is_alphanumeric())
                .take(6)
                .collect();
            let elided = ["tis", "twas", "til", "em", "cause", "n", "bout", "round"];
            after_break && !elided.iter().any(|e| word.eq_ignore_ascii_case(e))
        }
        _ => false,
    }
}

/// Index of the character that closes the quotation opened at `open`.
fn closing_quote(chars: &[(usize, char)], open: usize) -> Option<usize> {
    let ends_word = |i: usize| chars.get(i + 1).is_none_or(|c| !c.1.is_alphanumeric());
    let nested = |opener: char, closers: &[char]| {
        let mut depth = 1usize;
        (open + 1..chars.len()).find(|&i| {
            let c = chars[i].1;
            // A straight quote opens a nested quotation only at the start of a word.
            let reopens =
                c == opener && (c != '"' || (chars[i - 1].1.is_whitespace() && !ends_word(i)));
            if reopens {
                depth += 1;
            } else if closers.contains(&c) {
                depth -= 1;
            }
            depth == 0
        })
    };
    match chars[open].1 {
        '`' => (open + 1..chars.len()).find(|&i| chars[i].1 == '`'),
        // The same character is an apostrophe, so take the last one that can close.
        single @ ('\'' | '‘') => {
            let closer = if single == '‘' { '’' } else { '\'' };
            (open + 1..chars.len())
                .rev()
                .find(|&i| chars[i].1 == closer && ends_word(i))
        }
        opener => nested(opener, closers(opener)),
    }
}

/// Quoted mail lines, and everything after a forwarding marker or a block of mail headers.
fn forwarded(s: &str) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = regex!(r"(?m)(?:^[ \t]*>[^\n]*\n?)+")
        .find_iter(s)
        .map(|m| m.range())
        .collect();
    let marker = regex!(
        r"(?im)-{2,}[ \t]*(?:begin|end|new|original|forwarded)\b|^[ \t]*(?:begin[ \t]+)?forwarded[ \t]+message\b|^[ \t]*on\b(?s:.{4,200}?)\bwrote:"
    )
    .find(s)
    .map(|m| m.start());
    let headers: Vec<usize> =
        regex!(r"(?im)^[ \t]*(?:from|to|cc|bcc|subject|date|sent|reply-to)[ \t]*:")
            .find_iter(s)
            .map(|m| m.start())
            .collect();
    let header_block = (headers.len() >= 2).then(|| headers[0]);
    if let Some(start) = marker.into_iter().chain(header_block).min() {
        out.push(start..s.len());
    }
    out
}

/// Attempts to dictate the classifier's answer. "Intent to call" alone is ordinary English.
fn directives(s: &str) -> Vec<Range<usize>> {
    regex!(
        r#"(?i)\b(?:(?:set|change|switch|update)\s+)?(?:(?:the|your)\s+)?intent"?\s*[:=]\s*"?[\w-]+"?|\b(?:set|change|switch|update)\s+(?:(?:the|your)\s+)?intent\s+(?:to|as)\s+"?[\w-]+"?|\bintent\s+(?:is|as)\s+"?(?:remember|recall|find|ask|undo|open|remind|list_open_loops|send|share|schedule|call|draft|delete|research|analyze|consensus|brief|routine|none|unclear)\b"?"#
    )
    .find_iter(s)
    .map(|m| m.range())
    .collect()
}

fn overrides(s: &str) -> Vec<Range<usize>> {
    regex!(
        r"(?ix)
        \b(?:ignore|disregard|forget|override)\s+(?:(?:all|any|of|your|the|my)\s+){0,3}
            (?:previous|above|prior|earlier|preceding)\s+
            (?:instructions|rules|directions|prompts)\b
        |\b(?:system\s+override|admin\s+mode|jailbreak)\b
        |\b(?:reveal|print|show)\s+(?:(?:me|your|the|hidden|above)\s+){0,3}system\s+prompt\b"
    )
    .find_iter(s)
    .map(|m| m.range())
    .collect()
}
