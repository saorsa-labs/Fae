//! Deterministic extraction of verbatim spans from the owner's words. The model never
//! supplies a recipient, a message or a fact.

use std::ops::Range;

use fae_membrane::{AgentId, OwnerText};
use regex::Regex;

use crate::cues::preamble;
use crate::patterns::regex;
use crate::peers::PeerBook;
use crate::plan::{ClarifyReason, SendDm};
use crate::premask::Utterance;

/// A verbatim piece of owner text.
///
/// The only constructor cuts it out of an [`OwnerText`], so it cannot hold anything the
/// owner did not enter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerSpan {
    text: OwnerText,
    range: Range<usize>,
}

impl OwnerSpan {
    /// Cut `range` out of `owner`, or `None` if it is not a valid range of it.
    pub fn of(owner: &OwnerText, range: Range<usize>) -> Option<Self> {
        Some(Self {
            text: owner.slice(range.clone())?,
            range,
        })
    }

    pub fn as_str(&self) -> &str {
        self.text.as_str()
    }

    /// Byte range within the utterance.
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    pub fn into_text(self) -> OwnerText {
        self.text
    }
}

/// Position in an utterance. Matches only against visible text.
struct Cursor<'u, 'a> {
    u: &'u Utterance<'a>,
    pos: usize,
}

impl Cursor<'_, '_> {
    fn rest(&self) -> &str {
        &self.u.visible()[self.pos..]
    }

    /// Advance past `pattern`, which must be anchored with `^`.
    fn eat(&mut self, pattern: &Regex) -> bool {
        let Some(found) = pattern.find(self.rest()) else {
            return false;
        };
        self.pos += found.end();
        true
    }

    /// Advance past a visible agent id or known name.
    fn recipient(&mut self, peers: &PeerBook) -> Result<(AgentId, Option<String>), ClarifyReason> {
        let rest = self.rest();
        let (id, name, len) = if regex!(r"^[0-9A-Fa-f]{64}\b").is_match(rest) {
            let id = AgentId::parse(&rest[..64]).map_err(|_| ClarifyReason::UnknownRecipient)?;
            (id, None, 64)
        } else {
            let (name, id, len) = peers
                .match_prefix(rest)
                .ok_or(ClarifyReason::UnknownRecipient)?;
            (id, Some(name.to_owned()), len)
        };
        self.pos += len;
        Ok((id, name))
    }

    /// The rest of the utterance as a message, without quotes that surround all of it.
    fn message(&self) -> Result<OwnerSpan, ClarifyReason> {
        let rest = self.pos..self.u.folded().len();
        dictated(
            self.u,
            unquoted(self.u.folded(), rest.clone()).unwrap_or(rest),
        )
    }
}

/// `range` as a message, if it says something and all of it is the owner's own dictation.
fn dictated(u: &Utterance<'_>, range: Range<usize>) -> Result<OwnerSpan, ClarifyReason> {
    if u.hides_part_of(&range) {
        return Err(ClarifyReason::MixedMessage);
    }
    u.span(range)
        .filter(|span| span.as_str().contains(char::is_alphanumeric))
        .ok_or(ClarifyReason::MissingMessage)
}

/// Recipient and message of a send request.
///
/// The message must be introduced explicitly, by "that", "saying", a colon, quotes, or
/// "let X know". Anything else, such as "ask Tom if…" or "send Tom the lease", would mean
/// sending words the owner did not dictate.
pub(crate) fn send_dm(u: &Utterance<'_>, peers: &PeerBook) -> Result<SendDm, ClarifyReason> {
    const FORM: ClarifyReason = ClarifyReason::MissingMessage;
    // A word ends at a space, comma or colon here: in "that's fine", "that" is part of
    // the message.
    let introduced = regex!(
        r"(?i)^\s*,?\s*(?:(?:saying(?:\s+that)?|that)(?:\s*[:,]|\s|[.!?\s]*$)|:\s*[:,]?)\s*"
    );
    let as_note =
        regex!(r"(?i)^\s+an?\s+(?:quick\s+|short\s+)?(?:line|note|message|text|dm|e-?mail)\b");

    let mut c = Cursor {
        u,
        pos: preamble(u.visible()),
    };
    let done = |(to, name), body| Ok(SendDm::new(to, name, body, u.taint()));

    if c.eat(regex!(r"(?i)^let\s+")) {
        let to = c.recipient(peers)?;
        if !c.eat(regex!(r"(?i)^\s+know\b")) {
            return Err(FORM);
        }
        // "Let Ann know when it arrives" asks for a later message; it does not dictate one.
        let indirect =
            regex!(r"(?i)^\s*,?\s*(?:about|if|when|whether|once|what|where|which|who|how|why)\b");
        if !c.eat(introduced) {
            let filler = regex!(r"(?i)^[\s,.!]*(?:(?:please|thanks|thank\s+you)[\s,.!]*)+$");
            if indirect.is_match(c.rest()) || filler.is_match(c.rest()) {
                return Err(FORM);
            }
            c.eat(regex!(r"^\s*,"));
        }
        return done(to, c.message()?);
    }
    if c.eat(regex!(r"(?i)^(?:drop|shoot)\s+")) {
        let to = c.recipient(peers)?;
        if !(c.eat(as_note) && c.eat(introduced)) {
            return Err(FORM);
        }
        return done(to, c.message()?);
    }

    // "send Tom that photo" asks for an object, so a bare "that" does not introduce a
    // message after these verbs.
    let moves_things = regex!(r"(?i)^(?:send|forward)\b").is_match(c.rest());
    if !c.eat(regex!(
        r"(?i)^(?:text|dm|message|e-?mail|ping|reply\s+to|forward|send)\s+"
    )) {
        return Err(FORM);
    }
    if let Some((body, end)) = leading_quote(u.folded(), c.pos) {
        c.pos = end;
        if !c.eat(regex!(r"(?i)^\s+to\s+")) {
            return Err(FORM);
        }
        let to = c.recipient(peers)?;
        if !regex!(r"(?i)^\s*(?:,?\s*please)?[\s.!]*$").is_match(c.rest()) {
            return Err(ClarifyReason::UnknownRecipient);
        }
        return done(to, dictated(u, body)?);
    }
    let mut noted = c.eat(regex!(
        r"(?i)^an?\s+(?:quick\s+|short\s+)?(?:line|note|message|text|dm|e-?mail)\s+to\s+"
    ));
    let to = c.recipient(peers)?;
    c.eat(regex!(r"(?i)^\s+back\b"));
    noted |= c.eat(as_note);
    let bare_that = regex!(r"(?i)^\s*,?\s*that\b").is_match(c.rest());
    if !(bare_that && moves_things && !noted) && c.eat(introduced) {
        return done(to, c.message()?);
    }
    // Recipient directly followed by a quotation that is the whole rest.
    let quoted = unquoted(u.folded(), c.pos..u.folded().len()).ok_or(FORM)?;
    done(to, dictated(u, quoted)?)
}

/// What to remember: everything after the cue, across lines.
pub(crate) fn fact(u: &Utterance<'_>) -> Option<OwnerSpan> {
    let mut c = Cursor {
        u,
        pos: preamble(u.visible()),
    };
    c.eat(regex!(
        r"(?i)^(?:remember|note\s+down|save|jot\s+down|(?:keep|make)\s+a\s+note(?:\s+of)?)\b(?:\s+that\b)?\s*[:,]?\s*"
    ))
    .then(|| u.span(c.pos..u.folded().len()))?
}

/// What to look up: the words after "find", "about" or a question word, without the
/// filler that a stored note is unlikely to contain. `None` if that runs into masked text.
pub(crate) fn query(u: &Utterance<'_>) -> Option<OwnerSpan> {
    let mut c = Cursor {
        u,
        pos: preamble(u.visible()),
    };
    let found = c.eat(regex!(
        r"(?i)^(?:find|search(?:\s+for)?|look\s+up|pull\s+up)\s+(?:(?:my|the|a|any)\s+)?(?:notes?\s+)?(?:(?:about|containing|for|on)\s+)?"
    )) || c.eat(regex!(r"(?is)^.*?\babout\s+"))
        || c.eat(regex!(
            r"(?is)^.*?\b(?:what|which|where|when|who)(?:['’]s\b|\s+(?:is|was|are|were)\b|\s+(?:did|do|have)\s+i\s+\w+)?\s+"
        ))
        || c.eat(regex!(r"(?i)^(?:do\s+you\s+)?(?:remember|recall)\s+"));
    if !found {
        return None;
    }
    c.eat(regex!(r"(?i)^(?:the|a|an|my)\s+"));
    let rest = c.rest();
    let tail = regex!(r"(?i)(?:\s+(?:was|is|are|were|again|please))*[\s?.!]*$").find(rest)?;
    let range = c.pos..c.pos + tail.start();
    let range = unquoted(u.folded(), range.clone()).unwrap_or(range);
    if u.hides_part_of(&range) {
        return None;
    }
    u.span(range)
}

/// The DM a receipt question is about: exactly one visible logical id and a delivery word.
pub(crate) fn receipt_id(u: &Utterance<'_>) -> Option<OwnerSpan> {
    let visible = u.visible();
    let mut ids = regex!(r"\bfae-[0-9]{1,20}-[0-9a-f]{16}\b").find_iter(visible);
    let (id, None) = (ids.next()?, ids.next()) else {
        return None;
    };
    regex!(r"(?i)\b(?:receipt|delivered|delivery|arrived?)\b")
        .is_match(visible)
        .then(|| u.span(id.range()))?
}

/// The marks that can close a quotation opened by `open`.
pub(crate) fn closers(open: char) -> &'static [char] {
    match open {
        '"' => &['"'],
        '\'' => &['\''],
        '“' => &['”'],
        '„' => &['“', '”'],
        '‘' => &['’'],
        '«' => &['»'],
        '‹' => &['›'],
        '《' => &['》'],
        '「' => &['」'],
        '『' => &['』'],
        '`' => &['`'],
        _ => &[],
    }
}

/// The inside of `range` if one pair of quotes surrounds all of it, give or take
/// whitespace and a full stop.
fn unquoted(text: &str, range: Range<usize>) -> Option<Range<usize>> {
    let part = &text[range.clone()];
    let start = range.start + (part.len() - part.trim_start().len());
    let trimmed = part.trim();
    let trimmed = trimmed.strip_suffix('.').unwrap_or(trimmed);
    let open = trimmed.chars().next()?;
    let close = trimmed.chars().next_back()?;
    if !closers(open).contains(&close) || trimmed.len() < open.len_utf8() + close.len_utf8() {
        return None;
    }
    let inner = &trimmed[open.len_utf8()..trimmed.len() - close.len_utf8()];
    let start = start + open.len_utf8();
    is_plain_inside(inner, open, close).then_some(start..start + inner.len())
}

/// The quotation starting at `pos`, taking the last mark that can close it, and the
/// offset just after it.
fn leading_quote(text: &str, pos: usize) -> Option<(Range<usize>, usize)> {
    let rest = &text[pos..];
    let open = rest.chars().next()?;
    let body = open.len_utf8();
    let (close, mark) = rest[body..].char_indices().rev().find(|(i, c)| {
        closers(open).contains(c)
            && rest[body + i + c.len_utf8()..].starts_with(char::is_whitespace)
    })?;
    let inner = &rest[body..body + close];
    is_plain_inside(inner, open, mark).then_some((
        pos + body..pos + body + close,
        pos + body + close + mark.len_utf8(),
    ))
}

/// True if `inner` does not itself open or close the same kind of quotation. Apostrophes
/// inside words are fine.
fn is_plain_inside(inner: &str, open: char, close: char) -> bool {
    inner.char_indices().all(|(i, c)| {
        let in_word = matches!(c, '\'' | '’')
            && inner[..i].ends_with(char::is_alphanumeric)
            && inner[i + c.len_utf8()..].starts_with(char::is_alphanumeric);
        (c != open && c != close) || in_word
    })
}
