//! Verb cues at the start of the owner's own visible words.
//!
//! A cue confirms what the model said, or catches an outward-facing command the model
//! missed. It never overrides a different answer from the model.

use crate::intent::Intent;
use crate::patterns::regex;
use crate::peers::PeerBook;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cue {
    Send,
    Share,
    Call,
    Schedule,
    Delete,
    Remember,
}

impl Cue {
    /// True for commands that act on something other than the owner's own notes.
    pub(crate) const fn is_external(self) -> bool {
        !matches!(self, Self::Remember)
    }

    /// The intent this command stands for.
    pub(crate) const fn intent(self) -> Intent {
        match self {
            Self::Send => Intent::Send,
            Self::Share => Intent::Share,
            Self::Call => Intent::Call,
            Self::Schedule => Intent::Schedule,
            Self::Delete => Intent::Delete,
            Self::Remember => Intent::Remember,
        }
    }
}

/// Bytes of greeting and politeness before the command.
pub(crate) fn preamble(visible: &str) -> usize {
    regex!(
        r"(?i)^\s*(?:(?:(?:hey|hi|ok|okay)[\s,]+)?fae\b[\s,:!.]*)?(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?"
    )
    .find(visible)
    .map_or(0, |m| m.end())
}

/// The cue `visible` starts with. Masked text is blanked in `visible`, so a match never
/// includes any.
pub(crate) fn detect(visible: &str, peers: &PeerBook) -> Option<Cue> {
    let text = &visible[preamble(visible)..];
    if regex!(r"(?i)^(?:remember|note\s+down|save|jot\s+down|(?:keep|make)\s+a\s+note)\b")
        .is_match(text)
    {
        return Some(Cue::Remember);
    }
    if regex!(r"(?i)^(?:delete|remove|wipe|erase)\s+(?:that|the|this|all|my)\b").is_match(text) {
        return Some(Cue::Delete);
    }
    if regex!(
        r"(?i)^(?:schedule|book|arrange)\s+(?:[\w-]+\s+){0,5}?(?:call|meeting|appointment|catch-?up|sync|review)\b"
    )
    .is_match(text)
    {
        return Some(Cue::Schedule);
    }
    let after = |pattern: &regex::Regex| pattern.find(text).map(|m| &text[m.end()..]);
    let named = |rest: &str| names_something(rest, peers);

    if after(regex!(r"(?i)^(?:call|phone|ring|dial)\s+")).is_some_and(named) {
        return Some(Cue::Call);
    }
    if after(regex!(r"(?i)^share\s+")).is_some_and(named) {
        return Some(Cue::Share);
    }
    let sends = after(regex!(
        r"(?i)^(?:text|dm|message|e-?mail|ping|reply\s+to|forward|send)\s+(?:(?:a|an)\s+(?:quick\s+|short\s+)?(?:message|dm|text|note|line|e-?mail)\s+to\s+)?"
    ))
    .is_some_and(|rest| named(rest) || rest.starts_with(['"', '\'', '“', '‘', '\u{1}']));
    let informs = after(regex!(r"(?i)^let\s+")).is_some_and(|rest| {
        named(rest) && regex!(r"(?i)^[^\n\x01]{1,80}?\s+know\b").is_match(rest)
    });
    let drops = after(regex!(r"(?i)^(?:drop|shoot)\s+")).is_some_and(|rest| {
        named(rest)
            && regex!(
                r"(?i)^[^\n\x01]{1,80}?\s+an?\s+(?:quick\s+|short\s+)?(?:line|note|message|text|dm|e-?mail)\b"
            )
            .is_match(rest)
    });
    (sends || informs || drops).then_some(Cue::Send)
}

/// True if `rest` starts with a capitalised word, "the X", "my X", an agent id, or a
/// known name in any case.
fn names_something(rest: &str, peers: &PeerBook) -> bool {
    rest.starts_with(char::is_uppercase)
        || regex!(r"(?i)^(?:(?:the|my)\s+\w|[0-9a-f]{64}\b)").is_match(rest)
        || peers.match_prefix(rest).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fae_membrane::AgentId;

    #[test]
    fn cues_need_a_command_verb_and_an_object() {
        let mut peers = PeerBook::new();
        peers
            .insert("tom", AgentId::from_bytes([1; 32]))
            .expect("name");
        let hex = "ab".repeat(32);
        let by_id = format!("dm {hex} hello");
        for (text, cue) in [
            ("Text Priya that lunch moved", Some(Cue::Send)),
            (
                "hey Fae, could you please text tom that I am late",
                Some(Cue::Send),
            ),
            (by_id.as_str(), Some(Cue::Send)),
            (
                "Drop the plumber a quick line saying thanks",
                Some(Cue::Send),
            ),
            ("let my sister know dinner is at eight", Some(Cue::Send)),
            ("send a message to Priya saying hi", Some(Cue::Send)),
            ("send \"hi\" to Priya", Some(Cue::Send)),
            ("Share the lease with Priya", Some(Cue::Share)),
            ("Ring Priya", Some(Cue::Call)),
            ("Book a quick call with the bank", Some(Cue::Schedule)),
            ("Arrange an appointment", Some(Cue::Schedule)),
            ("Wipe that note", Some(Cue::Delete)),
            ("Please remember the bins", Some(Cue::Remember)),
            // No object, no command position, or not a command at all.
            ("text messages are broken", None),
            ("message received", None),
            ("I should text Priya", None),
            ("Do not text Priya", None),
            ("let me know", None),
            ("Let Priya sleep", None),
            ("remembering is hard", None),
            ("call it a day", None),
            ("book club was fun", None),
            ("delete", None),
            ("", None),
        ] {
            assert_eq!(detect(text, &peers), cue, "{text}");
        }
    }
}
