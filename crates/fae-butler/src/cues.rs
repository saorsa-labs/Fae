//! Verb cues at the start of the owner's own visible words.
//!
//! A cue confirms what the model said, or catches an outward-facing command the model
//! missed. It never overrides a different answer from the model. [`asks_for_brief`] is not
//! a cue: it stands in for the model on typed text.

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

/// True if all of `visible` asks for the brief, as in "What needs my attention?".
///
/// The pattern covers the whole text, so nothing can be masked and no second request can
/// ride along.
pub(crate) fn asks_for_brief(visible: &str) -> bool {
    regex!(
        r"(?ix)^(?:(?:tell|show)\s+me\s+)?
        (?:what\s+needs|(?:(?:is\s+there|does)\s+)?anything\s+(?:that\s+)?need(?:s|ing)?)
        \s+my\s+attention
        (?:\s+(?:today|tonight|now|right\s+now|this\s+(?:morning|afternoon|evening)))?
        (?:\s*,?\s*please)?[\s?.!]*$"
    )
    .is_match(&visible[preamble(visible)..])
}

/// The outward-facing command `visible` resembles, by a looser test than [`detect`].
///
/// Only for choosing a reply once the model has found no request. It accepts lower-case
/// names, addresses and any object, so it is wrong too often to act on.
pub(crate) fn resembles(visible: &str) -> Option<Cue> {
    let text = &visible[preamble(visible)..];
    // "Let me know" asks Fae, not someone else.
    if regex!(r"(?i)^let\s+(?:me|us)\b").is_match(text) {
        return None;
    }
    [
        (
            Cue::Send,
            regex!(
                r"(?ix)^(?:
                    (?:text|dm|message|e-?mail|ping|reply\s+to|forward|send)\s+
                        (?: \S+@\S+ | (?:\S+\s+){0,5}?\S+(?:\s*:|\s+(?:that|saying)\b) )
                    |(?:send|forward)\s+(?:\S+\s+){1,5}?to\s+\S
                    |let\s+(?:\S+\s+){1,4}?know\b
                    |(?:drop|shoot)\s+(?:\S+\s+){1,4}?an?\s+(?:quick\s+|short\s+)?(?:line|note|message|text|dm|e-?mail)\b
                )"
            ),
        ),
        (Cue::Share, regex!(r"(?i)^share\s+(?:\S+\s+){1,6}?with\s+\S")),
        (
            Cue::Call,
            regex!(r"(?i)^(?:call|phone|ring|dial)\s+\S+[\s.!]*$"),
        ),
        (
            Cue::Schedule,
            regex!(r"(?i)^(?:schedule|book|arrange)\s+(?:an?|the|my)\s+\S"),
        ),
        (
            Cue::Delete,
            regex!(r"(?i)^(?:delete|remove|wipe|erase)\s+\S"),
        ),
    ]
    .into_iter()
    .find(|(_, pattern)| pattern.is_match(text))
    .map(|(cue, _)| cue)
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

    #[test]
    fn a_brief_request_is_the_whole_text() {
        for text in [
            "What needs my attention?",
            "what needs my attention today",
            "Hey Fae, what needs my attention right now?",
            "Can you tell me what needs my attention, please?",
            "anything need my attention",
            "Does anything need my attention this morning?",
            "Is there anything that needs my attention?",
            "Anything needing my attention?!",
        ] {
            assert!(asks_for_brief(text), "{text}");
        }
        for text in [
            "",
            "attention",
            "What needs Ann's attention?",
            "What needs my attention to detail?",
            "What needs my attention in the lease?",
            "What needs my attention tomorrow?",
            "What needs my attention? Text Ann that hi",
            "What needs my attention and what is the garage code?",
            "Nothing needs my attention",
            "Ann asked what needs my attention",
            "Do not tell me what needs my attention",
            "Remember what needs my attention",
            "\"What needs my attention?\"",
            "What needs my attention?\u{1}",
        ] {
            assert!(!asks_for_brief(text), "{text}");
        }
    }

    #[test]
    fn loose_cues_name_commands_that_detect_leaves_out() {
        for (text, cue) in [
            ("text mum that I'm late", Some(Cue::Send)),
            ("text mum: I'm late", Some(Cue::Send)),
            ("Email bob@example.com that it is done", Some(Cue::Send)),
            ("email bob@example.com", Some(Cue::Send)),
            ("send this to mum", Some(Cue::Send)),
            ("Fae, let mum know dinner is ready", Some(Cue::Send)),
            ("drop mum a line", Some(Cue::Send)),
            ("share it with mum", Some(Cue::Share)),
            ("call mum", Some(Cue::Call)),
            ("Book a table for two", Some(Cue::Schedule)),
            ("Delete everything", Some(Cue::Delete)),
            ("please erase it", Some(Cue::Delete)),
            ("text messages are broken", None),
            ("message received", None),
            ("Do not text mum that I'm late", None),
            ("let me know that it worked", None),
            ("let it go", None),
            ("call it a day", None),
            ("book club was fun", None),
            ("share prices fell", None),
            ("delete", None),
            ("", None),
        ] {
            assert_eq!(resembles(text), cue, "{text}");
        }
    }
}
