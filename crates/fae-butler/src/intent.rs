//! Closed intent list and the strict parser for `{"intent","more"}`.

use serde::Deserialize;

use crate::tier1::Tier1Error;

macro_rules! intents {
    ($($variant:ident => $name:literal,)*) => {
        /// What the Tier-1 model may say an utterance asks for.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum Intent { $($variant,)* }

        impl Intent {
            /// Every intent, in the order the model was validated with.
            pub const ALL: &'static [Self] = &[$(Self::$variant,)*];

            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $name,)* }
            }
        }
    };
}

intents! {
    Remember => "remember",
    Recall => "recall",
    Find => "find",
    Ask => "ask",
    Undo => "undo",
    Open => "open",
    Remind => "remind",
    ListOpenLoops => "list_open_loops",
    Send => "send",
    Share => "share",
    Schedule => "schedule",
    Call => "call",
    Draft => "draft",
    Delete => "delete",
    Research => "research",
    Analyze => "analyze",
    Consensus => "consensus",
    Brief => "brief",
    Routine => "routine",
    None => "none",
    Unclear => "unclear",
}

impl Intent {
    fn parse(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|i| i.as_str() == name)
    }
}

/// A valid Tier-1 routing answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntentReply {
    pub intent: Intent,
    pub more: bool,
}

impl IntentReply {
    /// Accept exactly one JSON object with exactly the keys `intent` and `more`.
    ///
    /// Extra, missing or repeated keys, unknown intents, other types and trailing text
    /// are all errors.
    pub fn parse(content: &str) -> Result<Self, Tier1Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            intent: String,
            more: bool,
        }
        let wire: Wire = parse_object(content)?;
        let intent = Intent::parse(&wire.intent).ok_or(Tier1Error::Malformed("unknown intent"))?;
        Ok(Self {
            intent,
            more: wire.more,
        })
    }
}

/// Parse model output that must be a JSON object. Serde would also fill a struct from an
/// array, so that is ruled out first.
pub(crate) fn parse_object<'a, T: Deserialize<'a>>(content: &'a str) -> Result<T, Tier1Error> {
    if !content.trim_start().starts_with('{') {
        return Err(Tier1Error::Malformed("model output is not a JSON object"));
    }
    serde_json::from_str(content)
        .map_err(|_| Tier1Error::Malformed("model output does not match the schema"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn accepts_every_intent_and_only_the_exact_shape() {
        assert_eq!(Intent::ALL.len(), 21);
        for &intent in Intent::ALL {
            for more in [false, true] {
                let json = format!(r#" {{"more":{more},"intent":"{}"}} "#, intent.as_str());
                assert_eq!(IntentReply::parse(&json), Ok(IntentReply { intent, more }));
            }
        }
        for bad in [
            "",
            "null",
            "send",
            r#"["send",false]"#,
            r#"{"intent":"send"}"#,
            r#"{"more":false}"#,
            r#"{"intent":"SEND","more":false}"#,
            r#"{"intent":"exec","more":false}"#,
            r#"{"intent":{"send":null},"more":false}"#,
            r#"{"intent":"send","more":"false"}"#,
            r#"{"intent":"send","more":0}"#,
            r#"{"intent":"send","more":null}"#,
            r#"{"intent":"send","more":false,"to":"Bob"}"#,
            r#"{"intent":"none","intent":"send","more":false}"#,
            r#"{"intent":"send","more":false} ok"#,
            r#"{"intent":"send","more":false}{}"#,
            r#"{"intent":"send","more":fal"#,
            "```json\n{\"intent\":\"send\",\"more\":false}\n```",
        ] {
            assert!(
                matches!(IntentReply::parse(bad), Err(Tier1Error::Malformed(_))),
                "{bad}"
            );
        }
    }

    proptest! {
        #[test]
        fn arbitrary_output_never_panics(content in any::<String>()) {
            let _ = IntentReply::parse(&content);
        }

        #[test]
        fn any_extra_key_is_rejected(key in "[a-z]{1,8}", value in any::<i32>()) {
            let json = format!(r#"{{"intent":"none","more":false,"{key}":{value}}}"#);
            prop_assert!(IntentReply::parse(&json).is_err());
        }
    }
}
