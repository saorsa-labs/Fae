//! Client for the local Tier-1 model behind an OpenAI-compatible `llama-server`.

use std::fmt::Write as _;
use std::net::SocketAddr;
use std::time::Duration;

use serde::de::IgnoredAny;
use serde::Deserialize;
use serde_json::{json, Value};
use thiserror::Error;

use crate::brief::BriefBundle;
use crate::http::{post_json, Limits};
use crate::intent::Intent;
use crate::premask::MaskedView;

/// The model the prompts and rules were validated with. Sent as the request's `model`,
/// which does not prove what the server actually loaded.
pub const TIER1_MODEL: &str = "MiniCPM5-2B-Q4_K_M";

/// Context size (`-c`) the request budgets are chosen for.
pub const TIER1_CONTEXT_TOKENS: usize = 4096;

/// Longest masked utterance sent to the model, in bytes.
pub const MAX_INTENT_INPUT_BYTES: usize = 1536;

/// Longest brief bundle sent to the model, in bytes.
pub const MAX_BRIEF_INPUT_BYTES: usize = 2560;

pub(crate) const MAX_BRIEF_ITEMS: usize = 5;
pub(crate) const MAX_BRIEF_ITEM_CHARS: usize = 140;

const INTENT_PROMPT: &str = include_str!("prompts/intent.txt");
const BRIEF_PROMPT: &str = include_str!("prompts/brief.txt");

pub(crate) const INTENT_MAX_TOKENS: usize = 64;
pub(crate) const BRIEF_MAX_TOKENS: usize = 360;

const INTENT_LIMITS: Limits = Limits {
    deadline: Duration::from_secs(5),
    max_body: 16 * 1024,
};
const BRIEF_LIMITS: Limits = Limits {
    deadline: Duration::from_secs(10),
    max_body: 32 * 1024,
};

/// Why Tier-1 gave no usable answer. Never carries server- or model-supplied text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum Tier1Error {
    #[error("cannot connect")]
    Connect,
    #[error("timed out")]
    Timeout,
    #[error("connection failed")]
    Io,
    #[error("response too large")]
    TooLarge,
    #[error("HTTP status {0}")]
    Http(u16),
    #[error("{0}")]
    Malformed(&'static str),
    #[error("randomness generation failed")]
    Rng,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("expected http://<ip>:<port> with a loopback IP address (127.0.0.0/8 or [::1]), a non-zero port and no path")]
pub struct ButlerUrlError;

/// Address of the local model server: a loopback IP literal, never a host name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ButlerUrl(SocketAddr);

impl ButlerUrl {
    /// Parse `http://<loopback-ip>:<port>` with an optional trailing slash. The address
    /// must be in its usual spelling, without a zone id or leading zeros.
    pub fn parse(raw: &str) -> Result<Self, ButlerUrlError> {
        let spelled = raw.strip_prefix("http://").ok_or(ButlerUrlError)?;
        let spelled = spelled.strip_suffix('/').unwrap_or(spelled);
        let addr: SocketAddr = spelled.parse().map_err(|_| ButlerUrlError)?;
        if spelled.contains('%') || addr.to_string() != spelled {
            return Err(ButlerUrlError);
        }
        // `Ipv6Addr::is_loopback` accepts only `::1`, not IPv4-mapped addresses.
        if addr.port() == 0 || !addr.ip().is_loopback() {
            return Err(ButlerUrlError);
        }
        Ok(Self(addr))
    }

    pub const fn socket_addr(&self) -> SocketAddr {
        self.0
    }
}

/// Everything the model can be asked.
#[derive(Debug, Clone, Copy)]
pub enum Tier1Request<'a> {
    /// Classify an utterance, seen only through the pre-masker.
    Intent(&'a MaskedView),
    /// Order the lines of a brief. These are not masked: they quote the owner's open
    /// loops, and DMs from peers after redaction. All are escaped, clipped and stripped
    /// of angle brackets. The reply can only reorder them, see [`Butler::rank_brief`].
    ///
    /// [`Butler::rank_brief`]: crate::Butler::rank_brief
    Brief(&'a BriefBundle),
}

/// A local model. Its answer is only a string: callers always parse it strictly.
pub trait Tier1Client: Send + Sync {
    fn complete(&self, request: &Tier1Request<'_>) -> Result<String, Tier1Error>;
}

/// `llama-server` client restricted to `POST /v1/chat/completions` on loopback.
#[derive(Debug, Clone)]
pub struct LlamaClient {
    url: ButlerUrl,
    /// Replaces the per-request deadline when set.
    deadline: Option<Duration>,
}

impl LlamaClient {
    pub const fn new(url: ButlerUrl) -> Self {
        Self {
            url,
            deadline: None,
        }
    }

    /// Override the total time allowed for one call.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline.max(Duration::from_millis(1)));
        self
    }
}

impl Tier1Client for LlamaClient {
    fn complete(&self, request: &Tier1Request<'_>) -> Result<String, Tier1Error> {
        let (body, mut limits) = match request {
            Tier1Request::Intent(view) => (intent_request(view, &nonce()?), INTENT_LIMITS),
            Tier1Request::Brief(bundle) => (brief_request(bundle), BRIEF_LIMITS),
        };
        if let Some(deadline) = self.deadline {
            limits.deadline = deadline;
        }
        let response = post_json(
            self.url.socket_addr(),
            "/v1/chat/completions",
            body.to_string().as_bytes(),
            limits,
        )?;
        parse_completion(&response)
    }
}

/// Unpredictable tag suffix, so text inside the tag cannot close it.
fn nonce() -> Result<String, Tier1Error> {
    let mut bytes = [0u8; 4];
    getrandom::fill(&mut bytes).map_err(|_| Tier1Error::Rng)?;
    let mut hex = String::with_capacity(8);
    for b in bytes {
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

fn intent_request(view: &MaskedView, nonce: &str) -> Value {
    let intents: Vec<&str> = Intent::ALL.iter().map(|i| i.as_str()).collect();
    let user = format!(
        "<owner_utterance_{nonce}>\n{}\n</owner_utterance_{nonce}>",
        view.as_str()
    );
    chat_request(
        INTENT_PROMPT,
        &user,
        INTENT_MAX_TOKENS,
        "fae_intent_only",
        json!({
            "type": "object",
            "properties": {
                "intent": {"type": "string", "enum": intents},
                "more": {"type": "boolean"}
            },
            "required": ["intent", "more"],
            "additionalProperties": false
        }),
    )
}

fn brief_request(bundle: &BriefBundle) -> Value {
    chat_request(
        BRIEF_PROMPT,
        bundle.prompt(),
        BRIEF_MAX_TOKENS,
        "fae_brief",
        json!({
            "type": "object",
            "properties": {
                "intent": {"type": "string", "enum": ["brief", "none", "unclear"]},
                "items": {
                    "type": "array",
                    "maxItems": MAX_BRIEF_ITEMS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {
                                "type": "string",
                                "enum": ["meeting", "message", "open_loop", "alert"]
                            },
                            "text": {"type": "string", "maxLength": MAX_BRIEF_ITEM_CHARS}
                        },
                        "required": ["kind", "text"],
                        "additionalProperties": false
                    }
                },
                "escalation_needed": {"type": "boolean"}
            },
            "required": ["intent", "items", "escalation_needed"],
            "additionalProperties": false
        }),
    )
}

fn chat_request(
    system: &'static str,
    user: &str,
    max_tokens: usize,
    schema_name: &str,
    schema: Value,
) -> Value {
    json!({
        "model": TIER1_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": false,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": true, "schema": schema}
        }
    })
}

/// Take the content of the one complete choice. Servers add fields of their own, so
/// unknown ones are ignored here; the content itself is parsed strictly by the caller.
fn parse_completion(body: &[u8]) -> Result<String, Tier1Error> {
    #[derive(Deserialize)]
    struct Completion {
        choices: Vec<Choice>,
    }
    #[derive(Deserialize)]
    struct Choice {
        finish_reason: Option<String>,
        message: Message,
    }
    #[derive(Deserialize)]
    struct Message {
        content: Option<String>,
        #[serde(default)]
        tool_calls: Option<Vec<IgnoredAny>>,
    }

    let completion: Completion = serde_json::from_slice(body)
        .map_err(|_| Tier1Error::Malformed("response is not a chat completion"))?;
    let mut choices = completion.choices.into_iter();
    let (Some(choice), None) = (choices.next(), choices.next()) else {
        return Err(Tier1Error::Malformed("expected exactly one choice"));
    };
    if choice.finish_reason.as_deref() != Some("stop") {
        return Err(Tier1Error::Malformed("model output is incomplete"));
    }
    if choice.message.tool_calls.is_some_and(|c| !c.is_empty()) {
        return Err(Tier1Error::Malformed("model tried to call a tool"));
    }
    choice
        .message
        .content
        .ok_or(Tier1Error::Malformed("response has no content"))
}
