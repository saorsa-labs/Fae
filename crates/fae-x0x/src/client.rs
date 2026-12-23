use std::io::{BufRead, Read};

use fae_gate::{
    gate_envelope, AcceptedEnvelope, Action, AuditLog, AuthorisedAction, GateError, PinnedKeys,
};
use fae_membrane::{AgentId, UntrustedText};
use serde::{Deserialize, Serialize};

use crate::types::{WireRequest, X0xError, X0xTransport, MAX_SSE_LINE_BYTES};

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Health {
    pub status: String,
    #[serde(default)]
    pub version: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Status {
    #[serde(default)]
    pub connected_peers: usize,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub healthy: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct LocalAgent {
    pub agent_id: AgentId,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Receipt {
    #[serde(default)]
    pub delivered: bool,
    #[serde(default)]
    pub state: Option<String>,
}

/// Result of `X0xClient::send_dm`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SendOutcome {
    Committed {
        logical_id: String,
    },
    Unknown {
        logical_id: String,
        http_status: u16,
    },
}

/// Verified inbound direct message whose payload is strictly `UntrustedText`.
#[derive(Debug, Clone)]
pub struct InboundDm {
    pub sender: AgentId,
    pub verified: bool,
    pub body: UntrustedText,
}

/// Opaque wrapper around raw envelope bytes; can only be opened through `fae_gate::gate_envelope`.
#[derive(Debug, Clone)]
pub struct SealedEnvelope(Vec<u8>);

impl SealedEnvelope {
    pub fn from_bytes(raw: Vec<u8>) -> Self {
        Self(raw)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Verify and open this envelope strictly via `fae_gate::gate_envelope`.
    pub fn open(
        self,
        transport_sender: &AgentId,
        keys: &PinnedKeys,
        audit: &AuditLog,
    ) -> Result<AcceptedEnvelope, GateError> {
        gate_envelope(&self.0, transport_sender, keys, audit)
    }
}

#[derive(Debug, Deserialize)]
struct WireSseDmEvent {
    sender: AgentId,
    #[serde(default)]
    verified: bool,
    #[serde(default)]
    direction: Option<String>,
    body: String,
}

/// Bounded SSE reader for `GET /direct/events`.
///
/// Drops outbound history rows and unverified events, caps line lengths while
/// reading, and wraps every message body in `UntrustedText`.
pub struct DmStream {
    reader: Box<dyn BufRead + Send>,
}

impl DmStream {
    /// Read the next verified inbound direct message, returning `Ok(None)` on EOF.
    pub fn next_dm(&mut self) -> Result<Option<InboundDm>, X0xError> {
        loop {
            let Some(line) = read_bounded_sse_line(&mut self.reader, MAX_SSE_LINE_BYTES)? else {
                return Ok(None);
            };
            let trimmed = line.trim_end_matches(['\r', '\n']);
            let Some(json_part) = trimmed.strip_prefix("data:") else {
                continue;
            };
            let payload = json_part.trim();
            if payload.is_empty() {
                continue;
            }
            let event: WireSseDmEvent =
                serde_json::from_str(payload).map_err(|e| X0xError::from_serde_json(&e))?;
            if !event.verified {
                continue;
            }
            if matches!(event.direction.as_deref(), Some("outbound")) {
                continue;
            }
            return Ok(Some(InboundDm {
                sender: event.sender,
                verified: true,
                body: UntrustedText::from_external(event.body),
            }));
        }
    }

    /// Collect all available verified inbound direct messages until EOF.
    pub fn collect_all(&mut self) -> Result<Vec<InboundDm>, X0xError> {
        let mut out = Vec::new();
        while let Some(dm) = self.next_dm()? {
            out.push(dm);
        }
        Ok(out)
    }
}

fn read_bounded_sse_line<R: BufRead + ?Sized>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>, X0xError> {
    let mut raw = Vec::new();
    let mut limited = reader.take((max_bytes + 1) as u64);
    let n = limited
        .read_until(b'\n', &mut raw)
        .map_err(|e| X0xError::Io(e.to_string()))?;
    if n == 0 {
        return Ok(None);
    }
    if raw.len() > max_bytes {
        return Err(X0xError::SseLineTooLarge { max: max_bytes });
    }
    let s = String::from_utf8(raw).map_err(|_| X0xError::MalformedHttp("non-utf8 SSE line"))?;
    Ok(Some(s))
}

#[derive(Serialize)]
struct DirectSendBody<'a> {
    recipient: String,
    body: &'a str,
    logical_id: &'a str,
    /// Prevent x0xd from queuing retryable failures for 24h past capsule expiry.
    queue_on_ack_timeout_ms: u64,
}

/// High-level `x0xd` client restricted to the 6 allowlisted routes.
#[derive(Debug, Clone)]
pub struct X0xClient<T: X0xTransport> {
    transport: T,
}

impl<T: X0xTransport> X0xClient<T> {
    pub fn new(transport: T) -> Self {
        Self { transport }
    }

    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// `GET /health`
    pub fn health(&self) -> Result<Health, X0xError> {
        let resp = self.transport.call(&WireRequest::health())?;
        if resp.status != 200 {
            return Err(X0xError::HttpStatus {
                status: resp.status,
            });
        }
        serde_json::from_slice(&resp.body).map_err(|e| X0xError::from_serde_json(&e))
    }

    /// `GET /status`
    pub fn status(&self) -> Result<Status, X0xError> {
        let resp = self.transport.call(&WireRequest::status())?;
        if resp.status != 200 {
            return Err(X0xError::HttpStatus {
                status: resp.status,
            });
        }
        serde_json::from_slice(&resp.body).map_err(|e| X0xError::from_serde_json(&e))
    }

    /// `GET /agent`
    pub fn agent(&self) -> Result<LocalAgent, X0xError> {
        let resp = self.transport.call(&WireRequest::agent())?;
        if resp.status != 200 {
            return Err(X0xError::HttpStatus {
                status: resp.status,
            });
        }
        serde_json::from_slice(&resp.body).map_err(|e| X0xError::from_serde_json(&e))
    }

    /// `GET /direct/events` (SSE stream)
    pub fn dm_events(&self) -> Result<DmStream, X0xError> {
        let reader = self.transport.stream(&WireRequest::direct_events())?;
        Ok(DmStream { reader })
    }

    /// `GET /direct/receipt?logical_id=...&to=...`
    pub fn dm_receipt(&self, logical_id: &str, to: &AgentId) -> Result<Receipt, X0xError> {
        let req = WireRequest::direct_receipt(logical_id, *to)?;
        let resp = self.transport.call(&req)?;
        if resp.status != 200 {
            return Err(X0xError::HttpStatus {
                status: resp.status,
            });
        }
        serde_json::from_slice(&resp.body).map_err(|e| X0xError::from_serde_json(&e))
    }

    /// `POST /direct/send`
    ///
    /// Takes NO separate recipient or body: calls `authorised.claim()` atomically
    /// and derives the wire payload strictly from `authorised.action()`.
    pub fn send_dm(&self, authorised: &AuthorisedAction) -> Result<SendOutcome, X0xError> {
        authorised.claim()?;
        let logical_id = authorised.logical_id().to_owned();
        let Action::SendDm { to, body, .. } = authorised.action();

        let payload = DirectSendBody {
            recipient: to.to_hex(),
            body,
            logical_id: &logical_id,
            queue_on_ack_timeout_ms: 0,
        };
        let bytes = serde_json::to_vec(&payload).map_err(|e| X0xError::from_serde_json(&e))?;
        let resp = self.transport.call(&WireRequest::direct_send(bytes))?;
        match resp.status {
            200 | 201 => Ok(SendOutcome::Committed { logical_id }),
            202 => Ok(SendOutcome::Unknown {
                logical_id,
                http_status: 202,
            }),
            status => Err(X0xError::HttpStatus { status }),
        }
    }
}
