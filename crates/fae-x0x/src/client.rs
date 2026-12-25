use std::fmt;
use std::io::{BufRead, ErrorKind};
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use fae_gate::{
    gate_envelope, AcceptedEnvelope, Action, AuditLog, AuthorisedAction, Delivery, GateError,
    PinnedKeys,
};
use fae_membrane::{AgentId, UntrustedText};
use serde::{Deserialize, Serialize};

use crate::http::read_line_guarded;
use crate::types::{WireRequest, X0xError, X0xTransport, MAX_SSE_LINE_BYTES};

/// Maximum accumulated bytes across multi-line `data:` lines of one SSE event.
const MAX_SSE_EVENT_BYTES: usize = MAX_SSE_LINE_BYTES;

/// Response from `GET /health` matching `x0xd` (`src/server/routes/status.rs`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Health {
    pub ok: bool,
    pub status: String,
    pub version: String,
    pub peers: usize,
    pub send_ready_peers: usize,
    pub uptime_secs: u64,
    #[serde(default)]
    pub degraded_reason: Option<String>,
}

/// Response from `GET /status` matching `x0xd` (`src/server/routes/status.rs`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Status {
    pub ok: bool,
    pub status: String,
    pub version: String,
    pub uptime_secs: u64,
    pub agent_id: AgentId,
    pub peers: usize,
    pub send_ready_peers: usize,
    pub warnings: Vec<String>,
}

/// Response from `GET /agent` matching `x0xd`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct LocalAgent {
    pub ok: bool,
    pub agent_id: AgentId,
}

/// Response from `GET /direct/receipts/{logical_id}?agent_id=...` matching `x0xd`
/// (`src/server/routes/direct.rs`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Receipt {
    pub ok: bool,
    pub logical_id: String,
    pub agent_id: AgentId,
    pub request_id: String,
    pub status: String,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub payload_digest: Option<String>,
}

impl Receipt {
    /// True only when `x0xd` confirms durable recipient delivery (`delivered` or `delivered_late`).
    pub fn is_delivered(&self) -> bool {
        self.ok && matches!(self.status.as_str(), "delivered" | "delivered_late")
    }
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
    Failed {
        logical_id: String,
        http_status: u16,
        reason: String,
    },
}

/// First bytes of a DM payload that carries a signed `PeerEnvelope`. The rest of the
/// payload is the envelope JSON.
pub const ENVELOPE_DM_PREFIX: &[u8] = b"fae-envelope/1\n";

/// Payload of an inbound direct message.
#[derive(Debug, Clone)]
pub enum InboundBody {
    Text(UntrustedText),
    /// Marked as an envelope by [`ENVELOPE_DM_PREFIX`]. It has no text accessor, so one
    /// that fails the gate cannot be shown as a plain message.
    Envelope(SealedEnvelope),
}

/// Inbound direct message whose sender `x0xd` verified.
#[derive(Debug, Clone)]
pub struct InboundDm {
    pub sender: AgentId,
    pub verified: bool,
    /// BLAKE3 of the signed DM as its sender encoded it, computed by the receiving `x0xd`.
    ///
    /// The sender cannot choose it, nor give a new DM the id of another. It names the signed
    /// DM and not its delivery: reading the DM again, or receiving the identical bytes again,
    /// gives the same id. The same content signed again, as when its sender retries, has
    /// another. So this tells what was read, while replays of a `PeerEnvelope` are detected
    /// by the envelope's own id.
    ///
    /// `None` if `x0xd` is too old to give one, did not record the DM, or sent a malformed
    /// one.
    pub msg_id: Option<[u8; 32]>,
    pub body: InboundBody,
}

/// Opaque wrapper around raw envelope bytes; can only be opened through `fae_gate::gate_envelope`.
#[derive(Clone)]
pub struct SealedEnvelope(Vec<u8>);

impl fmt::Debug for SealedEnvelope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SealedEnvelope({} bytes, unverified)", self.0.len())
    }
}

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
        delivery: Delivery,
    ) -> Result<AcceptedEnvelope, GateError> {
        gate_envelope(&self.0, transport_sender, keys, audit, delivery)
    }
}

/// Wire JSON payload carried inside `GET /direct/events` (`direct_message` and
/// `history_direct_message` events in `x0xd`'s `src/server/sse.rs`).
#[derive(Debug, Deserialize)]
struct WireSseDmEvent {
    sender: Option<AgentId>,
    verified: bool,
    payload: String,
    #[serde(default)]
    direction: Option<String>,
    /// Any JSON, so that an unexpected id does not hide the DM.
    #[serde(default)]
    msg_id: serde_json::Value,
}

enum SseLineRead {
    Line(String),
    Eof,
    Timeout,
}

enum SseFrameResult {
    Dm(InboundDm),
    LiveMarker,
    Ignore,
}

/// Bounded SSE reader for `GET /direct/events` matching `x0xd`'s SSE contract.
///
/// Handles `event:` types (`direct_message`, `history_direct_message`, `live`),
/// multi-line `data:` concatenation, `: ping` keepalive comments, base64
/// `payload` decoding, and bounded draining with deadline/timeout tolerance.
pub struct DmStream {
    reader: Box<dyn BufRead + Send>,
    seen_live: bool,
}

impl DmStream {
    /// Read the next verified inbound direct message.
    ///
    /// Returns `Ok(None)` on EOF, read timeout, or `event: live` when draining.
    pub fn next_dm(&mut self) -> Result<Option<InboundDm>, X0xError> {
        match self.read_next_event(false, None)? {
            Some(SseFrameResult::Dm(dm)) => Ok(Some(dm)),
            Some(SseFrameResult::LiveMarker | SseFrameResult::Ignore) | None => Ok(None),
        }
    }

    /// Drain up to `max_events` verified inbound DMs, stopping cleanly at the
    /// `event: live` backfill boundary, EOF, `max_events`, or `deadline` (returning
    /// any messages already collected on timeout rather than discarding them).
    pub fn collect_bounded(
        &mut self,
        max_events: usize,
        deadline: Duration,
    ) -> Result<Vec<InboundDm>, X0xError> {
        let mut out = Vec::new();
        if max_events == 0 {
            return Ok(out);
        }
        let end = Instant::now() + deadline;
        while out.len() < max_events {
            if Instant::now() >= end {
                break;
            }
            match self.read_next_event(true, Some(end)) {
                Ok(Some(SseFrameResult::Dm(dm))) => out.push(dm),
                Ok(Some(SseFrameResult::LiveMarker)) | Ok(None) => break,
                Ok(Some(SseFrameResult::Ignore)) => continue,
                Err(e) => {
                    if !out.is_empty() {
                        break;
                    }
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    /// Collect available verified inbound direct messages using a bounded default
    /// drain (up to 1000 events, 5 s deadline, stopping at `event: live` or EOF).
    pub fn collect_all(&mut self) -> Result<Vec<InboundDm>, X0xError> {
        self.collect_bounded(1000, Duration::from_secs(5))
    }

    /// Read lines until a frame completes. `deadline` is checked before every refill
    /// so keepalive comments, never-terminated frames, or dripped bytes cannot outlast
    /// it.
    fn read_next_event(
        &mut self,
        stop_on_live: bool,
        deadline: Option<Instant>,
    ) -> Result<Option<SseFrameResult>, X0xError> {
        let mut event_name: Option<String> = None;
        let mut data_buf = String::new();
        let mut has_data = false;

        loop {
            if let Some(end) = deadline {
                if Instant::now() >= end {
                    return Ok(None);
                }
            }
            match read_bounded_sse_line(&mut self.reader, MAX_SSE_LINE_BYTES, deadline)? {
                SseLineRead::Line(line) => {
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        if has_data || event_name.is_some() {
                            let res = decode_sse_frame(event_name.take(), &data_buf, has_data);
                            data_buf.clear();
                            has_data = false;
                            match res {
                                SseFrameResult::Dm(dm) => return Ok(Some(SseFrameResult::Dm(dm))),
                                SseFrameResult::LiveMarker => {
                                    self.seen_live = true;
                                    if stop_on_live {
                                        return Ok(Some(SseFrameResult::LiveMarker));
                                    }
                                }
                                SseFrameResult::Ignore => {}
                            }
                        }
                        continue;
                    }
                    // SSE comment / keepalive (e.g. `: ping`).
                    if trimmed.starts_with(':') {
                        continue;
                    }
                    if let Some(rest) = trimmed.strip_prefix("event:") {
                        let ev = rest.strip_prefix(' ').unwrap_or(rest).trim();
                        event_name = Some(ev.to_owned());
                    } else if let Some(rest) = trimmed.strip_prefix("data:") {
                        let piece = rest.strip_prefix(' ').unwrap_or(rest);
                        let added = piece.len() + usize::from(has_data);
                        if data_buf.len().saturating_add(added) > MAX_SSE_EVENT_BYTES {
                            return Err(X0xError::SseLineTooLarge {
                                max: MAX_SSE_EVENT_BYTES,
                            });
                        }
                        if has_data {
                            data_buf.push('\n');
                        }
                        data_buf.push_str(piece);
                        has_data = true;
                    }
                }
                SseLineRead::Eof => {
                    if has_data || event_name.is_some() {
                        let res = decode_sse_frame(event_name.take(), &data_buf, has_data);
                        return match res {
                            SseFrameResult::Dm(dm) => Ok(Some(SseFrameResult::Dm(dm))),
                            SseFrameResult::LiveMarker => {
                                self.seen_live = true;
                                if stop_on_live {
                                    Ok(Some(SseFrameResult::LiveMarker))
                                } else {
                                    Ok(None)
                                }
                            }
                            SseFrameResult::Ignore => Ok(None),
                        };
                    }
                    return Ok(None);
                }
                SseLineRead::Timeout => {
                    return Ok(None);
                }
            }
        }
    }
}

fn decode_sse_frame(event_name: Option<String>, data: &str, has_data: bool) -> SseFrameResult {
    match event_name.as_deref() {
        Some("live") => return SseFrameResult::LiveMarker,
        Some("direct_message") | Some("history_direct_message") | None => {}
        Some(_) => return SseFrameResult::Ignore,
    }
    if !has_data {
        return SseFrameResult::Ignore;
    }
    let payload_json = data.trim();
    if payload_json.is_empty() {
        return SseFrameResult::Ignore;
    }
    // Skip undecodable/non-DM frames instead of aborting the entire stream.
    let Ok(event) = serde_json::from_str::<WireSseDmEvent>(payload_json) else {
        return SseFrameResult::Ignore;
    };
    if !event.verified {
        return SseFrameResult::Ignore;
    }
    let Some(sender) = event.sender else {
        return SseFrameResult::Ignore;
    };
    if let Some(ref dir) = event.direction {
        if dir != "inbound" {
            return SseFrameResult::Ignore;
        }
    }
    let Ok(decoded_bytes) = BASE64_STANDARD.decode(event.payload.as_bytes()) else {
        return SseFrameResult::Ignore;
    };
    // Checked before UTF-8, so a damaged envelope is still handled as an envelope.
    let body = if let Some(raw) = decoded_bytes.strip_prefix(ENVELOPE_DM_PREFIX) {
        InboundBody::Envelope(SealedEnvelope::from_bytes(raw.to_vec()))
    } else {
        let Ok(text) = String::from_utf8(decoded_bytes) else {
            return SseFrameResult::Ignore;
        };
        InboundBody::Text(UntrustedText::from_external(text))
    };
    SseFrameResult::Dm(InboundDm {
        sender,
        verified: true,
        // 64 hex characters, like an agent id.
        msg_id: event
            .msg_id
            .as_str()
            .and_then(|hex| AgentId::parse(hex).ok())
            .map(|id| *id.as_bytes()),
        body,
    })
}

/// Read one SSE line. `deadline` is checked before every refill; the wait inside one
/// refill is bounded by the transport's stream read timeout.
fn read_bounded_sse_line<R: BufRead + ?Sized>(
    reader: &mut R,
    max_bytes: usize,
    deadline: Option<Instant>,
) -> Result<SseLineRead, X0xError> {
    let mut raw = Vec::new();
    let in_time = |_: &R| Ok(deadline.is_none_or(|end| Instant::now() < end));
    match read_line_guarded(reader, max_bytes, &mut raw, in_time) {
        Ok(true) => {}
        Ok(false) => return Ok(SseLineRead::Timeout),
        Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
            return Ok(SseLineRead::Timeout);
        }
        Err(e) => return Err(X0xError::Io(e.to_string())),
    }
    if raw.is_empty() {
        return Ok(SseLineRead::Eof);
    }
    if raw.len() > max_bytes {
        return Err(X0xError::SseLineTooLarge { max: max_bytes });
    }
    let s = String::from_utf8(raw).map_err(|_| X0xError::MalformedHttp("non-utf8 SSE line"))?;
    Ok(SseLineRead::Line(s))
}

/// Request body for `POST /direct/send` matching `x0xd`'s `DirectSendRequest`.
#[derive(Serialize)]
struct DirectSendBody<'a> {
    agent_id: String,
    payload: String,
    logical_id: &'a str,
    require_durable_app_ack: bool,
}

/// Response body for `POST /direct/send` from `x0xd`.
#[derive(Debug, Deserialize)]
struct DirectSendResponse {
    ok: bool,
    #[serde(default)]
    outcome: Option<String>,
    #[serde(default)]
    path: Option<String>,
}

/// What `x0xd` answers if it refuses a request.
#[derive(Debug, Deserialize)]
struct ErrorResponse {
    error: String,
}

/// Why `x0xd` refused to send to this recipient, given the body of a 403. `None` if it refused
/// Fae itself, as it does when it does not accept the API token.
fn recipient_refused(body: &[u8]) -> Option<String> {
    let ErrorResponse { error } = serde_json::from_slice(body).ok()?;
    error.starts_with("recipient_").then_some(error)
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

    /// `GET /direct/events` (live SSE stream)
    pub fn dm_events(&self) -> Result<DmStream, X0xError> {
        let reader = self.transport.stream(&WireRequest::direct_events(None))?;
        Ok(DmStream {
            reader,
            seen_live: false,
        })
    }

    /// `GET /direct/events?backfill=<limit>` (bounded backfill replay + `live` marker)
    pub fn dm_events_backfill(&self, limit: usize) -> Result<DmStream, X0xError> {
        let reader = self
            .transport
            .stream(&WireRequest::direct_events(Some(limit)))?;
        Ok(DmStream {
            reader,
            seen_live: false,
        })
    }

    /// `GET /direct/receipts/{logical_id}?agent_id=<hex>`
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
    ///
    /// Only an HTTP 200 response with `ok: true` and a durable delivery confirmation
    /// (`path` present and no non-delivered `outcome`) maps to `SendOutcome::Committed`.
    pub fn send_dm(&self, authorised: &AuthorisedAction) -> Result<SendOutcome, X0xError> {
        authorised.claim()?;
        let logical_id = authorised.logical_id().to_owned();
        let Action::SendDm { to, body, .. } = authorised.action();

        let payload = DirectSendBody {
            agent_id: to.to_hex(),
            payload: BASE64_STANDARD.encode(body.as_bytes()),
            logical_id: &logical_id,
            require_durable_app_ack: true,
        };
        let bytes =
            serde_json::to_vec(&payload).map_err(|e| X0xError::PreSendSerialize(e.to_string()))?;
        let resp = self.transport.call(&WireRequest::direct_send(bytes))?;
        match resp.status {
            200 => {
                let parsed: DirectSendResponse = serde_json::from_slice(&resp.body)
                    .map_err(|e| X0xError::from_serde_json(&e))?;
                if parsed.outcome.as_deref() == Some("Unreachable") {
                    return Ok(SendOutcome::Failed {
                        logical_id,
                        http_status: 200,
                        reason: "Unreachable".to_owned(),
                    });
                }
                if parsed.outcome.as_deref() == Some("ack_unknown")
                    || parsed.outcome.as_deref() == Some("queued")
                {
                    return Ok(SendOutcome::Unknown {
                        logical_id,
                        http_status: 200,
                    });
                }
                if parsed.ok
                    && parsed.path.is_some()
                    && matches!(parsed.outcome.as_deref(), None | Some("delivered"))
                {
                    Ok(SendOutcome::Committed { logical_id })
                } else {
                    Ok(SendOutcome::Unknown {
                        logical_id,
                        http_status: 200,
                    })
                }
            }
            202 => Ok(SendOutcome::Unknown {
                logical_id,
                http_status: 202,
            }),
            403 => match recipient_refused(&resp.body) {
                Some(reason) => Ok(SendOutcome::Failed {
                    logical_id,
                    http_status: 403,
                    reason,
                }),
                None => Err(X0xError::HttpStatus { status: 403 }),
            },
            status => Err(X0xError::HttpStatus { status }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Read};
    use std::sync::mpsc;
    use std::thread;

    use super::*;

    /// Endless reader that repeats one SSE line forever without EOF or timeout.
    struct RepeatLine {
        line: &'static [u8],
        pos: usize,
    }

    impl Read for RepeatLine {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            for slot in buf.iter_mut() {
                *slot = self.line[self.pos];
                self.pos = (self.pos + 1) % self.line.len();
            }
            Ok(buf.len())
        }
    }

    #[test]
    fn collect_bounded_deadline_holds_against_endless_pings_and_incomplete_frames() {
        for line in [&b": ping\n"[..], &b"event: direct_message\n"[..]] {
            let (tx, rx) = mpsc::channel();
            // Run off-thread so a regression fails the test instead of hanging it.
            thread::spawn(move || {
                let mut stream = DmStream {
                    reader: Box::new(BufReader::new(RepeatLine { line, pos: 0 })),
                    seen_live: false,
                };
                let start = Instant::now();
                let msgs = stream.collect_bounded(10, Duration::from_millis(100));
                let _ = tx.send((msgs.map(|m| m.len()), start.elapsed()));
            });
            let (count, elapsed) = rx
                .recv_timeout(Duration::from_secs(5))
                .expect("collect_bounded must return at its deadline");
            assert_eq!(count.expect("no error"), 0);
            assert!(elapsed >= Duration::from_millis(100));
            assert!(elapsed < Duration::from_secs(2), "took {elapsed:?}");
        }
    }
}
