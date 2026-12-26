use std::collections::VecDeque;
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
use crate::types::{WireRequest, X0xError, X0xTransport, MAX_SSE_BACKFILL, MAX_SSE_EVENT_BYTES};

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
    /// When the receiving `x0xd` got the DM by its own clock, in milliseconds since 1970.
    ///
    /// `None` if `x0xd` gave no sensible time.
    pub received_at_ms: Option<u64>,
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

    /// The id that the envelope gives itself, if it can be read. None of it is verified, so
    /// this is only for deciding which of several to open first.
    pub fn claimed_id(&self) -> Option<String> {
        #[derive(Deserialize)]
        struct Claim {
            envelope_id: String,
        }
        let claim: Claim = serde_json::from_slice(&self.0).ok()?;
        Some(claim.envelope_id)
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
    /// Any JSON, for the same reason.
    #[serde(default)]
    received_at: serde_json::Value,
}

/// The `event:` that `x0xd` gives a DM from its history.
const STORED_DM_EVENT: &str = "history_direct_message";

enum SseLine {
    /// Of a comment that is too long, only the colon it begins with.
    Text(String),
    /// Longer than [`MAX_SSE_EVENT_BYTES`]. All of it was read, and dropped.
    TooLong,
    End(DrainEnd),
}

enum SseEvent {
    Dm(InboundDm),
    /// Too large to keep, and possibly a DM.
    Oversized,
    /// Nothing to show, such as a DM that was sent, or one that `x0xd` could not verify.
    Ignored,
    End(DrainEnd),
}

/// Why [`DmStream::collect_bounded`] stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrainEnd {
    /// `x0xd` said that all of the backfill has been sent.
    Live,
    /// The deadline passed first.
    Deadline,
    /// Nothing arrived for as long as the transport waits for data.
    Stalled,
    /// The stream ended first.
    Closed,
    /// The stream could not be read any further.
    Failed(X0xError),
}

/// What [`DmStream::collect_bounded`] got.
#[derive(Debug, Clone)]
pub struct Drain {
    /// The newest verified inbound DMs, oldest first.
    pub dms: Vec<InboundDm>,
    /// The ids of older verified inbound DMs that were left out, because there were too many.
    /// Oldest first, and at most [`MAX_SSE_BACKFILL`]. An id can be there more than once, and
    /// in `dms` as well, if `x0xd` replayed its DM more than once.
    pub evicted_ids: Vec<[u8; 32]>,
    /// How many more were left out whose id is not in `evicted_ids`, because they have none or
    /// there were too many. Nobody can tell which ones they were.
    pub evicted_unidentified: usize,
    /// How many stored DMs `x0xd` replayed, whether received or sent, and readable or not. If
    /// that is as many as were asked for, it may have older ones.
    pub stored: usize,
    /// How many events were too large to read. Any of them may have been a DM.
    pub oversized: usize,
    pub end: DrainEnd,
}

/// Bounded SSE reader for `GET /direct/events` matching `x0xd`'s SSE contract.
///
/// Handles `event:` types (`direct_message`, `history_direct_message`, `live`),
/// multi-line `data:` concatenation, `: ping` keepalive comments, base64
/// `payload` decoding, and bounded draining with deadline/timeout tolerance.
pub struct DmStream {
    reader: Box<dyn BufRead + Send>,
}

impl DmStream {
    /// Read up to the `event: live` marker that ends the backfill, and keep the newest
    /// `max_dms` verified inbound DMs.
    ///
    /// Stops early at `deadline`, or if the stream stalls, ends or fails. What had arrived by
    /// then is kept, and [`Drain::end`] says why there may be more. An event that is too
    /// large is skipped and counted, and so are DMs older than the newest `max_dms`.
    ///
    /// `x0xd` also sends the marker if it could not read its own history, so not even
    /// [`DrainEnd::Live`] proves that there is nothing else.
    pub fn collect_bounded(&mut self, max_dms: usize, deadline: Duration) -> Drain {
        let deadline = Instant::now() + deadline;
        let mut dms: VecDeque<InboundDm> = VecDeque::new();
        let mut evicted_ids = Vec::new();
        let (mut evicted_unidentified, mut stored, mut oversized) = (0, 0, 0);
        let end = loop {
            let (event, is_stored) = self.read_event(deadline);
            stored += usize::from(is_stored);
            match event {
                SseEvent::Dm(dm) => {
                    dms.push_back(dm);
                    if dms.len() > max_dms {
                        match dms.pop_front().and_then(|oldest| oldest.msg_id) {
                            Some(id) if evicted_ids.len() < MAX_SSE_BACKFILL => {
                                evicted_ids.push(id);
                            }
                            _ => evicted_unidentified += 1,
                        }
                    }
                }
                SseEvent::Oversized => oversized += 1,
                SseEvent::Ignored => {}
                SseEvent::End(end) => break end,
            }
        };
        Drain {
            dms: dms.into(),
            evicted_ids,
            evicted_unidentified,
            stored,
            oversized,
            end,
        }
    }

    /// [`Self::collect_bounded`] with a default of 1000 DMs and 5 s.
    pub fn collect_all(&mut self) -> Drain {
        self.collect_bounded(1000, Duration::from_secs(5))
    }

    /// Read lines until an event is complete, or the stream ends. Also says whether the event
    /// was a stored DM, whatever became of it.
    ///
    /// `deadline` is checked before every refill so keepalive comments, never-terminated
    /// events, or dripped bytes cannot outlast it.
    fn read_event(&mut self, deadline: Instant) -> (SseEvent, bool) {
        let mut name: Option<String> = None;
        let mut data: Option<String> = None;
        let mut oversized = false;
        loop {
            let pending = oversized || name.is_some() || data.is_some();
            let line = match read_sse_line(&mut self.reader, deadline) {
                SseLine::Text(line) => line,
                SseLine::TooLong => {
                    oversized = true;
                    data = None;
                    continue;
                }
                // An event that lacks only the blank line after it is complete enough. The
                // next read reports the end.
                SseLine::End(DrainEnd::Closed) if pending => String::new(),
                SseLine::End(end) => return (SseEvent::End(end), false),
            };
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if pending {
                    let event = decode_event(name.as_deref(), data.as_deref(), oversized);
                    return (event, name.as_deref() == Some(STORED_DM_EVENT));
                }
            } else if let Some(rest) = line.strip_prefix("event:") {
                name = Some(rest.trim().to_owned());
            } else if let Some(rest) = line.strip_prefix("data:") {
                let piece = rest.strip_prefix(' ').unwrap_or(rest);
                let len = data.as_ref().map_or(0, |data| data.len() + 1);
                if oversized || len + piece.len() > MAX_SSE_EVENT_BYTES {
                    oversized = true;
                    data = None;
                } else if let Some(data) = &mut data {
                    data.push('\n');
                    data.push_str(piece);
                } else {
                    data = Some(piece.to_owned());
                }
            }
        }
    }
}

fn decode_event(name: Option<&str>, data: Option<&str>, oversized: bool) -> SseEvent {
    match name {
        Some("live") => SseEvent::End(DrainEnd::Live),
        Some("direct_message" | STORED_DM_EVENT) | None => {
            if oversized {
                return SseEvent::Oversized;
            }
            // Skip an undecodable one instead of giving up on the entire stream.
            data.and_then(decode_dm)
                .map_or(SseEvent::Ignored, SseEvent::Dm)
        }
        Some(_) => SseEvent::Ignored,
    }
}

/// The DM in the `data` of an event, if it is inbound and verified.
fn decode_dm(data: &str) -> Option<InboundDm> {
    let event: WireSseDmEvent = serde_json::from_str(data).ok()?;
    if !event.verified || event.direction.is_some_and(|dir| dir != "inbound") {
        return None;
    }
    let sender = event.sender?;
    let payload = BASE64_STANDARD.decode(event.payload).ok()?;
    // Checked before UTF-8, so a damaged envelope is still handled as an envelope.
    let body = if let Some(raw) = payload.strip_prefix(ENVELOPE_DM_PREFIX) {
        InboundBody::Envelope(SealedEnvelope::from_bytes(raw.to_vec()))
    } else {
        InboundBody::Text(UntrustedText::from_external(
            String::from_utf8(payload).ok()?,
        ))
    };
    Some(InboundDm {
        sender,
        verified: true,
        // 64 hex characters, like an agent id.
        msg_id: event
            .msg_id
            .as_str()
            .and_then(|hex| AgentId::parse(hex).ok())
            .map(|id| *id.as_bytes()),
        received_at_ms: event.received_at.as_u64(),
        body,
    })
}

/// Read one SSE line, dropping one that is too long. `deadline` is checked before every
/// refill; the wait inside one refill is bounded by the transport's stream read timeout.
fn read_sse_line<R: BufRead + ?Sized>(reader: &mut R, deadline: Instant) -> SseLine {
    let mut raw = Vec::new();
    let mut too_long = false;
    let mut comment = false;
    loop {
        let in_time = |_: &R| Ok(Instant::now() < deadline);
        match read_line_guarded(reader, MAX_SSE_EVENT_BYTES, &mut raw, in_time) {
            Ok(true) => {}
            Ok(false) => return SseLine::End(DrainEnd::Deadline),
            Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                return SseLine::End(DrainEnd::Stalled);
            }
            Err(e) => return SseLine::End(DrainEnd::Failed(X0xError::Io(e.to_string()))),
        }
        if raw.len() <= MAX_SSE_EVENT_BYTES {
            break;
        }
        if !too_long {
            too_long = true;
            comment = raw.starts_with(b":");
        }
        if raw.ends_with(b"\n") {
            break;
        }
        raw.clear();
    }
    if comment {
        SseLine::Text(":".to_owned())
    } else if too_long {
        SseLine::TooLong
    } else if raw.is_empty() {
        SseLine::End(DrainEnd::Closed)
    } else {
        String::from_utf8(raw).map_or(
            SseLine::End(DrainEnd::Failed(X0xError::MalformedHttp(
                "non-utf8 SSE line",
            ))),
            SseLine::Text,
        )
    }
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

/// Why `x0xd` refused a request, given the body of a 403, if it says so. It is never about a
/// token that it does not know, which gets a 401.
fn refusal(body: &[u8]) -> Option<String> {
    let ErrorResponse { error } = serde_json::from_slice(body).ok()?;
    Some(error)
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
        Ok(DmStream { reader })
    }

    /// `GET /direct/events?backfill=<limit>` (bounded backfill replay + `live` marker)
    pub fn dm_events_backfill(&self, limit: usize) -> Result<DmStream, X0xError> {
        let reader = self
            .transport
            .stream(&WireRequest::direct_events(Some(limit)))?;
        Ok(DmStream { reader })
    }

    /// `GET /direct/receipts/{logical_id}?agent_id=<hex>`
    pub fn dm_receipt(&self, logical_id: &str, to: &AgentId) -> Result<Receipt, X0xError> {
        let req = WireRequest::direct_receipt(logical_id, *to)?;
        let resp = self.transport.call(&req)?;
        match resp.status {
            200 => serde_json::from_slice(&resp.body).map_err(|e| X0xError::from_serde_json(&e)),
            403 => {
                Err(refusal(&resp.body)
                    .map_or(X0xError::HttpStatus { status: 403 }, X0xError::Refused))
            }
            status => Err(X0xError::HttpStatus { status }),
        }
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
            403 => match refusal(&resp.body) {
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
        for line in [
            &b": ping\n"[..],
            b"event: direct_message\n",
            b"endless line",
        ] {
            let (tx, rx) = mpsc::channel();
            // Run off-thread so a regression fails the test instead of hanging it.
            thread::spawn(move || {
                let mut stream = DmStream {
                    reader: Box::new(BufReader::new(RepeatLine { line, pos: 0 })),
                };
                let start = Instant::now();
                let drain = stream.collect_bounded(10, Duration::from_millis(100));
                let _ = tx.send((drain, start.elapsed()));
            });
            let (drain, elapsed) = rx
                .recv_timeout(Duration::from_secs(5))
                .expect("collect_bounded must return at its deadline");
            assert_eq!(drain.end, DrainEnd::Deadline);
            assert!(drain.dms.is_empty());
            assert!(elapsed >= Duration::from_millis(100));
            assert!(elapsed < Duration::from_secs(2), "took {elapsed:?}");
        }
    }
}
