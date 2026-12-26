use std::io::{BufRead, Cursor};
use std::sync::{Arc, Mutex};

use crate::types::{WireRequest, WireResponse, X0xError, X0xTransport};

/// Record of an HTTP request issued through `MockTransport`.
#[derive(Debug, Clone)]
pub struct RecordedCall {
    pub method: String,
    pub path: String,
    pub body: Option<Vec<u8>>,
}

struct MockState {
    calls: Vec<RecordedCall>,
    send_status: u16,
    send_body_override: Option<Vec<u8>>,
    send_error: Option<fn() -> X0xError>,
    sse_payload: String,
    agent_id_hex: String,
}

/// Deterministic in-memory `X0xTransport` mirroring the real `x0xd` wire contract.
#[derive(Clone)]
pub struct MockTransport {
    state: Arc<Mutex<MockState>>,
}

impl MockTransport {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(MockState {
                calls: Vec::new(),
                send_status: 200,
                send_body_override: None,
                send_error: None,
                // No stored DMs.
                sse_payload: "event: live\ndata: {}\n\n".to_owned(),
                agent_id_hex: "11".repeat(32),
            })),
        }
    }

    pub fn set_send_status(&self, status: u16) {
        if let Ok(mut g) = self.state.lock() {
            g.send_status = status;
            g.send_body_override = None;
            g.send_error = None;
        }
    }

    pub fn set_send_response(&self, status: u16, body: Vec<u8>) {
        if let Ok(mut g) = self.state.lock() {
            g.send_status = status;
            g.send_body_override = Some(body);
            g.send_error = None;
        }
    }

    pub fn set_send_error(&self, err_fn: fn() -> X0xError) {
        if let Ok(mut g) = self.state.lock() {
            g.send_error = Some(err_fn);
        }
    }

    pub fn set_sse_payload(&self, payload: String) {
        if let Ok(mut g) = self.state.lock() {
            g.sse_payload = payload;
        }
    }

    pub fn recorded_calls(&self) -> Vec<RecordedCall> {
        self.state
            .lock()
            .map(|g| g.calls.clone())
            .unwrap_or_default()
    }
}

impl Default for MockTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl X0xTransport for MockTransport {
    fn call(&self, req: &WireRequest) -> Result<WireResponse, X0xError> {
        let path = req.path_and_query();
        let method = req.method().to_owned();
        let mut guard = self
            .state
            .lock()
            .map_err(|_| X0xError::PreSendIo("mock lock poisoned".to_owned()))?;
        guard.calls.push(RecordedCall {
            method: method.clone(),
            path: path.clone(),
            body: req.body().map(|b| b.to_vec()),
        });

        let (status, body) = match (method.as_str(), path.as_str()) {
            ("GET", "/health") => (
                200,
                br#"{"ok":true,"status":"healthy","version":"mock-0.65.0","peers":1,"send_ready_peers":1,"uptime_secs":42,"unsigned_group_cards_refused":0}"#
                    .to_vec(),
            ),
            ("GET", "/status") => (
                200,
                format!(
                    r#"{{"ok":true,"status":"connected","version":"mock-0.65.0","uptime_secs":42,"api_address":"127.0.0.1:12700","external_addrs":[],"agent_id":"{}","peers":1,"send_ready_peers":1,"revocation_resync_required":false,"warnings":[]}}"#,
                    guard.agent_id_hex
                )
                .into_bytes(),
            ),
            ("GET", "/agent") => (
                200,
                format!(r#"{{"ok":true,"agent_id":"{}"}}"#, guard.agent_id_hex).into_bytes(),
            ),
            ("GET", p) if p.starts_with("/direct/receipts/") => {
                let rest = p.trim_start_matches("/direct/receipts/");
                let (logical_id, query) = rest.split_once('?').unwrap_or((rest, ""));
                let agent_hex = query
                    .strip_prefix("agent_id=")
                    .unwrap_or(&guard.agent_id_hex);
                (
                    200,
                    format!(
                        r#"{{"ok":true,"logical_id":"{logical_id}","agent_id":"{agent_hex}","request_id":"{}","status":"delivered"}}"#,
                        "aa".repeat(16)
                    )
                    .into_bytes(),
                )
            }
            ("POST", "/direct/send") => {
                if let Some(err_fn) = guard.send_error {
                    return Err(err_fn());
                }
                let st = guard.send_status;
                let b = if let Some(ref custom) = guard.send_body_override {
                    custom.clone()
                } else if st == 202 {
                    format!(
                        r#"{{"ok":true,"outcome":"queued","logical_id":"mock-1","agent_id":"{}","request_id":"{}","deliver_until_ms":9999999999999}}"#,
                        guard.agent_id_hex,
                        "bb".repeat(16)
                    )
                    .into_bytes()
                } else if st == 200 {
                    format!(
                        r#"{{"ok":true,"path":"gossip_inbox","retries_used":0,"request_id":"{}","require_ack":null,"last_ack_publish_ms":null,"ack_publish_route_failed":0}}"#,
                        "cc".repeat(16)
                    )
                    .into_bytes()
                } else {
                    br#"{"ok":false,"error":"send_failed","detail":"mock error"}"#.to_vec()
                };
                (st, b)
            }
            _ => (404, br#"{"ok":false,"error":"not_found"}"#.to_vec()),
        };

        Ok(WireResponse { status, body })
    }

    fn stream(&self, req: &WireRequest) -> Result<Box<dyn BufRead + Send>, X0xError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| X0xError::PreSendIo("mock lock poisoned".to_owned()))?;
        guard.calls.push(RecordedCall {
            method: req.method().to_owned(),
            path: req.path_and_query(),
            body: req.body().map(|b| b.to_vec()),
        });
        let data = guard.sse_payload.as_bytes().to_vec();
        Ok(Box::new(Cursor::new(data)))
    }
}
