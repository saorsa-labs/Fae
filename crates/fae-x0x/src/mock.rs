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
    sse_payload: String,
    agent_id_hex: String,
}

/// Deterministic in-memory `X0xTransport` for tests and `--transport mock`.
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
                sse_payload: String::new(),
                agent_id_hex: "11".repeat(32),
            })),
        }
    }

    pub fn set_send_status(&self, status: u16) {
        if let Ok(mut g) = self.state.lock() {
            g.send_status = status;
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
            .map_err(|_| X0xError::Io("mock lock poisoned".to_owned()))?;
        guard.calls.push(RecordedCall {
            method: method.clone(),
            path: path.clone(),
            body: req.body().map(|b| b.to_vec()),
        });

        let (status, body) = match (method.as_str(), path.as_str()) {
            ("GET", "/health") => (200, br#"{"status":"ok","version":"mock-0.1"}"#.to_vec()),
            ("GET", "/status") => (
                200,
                br#"{"connected_peers":0,"mode":"mock","healthy":true}"#.to_vec(),
            ),
            ("GET", "/agent") => (
                200,
                format!(r#"{{"agent_id":"{}"}}"#, guard.agent_id_hex).into_bytes(),
            ),
            ("GET", p) if p.starts_with("/direct/receipt") => {
                (200, br#"{"delivered":true,"state":"committed"}"#.to_vec())
            }
            ("POST", "/direct/send") => {
                let st = guard.send_status;
                let b = if st == 202 {
                    br#"{"status":"queued"}"#.to_vec()
                } else {
                    br#"{"status":"sent"}"#.to_vec()
                };
                (st, b)
            }
            _ => (404, br#"{"error":"not_found"}"#.to_vec()),
        };

        Ok(WireResponse { status, body })
    }

    fn stream(&self, req: &WireRequest) -> Result<Box<dyn BufRead + Send>, X0xError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| X0xError::Io("mock lock poisoned".to_owned()))?;
        guard.calls.push(RecordedCall {
            method: req.method().to_owned(),
            path: req.path_and_query(),
            body: req.body().map(|b| b.to_vec()),
        });
        let data = guard.sse_payload.as_bytes().to_vec();
        Ok(Box::new(Cursor::new(data)))
    }
}
