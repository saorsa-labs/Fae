use std::fmt;
use std::io::BufRead;
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::str::FromStr;

use fae_gate::GateError;
use fae_membrane::AgentId;
use thiserror::Error;
use zeroize::Zeroizing;

/// Hard response body cap for synchronous x0xd HTTP calls (64 KiB).
pub const MAX_HTTP_BODY_BYTES: usize = 64 * 1024;

/// Hard line byte cap for SSE streaming lines (64 KiB).
pub const MAX_SSE_LINE_BYTES: usize = 64 * 1024;

/// Closed allowlist of routes that `fae-x0x` can ever construct.
///
/// Snapshot-tested to ensure `/exec/*`, `/acl/*`, `/shutdown`, and `/rider/*`
/// can never be reached.
pub const ALLOWED_ROUTE_SNAPSHOT: &[(&str, &str)] = &[
    ("GET", "/health"),
    ("GET", "/status"),
    ("GET", "/agent"),
    ("GET", "/direct/events"),
    ("GET", "/direct/receipt"),
    ("POST", "/direct/send"),
];

/// Errors returned by `fae-x0x`.
#[derive(Debug, Error)]
pub enum X0xError {
    #[error("invalid loopback address: must be an IP literal on 127.0.0.0/8 or ::1 with port")]
    InvalidLoopbackAddr,
    #[error("API token file has insecure permissions (must not be group/other readable)")]
    InsecureTokenFilePermissions,
    #[error("invalid API token (empty or contains control characters)")]
    InvalidApiToken,
    #[error("invalid query parameter for allowlisted route")]
    InvalidQueryParam,
    #[error("HTTP redirect rejected (status {0})")]
    RedirectRejected(u16),
    #[error("HTTP response exceeded maximum allowed size ({max} bytes)")]
    ResponseTooLarge { max: usize },
    #[error("SSE stream line exceeded maximum allowed size ({max} bytes)")]
    SseLineTooLarge { max: usize },
    #[error("malformed HTTP response: {0}")]
    MalformedHttp(&'static str),
    #[error("unexpected HTTP status {status}")]
    HttpStatus { status: u16 },
    #[error("JSON decode error ({category} at line {line}, column {column})")]
    JsonDecode {
        category: &'static str,
        line: usize,
        column: usize,
    },
    #[error("I/O error: {0}")]
    Io(String),
    #[error("gate error: {0}")]
    Gate(#[from] GateError),
}

impl X0xError {
    pub(crate) fn from_serde_json(err: &serde_json::Error) -> Self {
        let category = match err.classify() {
            serde_json::error::Category::Io => "io",
            serde_json::error::Category::Syntax => "syntax",
            serde_json::error::Category::Data => "data",
            serde_json::error::Category::Eof => "eof",
        };
        Self::JsonDecode {
            category,
            line: err.line(),
            column: err.column(),
        }
    }
}

/// Strictly validated loopback socket address (IP literal only; no DNS, no `"localhost"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopbackAddr(SocketAddr);

impl LoopbackAddr {
    /// Parse an IP literal `ip:port` and verify strict loopback (`127.0.0.0/8` or `::1`).
    pub fn parse(raw: &str) -> Result<Self, X0xError> {
        let addr = SocketAddr::from_str(raw).map_err(|_| X0xError::InvalidLoopbackAddr)?;
        let is_loopback = match addr.ip() {
            IpAddr::V4(v4) => v4.is_loopback(),
            // Ipv6Addr::is_loopback() matches ONLY `::1` (rejects IPv4-mapped `::ffff:*`).
            IpAddr::V6(v6) => v6.is_loopback(),
        };
        if !is_loopback {
            return Err(X0xError::InvalidLoopbackAddr);
        }
        Ok(Self(addr))
    }

    pub const fn socket_addr(&self) -> SocketAddr {
        self.0
    }
}

/// Zeroized-on-drop bearer token with redacted `Debug` output.
#[derive(Clone)]
pub struct ApiToken(Zeroizing<String>);

impl ApiToken {
    /// Validate and wrap an API token string.
    pub fn from_string(raw: String) -> Result<Self, X0xError> {
        let trimmed = raw.trim_end_matches(['\r', '\n']).to_owned();
        if trimmed.is_empty()
            || trimmed
                .bytes()
                .any(|b| b <= 0x20 || b == 0x7F || b == b'\r' || b == b'\n')
        {
            return Err(X0xError::InvalidApiToken);
        }
        Ok(Self(Zeroizing::new(trimmed)))
    }

    /// Load an API token from disk, refusing group- or world-readable files on Unix.
    pub fn load_from_file(path: &Path) -> Result<Self, X0xError> {
        let meta = std::fs::metadata(path).map_err(|e| X0xError::Io(e.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if (meta.permissions().mode() & 0o077) != 0 {
                return Err(X0xError::InsecureTokenFilePermissions);
            }
        }
        #[cfg(not(unix))]
        let _ = meta;

        let contents = std::fs::read_to_string(path).map_err(|e| X0xError::Io(e.to_string()))?;
        Self::from_string(contents)
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ApiToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiToken([REDACTED])")
    }
}

/// Closed private route allowlist. No caller can fabricate arbitrary paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Route {
    Health,
    Status,
    Agent,
    DirectEvents,
    DirectReceipt { logical_id: String, to: AgentId },
    DirectSend,
}

/// Allowlist-by-construction HTTP request. Constructible only inside `fae-x0x`.
#[derive(Debug, Clone)]
pub struct WireRequest {
    route: Route,
    body: Option<Vec<u8>>,
}

impl WireRequest {
    pub(crate) fn health() -> Self {
        Self {
            route: Route::Health,
            body: None,
        }
    }

    pub(crate) fn status() -> Self {
        Self {
            route: Route::Status,
            body: None,
        }
    }

    pub(crate) fn agent() -> Self {
        Self {
            route: Route::Agent,
            body: None,
        }
    }

    pub(crate) fn direct_events() -> Self {
        Self {
            route: Route::DirectEvents,
            body: None,
        }
    }

    pub(crate) fn direct_receipt(logical_id: &str, to: AgentId) -> Result<Self, X0xError> {
        if logical_id.is_empty()
            || logical_id.len() > 128
            || !logical_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(X0xError::InvalidQueryParam);
        }
        Ok(Self {
            route: Route::DirectReceipt {
                logical_id: logical_id.to_owned(),
                to,
            },
            body: None,
        })
    }

    pub(crate) fn direct_send(body: Vec<u8>) -> Self {
        Self {
            route: Route::DirectSend,
            body: Some(body),
        }
    }

    pub fn method(&self) -> &'static str {
        match &self.route {
            Route::Health
            | Route::Status
            | Route::Agent
            | Route::DirectEvents
            | Route::DirectReceipt { .. } => "GET",
            Route::DirectSend => "POST",
        }
    }

    pub fn path_and_query(&self) -> String {
        match &self.route {
            Route::Health => "/health".to_owned(),
            Route::Status => "/status".to_owned(),
            Route::Agent => "/agent".to_owned(),
            Route::DirectEvents => "/direct/events".to_owned(),
            Route::DirectReceipt { logical_id, to } => {
                format!("/direct/receipt?logical_id={logical_id}&to={}", to.to_hex())
            }
            Route::DirectSend => "/direct/send".to_owned(),
        }
    }

    pub fn body(&self) -> Option<&[u8]> {
        self.body.as_deref()
    }
}

/// Raw HTTP response returned by an `X0xTransport`.
#[derive(Debug, Clone)]
pub struct WireResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

/// Transport abstraction allowing pure-Rust loopback HTTP or deterministic mocks.
pub trait X0xTransport: Send + Sync {
    fn call(&self, req: &WireRequest) -> Result<WireResponse, X0xError>;
    fn stream(&self, req: &WireRequest) -> Result<Box<dyn BufRead + Send>, X0xError>;
}
