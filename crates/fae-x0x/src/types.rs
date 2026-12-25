use std::fmt;
use std::fs::OpenOptions;
use std::io::{BufRead, Read};
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::str::FromStr;

use fae_gate::GateError;
use fae_membrane::AgentId;
use thiserror::Error;
use zeroize::{Zeroize, Zeroizing};

/// Hard response body cap for synchronous x0xd HTTP calls (64 KiB).
pub const MAX_HTTP_BODY_BYTES: usize = 64 * 1024;

/// Hard byte cap for one SSE event, and so for one line of it (96 KiB).
///
/// The largest DM that `x0xd` accepts has a payload of 49,152 bytes. That is 64 KiB of
/// base64, which leaves 32 KiB for the rest of the event.
pub const MAX_SSE_EVENT_BYTES: usize = 96 * 1024;

/// Maximum allowed size of an API token file on disk (4 KiB).
const MAX_TOKEN_FILE_BYTES: usize = 4 * 1024;

/// Maximum backfill limit accepted for `GET /direct/events?backfill=N`. `x0xd` replays no
/// more than this many of its newest stored DMs, whether received or sent.
pub const MAX_SSE_BACKFILL: usize = 500;

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
const UNIX_O_NOFOLLOW: Option<i32> = Some(0x0100);

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64"
    )
))]
const UNIX_O_NOFOLLOW: Option<i32> = Some(0o400_000);

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc64",
        target_arch = "powerpc"
    )
))]
const UNIX_O_NOFOLLOW: Option<i32> = Some(0o100_000);

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "loongarch64",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc64",
                target_arch = "powerpc"
            )
        )
    ))
))]
const UNIX_O_NOFOLLOW: Option<i32> = None;

/// `O_NONBLOCK`, so opening a FIFO swapped in after the `lstat` check cannot hang.
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
const UNIX_O_NONBLOCK: Option<i32> = Some(0x0004);

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc64",
        target_arch = "powerpc"
    )
))]
const UNIX_O_NONBLOCK: Option<i32> = Some(0o4000);

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "loongarch64",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc64",
                target_arch = "powerpc"
            )
        )
    ))
))]
const UNIX_O_NONBLOCK: Option<i32> = None;

/// Flags added to every Unix open: never follow a symlink, never block on a FIFO.
#[cfg(unix)]
fn unix_open_flags() -> i32 {
    UNIX_O_NOFOLLOW.unwrap_or(0) | UNIX_O_NONBLOCK.unwrap_or(0)
}

/// Closed allowlist of routes that `fae-x0x` can ever construct.
///
/// Snapshot-tested to ensure `/exec/*`, `/acl/*`, `/shutdown`, and `/rider/*`
/// can never be reached.
pub const ALLOWED_ROUTE_SNAPSHOT: &[(&str, &str)] = &[
    ("GET", "/health"),
    ("GET", "/status"),
    ("GET", "/agent"),
    ("GET", "/direct/events"),
    ("GET", "/direct/receipts/{logical_id}"),
    ("POST", "/direct/send"),
];

/// Errors returned by `fae-x0x`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum X0xError {
    #[error(
        "invalid loopback address: must be an IP literal on 127.0.0.0/8 or ::1 with non-zero port"
    )]
    InvalidLoopbackAddr,
    #[error("API token file has insecure permissions (must not be group/other readable)")]
    InsecureTokenFilePermissions,
    #[error("invalid API token (empty, too large, non-regular file, or contains non-visible-ASCII bytes)")]
    InvalidApiToken,
    #[error("invalid query parameter for allowlisted route")]
    InvalidQueryParam,
    #[error("pre-send connection/setup I/O error: {0}")]
    PreSendIo(String),
    #[error("pre-send request serialization error: {0}")]
    PreSendSerialize(String),
    #[error("HTTP redirect rejected (status {0})")]
    RedirectRejected(u16),
    #[error("HTTP response exceeded maximum allowed size ({max} bytes)")]
    ResponseTooLarge { max: usize },
    #[error("malformed HTTP response: {0}")]
    MalformedHttp(&'static str),
    #[error("unexpected HTTP status {status}")]
    HttpStatus { status: u16 },
    /// HTTP 403, with the reason that `x0xd` gave.
    #[error("x0xd refused the request: {0}")]
    Refused(String),
    #[error("JSON decode error ({category} at line {line}, column {column})")]
    JsonDecode {
        category: &'static str,
        line: usize,
        column: usize,
    },
    #[error("post-send I/O error: {0}")]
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

    /// True if `x0xd` could not be reached, or did not accept the API token. Then nothing
    /// was asked of it, and the answer lies with `x0xd` or its token.
    ///
    /// Not true of a 403: `x0xd` knows the token then, but does not allow the request.
    pub fn is_unreachable_or_unauthorised(&self) -> bool {
        matches!(self, Self::PreSendIo(_) | Self::HttpStatus { status: 401 })
    }

    /// True if `x0xd` understood the request, but does not allow it.
    pub fn is_refused(&self) -> bool {
        matches!(self, Self::Refused(_) | Self::HttpStatus { status: 403 })
    }

    /// Returns `true` ONLY when this error proves no request was committed by
    /// `x0xd` (safe to settle as `Outcome::Failed`).
    ///
    /// Any post-send I/O error, timeout, malformed HTTP/JSON response, HTTP 408,
    /// redirect, or 5xx response returns `false` and MUST be settled as
    /// `Outcome::Unknown` so callers do not blindly duplicate an irreversible DM.
    pub fn is_definitively_not_sent(&self) -> bool {
        match self {
            Self::InvalidLoopbackAddr
            | Self::InsecureTokenFilePermissions
            | Self::InvalidApiToken
            | Self::InvalidQueryParam
            | Self::PreSendIo(_)
            | Self::PreSendSerialize(_)
            | Self::Refused(_)
            | Self::Gate(_) => true,
            Self::HttpStatus { status } => (400..=499).contains(status) && *status != 408,
            Self::RedirectRejected(_)
            | Self::ResponseTooLarge { .. }
            | Self::MalformedHttp(_)
            | Self::JsonDecode { .. }
            | Self::Io(_) => false,
        }
    }
}

/// Strictly validated loopback socket address (IP literal only; no DNS, no `"localhost"`, non-zero port).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopbackAddr(SocketAddr);

impl LoopbackAddr {
    /// Parse an IP literal `ip:port` and verify strict loopback (`127.0.0.0/8` or `::1`)
    /// with a non-zero port.
    pub fn parse(raw: &str) -> Result<Self, X0xError> {
        let addr = SocketAddr::from_str(raw).map_err(|_| X0xError::InvalidLoopbackAddr)?;
        if addr.port() == 0 {
            return Err(X0xError::InvalidLoopbackAddr);
        }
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
    /// Validate and wrap an API token string, zeroizing the owned buffer in place
    /// on both success and error.
    pub fn from_string(raw: String) -> Result<Self, X0xError> {
        Self::from_zeroizing(Zeroizing::new(raw))
    }

    /// Validate and wrap a `Zeroizing<String>` bearer token without leaving
    /// unzeroized copies. Requires strictly visible ASCII (`0x21..=0x7E`).
    pub fn from_zeroizing(mut raw: Zeroizing<String>) -> Result<Self, X0xError> {
        while raw.ends_with('\n') || raw.ends_with('\r') {
            raw.pop();
        }
        if raw.is_empty()
            || raw.len() > MAX_TOKEN_FILE_BYTES
            || !raw.bytes().all(|b| (0x21..=0x7E).contains(&b))
        {
            return Err(X0xError::InvalidApiToken);
        }
        Ok(Self(raw))
    }

    /// Load an API token from disk in a single open: rejects symlinks (`O_NOFOLLOW`),
    /// FIFOs (`O_NONBLOCK`) and other non-regular files, oversized files, and group/world-readable Unix modes,
    /// reading directly into a zeroized buffer.
    pub fn load_from_file(path: &Path) -> Result<Self, X0xError> {
        match std::fs::symlink_metadata(path) {
            Ok(sm) => {
                // Also rejects FIFOs/devices up front, since `open()` could block on them.
                if !sm.file_type().is_file() {
                    return Err(X0xError::InvalidApiToken);
                }
            }
            Err(e) => return Err(X0xError::PreSendIo(e.to_string())),
        }
        Self::open_and_read(path)
    }

    /// Open and validate through one descriptor. Safe even if `path` was swapped
    /// for a symlink or FIFO after the check in [`Self::load_from_file`].
    fn open_and_read(path: &Path) -> Result<Self, X0xError> {
        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(unix_open_flags());
        }
        let file = opts
            .open(path)
            .map_err(|e| X0xError::PreSendIo(e.to_string()))?;

        let meta = file
            .metadata()
            .map_err(|e| X0xError::PreSendIo(e.to_string()))?;
        if !meta.is_file() {
            return Err(X0xError::InvalidApiToken);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if (meta.permissions().mode() & 0o077) != 0 {
                return Err(X0xError::InsecureTokenFilePermissions);
            }
        }

        let mut buf = Zeroizing::new(Vec::new());
        let mut limited = file.take((MAX_TOKEN_FILE_BYTES.saturating_add(1)) as u64);
        limited
            .read_to_end(&mut buf)
            .map_err(|e| X0xError::PreSendIo(e.to_string()))?;
        if buf.len() > MAX_TOKEN_FILE_BYTES {
            return Err(X0xError::InvalidApiToken);
        }

        let raw_bytes = std::mem::take(&mut *buf);
        let raw_str = match String::from_utf8(raw_bytes) {
            Ok(s) => Zeroizing::new(s),
            Err(err) => {
                let mut invalid = err.into_bytes();
                invalid.zeroize();
                return Err(X0xError::InvalidApiToken);
            }
        };
        Self::from_zeroizing(raw_str)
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
    DirectEvents { backfill: Option<usize> },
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

    pub(crate) fn direct_events(backfill: Option<usize>) -> Self {
        let clamped = backfill.map(|n| n.min(MAX_SSE_BACKFILL));
        Self {
            route: Route::DirectEvents { backfill: clamped },
            body: None,
        }
    }

    pub(crate) fn direct_receipt(logical_id: &str, to: AgentId) -> Result<Self, X0xError> {
        // Matches x0x::dm::DmLogicalId::parse: 1..=128 chars of [a-z0-9._:-].
        if logical_id.is_empty()
            || logical_id.len() > 128
            || !logical_id.bytes().all(|b| {
                matches!(
                    b,
                    b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b':'
                )
            })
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
            | Route::DirectEvents { .. }
            | Route::DirectReceipt { .. } => "GET",
            Route::DirectSend => "POST",
        }
    }

    pub fn path_and_query(&self) -> String {
        match &self.route {
            Route::Health => "/health".to_owned(),
            Route::Status => "/status".to_owned(),
            Route::Agent => "/agent".to_owned(),
            Route::DirectEvents { backfill: None } => "/direct/events".to_owned(),
            Route::DirectEvents { backfill: Some(n) } => format!("/direct/events?backfill={n}"),
            Route::DirectReceipt { logical_id, to } => {
                format!("/direct/receipts/{logical_id}?agent_id={}", to.to_hex())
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn fifo_swapped_in_after_the_lstat_check_is_rejected_without_blocking() {
        let path = std::env::temp_dir().join(format!("fae-token-swap-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        assert!(std::process::Command::new("mkfifo")
            .arg(&path)
            .status()
            .expect("mkfifo")
            .success());
        let (tx, rx) = std::sync::mpsc::channel();
        let target = path.clone();
        // Off-thread so a blocking open fails the test instead of hanging it.
        std::thread::spawn(move || tx.send(ApiToken::open_and_read(&target)));
        let res = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("open must not block on a FIFO");
        assert!(matches!(res, Err(X0xError::InvalidApiToken)));
        let _ = std::fs::remove_file(&path);
    }
}
