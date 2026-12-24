use std::fmt::Write as _;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use zeroize::Zeroizing;

use crate::types::{
    ApiToken, LoopbackAddr, WireRequest, WireResponse, X0xError, X0xTransport, MAX_HTTP_BODY_BYTES,
};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_TRAILER_BYTES: usize = 4 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const IO_TIMEOUT: Duration = Duration::from_secs(10);
/// Must exceed `x0xd`'s 16 s `/direct/send` budget (2 attempts x 8 s).
const DEFAULT_CALL_DEADLINE: Duration = Duration::from_secs(20);
const STREAM_READ_TIMEOUT: Duration = Duration::from_secs(2);

/// Pure-Rust loopback-only HTTP/1.1 transport over `std::net::TcpStream`.
#[derive(Debug, Clone)]
pub struct LoopbackHttp {
    addr: LoopbackAddr,
    token: Option<ApiToken>,
    call_deadline: Duration,
    stream_read_timeout: Duration,
}

impl LoopbackHttp {
    pub fn new(addr: LoopbackAddr, token: Option<ApiToken>) -> Self {
        Self {
            addr,
            token,
            call_deadline: DEFAULT_CALL_DEADLINE,
            stream_read_timeout: STREAM_READ_TIMEOUT,
        }
    }

    /// Override the overall wall-clock deadline for synchronous HTTP calls.
    pub fn with_call_deadline(mut self, deadline: Duration) -> Self {
        self.call_deadline = deadline.max(Duration::from_millis(1));
        self
    }

    /// Override the per-read timeout for streaming SSE endpoints.
    pub fn with_stream_read_timeout(mut self, timeout: Duration) -> Self {
        self.stream_read_timeout = timeout.max(Duration::from_millis(1));
        self
    }

    fn connect_and_send(
        &self,
        req: &WireRequest,
        accept: &str,
        deadline: Instant,
    ) -> Result<(u16, bool, Option<usize>, BufReader<TcpStream>), X0xError> {
        let mut stream = TcpStream::connect_timeout(&self.addr.socket_addr(), CONNECT_TIMEOUT)
            .map_err(|e| X0xError::PreSendIo(e.to_string()))?;
        let write_timeout = remaining_until(deadline)?.min(IO_TIMEOUT);
        stream
            .set_write_timeout(Some(write_timeout))
            .map_err(|e| X0xError::PreSendIo(e.to_string()))?;

        let path = req.path_and_query();
        let host = self.addr.socket_addr();
        // Pre-size so the buffer never reallocates once the token is written: a
        // reallocation would free the old copy without zeroizing it. The fixed
        // request line and header text fits in 256 bytes; the path and token vary.
        let token_len = self.token.as_ref().map_or(0, |t| t.as_str().len());
        let capacity = 256 + path.len() + token_len;
        let mut wire = Zeroizing::new(String::with_capacity(capacity));
        let _ = write!(
            wire,
            "{} {} HTTP/1.1\r\nHost: {}\r\nAccept: {}\r\nConnection: close\r\n",
            req.method(),
            path,
            host,
            accept
        );
        if let Some(ref token) = self.token {
            wire.push_str("Authorization: Bearer ");
            wire.push_str(token.as_str());
            wire.push_str("\r\n");
        }
        if let Some(body) = req.body() {
            wire.push_str("Content-Type: application/json\r\n");
            let _ = write!(wire, "Content-Length: {}\r\n", body.len());
        }
        wire.push_str("\r\n");

        // Any I/O failure from here onward occurs while or after bytes hit the socket.
        stream
            .write_all(wire.as_bytes())
            .map_err(|e| X0xError::Io(e.to_string()))?;
        drop(wire);
        if let Some(body) = req.body() {
            stream
                .write_all(body)
                .map_err(|e| X0xError::Io(e.to_string()))?;
        }
        stream.flush().map_err(|e| X0xError::Io(e.to_string()))?;

        let mut reader = BufReader::new(stream);
        let (status, chunked, content_length) = read_response_head(&mut reader, deadline)?;
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            return Err(X0xError::RedirectRejected(status));
        }

        Ok((status, chunked, content_length, reader))
    }
}

impl X0xTransport for LoopbackHttp {
    fn call(&self, req: &WireRequest) -> Result<WireResponse, X0xError> {
        let deadline = Instant::now() + self.call_deadline;
        let (status, chunked, content_length, mut reader) =
            self.connect_and_send(req, "application/json", deadline)?;

        let body = if chunked {
            read_chunked_bounded(&mut reader, MAX_HTTP_BODY_BYTES, deadline)?
        } else if let Some(len) = content_length {
            if len > MAX_HTTP_BODY_BYTES {
                return Err(X0xError::ResponseTooLarge {
                    max: MAX_HTTP_BODY_BYTES,
                });
            }
            read_exact_with_deadline(&mut reader, len, deadline)?
        } else {
            read_to_end_bounded_with_deadline(&mut reader, MAX_HTTP_BODY_BYTES, deadline)?
        };

        Ok(WireResponse { status, body })
    }

    fn stream(&self, req: &WireRequest) -> Result<Box<dyn BufRead + Send>, X0xError> {
        let head_deadline = Instant::now() + self.call_deadline;
        let (status, chunked, _content_length, reader) =
            self.connect_and_send(req, "text/event-stream", head_deadline)?;
        if status != 200 {
            return Err(X0xError::HttpStatus { status });
        }
        reader
            .get_ref()
            .set_read_timeout(Some(self.stream_read_timeout))
            .map_err(|e| X0xError::Io(e.to_string()))?;
        if chunked {
            Ok(Box::new(BufReader::new(ChunkedReader::new(
                reader,
                self.stream_read_timeout,
            ))))
        } else {
            Ok(Box::new(reader))
        }
    }
}

fn remaining_until(deadline: Instant) -> Result<Duration, X0xError> {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return Err(X0xError::Io("request deadline exceeded".to_owned()));
    }
    Ok(rem)
}

/// Bound the next socket read by the time left until `deadline`. Not capped at
/// `IO_TIMEOUT`: `x0xd` may stay silent for its full send budget before replying.
fn arm_deadline(reader: &BufReader<TcpStream>, deadline: Instant) -> std::io::Result<()> {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return Err(std::io::Error::new(
            ErrorKind::TimedOut,
            "request deadline exceeded",
        ));
    }
    // Buffered data needs no socket read, and configuring a socket the peer has already
    // closed can fail on macOS.
    if reader.buffer().is_empty() {
        reader.get_ref().set_read_timeout(Some(rem))?;
    }
    Ok(())
}

fn apply_deadline(reader: &BufReader<TcpStream>, deadline: Instant) -> Result<(), X0xError> {
    arm_deadline(reader, deadline).map_err(|e| X0xError::Io(e.to_string()))
}

fn read_exact_with_deadline(
    reader: &mut BufReader<TcpStream>,
    len: usize,
    deadline: Instant,
) -> Result<Vec<u8>, X0xError> {
    let mut buf = vec![0u8; len];
    let mut offset = 0usize;
    while offset < len {
        apply_deadline(reader, deadline)?;
        let n = reader
            .read(&mut buf[offset..])
            .map_err(|e| X0xError::Io(e.to_string()))?;
        if n == 0 {
            return Err(X0xError::MalformedHttp("unexpected EOF in response body"));
        }
        offset += n;
    }
    Ok(buf)
}

fn read_to_end_bounded_with_deadline(
    reader: &mut BufReader<TcpStream>,
    max: usize,
    deadline: Instant,
) -> Result<Vec<u8>, X0xError> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        apply_deadline(reader, deadline)?;
        let n = reader
            .read(&mut chunk)
            .map_err(|e| X0xError::Io(e.to_string()))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max {
            return Err(X0xError::ResponseTooLarge { max });
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

fn read_response_head(
    reader: &mut BufReader<TcpStream>,
    deadline: Instant,
) -> Result<(u16, bool, Option<usize>), X0xError> {
    let mut header_bytes = 0usize;
    let status_line = read_crlf_line_bounded(reader, MAX_HEADER_BYTES, deadline)?;
    header_bytes += status_line.len();
    let trimmed_status = status_line
        .strip_suffix("\r\n")
        .ok_or(X0xError::MalformedHttp("status line missing CRLF"))?;

    let mut parts = trimmed_status.split(' ');
    let proto = parts
        .next()
        .ok_or(X0xError::MalformedHttp("missing proto"))?;
    if proto != "HTTP/1.1" && proto != "HTTP/1.0" {
        return Err(X0xError::MalformedHttp("unsupported HTTP version"));
    }
    let status_str = parts
        .next()
        .ok_or(X0xError::MalformedHttp("missing status code"))?;
    if status_str.len() != 3 || !status_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(X0xError::MalformedHttp("invalid status code"));
    }
    let status: u16 = status_str
        .parse()
        .map_err(|_| X0xError::MalformedHttp("invalid status code"))?;
    if !(100..=599).contains(&status) {
        return Err(X0xError::MalformedHttp("status code out of range"));
    }

    let mut has_transfer_encoding = false;
    let mut chunked = false;
    let mut content_length: Option<usize> = None;

    loop {
        if header_bytes >= MAX_HEADER_BYTES {
            return Err(X0xError::MalformedHttp("headers too large"));
        }
        let line = read_crlf_line_bounded(reader, MAX_HEADER_BYTES - header_bytes, deadline)?;
        header_bytes += line.len();
        let trimmed = line
            .strip_suffix("\r\n")
            .ok_or(X0xError::MalformedHttp("header line missing CRLF"))?;
        if trimmed.is_empty() {
            break;
        }
        let Some((name, value)) = trimmed.split_once(':') else {
            return Err(X0xError::MalformedHttp("header line missing colon"));
        };
        if name.is_empty() || name.contains(char::is_whitespace) {
            return Err(X0xError::MalformedHttp("invalid header name"));
        }
        let lower = name.to_ascii_lowercase();
        let val = value.trim();
        if lower == "transfer-encoding" {
            if has_transfer_encoding {
                return Err(X0xError::MalformedHttp(
                    "duplicate transfer-encoding header",
                ));
            }
            has_transfer_encoding = true;
            // Strict token match: reject stacked encodings or substring tricks.
            let tokens: Vec<String> = val
                .split(',')
                .map(|t| t.trim().to_ascii_lowercase())
                .collect();
            if tokens.len() != 1 || tokens[0] != "chunked" {
                return Err(X0xError::MalformedHttp("unsupported transfer-encoding"));
            }
            chunked = true;
        } else if lower == "content-length" {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(X0xError::MalformedHttp("invalid content-length"));
            }
            let parsed: usize = val
                .parse()
                .map_err(|_| X0xError::MalformedHttp("invalid content-length"))?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err(X0xError::MalformedHttp(
                        "conflicting duplicate content-length headers",
                    ));
                }
            } else {
                content_length = Some(parsed);
            }
        }
    }

    if has_transfer_encoding && content_length.is_some() {
        return Err(X0xError::MalformedHttp(
            "ambiguous response with both transfer-encoding and content-length",
        ));
    }

    Ok((status, chunked, content_length))
}

/// Read up to and including `\n`, appending to `out`, stopping once `out` exceeds `max`.
///
/// `before_fill` runs ahead of every refill, not just once per line, so a peer that
/// drips single bytes cannot stretch one line past a deadline. Returns `false` if
/// `before_fill` asked to stop.
pub(crate) fn read_line_guarded<R: BufRead + ?Sized>(
    reader: &mut R,
    max: usize,
    out: &mut Vec<u8>,
    mut before_fill: impl FnMut(&R) -> std::io::Result<bool>,
) -> std::io::Result<bool> {
    loop {
        if !before_fill(reader)? {
            return Ok(false);
        }
        let available = match reader.fill_buf() {
            Ok(buf) => buf,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if available.is_empty() {
            return Ok(true);
        }
        let room = (max.saturating_add(1) - out.len()).min(available.len());
        let window = &available[..room];
        let newline = window.iter().position(|&b| b == b'\n');
        let used = newline.map_or(room, |i| i + 1);
        out.extend_from_slice(&window[..used]);
        reader.consume(used);
        if newline.is_some() || out.len() > max {
            return Ok(true);
        }
    }
}

fn read_crlf_line_bounded(
    reader: &mut BufReader<TcpStream>,
    max: usize,
    deadline: Instant,
) -> Result<String, X0xError> {
    let mut raw = Vec::new();
    read_line_guarded(reader, max, &mut raw, |r| {
        arm_deadline(r, deadline).map(|()| true)
    })
    .map_err(|e| X0xError::Io(e.to_string()))?;
    if raw.is_empty() {
        return Err(X0xError::MalformedHttp("unexpected EOF in header"));
    }
    if raw.len() > max {
        return Err(X0xError::MalformedHttp("header line too long"));
    }
    String::from_utf8(raw).map_err(|_| X0xError::MalformedHttp("non-utf8 header"))
}

fn parse_chunk_size_line(line: &str) -> Result<usize, X0xError> {
    let body = line
        .strip_suffix("\r\n")
        .ok_or(X0xError::MalformedHttp("chunk size line missing CRLF"))?;
    let size_part = body.split(';').next().unwrap_or("");
    // Allow optional trailing HTTP OWS before a chunk extension, never leading '+' or whitespace.
    let size_hex = size_part.trim_end_matches([' ', '\t']);
    if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(X0xError::MalformedHttp("invalid chunk size"));
    }
    usize::from_str_radix(size_hex, 16).map_err(|_| X0xError::MalformedHttp("invalid chunk size"))
}

/// Drain trailers up to the final empty line.
fn drain_chunk_trailers(
    reader: &mut BufReader<TcpStream>,
    deadline: Instant,
) -> Result<(), X0xError> {
    let mut trailer_bytes = 0usize;
    loop {
        if trailer_bytes >= MAX_TRAILER_BYTES {
            return Err(X0xError::MalformedHttp("chunk trailers too large"));
        }
        let line = read_crlf_line_bounded(reader, MAX_TRAILER_BYTES - trailer_bytes, deadline)?;
        trailer_bytes += line.len();
        let trimmed = line
            .strip_suffix("\r\n")
            .ok_or(X0xError::MalformedHttp("chunk trailer missing CRLF"))?;
        if trimmed.is_empty() {
            return Ok(());
        }
    }
}

fn read_chunked_bounded(
    reader: &mut BufReader<TcpStream>,
    max: usize,
    deadline: Instant,
) -> Result<Vec<u8>, X0xError> {
    let mut out = Vec::new();
    loop {
        let size_line = read_crlf_line_bounded(reader, 128, deadline)?;
        let size = parse_chunk_size_line(&size_line)?;
        if size == 0 {
            drain_chunk_trailers(reader, deadline)?;
            break;
        }
        if out.len().saturating_add(size) > max {
            return Err(X0xError::ResponseTooLarge { max });
        }
        let start = out.len();
        out.resize(start + size, 0);
        let mut offset = 0usize;
        while offset < size {
            apply_deadline(reader, deadline)?;
            let n = reader
                .read(&mut out[start + offset..])
                .map_err(|e| X0xError::Io(e.to_string()))?;
            if n == 0 {
                return Err(X0xError::MalformedHttp("unexpected EOF in chunk body"));
            }
            offset += n;
        }
        let mut crlf = [0u8; 2];
        let mut crlf_read = 0usize;
        while crlf_read < 2 {
            apply_deadline(reader, deadline)?;
            let n = reader
                .read(&mut crlf[crlf_read..])
                .map_err(|e| X0xError::Io(e.to_string()))?;
            if n == 0 {
                return Err(X0xError::MalformedHttp("unexpected EOF before chunk CRLF"));
            }
            crlf_read += n;
        }
        if crlf != *b"\r\n" {
            return Err(X0xError::MalformedHttp("missing CRLF after chunk data"));
        }
    }
    Ok(out)
}

/// Streaming bounded chunked transfer decoder for SSE endpoints.
///
/// Each `read` call gets `read_timeout` in total. Framing yields no data to the caller,
/// so without that bound a peer dripping chunk headers could stall one call forever.
struct ChunkedReader {
    inner: BufReader<TcpStream>,
    read_timeout: Duration,
    remaining_in_chunk: usize,
    /// The CRLF that ends the current chunk has not been consumed yet.
    crlf_pending: bool,
    /// Partial framing line, kept so a timeout does not lose stream position.
    line: Vec<u8>,
    done: bool,
}

impl ChunkedReader {
    fn new(inner: BufReader<TcpStream>, read_timeout: Duration) -> Self {
        Self {
            inner,
            read_timeout,
            remaining_in_chunk: 0,
            crlf_pending: false,
            line: Vec::new(),
            done: false,
        }
    }

    /// Read one framing line, resuming any partial one.
    fn read_framing_line(&mut self, deadline: Instant) -> std::io::Result<String> {
        const MAX: usize = 128;
        read_line_guarded(&mut self.inner, MAX, &mut self.line, |r| {
            arm_deadline(r, deadline).map(|()| true)
        })?;
        let raw = std::mem::take(&mut self.line);
        if raw.last() != Some(&b'\n') {
            return Err(if raw.len() > MAX {
                invalid_data("chunk line too long")
            } else {
                std::io::Error::new(ErrorKind::UnexpectedEof, "unexpected EOF in chunk header")
            });
        }
        String::from_utf8(raw).map_err(|_| invalid_data("non-utf8 chunk line"))
    }
}

fn invalid_data(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::new(ErrorKind::InvalidData, msg.into())
}

impl Read for ChunkedReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        let deadline = Instant::now() + self.read_timeout;
        while self.remaining_in_chunk == 0 {
            if self.crlf_pending {
                if self.read_framing_line(deadline)? != "\r\n" {
                    return Err(invalid_data("missing CRLF after chunk data"));
                }
                self.crlf_pending = false;
            }
            let size_line = self.read_framing_line(deadline)?;
            let size =
                parse_chunk_size_line(&size_line).map_err(|e| invalid_data(e.to_string()))?;
            if size == 0 {
                self.done = true;
                drain_chunk_trailers(&mut self.inner, deadline)
                    .map_err(|e| invalid_data(e.to_string()))?;
                return Ok(0);
            }
            self.remaining_in_chunk = size;
        }
        let to_read = buf.len().min(self.remaining_in_chunk);
        arm_deadline(&self.inner, deadline)?;
        let n = self.inner.read(&mut buf[..to_read])?;
        if n == 0 {
            return Err(std::io::Error::new(
                ErrorKind::UnexpectedEof,
                "unexpected EOF inside chunk",
            ));
        }
        self.remaining_in_chunk -= n;
        self.crlf_pending = self.remaining_in_chunk == 0;
        Ok(n)
    }
}
