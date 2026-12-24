//! Minimal loopback HTTP/1.1 `POST` over `std::net::TcpStream`.
//!
//! Deliberately separate from the `fae-x0x` client, whose error handling decides whether
//! a DM may have been sent. It applies the same limits: one deadline for the whole call,
//! checked before every read, strict framing, and capped sizes.

use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use crate::tier1::Tier1Error;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(1);
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_TRAILER_BYTES: usize = 4 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 128;
const CRLF_BYTES: usize = 2;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    /// Budget for the whole call, including connecting.
    pub(crate) deadline: Duration,
    pub(crate) max_body: usize,
}

/// `POST` a JSON body and return the body of a 200 response.
pub(crate) fn post_json(
    addr: SocketAddr,
    path: &'static str,
    body: &[u8],
    limits: Limits,
) -> Result<Vec<u8>, Tier1Error> {
    let deadline = Instant::now() + limits.deadline;
    let mut stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT.min(limits.deadline))
        .map_err(|_| Tier1Error::Connect)?;
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nAccept: application/json\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    for mut part in [head.as_bytes(), body] {
        while !part.is_empty() {
            stream
                .set_write_timeout(Some(remaining(deadline)?))
                .map_err(io_error)?;
            match stream.write(part) {
                Ok(0) => return Err(Tier1Error::Io),
                Ok(n) => part = &part[n..],
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(io_error(e)),
            }
        }
    }

    let mut response = Response {
        reader: BufReader::new(stream),
        deadline,
        max_body: limits.max_body,
    };
    let framing = response.head()?;
    response.body(framing)
}

fn remaining(deadline: Instant) -> Result<Duration, Tier1Error> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(Tier1Error::Timeout);
    }
    Ok(left)
}

fn io_error(err: std::io::Error) -> Tier1Error {
    match err.kind() {
        ErrorKind::TimedOut | ErrorKind::WouldBlock => Tier1Error::Timeout,
        _ => Tier1Error::Io,
    }
}

enum Framing {
    Chunked,
    Length(usize),
    UntilClose,
}

struct Response {
    reader: BufReader<TcpStream>,
    deadline: Instant,
    max_body: usize,
}

impl Response {
    /// Buffered bytes, refilled under the deadline. Empty at end of stream.
    fn fill(&mut self) -> Result<&[u8], Tier1Error> {
        while self.reader.buffer().is_empty() {
            let left = remaining(self.deadline)?;
            self.reader
                .get_ref()
                .set_read_timeout(Some(left))
                .map_err(io_error)?;
            match self.reader.fill_buf() {
                Ok(_) => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(io_error(e)),
            }
        }
        // Dripped bytes keep the buffer non-empty, so check here as well.
        remaining(self.deadline)?;
        Ok(self.reader.buffer())
    }

    /// Read one CRLF-terminated line of at most `max` bytes, and return it without the CRLF.
    /// The CRLF counts towards `max`.
    fn line(&mut self, max: usize) -> Result<String, Tier1Error> {
        let mut raw = Vec::new();
        loop {
            let available = self.fill()?;
            if available.is_empty() {
                return Err(Tier1Error::Malformed("response ended early"));
            }
            let newline = available.iter().position(|&b| b == b'\n');
            let used = newline.map_or(available.len(), |i| i + 1);
            if raw.len() + used > max {
                return Err(Tier1Error::Malformed("response line too long"));
            }
            raw.extend_from_slice(&available[..used]);
            self.reader.consume(used);
            if newline.is_some() {
                break;
            }
        }
        if !raw.ends_with(b"\r\n") {
            return Err(Tier1Error::Malformed("response line missing CRLF"));
        }
        raw.truncate(raw.len() - 2);
        String::from_utf8(raw).map_err(|_| Tier1Error::Malformed("non-UTF-8 response line"))
    }

    /// Append exactly `len` bytes to `out`.
    fn exact(&mut self, len: usize, out: &mut Vec<u8>) -> Result<(), Tier1Error> {
        let mut left = len;
        while left > 0 {
            let available = self.fill()?;
            if available.is_empty() {
                return Err(Tier1Error::Malformed("response ended early"));
            }
            let used = available.len().min(left);
            out.extend_from_slice(&available[..used]);
            self.reader.consume(used);
            left -= used;
        }
        Ok(())
    }

    fn head(&mut self) -> Result<Framing, Tier1Error> {
        let status_line = self.line(MAX_HEADER_BYTES)?;
        let mut left = MAX_HEADER_BYTES - (status_line.len() + CRLF_BYTES);
        let mut parts = status_line.split(' ');
        if !matches!(parts.next(), Some("HTTP/1.1" | "HTTP/1.0")) {
            return Err(Tier1Error::Malformed("unsupported HTTP version"));
        }
        let status = parts
            .next()
            .filter(|s| s.len() == 3 && s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or(Tier1Error::Malformed("invalid status code"))?;
        // Redirects included: they are never followed.
        if status != 200 {
            return Err(Tier1Error::Http(status));
        }

        let mut chunked = false;
        let mut length: Option<usize> = None;
        loop {
            let line = self.line(left)?;
            left -= line.len() + CRLF_BYTES;
            if line.is_empty() {
                break;
            }
            let (name, value) = line
                .split_once(':')
                .filter(|(n, _)| !n.is_empty() && !n.contains(char::is_whitespace))
                .ok_or(Tier1Error::Malformed("invalid header"))?;
            let value = value.trim();
            if name.eq_ignore_ascii_case("transfer-encoding") {
                if chunked || !value.eq_ignore_ascii_case("chunked") {
                    return Err(Tier1Error::Malformed("unsupported transfer-encoding"));
                }
                chunked = true;
            } else if name.eq_ignore_ascii_case("content-length") {
                let parsed = parse_digits(value, 10)
                    .ok_or(Tier1Error::Malformed("invalid content-length"))?;
                if length.is_some_and(|l| l != parsed) {
                    return Err(Tier1Error::Malformed("conflicting content-length"));
                }
                length = Some(parsed);
            }
        }
        match (chunked, length) {
            (true, Some(_)) => Err(Tier1Error::Malformed("ambiguous response framing")),
            (true, None) => Ok(Framing::Chunked),
            (false, Some(len)) => Ok(Framing::Length(len)),
            (false, None) => Ok(Framing::UntilClose),
        }
    }

    fn body(&mut self, framing: Framing) -> Result<Vec<u8>, Tier1Error> {
        let mut out = Vec::new();
        match framing {
            Framing::Length(len) => {
                self.check_size(len)?;
                self.exact(len, &mut out)?;
            }
            Framing::UntilClose => loop {
                let available = self.fill()?.len();
                if available == 0 {
                    break;
                }
                self.check_size(out.len().saturating_add(available))?;
                self.exact(available, &mut out)?;
            },
            Framing::Chunked => loop {
                let line = self.line(MAX_CHUNK_LINE_BYTES)?;
                let digits = line.split(';').next().unwrap_or("").trim_end();
                let size =
                    parse_digits(digits, 16).ok_or(Tier1Error::Malformed("invalid chunk size"))?;
                if size == 0 {
                    self.trailers()?;
                    break;
                }
                self.check_size(out.len().saturating_add(size))?;
                self.exact(size, &mut out)?;
                if !self.line(MAX_CHUNK_LINE_BYTES)?.is_empty() {
                    return Err(Tier1Error::Malformed("missing CRLF after chunk"));
                }
            },
        }
        Ok(out)
    }

    fn trailers(&mut self) -> Result<(), Tier1Error> {
        let mut left = MAX_TRAILER_BYTES;
        loop {
            let line = self.line(left)?;
            if line.is_empty() {
                return Ok(());
            }
            left -= line.len() + CRLF_BYTES;
        }
    }

    fn check_size(&self, len: usize) -> Result<(), Tier1Error> {
        if len > self.max_body {
            return Err(Tier1Error::TooLarge);
        }
        Ok(())
    }
}

/// Parse digits only: no sign, prefix or whitespace, which `from_str_radix` may allow.
fn parse_digits(text: &str, radix: u32) -> Option<usize> {
    if !text.chars().all(|c| c.is_digit(radix)) {
        return None;
    }
    usize::from_str_radix(text, radix).ok()
}
