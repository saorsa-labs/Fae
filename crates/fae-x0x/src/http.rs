use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::types::{
    ApiToken, LoopbackAddr, WireRequest, WireResponse, X0xError, X0xTransport, MAX_HTTP_BODY_BYTES,
};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Pure-Rust loopback-only HTTP/1.1 transport over `std::net::TcpStream`.
#[derive(Debug, Clone)]
pub struct LoopbackHttp {
    addr: LoopbackAddr,
    token: Option<ApiToken>,
}

impl LoopbackHttp {
    pub fn new(addr: LoopbackAddr, token: Option<ApiToken>) -> Self {
        Self { addr, token }
    }

    fn connect_and_send(
        &self,
        req: &WireRequest,
        accept: &str,
        stream_read_timeout: Option<Duration>,
    ) -> Result<(u16, bool, Option<usize>, BufReader<TcpStream>), X0xError> {
        let mut stream = TcpStream::connect_timeout(&self.addr.socket_addr(), CONNECT_TIMEOUT)
            .map_err(|e| X0xError::Io(e.to_string()))?;
        stream
            .set_write_timeout(Some(IO_TIMEOUT))
            .map_err(|e| X0xError::Io(e.to_string()))?;
        stream
            .set_read_timeout(stream_read_timeout)
            .map_err(|e| X0xError::Io(e.to_string()))?;

        let path = req.path_and_query();
        let host = self.addr.socket_addr();
        let mut wire = format!(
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
            wire.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        wire.push_str("\r\n");

        stream
            .write_all(wire.as_bytes())
            .map_err(|e| X0xError::Io(e.to_string()))?;
        if let Some(body) = req.body() {
            stream
                .write_all(body)
                .map_err(|e| X0xError::Io(e.to_string()))?;
        }
        stream.flush().map_err(|e| X0xError::Io(e.to_string()))?;

        let mut reader = BufReader::new(stream);
        let (status, chunked, content_length) = read_response_head(&mut reader)?;
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            return Err(X0xError::RedirectRejected(status));
        }

        Ok((status, chunked, content_length, reader))
    }
}

impl X0xTransport for LoopbackHttp {
    fn call(&self, req: &WireRequest) -> Result<WireResponse, X0xError> {
        let (status, chunked, content_length, mut reader) =
            self.connect_and_send(req, "application/json", Some(IO_TIMEOUT))?;

        let body = if chunked {
            read_chunked_bounded(&mut reader, MAX_HTTP_BODY_BYTES)?
        } else if let Some(len) = content_length {
            if len > MAX_HTTP_BODY_BYTES {
                return Err(X0xError::ResponseTooLarge {
                    max: MAX_HTTP_BODY_BYTES,
                });
            }
            let mut buf = vec![0u8; len];
            reader
                .read_exact(&mut buf)
                .map_err(|e| X0xError::Io(e.to_string()))?;
            buf
        } else {
            let mut buf = Vec::new();
            let mut limited = reader.take((MAX_HTTP_BODY_BYTES + 1) as u64);
            limited
                .read_to_end(&mut buf)
                .map_err(|e| X0xError::Io(e.to_string()))?;
            if buf.len() > MAX_HTTP_BODY_BYTES {
                return Err(X0xError::ResponseTooLarge {
                    max: MAX_HTTP_BODY_BYTES,
                });
            }
            buf
        };

        Ok(WireResponse { status, body })
    }

    fn stream(&self, req: &WireRequest) -> Result<Box<dyn BufRead + Send>, X0xError> {
        let (status, chunked, _content_length, reader) =
            self.connect_and_send(req, "text/event-stream", Some(Duration::from_secs(30)))?;
        if status != 200 {
            return Err(X0xError::HttpStatus { status });
        }
        if chunked {
            Ok(Box::new(BufReader::new(ChunkedReader::new(reader))))
        } else {
            Ok(Box::new(reader))
        }
    }
}

fn read_response_head<R: BufRead>(reader: &mut R) -> Result<(u16, bool, Option<usize>), X0xError> {
    let mut header_bytes = 0usize;
    let status_line = read_crlf_line_bounded(reader, MAX_HEADER_BYTES)?;
    header_bytes += status_line.len();
    let mut parts = status_line.split_whitespace();
    let proto = parts
        .next()
        .ok_or(X0xError::MalformedHttp("missing proto"))?;
    if !proto.starts_with("HTTP/1.") {
        return Err(X0xError::MalformedHttp("unsupported HTTP version"));
    }
    let status_str = parts
        .next()
        .ok_or(X0xError::MalformedHttp("missing status code"))?;
    let status: u16 = status_str
        .parse()
        .map_err(|_| X0xError::MalformedHttp("invalid status code"))?;

    let mut chunked = false;
    let mut content_length = None;

    loop {
        if header_bytes > MAX_HEADER_BYTES {
            return Err(X0xError::MalformedHttp("headers too large"));
        }
        let line = read_crlf_line_bounded(reader, MAX_HEADER_BYTES - header_bytes)?;
        header_bytes += line.len();
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            let lower = name.trim().to_ascii_lowercase();
            let val = value.trim();
            if lower == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if lower == "content-length" {
                let parsed: usize = val
                    .parse()
                    .map_err(|_| X0xError::MalformedHttp("invalid content-length"))?;
                content_length = Some(parsed);
            }
        }
    }

    Ok((status, chunked, content_length))
}

fn read_crlf_line_bounded<R: BufRead>(reader: &mut R, max: usize) -> Result<String, X0xError> {
    let mut raw = Vec::new();
    let mut limited = reader.take((max + 1) as u64);
    let n = limited
        .read_until(b'\n', &mut raw)
        .map_err(|e| X0xError::Io(e.to_string()))?;
    if n == 0 {
        return Err(X0xError::MalformedHttp("unexpected EOF in header"));
    }
    if raw.len() > max {
        return Err(X0xError::MalformedHttp("header line too long"));
    }
    String::from_utf8(raw).map_err(|_| X0xError::MalformedHttp("non-utf8 header"))
}

fn read_chunked_bounded<R: BufRead>(reader: &mut R, max: usize) -> Result<Vec<u8>, X0xError> {
    let mut out = Vec::new();
    loop {
        let size_line = read_crlf_line_bounded(reader, 128)?;
        let size_hex = size_line.trim().split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| X0xError::MalformedHttp("invalid chunk size"))?;
        if size == 0 {
            let _ = read_crlf_line_bounded(reader, 128)?;
            break;
        }
        if out.len().saturating_add(size) > max {
            return Err(X0xError::ResponseTooLarge { max });
        }
        let start = out.len();
        out.resize(start + size, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|e| X0xError::Io(e.to_string()))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| X0xError::Io(e.to_string()))?;
    }
    Ok(out)
}

/// Streaming bounded chunked transfer decoder for SSE endpoints.
struct ChunkedReader<R> {
    inner: R,
    remaining_in_chunk: usize,
    done: bool,
}

impl<R> ChunkedReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            remaining_in_chunk: 0,
            done: false,
        }
    }
}

impl<R: BufRead> Read for ChunkedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        while self.remaining_in_chunk == 0 {
            let size_line = read_crlf_line_bounded(&mut self.inner, 128)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
            let size_hex = size_line.trim().split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size_hex, 16)
                .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad chunk"))?;
            if size == 0 {
                self.done = true;
                return Ok(0);
            }
            self.remaining_in_chunk = size;
        }
        let to_read = buf.len().min(self.remaining_in_chunk);
        let n = self.inner.read(&mut buf[..to_read])?;
        if n == 0 {
            self.done = true;
            return Ok(0);
        }
        self.remaining_in_chunk -= n;
        if self.remaining_in_chunk == 0 {
            let mut crlf = [0u8; 2];
            self.inner.read_exact(&mut crlf)?;
        }
        Ok(n)
    }
}
