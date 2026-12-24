//! Streaming HTTP/Hugging Face helpers and a `ureq`-backed HTTP `Range`
//! [`ChunkReader`] for reading only the needed row groups from huge remote
//! Parquet shards without downloading multi-GB files.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Duration;

use bytes::Bytes;
use flate2::read::MultiGzDecoder;
use parquet::errors::{ParquetError, Result as ParquetResult};
use parquet::file::reader::{ChunkReader, Length};
use serde::Deserialize;
use ureq::Agent;

use crate::DataError;

/// Build a shared `ureq::Agent` with sensible timeouts for HF Hub streaming.
/// Keeps ureq's default `RedirectAuthHeaders::Never` so `HF_TOKEN` is never
/// forwarded to external CDN/S3 hosts after redirects.
pub fn build_http_agent() -> Agent {
    Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build()
        .into()
}

/// Read an optional Hugging Face bearer token from `HF_TOKEN` (if non-empty).
pub fn hf_token_from_env() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn apply_auth(
    mut req: ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    hf_token: Option<&str>,
) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
    if let Some(tok) = hf_token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    req
}

fn parse_content_range_total(header_val: &str) -> Option<u64> {
    // Format: "bytes 0-0/123456"
    let (_, total) = header_val.rsplit_once('/')?;
    let total = total.trim();
    if total == "*" {
        return None;
    }
    total.parse::<u64>().ok()
}

/// Random-access HTTP `Range` reader implementing Parquet's [`ChunkReader`].
#[derive(Clone)]
pub struct HttpRangeReader {
    agent: Agent,
    url: String,
    hf_token: Option<String>,
    len: u64,
}

impl HttpRangeReader {
    /// Probe the remote object's length via `HEAD`, falling back to
    /// `GET Range: bytes=0-0` when `Content-Length` is absent.
    pub fn open(agent: Agent, url: String, hf_token: Option<String>) -> Result<Self, DataError> {
        let head_len = apply_auth(agent.head(&url), hf_token.as_deref())
            .call()
            .ok()
            .and_then(|resp| {
                resp.headers()
                    .get("content-length")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok())
            });

        let len = if let Some(n) = head_len.filter(|&n| n > 0) {
            n
        } else {
            let resp = apply_auth(
                agent.get(&url).header("Range", "bytes=0-0"),
                hf_token.as_deref(),
            )
            .call()
            .map_err(|e| DataError::http(&url, format!("range probe failed: {e}")))?;
            resp.headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range_total)
                .or_else(|| {
                    resp.headers()
                        .get("content-length")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                })
                .ok_or_else(|| {
                    DataError::http(
                        &url,
                        "server did not report Content-Length or Content-Range",
                    )
                })?
        };

        Ok(Self {
            agent,
            url,
            hf_token,
            len,
        })
    }
}

impl Length for HttpRangeReader {
    fn len(&self) -> u64 {
        self.len
    }
}

/// Fixed slice size fetched by [`ChunkedRangeRead`] on each HTTP `Range` request.
const RANGE_CHUNK_SIZE: usize = 512 * 1024;

/// Bounded lazy HTTP `Range` stream that fetches at most [`RANGE_CHUNK_SIZE`]
/// bytes per request instead of issuing open-ended `bytes={start}-` downloads.
pub struct ChunkedRangeRead {
    reader: HttpRangeReader,
    pos: u64,
    buf: Bytes,
    buf_pos: usize,
}

impl Read for ChunkedRangeRead {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.buf_pos >= self.buf.len() {
            if self.pos >= self.reader.len {
                return Ok(0);
            }
            let remaining = self.reader.len - self.pos;
            let fetch_len = (RANGE_CHUNK_SIZE as u64).min(remaining) as usize;
            self.buf = self
                .reader
                .get_bytes(self.pos, fetch_len)
                .map_err(std::io::Error::other)?;
            self.buf_pos = 0;
        }
        let avail = &self.buf[self.buf_pos..];
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.buf_pos += n;
        self.pos += n as u64;
        Ok(n)
    }
}

impl ChunkReader for HttpRangeReader {
    type T = ChunkedRangeRead;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        Ok(ChunkedRangeRead {
            reader: self.clone(),
            pos: start,
            buf: Bytes::new(),
            buf_pos: 0,
        })
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        if length == 0 {
            return Ok(Bytes::new());
        }
        let end = start
            .checked_add(length as u64 - 1)
            .ok_or_else(|| ParquetError::General("byte range overflow".into()))?;
        let mut resp = apply_auth(
            self.agent
                .get(&self.url)
                .header("Range", &format!("bytes={start}-{end}")),
            self.hf_token.as_deref(),
        )
        .call()
        .map_err(|e| ParquetError::External(Box::new(e)))?;
        let limit = (length as u64).saturating_add(4096);
        let buf = resp
            .body_mut()
            .with_config()
            .limit(limit)
            .read_to_vec()
            .map_err(|e| ParquetError::External(Box::new(e)))?;
        if buf.len() != length {
            return Err(ParquetError::EOF(format!(
                "HTTP range {start}-{end}: expected {length} bytes, got {}",
                buf.len()
            )));
        }
        Ok(Bytes::from(buf))
    }
}

#[derive(Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
}

/// Build the Hugging Face resolve URL for a file inside a dataset repo.
pub fn hf_resolve_url(repo: &str, revision: &str, path: &str) -> String {
    let clean = path.trim_start_matches('/');
    format!("https://huggingface.co/datasets/{repo}/resolve/{revision}/{clean}")
}

/// Recursively list file paths under `path_prefix` via the Hugging Face Hub
/// tree API, returning sorted file paths.
pub fn hf_list_files(
    agent: &Agent,
    repo: &str,
    revision: &str,
    path_prefix: &str,
    hf_token: Option<&str>,
) -> Result<Vec<String>, DataError> {
    let mut out = Vec::new();
    let mut stack = vec![path_prefix.trim_matches('/').to_owned()];
    while let Some(prefix) = stack.pop() {
        let url = if prefix.is_empty() {
            format!("https://huggingface.co/api/datasets/{repo}/tree/{revision}")
        } else {
            format!("https://huggingface.co/api/datasets/{repo}/tree/{revision}/{prefix}")
        };
        let mut resp = apply_auth(agent.get(&url), hf_token)
            .call()
            .map_err(|e| DataError::http(&url, format!("HF tree listing failed: {e}")))?;
        let entries: Vec<HfTreeEntry> = resp
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024)
            .read_to_vec()
            .map_err(|e| DataError::http(&url, format!("read tree body failed: {e}")))
            .and_then(|bytes| {
                serde_json::from_slice(&bytes).map_err(|e| DataError::json(&url, e))
            })?;
        for entry in entries {
            if entry.kind == "directory" {
                stack.push(entry.path);
            } else if entry.kind == "file" {
                out.push(entry.path);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Download a remote object to `dest` using buffered streaming I/O.
pub fn download_to_file(
    agent: &Agent,
    url: &str,
    hf_token: Option<&str>,
    dest: &Path,
) -> Result<u64, DataError> {
    let resp = apply_auth(agent.get(url), hf_token)
        .call()
        .map_err(|e| DataError::http(url, format!("GET failed: {e}")))?;
    let mut src = resp.into_body().into_reader();
    let file = File::create(dest).map_err(|e| DataError::io(dest, e))?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    let n = std::io::copy(&mut src, &mut writer).map_err(|e| DataError::io(dest, e))?;
    writer.flush().map_err(|e| DataError::io(dest, e))?;
    Ok(n)
}

/// Open an HTTP stream as a buffered reader with transparent `.gz` / `.zst`
/// decompression inferred from the URL extension.
pub fn open_http_bufread(
    agent: &Agent,
    url: &str,
    hf_token: Option<&str>,
) -> Result<Box<dyn BufRead>, DataError> {
    let resp = apply_auth(agent.get(url), hf_token)
        .call()
        .map_err(|e| DataError::http(url, format!("GET failed: {e}")))?;
    let reader = resp.into_body().into_reader();
    let lower = url.to_ascii_lowercase();
    let clean = lower.split('?').next().unwrap_or(&lower);
    if clean.ends_with(".gz") {
        Ok(Box::new(BufReader::with_capacity(
            256 * 1024,
            MultiGzDecoder::new(reader),
        )))
    } else if clean.ends_with(".zst") || clean.ends_with(".zstd") {
        let dec = zstd::stream::read::Decoder::new(reader)
            .map_err(|e| DataError::http(url, format!("zstd init failed: {e}")))?;
        Ok(Box::new(BufReader::with_capacity(256 * 1024, dec)))
    } else {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, reader)))
    }
}
