//! Loader for the `--pinned-keys` file: who the owner knows, and which key signs for them.

use std::path::Path;

use fae_butler::PeerBook;
use fae_gate::PinnedKeys;
use fae_membrane::AgentId;
use fae_vault::read_private_file;
use serde::Deserialize;

const MAX_FILE_BYTES: usize = 256 * 1024;
const MAX_PEERS: usize = 1024;
const SCHEMA_VERSION: u16 = 1;

/// Peers named by the owner. Without a file there are none, so every signed envelope is
/// rejected and natural-language sends need an agent id.
#[derive(Debug, Default)]
pub struct Peers {
    pub book: PeerBook,
    pub keys: PinnedKeys,
    /// Those in the file without a name, whether or not they have a key.
    pub unnamed: Vec<AgentId>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PeersFile {
    schema_version: u16,
    peers: Vec<PeerEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PeerEntry {
    agent_id: AgentId,
    #[serde(default)]
    envelope_key: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

impl Peers {
    /// Load an owner-private JSON file. Anything unexpected in it is an error, because a
    /// half-read trust list is worse than none.
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = read_private_file(path, MAX_FILE_BYTES).map_err(|e| e.to_string())?;
        Self::parse(&bytes)
    }

    fn parse(bytes: &[u8]) -> Result<Self, String> {
        // The position is enough to find the mistake; the message could quote the file.
        let file: PeersFile = serde_json::from_slice(bytes)
            .map_err(|e| format!("invalid JSON at line {}, column {}", e.line(), e.column()))?;
        if file.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {SCHEMA_VERSION})",
                file.schema_version
            ));
        }
        if file.peers.len() > MAX_PEERS {
            return Err(format!("more than {MAX_PEERS} peers"));
        }
        let mut peers = Self::default();
        let mut seen = std::collections::BTreeSet::new();
        for (i, entry) in file.peers.into_iter().enumerate() {
            let fail = |e: &dyn std::fmt::Display| format!("peer {}: {e}", i + 1);
            if !seen.insert(entry.agent_id) {
                return Err(fail(&"agent_id is listed twice"));
            }
            if let Some(name) = &entry.name {
                peers
                    .book
                    .insert(name, entry.agent_id)
                    .map_err(|e| fail(&e))?;
            } else {
                peers.unnamed.push(entry.agent_id);
            }
            if let Some(hex) = &entry.envelope_key {
                // Same encoding as an agent id: 32 bytes as 64 hex digits.
                let key = AgentId::parse(hex)
                    .map_err(|_| fail(&"envelope_key must be 64 hexadecimal characters"))?;
                peers
                    .keys
                    .insert_bytes(entry.agent_id, key.as_bytes())
                    .map_err(|e| fail(&e))?;
            }
        }
        Ok(peers)
    }
}

#[cfg(test)]
mod tests {
    use ed25519_dalek::SigningKey;

    use super::*;

    fn hex(bytes: [u8; 32]) -> String {
        AgentId::from_bytes(bytes).to_hex()
    }

    #[test]
    fn valid_files_fill_names_and_keys_independently() {
        let key = SigningKey::from_bytes(&[3; 32]).verifying_key();
        let json = format!(
            r#"{{"schema_version":1,"peers":[
                {{"agent_id":"{a}","envelope_key":"{k}","name":"Ann"}},
                {{"agent_id":"{b}","name":"Bob"}},
                {{"agent_id":"{c}","envelope_key":"{k}"}},
                {{"agent_id":"{d}"}}]}}"#,
            a = hex([1; 32]),
            b = hex([2; 32]),
            c = hex([4; 32]),
            d = hex([5; 32]),
            k = hex(key.to_bytes()),
        );
        let peers = Peers::parse(json.as_bytes()).expect("valid");
        let id = |b| AgentId::from_bytes([b; 32]);
        assert_eq!(peers.book.name_of(&id(1)), Some("Ann"));
        assert_eq!(peers.book.name_of(&id(4)), None);
        assert_eq!(peers.keys.get(&id(1)), Some(&key));
        assert_eq!(peers.keys.get(&id(2)), None);
        assert_eq!(peers.keys.get(&id(4)), Some(&key));
        assert_eq!(peers.unnamed, [id(4), id(5)]);
    }

    #[test]
    fn mistakes_are_errors() {
        let (a, b) = (hex([1; 32]), hex([2; 32]));
        let weak = format!("01{}", "00".repeat(31));
        for (peers, expected) in [
            (
                format!(r#"{{"agent_id":"{a}"}},{{"agent_id":"{a}"}}"#),
                "twice",
            ),
            (
                format!(r#"{{"agent_id":"{a}","name":"Ann"}},{{"agent_id":"{b}","name":"ann"}}"#),
                "peer 2: two peers have the same name",
            ),
            (format!(r#"{{"agent_id":"{a}","name":""}}"#), "peer names"),
            (
                format!(r#"{{"agent_id":"{a}","envelope_key":"ab"}}"#),
                "64 hex",
            ),
            (
                format!(r#"{{"agent_id":"{a}","envelope_key":"{weak}"}}"#),
                "pinned key",
            ),
            (
                format!(r#"{{"agent_id":"{a}","key":"{b}"}}"#),
                "invalid JSON",
            ),
            (r#"{"agent_id":"ab"}"#.to_owned(), "invalid JSON"),
            (r#"{"name":"Ann"}"#.to_owned(), "invalid JSON"),
        ] {
            let json = format!(r#"{{"schema_version":1,"peers":[{peers}]}}"#);
            let err = Peers::parse(json.as_bytes()).expect_err(&json);
            assert!(err.contains(expected), "{err}");
        }
        for json in [
            "",
            "[]",
            r#"{"peers":[]}"#,
            r#"{"schema_version":2,"peers":[]}"#,
            r#"{"schema_version":1,"peers":[],"x":1}"#,
        ] {
            assert!(Peers::parse(json.as_bytes()).is_err(), "{json}");
        }
        let many: Vec<String> = (0..=MAX_PEERS)
            .map(|i| format!(r#"{{"agent_id":"{i:064x}"}}"#))
            .collect();
        let json = format!(r#"{{"schema_version":1,"peers":[{}]}}"#, many.join(","));
        assert!(Peers::parse(json.as_bytes())
            .expect_err("too many")
            .contains("more than"));
    }
}
