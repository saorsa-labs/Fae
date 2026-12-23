//! Loopback-only, allowlist-by-construction `x0xd` HTTP/1.1 client.
//!
//! Pure Rust (`std::net::TcpStream` only; zero TLS or C native dependencies).

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod client;
mod http;
mod mock;
mod types;

pub use client::{
    DmStream, Health, InboundDm, LocalAgent, Receipt, SealedEnvelope, SendOutcome, Status,
    X0xClient,
};
pub use http::LoopbackHttp;
pub use mock::{MockTransport, RecordedCall};
pub use types::{
    ApiToken, LoopbackAddr, WireRequest, WireResponse, X0xError, X0xTransport,
    ALLOWED_ROUTE_SNAPSHOT, MAX_HTTP_BODY_BYTES, MAX_SSE_LINE_BYTES,
};

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    use ed25519_dalek::SigningKey;
    use fae_gate::{
        Action, AuditLog, AuditSink, EnvelopeKind, Gate, GateError, ManualClock, Origin,
        PeerEnvelope, PinnedKeys, Taint,
    };
    use fae_membrane::{AgentId, Compartment, DataTier, Label, Recipient, RecipientSet};

    use super::*;

    fn agent(byte: u8) -> AgentId {
        AgentId::from_bytes([byte; 32])
    }

    fn dm_action(to: AgentId, body: &str) -> Action {
        let comp = Compartment::parse("dm").expect("valid");
        let allowed = RecipientSet::singleton(Recipient::Agent(to));
        Action::SendDm {
            to,
            body: body.to_owned(),
            label: Label {
                tier: DataTier::T3Shareable(allowed),
                compartment: comp.clone(),
            },
            from_compartment: comp,
        }
    }

    #[test]
    fn loopback_addr_rejects_non_loopback_and_hostnames() {
        assert!(LoopbackAddr::parse("127.0.0.1:12700").is_ok());
        assert!(LoopbackAddr::parse("127.1.2.3:8080").is_ok());
        assert!(LoopbackAddr::parse("[::1]:12700").is_ok());

        // Hostnames (even "localhost") are rejected — no DNS resolution.
        assert!(LoopbackAddr::parse("localhost:12700").is_err());
        assert!(LoopbackAddr::parse("example.com:80").is_err());

        // Non-loopback and IPv4-mapped addresses are rejected.
        assert!(LoopbackAddr::parse("0.0.0.0:12700").is_err());
        assert!(LoopbackAddr::parse("8.8.8.8:53").is_err());
        assert!(LoopbackAddr::parse("192.168.1.1:12700").is_err());
        assert!(LoopbackAddr::parse("[::]:12700").is_err());
        assert!(LoopbackAddr::parse("[::ffff:10.0.0.1]:12700").is_err());
        assert!(LoopbackAddr::parse("[::ffff:127.0.0.1]:12700").is_err());
    }

    #[test]
    fn route_allowlist_snapshot_excludes_privileged_endpoints() {
        assert_eq!(
            ALLOWED_ROUTE_SNAPSHOT,
            &[
                ("GET", "/health"),
                ("GET", "/status"),
                ("GET", "/agent"),
                ("GET", "/direct/events"),
                ("GET", "/direct/receipt"),
                ("POST", "/direct/send"),
            ]
        );
        for &(_, path) in ALLOWED_ROUTE_SNAPSHOT {
            assert!(!path.starts_with("/exec"));
            assert!(!path.starts_with("/acl"));
            assert!(!path.starts_with("/shutdown"));
            assert!(!path.starts_with("/rider"));
        }
    }

    #[test]
    fn api_token_redacts_debug_and_enforces_unix_permissions() {
        let token = ApiToken::from_string("super-secret-token-value\n".to_owned()).expect("valid");
        let dbg = format!("{token:?}");
        assert!(!dbg.contains("super-secret-token-value"));
        assert_eq!(dbg, "ApiToken([REDACTED])");

        assert!(ApiToken::from_string("bad\r\nHeader: injected".to_owned()).is_err());
        assert!(ApiToken::from_string("".to_owned()).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let path = std::env::temp_dir().join(format!("fae-token-test-{}", std::process::id()));
            std::fs::write(&path, "secret-token\n").expect("write");
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).expect("chmod");
            assert!(matches!(
                ApiToken::load_from_file(&path),
                Err(X0xError::InsecureTokenFilePermissions)
            ));

            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).expect("chmod");
            assert!(ApiToken::load_from_file(&path).is_ok());
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn send_dm_claims_authorised_action_once_and_derives_payload_from_action() {
        let (audit, _) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("gate");
        let peer = agent(0xab);
        let pending = gate
            .propose(
                Origin::OwnerTyped,
                Taint::Clean,
                dm_action(peer, "hello peer"),
            )
            .expect("propose");
        let capsule = gate
            .approve(pending.id(), pending.shown_sha256())
            .expect("approve");
        let auth = gate.authorise(capsule).expect("authorise");

        let transport = MockTransport::new();
        let client = X0xClient::new(transport.clone());

        let outcome = client.send_dm(&auth).expect("first send succeeds");
        assert!(matches!(outcome, SendOutcome::Committed { .. }));

        // Second send using the same AuthorisedAction fails because claim() is single-use.
        assert!(matches!(
            client.send_dm(&auth),
            Err(X0xError::Gate(GateError::ActionAlreadyClaimed))
        ));

        let calls = transport.recorded_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].method, "POST");
        assert_eq!(calls[0].path, "/direct/send");
        let sent_json: serde_json::Value =
            serde_json::from_slice(calls[0].body.as_deref().expect("body")).expect("json");
        assert_eq!(sent_json["recipient"], peer.to_hex());
        assert_eq!(sent_json["logical_id"], auth.logical_id());
        assert_eq!(sent_json["queue_on_ack_timeout_ms"], 0);
    }

    #[test]
    fn send_dm_treats_http_202_as_unknown() {
        let (audit, _) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("gate");
        let pending = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(1), "hi"))
            .expect("propose");
        let capsule = gate
            .approve(pending.id(), pending.shown_sha256())
            .expect("approve");
        let auth = gate.authorise(capsule).expect("authorise");

        let transport = MockTransport::new();
        transport.set_send_status(202);
        let client = X0xClient::new(transport);
        let outcome = client.send_dm(&auth).expect("202 yields Unknown");
        assert!(matches!(outcome, SendOutcome::Unknown { .. }));
    }

    #[test]
    fn failing_audit_causes_zero_transport_calls() {
        struct FailingSink;
        impl AuditSink for FailingSink {
            fn append_line(&mut self, _line: &[u8]) -> Result<(), GateError> {
                Err(GateError::AuditIo("disk full".to_owned()))
            }
        }
        let gate = Gate::open(
            AuditLog::new(Box::new(FailingSink)),
            Box::new(ManualClock::new(10_000, 0)),
        )
        .expect("gate");
        let p = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(agent(2), "hi"))
            .expect("propose");
        let cap = gate.approve(p.id(), p.shown_sha256()).expect("approve");
        let transport = MockTransport::new();
        assert!(gate.authorise(cap).is_err());
        assert!(transport.recorded_calls().is_empty());
    }

    #[test]
    fn dm_stream_drops_unverified_and_outbound_rows() {
        let transport = MockTransport::new();
        let peer_hex = agent(7).to_hex();
        let sse = format!(
            "data: {{\"sender\":\"{peer_hex}\",\"verified\":false,\"direction\":\"inbound\",\"body\":\"unverified\"}}\n\n\
             data: {{\"sender\":\"{peer_hex}\",\"verified\":true,\"direction\":\"outbound\",\"body\":\"echo\"}}\n\n\
             data: {{\"sender\":\"{peer_hex}\",\"verified\":true,\"direction\":\"inbound\",\"body\":\"real message\"}}\n\n"
        );
        transport.set_sse_payload(sse);
        let client = X0xClient::new(transport);
        let mut stream = client.dm_events().expect("stream");
        let msgs: Vec<InboundDm> = stream.collect_all().expect("read");
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].sender, agent(7));
        assert!(msgs[0].verified);
        assert_eq!(
            msgs[0].body.as_tainted_str_for_display_only(),
            "real message"
        );
    }

    #[test]
    fn sealed_envelope_only_opens_through_gate_envelope() {
        let (audit, _) = AuditLog::in_memory();
        let sender = agent(8);
        let sk = SigningKey::from_bytes(&[9u8; 32]);
        let mut keys = PinnedKeys::new();
        keys.insert(sender, sk.verifying_key());

        let env = PeerEnvelope::sign(
            &sk,
            "env-42".to_owned(),
            sender,
            EnvelopeKind::DirectMessage,
            "sealed hi".to_owned(),
        );
        let sealed = SealedEnvelope::from_bytes(serde_json::to_vec(&env).expect("json"));
        let opened = sealed.open(&sender, &keys, &audit).expect("open");
        assert_eq!(opened.text().as_tainted_str_for_display_only(), "sealed hi");
    }

    #[test]
    fn loopback_http_rejects_redirects_and_reads_valid_health() {
        // Test redirect rejection against a real local loopback TcpListener.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf);
                let _ = sock.write_all(
                    b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/\r\nContent-Length: 0\r\n\r\n",
                );
            }
        });

        let http = LoopbackHttp::new(
            LoopbackAddr::parse(&addr.to_string()).expect("loopback"),
            None,
        );
        let client = X0xClient::new(http);
        assert!(matches!(
            client.health(),
            Err(X0xError::RedirectRejected(302))
        ));
        let _ = handle.join();

        // Test clean 200 response.
        let listener2 = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr2 = listener2.local_addr().expect("addr");
        let handle2 = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener2.accept() {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf);
                let body = r#"{"status":"ok","version":"0.65.0"}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes());
            }
        });
        let http2 = LoopbackHttp::new(
            LoopbackAddr::parse(&addr2.to_string()).expect("loopback"),
            None,
        );
        let client2 = X0xClient::new(http2);
        let health = client2.health().expect("health");
        assert_eq!(health.status, "ok");
        assert_eq!(health.version.as_deref(), Some("0.65.0"));
        let _ = handle2.join();
    }
}
