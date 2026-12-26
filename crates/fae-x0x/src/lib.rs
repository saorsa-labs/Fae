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
    DmStream, Drain, DrainEnd, Health, InboundBody, InboundDm, LocalAgent, Receipt, SealedEnvelope,
    SendOutcome, Status, X0xClient, ENVELOPE_DM_PREFIX,
};
pub use http::LoopbackHttp;
pub use mock::{MockTransport, RecordedCall};
pub use types::{
    ApiToken, LoopbackAddr, WireRequest, WireResponse, X0xError, X0xTransport,
    ALLOWED_ROUTE_SNAPSHOT, MAX_HTTP_BODY_BYTES, MAX_SSE_BACKFILL, MAX_SSE_EVENT_BYTES,
};

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
    use base64::Engine as _;
    use ed25519_dalek::SigningKey;
    use fae_gate::{
        Action, AuditLog, AuditSink, Delivery, EnvelopeKind, Gate, GateError, ManualClock, Origin,
        PeerEnvelope, PinnedKeys, Taint,
    };
    use fae_membrane::{AgentId, Compartment, DataTier, Label, Recipient, RecipientSet};

    use super::*;

    fn shown(dm: &InboundDm) -> String {
        match &dm.body {
            InboundBody::Text(text) => text.to_escaped_display(),
            InboundBody::Envelope(sealed) => panic!("expected text, got {sealed:?}"),
        }
    }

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

    fn mint_auth(peer: AgentId, body: &str) -> fae_gate::AuthorisedAction {
        let (audit, _) = AuditLog::in_memory();
        let gate = Gate::open(audit, Box::new(ManualClock::new(10_000, 0))).expect("gate");
        let pending = gate
            .propose(Origin::OwnerTyped, Taint::Clean, dm_action(peer, body))
            .expect("propose");
        let capsule = gate
            .approve(pending.id(), Origin::OwnerTyped, pending.shown_sha256())
            .expect("approve");
        gate.authorise(capsule).expect("authorise")
    }

    fn serve_raw_once(response: &'static [u8]) -> (LoopbackHttp, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf);
                let _ = sock.write_all(response);
                let _ = sock.flush();
            }
        });
        let http = LoopbackHttp::new(
            LoopbackAddr::parse(&addr.to_string()).expect("loopback"),
            None,
        );
        (http, handle)
    }

    #[test]
    fn loopback_addr_rejects_non_loopback_hostnames_and_port_zero() {
        assert!(LoopbackAddr::parse("127.0.0.1:12700").is_ok());
        assert!(LoopbackAddr::parse("127.1.2.3:8080").is_ok());
        assert!(LoopbackAddr::parse("[::1]:12700").is_ok());

        // Port 0 is rejected.
        assert!(LoopbackAddr::parse("127.0.0.1:0").is_err());
        assert!(LoopbackAddr::parse("[::1]:0").is_err());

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
                ("GET", "/direct/receipts/{logical_id}"),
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
    fn api_token_enforces_visible_ascii_symlink_rejection_and_unix_permissions() {
        let token =
            ApiToken::from_string("super-secret-token-value\r\n".to_owned()).expect("valid");
        let dbg = format!("{token:?}");
        assert!(!dbg.contains("super-secret-token-value"));
        assert_eq!(dbg, "ApiToken([REDACTED])");

        assert!(ApiToken::from_string("bad\r\nHeader: injected".to_owned()).is_err());
        assert!(ApiToken::from_string("bad space".to_owned()).is_err());
        assert!(ApiToken::from_string("non-ascii-\u{0085}-c1".to_owned()).is_err());
        assert!(ApiToken::from_string("emoji-\u{1F600}".to_owned()).is_err());
        assert!(ApiToken::from_string("".to_owned()).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::{symlink, PermissionsExt};
            let dir =
                std::env::temp_dir().join(format!("fae-token-test-dir-{}", std::process::id()));
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join("api.token");
            let link = dir.join("api-link.token");
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(&link);

            std::fs::write(&path, "secret-token\n").expect("write");
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).expect("chmod");
            assert!(matches!(
                ApiToken::load_from_file(&path),
                Err(X0xError::InsecureTokenFilePermissions)
            ));

            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).expect("chmod");
            assert!(ApiToken::load_from_file(&path).is_ok());

            // Symlinks and directories must be rejected.
            symlink(&path, &link).expect("symlink");
            assert!(matches!(
                ApiToken::load_from_file(&link),
                Err(X0xError::InvalidApiToken)
            ));
            assert!(matches!(
                ApiToken::load_from_file(&dir),
                Err(X0xError::InvalidApiToken)
            ));

            // A FIFO must be rejected before `open()`, which would block with no writer.
            let fifo = dir.join("api.fifo");
            let _ = std::fs::remove_file(&fifo);
            let made = std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .expect("mkfifo");
            assert!(made.success());
            assert!(matches!(
                ApiToken::load_from_file(&fifo),
                Err(X0xError::InvalidApiToken)
            ));

            let _ = std::fs::remove_file(&fifo);
            let _ = std::fs::remove_file(&link);
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_dir(&dir);
        }
    }

    #[test]
    fn send_dm_uses_real_x0xd_contract_and_claims_once() {
        let peer = agent(0xab);
        let auth = mint_auth(peer, "hello peer");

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
        assert_eq!(sent_json["agent_id"], peer.to_hex());
        assert_eq!(sent_json["payload"], BASE64_STANDARD.encode(b"hello peer"));
        assert_eq!(sent_json["logical_id"], auth.logical_id());
        assert_eq!(sent_json["require_durable_app_ack"], true);
        assert!(sent_json.get("recipient").is_none());
        assert!(sent_json.get("body").is_none());
        assert!(sent_json.get("queue_on_ack_timeout_ms").is_none());
    }

    #[test]
    fn send_dm_maps_real_x0xd_outcomes_accurately() {
        let transport = MockTransport::new();
        let client = X0xClient::new(transport.clone());

        // 1. 202 queued -> Unknown
        transport.set_send_status(202);
        let auth_202 = mint_auth(agent(1), "queued");
        assert!(matches!(
            client.send_dm(&auth_202),
            Ok(SendOutcome::Unknown {
                http_status: 202,
                ..
            })
        ));

        // 2. 200 Unreachable -> Failed (NOT Committed!)
        transport.set_send_response(
            200,
            br#"{"ok":true,"outcome":"Unreachable","addr":null}"#.to_vec(),
        );
        let auth_unreach = mint_auth(agent(1), "unreach");
        assert!(matches!(
            client.send_dm(&auth_unreach),
            Ok(SendOutcome::Failed {
                http_status: 200,
                ..
            })
        ));

        // 3. 200 ack_unknown -> Unknown (NOT Committed!)
        transport.set_send_response(
            200,
            br#"{"ok":false,"outcome":"ack_unknown","logical_id":"fae-1"}"#.to_vec(),
        );
        let auth_ack_unk = mint_auth(agent(1), "ack_unknown");
        assert!(matches!(
            client.send_dm(&auth_ack_unk),
            Ok(SendOutcome::Unknown {
                http_status: 200,
                ..
            })
        ));

        // 4. 504 timeout with ack_unknown -> Err(HttpStatus 504), NOT definitively_not_sent (ambiguous!)
        transport.set_send_response(
            504,
            br#"{"ok":false,"error":"timeout","outcome":"ack_unknown","detail":"timed out"}"#
                .to_vec(),
        );
        let auth_504 = mint_auth(agent(1), "timeout");
        let err_504 = client.send_dm(&auth_504).unwrap_err();
        assert!(!err_504.is_definitively_not_sent());

        // 5. 403 -> Failed with the reason that x0xd gave, whatever it is about. Without one
        // -> Err(HttpStatus 403), definitively_not_sent! Only a 401 is about Fae's token.
        for reason in [
            "recipient_pairing_denied",
            "rider tokens are denied on this route",
        ] {
            let body = format!(r#"{{"ok":false,"error":"{reason}"}}"#);
            transport.set_send_response(403, body.into_bytes());
            assert!(matches!(
                client.send_dm(&mint_auth(agent(1), "denied")),
                Ok(SendOutcome::Failed { http_status: 403, reason: given, .. })
                    if given == reason
            ));
        }
        for status in [401, 403] {
            transport.set_send_response(status, b"no".to_vec());
            let err = client.send_dm(&mint_auth(agent(1), "denied")).unwrap_err();
            assert!(err.is_definitively_not_sent());
            assert_eq!(err.is_unreachable_or_unauthorised(), status == 401);
            assert_eq!(err.is_refused(), status == 403);
        }
        assert!(X0xError::Refused("no".into()).is_definitively_not_sent());

        // 6. 408 Request Timeout -> ambiguous (NOT definitively_not_sent)!
        assert!(!X0xError::HttpStatus { status: 408 }.is_definitively_not_sent());
        assert!(X0xError::PreSendIo("connection refused".into()).is_definitively_not_sent());
        assert!(!X0xError::Io("read timed out".into()).is_definitively_not_sent());
        assert!(!X0xError::MalformedHttp("bad").is_definitively_not_sent());
    }

    #[test]
    fn x0xd_wire_contract_fixtures_for_health_status_receipt_and_events() {
        let peer = agent(7);
        let peer_hex = peer.to_hex();
        let machine_hex = "b2".repeat(32);

        // Contract test against real x0xd GET /health + GET /status + GET /direct/receipts/{id}
        let transport = MockTransport::new();
        let client = X0xClient::new(transport.clone());

        let health = client.health().expect("health");
        assert!(health.ok);
        assert_eq!(health.status, "healthy");
        assert_eq!(health.peers, 1);
        assert_eq!(health.send_ready_peers, 1);

        let status = client.status().expect("status");
        assert!(status.ok);
        assert_eq!(status.status, "connected");
        assert_eq!(status.peers, 1);
        assert_eq!(status.send_ready_peers, 1);

        // Schema drift must fail loudly (no silent #[serde(default)] on Status/Health fields).
        assert!(serde_json::from_str::<Status>(r#"{"connected_peers":0,"healthy":true}"#).is_err());
        assert!(
            serde_json::from_str::<Receipt>(r#"{"delivered":true,"state":"committed"}"#).is_err()
        );

        // Real x0xd receipt route & response shape: GET /direct/receipts/{logical_id}?agent_id=...
        let receipt = client.dm_receipt("fae-1-abcdef", &peer).expect("receipt");
        assert!(receipt.is_delivered());
        assert_eq!(receipt.logical_id, "fae-1-abcdef");
        assert_eq!(receipt.agent_id, peer);
        let calls = transport.recorded_calls();
        assert_eq!(
            calls.last().expect("call").path,
            format!("/direct/receipts/fae-1-abcdef?agent_id={peer_hex}")
        );

        // Real x0xd SSE events: keepalive comment, history_direct_message, multi-line data:,
        // base64 payload, unverified drop, malformed frame skip, and `event: live` terminator!
        let payload_b64 = BASE64_STANDARD.encode(b"hello from x0xd");
        let multiline_payload_b64 = BASE64_STANDARD.encode(b"multiline frame");
        let sse = format!(
            ": ping\n\n\
             event: history_direct_message\n\
             data: {{\"sender\":\"{peer_hex}\",\"machine_id\":\"{machine_hex}\",\"payload\":\"{payload_b64}\",\"received_at\":1774860000,\"verified\":true}}\n\n\
             event: direct_message\n\
             data: {{\"sender\":\"{peer_hex}\",\"machine_id\":\"{machine_hex}\",\"payload\":\"{payload_b64}\",\"received_at\":1774860001,\"verified\":false}}\n\n\
             event: direct_message\n\
             data: not-valid-json\n\n\
             event: direct_message\n\
             data: {{\"sender\":\"{peer_hex}\",\n\
             data: \"machine_id\":\"{machine_hex}\",\"payload\":\"{multiline_payload_b64}\",\"received_at\":1774860002,\"verified\":true}}\n\n\
             event: live\n\
             data: {{}}\n\n\
             event: direct_message\n\
             data: {{\"sender\":\"{peer_hex}\",\"machine_id\":\"{machine_hex}\",\"payload\":\"{payload_b64}\",\"received_at\":1774860003,\"verified\":true}}\n\n"
        );
        transport.set_sse_payload(sse);
        let mut stream = client.dm_events_backfill(50).expect("stream");
        let drain = stream.collect_bounded(50, Duration::from_secs(2));
        assert_eq!((drain.end, drain.oversized), (DrainEnd::Live, 0));
        let msgs = drain.dms;
        // Stopped cleanly at `event: live` before the 4th message!
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].sender, peer);
        assert_eq!(shown(&msgs[0]), "hello from x0xd");
        assert_eq!(shown(&msgs[1]), "multiline frame");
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
        let cap = gate
            .approve(p.id(), Origin::OwnerTyped, p.shown_sha256())
            .expect("approve");
        let transport = MockTransport::new();
        assert!(gate.authorise(cap).is_err());
        assert!(transport.recorded_calls().is_empty());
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
        let opened = sealed
            .open(&sender, &keys, &audit, Delivery::New)
            .expect("open");
        assert_eq!(opened.text().to_escaped_display(), "sealed hi");
    }

    #[test]
    fn a_dm_id_is_optional_and_a_malformed_one_does_not_hide_the_dm() {
        let (sender, id) = (agent(4), [0xab; 32]);
        let hex = AgentId::from_bytes(id).to_hex();
        let cases = [
            (format!(r#","msg_id":"{hex}""#), Some(id)),
            (String::new(), None),
            (r#","msg_id":null"#.to_owned(), None),
            (r#","msg_id":7"#.to_owned(), None),
            (r#","msg_id":"abc""#.to_owned(), None),
            (format!(r#","msg_id":"{hex}00""#), None),
        ];
        let mock = MockTransport::new();
        let frames = cases.iter().map(|(field, _)| {
            format!(
                "event: history_direct_message\ndata: {{\"sender\":\"{sender}\",\"verified\":true,\"payload\":\"aGk=\"{field}}}\n\n"
            )
        });
        mock.set_sse_payload(frames.collect::<String>());
        let dms = X0xClient::new(mock)
            .dm_events()
            .expect("stream")
            .collect_all()
            .dms;
        let ids: Vec<_> = dms.iter().map(|dm| dm.msg_id).collect();
        assert_eq!(ids, cases.map(|(_, expected)| expected));
    }

    /// A stored DM from agent 4 as `x0xd` replays it.
    fn event(payload: &[u8]) -> String {
        format!(
            "event: history_direct_message\ndata: {{\"sender\":\"{}\",\"verified\":true,\"payload\":\"{}\"}}\n\n",
            agent(4),
            BASE64_STANDARD.encode(payload)
        )
    }

    const LIVE: &str = "event: live\ndata: {}\n\n";

    fn drain(events: String, max_dms: usize) -> Drain {
        let mock = MockTransport::new();
        mock.set_sse_payload(events);
        let mut stream = X0xClient::new(mock).dm_events_backfill(5).expect("stream");
        stream.collect_bounded(max_dms, Duration::from_secs(5))
    }

    #[test]
    fn the_time_is_optional_and_a_malformed_one_does_not_hide_the_dm() {
        let cases = [
            (
                r#""verified":true,"received_at":1774860000123"#,
                Some(1_774_860_000_123),
            ),
            (r#""verified":true"#, None),
            (r#""verified":true,"received_at":null"#, None),
            (r#""verified":true,"received_at":-5"#, None),
            (r#""verified":true,"received_at":1.5"#, None),
            (r#""verified":true,"received_at":"today""#, None),
        ];
        let events = cases.map(|(fields, _)| event(b"hi").replace(r#""verified":true"#, fields));
        let drain = drain(events.concat() + LIVE, 10);
        let times: Vec<_> = drain.dms.iter().map(|dm| dm.received_at_ms).collect();
        assert_eq!(times, cases.map(|(_, expected)| expected));
    }

    #[test]
    fn oversized_events_are_counted_and_hide_nothing_else() {
        let over = "x".repeat(MAX_SSE_EVENT_BYTES);
        let largest = vec![b'm'; 49_152];
        let many_lines = format!("data: {}\n", "y".repeat(1000)).repeat(100);
        for (what, large, counted) in [
            ("payload", event(&largest.repeat(2)), 1),
            (
                "many lines",
                format!("event: direct_message\n{many_lines}\n"),
                1,
            ),
            ("no name", format!("data: {over}\n\n"), 1),
            (
                "name afterwards",
                format!("data: {over}\nevent: direct_message\n\n"),
                1,
            ),
            (
                "line ending at the cap",
                format!("data: {}\n\n", &over[6..]),
                1,
            ),
            // Known not to be a DM.
            (
                "other event",
                format!("event: direct.request\ndata: {over}\n\n"),
                0,
            ),
            ("comment", format!(": {over}{over}\n\n"), 0),
        ] {
            for place in 0..3 {
                let mut events = [event(b"one"), event(&largest)].to_vec();
                events.insert(place, large.clone());
                let drain = drain(events.concat() + LIVE, 10);
                assert_eq!(drain.end, DrainEnd::Live, "{what}");
                assert_eq!(drain.oversized, counted, "{what}");
                let texts: Vec<_> = drain.dms.iter().map(shown).collect();
                assert_eq!(texts.len(), 2, "{what}");
                assert_eq!(texts[0], "one", "{what}");
                assert_eq!(texts[1].as_bytes(), largest, "{what}");
            }
        }
        // The longest line that still fits.
        let fits = format!("data: {}\n\n", &over[7..]);
        assert_eq!(drain(fits + LIVE, 10).oversized, 0);
    }

    #[test]
    fn a_drain_keeps_the_newest_dms_and_says_how_it_ended() {
        let numbered: String = (0..7).map(|i| event(i.to_string().as_bytes())).collect();
        let all = drain(numbered.clone() + LIVE + &event(b"later"), 3);
        assert_eq!(all.end, DrainEnd::Live);
        let texts: Vec<_> = all.dms.iter().map(shown).collect();
        assert_eq!(texts, ["4", "5", "6"]);
        assert_eq!((all.evicted_unidentified, all.stored), (4, 7));
        assert!(all.evicted_ids.is_empty());

        // Only DMs that were received can be left out, but every stored one is counted.
        let sent = event(b"out").replace("true", r#"true,"direction":"outbound""#);
        let live_dm = event(b"now").replace("history_", "");
        let other = "event: direct.request\ndata: {}\n\n";
        let large = event(&vec![b'x'; MAX_SSE_EVENT_BYTES]);
        let mixed = [&sent, &event(b"in"), &sent, &live_dm, other, &large, LIVE].concat();
        let mixed = drain(mixed, 2);
        assert!(mixed.evicted_ids.is_empty());
        let counts = (mixed.evicted_unidentified, mixed.stored, mixed.oversized);
        assert_eq!(counts, (0, 4, 1));

        let closed = drain(numbered.clone(), 10);
        assert_eq!((closed.end, closed.dms.len()), (DrainEnd::Closed, 7));
        // Without the blank line after it, the marker is still there.
        assert_eq!(drain(LIVE.trim_end().to_owned(), 10).end, DrainEnd::Live);
        // Cut off in the middle of a DM.
        let cut = drain(numbered[..numbered.len() - 9].to_owned(), 10);
        assert_eq!((cut.end, cut.dms.len()), (DrainEnd::Closed, 6));
    }

    #[test]
    fn a_drain_says_which_dms_it_left_out_as_far_as_it_can() {
        let id = |n: usize| AgentId::from_bytes([u8::try_from(n % 251).expect("byte"); 32]);
        let with_id = |n| {
            let field = format!(r#""verified":true,"msg_id":"{}""#, id(n));
            event(b"hi").replace(r#""verified":true"#, &field)
        };
        // The first is there twice, and once more among those that are kept.
        let events = [with_id(1), with_id(1), event(b"hi"), with_id(2), with_id(1)];
        let some = drain(events.concat() + LIVE, 1);
        assert_eq!(some.evicted_ids, [1, 1, 2].map(|n| *id(n).as_bytes()));
        assert_eq!(some.evicted_unidentified, 1);
        assert_eq!(some.dms.len(), 1);

        // However much `x0xd` sends, the list stays short, and nothing goes uncounted.
        let many: String = (0..MAX_SSE_BACKFILL + 8).map(with_id).collect();
        let many = drain(many + LIVE, 1);
        assert_eq!(many.evicted_ids.len(), MAX_SSE_BACKFILL);
        assert_eq!(many.evicted_unidentified, 7);
    }

    #[test]
    fn prefixed_dms_become_sealed_envelopes_even_when_damaged() {
        let sender = agent(4);
        let mock = MockTransport::new();
        let frame = |payload: &[u8]| {
            format!(
                "event: direct_message\ndata: {{\"sender\":\"{sender}\",\"verified\":true,\"payload\":\"{}\"}}\n\n",
                BASE64_STANDARD.encode(payload)
            )
        };
        let signer = SigningKey::from_bytes(&[5; 32]);
        let env = PeerEnvelope::sign(
            &signer,
            "env-1".to_owned(),
            sender,
            EnvelopeKind::DirectMessage,
            "signed hello".to_owned(),
        );
        let mut good = ENVELOPE_DM_PREFIX.to_vec();
        good.extend(serde_json::to_vec(&env).expect("json"));
        let damaged = [ENVELOPE_DM_PREFIX, b"\xff\xfe"].concat();
        mock.set_sse_payload(
            [&good[..], &damaged, b"fae-envelope/1 no newline"]
                .map(frame)
                .concat(),
        );
        let client = X0xClient::new(mock);
        let mut dms = client
            .dm_events()
            .expect("stream")
            .collect_all()
            .dms
            .into_iter();

        let mut keys = PinnedKeys::new();
        keys.insert(sender, signer.verifying_key());
        let (audit, _) = AuditLog::in_memory();
        let mut open = || match dms.next().expect("dm").body {
            InboundBody::Envelope(sealed) => sealed.open(&sender, &keys, &audit, Delivery::New),
            InboundBody::Text(_) => panic!("envelope shown as text"),
        };
        let accepted = open().expect("genuine envelope");
        assert_eq!(accepted.text().to_escaped_display(), "signed hello");
        assert!(matches!(open(), Err(GateError::InvalidJson { .. })));
        assert_eq!(shown(&dms.next().expect("dm")), "fae-envelope/1 no newline");
    }

    #[test]
    fn loopback_http_hardening_rejects_ambiguous_and_malformed_responses() {
        // 1. Redirect rejected
        let (http, h) = serve_raw_once(
            b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(matches!(
            X0xClient::new(http).health(),
            Err(X0xError::RedirectRejected(302))
        ));
        let _ = h.join();

        // 2. Malformed HTTP version ("HTTP/1.foo")
        let (http, h) = serve_raw_once(b"HTTP/1.foo 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        assert!(matches!(
            X0xClient::new(http).health(),
            Err(X0xError::MalformedHttp(_))
        ));
        let _ = h.join();

        // 3. Leading '+' in status code ("+200")
        let (http, h) = serve_raw_once(b"HTTP/1.1 +200 OK\r\nContent-Length: 2\r\n\r\n{}");
        assert!(matches!(
            X0xClient::new(http).health(),
            Err(X0xError::MalformedHttp(_))
        ));
        let _ = h.join();

        // 4. Both Transfer-Encoding and Content-Length present -> rejected
        let (http, h) = serve_raw_once(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n0\r\n\r\n",
        );
        assert!(matches!(
            X0xClient::new(http).health(),
            Err(X0xError::MalformedHttp(_))
        ));
        let _ = h.join();

        // 5. Conflicting duplicate Content-Length -> rejected
        let (http, h) =
            serve_raw_once(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 5\r\n\r\n{}");
        assert!(matches!(
            X0xClient::new(http).health(),
            Err(X0xError::MalformedHttp(_))
        ));
        let _ = h.join();

        // 6. Non-chunked / substring Transfer-Encoding -> rejected
        let (http, h) =
            serve_raw_once(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: unchunked\r\n\r\n0\r\n\r\n");
        assert!(matches!(
            X0xClient::new(http).health(),
            Err(X0xError::MalformedHttp(_))
        ));
        let _ = h.join();

        // 7. Leading '+' in chunk size -> rejected
        let (http, h) = serve_raw_once(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+2\r\n{}\r\n0\r\n\r\n",
        );
        assert!(matches!(
            X0xClient::new(http).health(),
            Err(X0xError::MalformedHttp(_))
        ));
        let _ = h.join();

        // 8. Non-CRLF chunk data terminator -> rejected
        let (http, h) = serve_raw_once(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}XX0\r\n\r\n",
        );
        assert!(matches!(
            X0xClient::new(http).health(),
            Err(X0xError::MalformedHttp(_))
        ));
        let _ = h.join();

        // 9. Valid chunked response with trailer header -> accepted!
        let valid_health = r#"{"ok":true,"status":"healthy","version":"0.65.0","peers":2,"send_ready_peers":2,"uptime_secs":99}"#;
        let chunked_resp = format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\nX-Trailer: ok\r\n\r\n",
            valid_health.len(),
            valid_health
        );
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf);
                let _ = sock.write_all(chunked_resp.as_bytes());
            }
        });
        let http = LoopbackHttp::new(
            LoopbackAddr::parse(&addr.to_string()).expect("loopback"),
            None,
        );
        let health = X0xClient::new(http).health().expect("valid chunked health");
        assert!(health.ok);
        assert_eq!(health.status, "healthy");
        assert_eq!(health.version, "0.65.0");
        assert_eq!(health.peers, 2);
        let _ = handle.join();

        // 10. Whitespace in, before the colon of, or in place of a header name -> rejected
        for resp in [
            &b"HTTP/1.1 200 OK\r\nContent-Length : 2\r\n\r\n{}"[..],
            &b"HTTP/1.1 200 OK\r\n Content-Length: 2\r\n\r\n{}"[..],
            &b"HTTP/1.1 200 OK\r\n: 2\r\n\r\n{}"[..],
        ] {
            let (http, h) = serve_raw_once(resp);
            assert!(matches!(
                X0xClient::new(http).health(),
                Err(X0xError::MalformedHttp("invalid header name"))
            ));
            let _ = h.join();
        }
    }

    #[test]
    fn call_deadline_is_enforced_between_chunk_trailer_lines() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf);
                let _ =
                    sock.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n");
                // Drip trailers for ~3 s, each well inside a single read timeout.
                for _ in 0..60 {
                    if sock.write_all(b"X-T: 1\r\n").is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(50));
                }
            }
        });
        let http = LoopbackHttp::new(
            LoopbackAddr::parse(&addr.to_string()).expect("loopback"),
            None,
        )
        .with_call_deadline(Duration::from_millis(300));
        let start = std::time::Instant::now();
        assert!(matches!(
            X0xClient::new(http).health(),
            Err(X0xError::Io(_))
        ));
        assert!(start.elapsed() < Duration::from_secs(2));
        let _ = handle.join();
    }

    /// Serve `head` at once, then `drip` repeated one byte every 20 ms for up to 5 s.
    fn serve_dripping(
        head: &'static [u8],
        drip: &'static [u8],
    ) -> (LoopbackHttp, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf);
                let _ = sock.write_all(head);
                for byte in drip.iter().cycle().take(250) {
                    if sock.write_all(&[*byte]).is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
            }
        });
        let http = LoopbackHttp::new(
            LoopbackAddr::parse(&addr.to_string()).expect("loopback"),
            None,
        );
        (http, handle)
    }

    #[test]
    fn call_deadline_is_enforced_within_every_kind_of_dripped_line() {
        for (what, head, drip) in [
            ("status line", &b"HTTP/1.1 200 "[..], &b"O"[..]),
            ("header", b"HTTP/1.1 200 OK\r\nX-Slow: ", b"a"),
            (
                "chunk size",
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2;",
                b"x",
            ),
            (
                "trailer",
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-T: ",
                b"a",
            ),
            (
                "body",
                b"HTTP/1.1 200 OK\r\nContent-Length: 5000\r\n\r\n",
                b"a",
            ),
        ] {
            let (http, handle) = serve_dripping(head, drip);
            let http = http.with_call_deadline(Duration::from_millis(300));
            let start = std::time::Instant::now();
            let res = X0xClient::new(http).health();
            let elapsed = start.elapsed();
            assert!(matches!(res, Err(X0xError::Io(_))), "{what}: {res:?}");
            assert!(elapsed >= Duration::from_millis(250), "{what}: {elapsed:?}");
            assert!(elapsed < Duration::from_secs(2), "{what}: {elapsed:?}");
            let _ = handle.join();
        }
    }

    #[test]
    fn sse_drain_deadline_holds_against_dripped_lines_and_chunk_framing() {
        for (what, head, drip) in [
            (
                "plain line",
                &b"HTTP/1.1 200 OK\r\n\r\ndata: "[..],
                &b"a"[..],
            ),
            (
                "chunked line",
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n",
                b"1\r\na\r\n",
            ),
            (
                "chunk header",
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1;",
                b"x",
            ),
        ] {
            let (http, handle) = serve_dripping(head, drip);
            let client = X0xClient::new(http.with_stream_read_timeout(Duration::from_millis(300)));
            let mut stream = client.dm_events().expect("stream");
            let start = std::time::Instant::now();
            let drain = stream.collect_bounded(10, Duration::from_millis(300));
            assert!(drain.dms.is_empty());
            // Dripped framing yields no data, which the transport takes for a stall.
            assert!(
                matches!(drain.end, DrainEnd::Deadline | DrainEnd::Stalled),
                "{what}: {:?}",
                drain.end
            );
            let elapsed = start.elapsed();
            assert!(elapsed < Duration::from_secs(2), "{what}: {elapsed:?}");
            drop(stream);
            let _ = handle.join();
        }
    }

    #[test]
    fn chunked_sse_events_split_across_chunks_are_reassembled() {
        let peer_hex = agent(3).to_hex();
        let payload = BASE64_STANDARD.encode(b"in pieces");
        let event = format!(
            "event: direct_message\ndata: {{\"sender\":\"{peer_hex}\",\"payload\":\"{payload}\",\"verified\":true}}\n\nevent: live\ndata: {{}}\n\n"
        );
        let mut resp = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_owned();
        for piece in event.as_bytes().chunks(7) {
            let piece = std::str::from_utf8(piece).expect("ascii");
            resp.push_str(&format!("{:x}\r\n{piece}\r\n", piece.len()));
        }
        resp.push_str("0\r\n\r\n");
        let (http, handle) = serve_raw_once(Box::leak(resp.into_boxed_str()).as_bytes());
        let mut stream = X0xClient::new(http).dm_events().expect("stream");
        let msgs = stream.collect_all().dms;
        assert_eq!(msgs.len(), 1);
        assert_eq!(shown(&msgs[0]), "in pieces");
        let _ = handle.join();
    }

    #[test]
    fn sse_bounded_drain_returns_partial_results_on_endless_stream_timeout() {
        let peer = agent(3);
        let peer_hex = peer.to_hex();
        let payload_b64 = BASE64_STANDARD.encode(b"arrived before stall");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf);
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
                let ev = format!(
                    "event: direct_message\ndata: {{\"sender\":\"{peer_hex}\",\"payload\":\"{payload_b64}\",\"verified\":true}}\n\n"
                );
                let _ = sock.write_all(head.as_bytes());
                let _ = sock.write_all(ev.as_bytes());
                let _ = sock.flush();
                // Keep socket open without sending `event: live` or EOF.
                thread::sleep(Duration::from_millis(600));
            }
        });

        let http = LoopbackHttp::new(
            LoopbackAddr::parse(&addr.to_string()).expect("loopback"),
            None,
        )
        .with_stream_read_timeout(Duration::from_millis(120));
        let client = X0xClient::new(http);
        let mut stream = client.dm_events().expect("stream");
        let drain = stream.collect_bounded(10, Duration::from_millis(300));
        assert_eq!(drain.end, DrainEnd::Stalled);
        assert_eq!(drain.dms.len(), 1);
        assert_eq!(shown(&drain.dms[0]), "arrived before stall");
        let _ = handle.join();
    }
}
