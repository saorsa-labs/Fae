#!/usr/bin/env python3
"""Build OpenAI/ChatML tool schemas covering 100% of x0x_capability_manifest.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def fn(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


def build_grouped_tools() -> list[dict[str, Any]]:
    """Concise, strongly-typed tool surface covering 100% of x0x 0.63 + Fae extensions."""
    return [
        fn(
            "x0x_node_status",
            "Check x0xd daemon health, runtime status, uptime, constitution, problem reports, or gracefully stop the daemon.",
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "health",
                        "status",
                        "stop",
                        "report_create",
                        "report_list",
                        "report_get",
                        "constitution",
                        "doctor",
                        "instances",
                        "start",
                        "routes",
                        "tree",
                        "uninstall",
                        "purge",
                    ],
                },
                "report_id": {"type": "string"},
                "deliver_to": {"type": "string"},
                "deliver_to_maintainer": {"type": "boolean"},
                "config_path": {"type": "string"},
                "foreground": {"type": "boolean"},
                "bundle_path": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_auth_session",
            "Manage x0xd GUI/API session tokens (create, refresh, revoke).",
            {
                "action": {"type": "string", "enum": ["create", "refresh", "revoke"]},
                "idle_ms": {"type": "integer"},
            },
            ["action"],
        ),
        fn(
            "x0x_identity",
            "Inspect or manage agent/user identity, announcements, agent cards, A2A card, introductions, onboarding, profile, signing, verification, and revocations.",
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "agent_info",
                        "user_id",
                        "user_id_create",
                        "user_id_inspect",
                        "announce",
                        "card",
                        "a2a_card",
                        "introduction",
                        "onboard",
                        "import_card",
                        "sign",
                        "verify",
                        "profile_get",
                        "profile_set",
                        "revoke",
                        "revocations",
                        "rebuild_revocation_store",
                    ],
                },
                "include_user_identity": {"type": "boolean"},
                "human_consent": {"type": "boolean"},
                "withdraw_consent": {"type": "boolean"},
                "display_name": {"type": "string"},
                "human_name": {"type": "string"},
                "machine_name": {"type": "string"},
                "include_groups": {"type": "boolean"},
                "include_local_addresses": {"type": "boolean"},
                "peer": {"type": "string"},
                "card": {"type": "string"},
                "trust_level": {"type": "string", "enum": ["blocked", "unknown", "known", "trusted"]},
                "context": {"type": "string"},
                "payload_b64": {"type": "string"},
                "signature_b64": {"type": "string"},
                "public_key_b64": {"type": "string"},
                "agent_id": {"type": "string"},
                "machine_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_owner_and_sync",
            "Manage owner agents, owner machines, lost devices, placement, home space, Tier-1 device sync, key-move ceremonies, and owner group recovery mandates.",
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "home_get",
                        "home_rename",
                        "home_seat",
                        "owner_agents",
                        "owner_machines",
                        "owner_placement",
                        "agent_placement",
                        "issue_agent",
                        "revoke_agent",
                        "lose_device",
                        "recovery_mandate",
                        "sync_devices",
                        "sync_enroll",
                        "sync_revoke",
                        "move_list",
                        "move_authorize",
                        "move_export",
                        "move_import",
                        "move_activate",
                        "move_abort",
                        "move_retire",
                    ],
                },
                "name": {"type": "string"},
                "agent_id": {"type": "string"},
                "machine_id": {"type": "string"},
                "agent_public_key": {"type": "string"},
                "mode": {"type": "string"},
                "label": {"type": "string"},
                "reason": {"type": "string"},
                "force": {"type": "boolean"},
                "group_id": {"type": "string"},
                "promoted_agent_id": {"type": "string"},
                "to_machine": {"type": "string"},
                "placement": {"type": "string"},
                "move_epoch": {"type": "integer"},
                "ttl_secs": {"type": "integer"},
            },
            ["action"],
        ),
        fn(
            "x0x_network_and_diagnostics",
            "Inspect peers, network status, bootstrap cache, probe peer health, event streams, or query any diagnostics subsystem.",
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "peers",
                        "network_status",
                        "bootstrap_cache",
                        "peer_probe",
                        "peer_health",
                        "peers_events",
                        "events",
                        "diagnostics",
                    ],
                },
                "peer_id": {"type": "string"},
                "timeout_ms": {"type": "integer"},
                "subsystem": {
                    "type": "string",
                    "enum": [
                        "connectivity",
                        "ack",
                        "gossip",
                        "transport",
                        "upgrade",
                        "relay",
                        "dm",
                        "groups",
                        "history",
                        "state-sync",
                        "exec",
                        "connect",
                        "ws",
                        "sidecar-quarantine",
                        "webhooks",
                    ],
                },
                "agent_id": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_presence_and_discovery",
            "Discover online peers, FOAF random walks, 4-word speakable lookups, discovered agents/machines, presence events, and reachability.",
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "presence_all",
                        "presence_online",
                        "presence_foaf",
                        "presence_find",
                        "presence_status",
                        "presence_events",
                        "agents_list",
                        "agents_get",
                        "agents_find",
                        "agents_reachability",
                        "agents_machine",
                        "agents_by_user",
                        "machines_list",
                        "machines_get",
                        "machines_by_user",
                        "find_words",
                        "connect_words",
                    ],
                },
                "agent_id": {"type": "string"},
                "machine_id": {"type": "string"},
                "user_id": {"type": "string"},
                "words": {"type": "string"},
                "ttl": {"type": "integer"},
                "timeout_ms": {"type": "integer"},
                "unfiltered": {"type": "boolean"},
                "wait": {"type": "boolean"},
            },
            ["action"],
        ),
        fn(
            "x0x_contacts_and_trust",
            "Manage contacts, trust levels, pinned machines, revocations, and trust evaluation.",
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "list",
                        "add",
                        "update",
                        "remove",
                        "set_trust",
                        "revoke",
                        "revocations",
                        "machines_list",
                        "machines_add",
                        "machines_remove",
                        "machines_pin",
                        "machines_unpin",
                        "trust_evaluate",
                    ],
                },
                "agent_id": {"type": "string"},
                "machine_id": {"type": "string"},
                "trust_level": {"type": "string", "enum": ["blocked", "unknown", "known", "trusted"]},
                "identity_type": {"type": "string"},
                "label": {"type": "string"},
                "pinned": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_names",
            "Manage local TOFU petnames, owner labels, machine labels, pins, and name suggestions.",
            {
                "action": {"type": "string", "enum": ["list", "resolve", "owner_add", "owner_rm", "machine_label", "unpin", "accept", "dismiss"]},
                "name": {"type": "string"},
                "label": {"type": "string"},
                "user_id": {"type": "string"},
                "machine_id": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_direct_messaging",
            "Connect to peers/machines, send encrypted direct messages (including #2469 owner-to-rider DMs), inspect receipts/events, and manage pending DM requests.",
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "connect_agent",
                        "connect_machine",
                        "send",
                        "send_to_rider",
                        "connections",
                        "receipt",
                        "cancel",
                        "events",
                        "requests_list",
                        "requests_accept",
                        "requests_drop",
                    ],
                },
                "agent_id": {"type": "string"},
                "machine_id": {"type": "string"},
                "to_rider": {"type": "string"},
                "payload": {"type": "string"},
                "logical_id": {"type": "string"},
                "require_ack_ms": {"type": "integer"},
                "prefer_raw_quic": {"type": "boolean"},
                "raw_quic_receive_ack_ms": {"type": "integer"},
                "stop_fallback_on_raw_error": {"type": "boolean"},
                "require_gossip": {"type": "boolean"},
                "require_durable_app_ack": {"type": "boolean"},
                "deliver_until_ms": {"type": "integer"},
                "backfill": {"type": "integer"},
                "request_id": {"type": "string"},
                "sender_agent_id": {"type": "string"},
                "sender_user_id": {"type": "string"},
                "limit": {"type": "integer"},
                "trust_sender": {"type": "boolean"},
                "accept_all_from_sender": {"type": "boolean"},
                "block_sender": {"type": "boolean"},
            },
            ["action"],
        ),
        fn(
            "x0x_pubsub",
            "Publish to or manage gossip pub/sub topic subscriptions.",
            {
                "action": {"type": "string", "enum": ["publish", "subscribe", "unsubscribe"]},
                "topic": {"type": "string"},
                "payload": {"type": "string"},
                "subscription_id": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_history",
            "Query, search, inspect policy/stats, retain, or purge local durable message history.",
            {
                "action": {"type": "string", "enum": ["list", "message", "search", "scopes", "stats", "policy", "retain", "purge"]},
                "scope": {"type": "string"},
                "msg_id": {"type": "string"},
                "query": {"type": "string"},
                "limit": {"type": "integer"},
                "since_ms": {"type": "integer"},
                "until_ms": {"type": "integer"},
                "before_id": {"type": "integer"},
                "max_rows": {"type": "integer"},
                "budget_ms": {"type": "integer"},
            },
            ["action"],
        ),
        fn(
            "x0x_named_groups",
            "Create, join, invite, message, manage members/roles/bans/requests, discover shards, and inspect state/GSS crypto for Named Groups.",
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "list",
                        "create",
                        "info",
                        "update",
                        "leave",
                        "policy",
                        "set_name",
                        "members",
                        "add_member",
                        "remove_member",
                        "set_role",
                        "ban",
                        "unban",
                        "invite",
                        "join",
                        "open_join",
                        "join_status",
                        "send",
                        "messages",
                        "delegate",
                        "delegations",
                        "requests",
                        "request_access",
                        "approve_request",
                        "reject_request",
                        "cancel_request",
                        "discover",
                        "discover_nearby",
                        "discover_subscriptions",
                        "discover_subscribe",
                        "discover_unsubscribe",
                        "card",
                        "card_import",
                        "state",
                        "state_commits",
                        "state_seal",
                        "state_withdraw",
                        "recovery",
                        "reseat",
                        "rebind_certificate",
                        "quarantine_clear",
                        "secure_send",
                        "secure_encrypt",
                        "secure_decrypt",
                        "secure_reseal",
                        "secure_open_envelope",
                        "store_create",
                    ],
                },
                "group_id": {"type": "string"},
                "name": {"type": "string"},
                "description": {"type": "string"},
                "display_name": {"type": "string"},
                "preset": {"type": "string", "enum": ["private_secure", "public_request_secure", "public_open", "public_announce"]},
                "agent_id": {"type": "string"},
                "role": {"type": "string"},
                "invite": {"type": "string"},
                "body": {"type": "string"},
                "ciphertext": {"type": "string"},
                "envelope": {"type": "object"},
                "thread_root": {"type": "string"},
                "limit": {"type": "integer"},
                "q": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "after": {"type": "string"},
                "request_id": {"type": "string"},
                "to_agent": {"type": "string"},
                "scope": {"type": "string"},
                "expiry_ms": {"type": "integer"},
                "expiry_secs": {"type": "integer"},
                "kind": {"type": "string"},
                "shard": {"type": "string"},
                "reason": {"type": "string"},
                "force": {"type": "boolean"},
            },
            ["action"],
        ),
        fn(
            "x0x_mls_groups",
            "Manage low-level MLS encrypted groups (list, create, get, add/remove member, encrypt, decrypt, welcome).",
            {
                "action": {"type": "string", "enum": ["list", "create", "get", "add_member", "remove_member", "encrypt", "decrypt", "welcome"]},
                "group_id": {"type": "string"},
                "agent_id": {"type": "string"},
                "payload": {"type": "string"},
                "ciphertext": {"type": "string"},
                "epoch": {"type": "integer"},
            },
            ["action"],
        ),
        fn(
            "x0x_tasks",
            "Manage collaborative CRDT task lists (list, create, show tasks, add task, claim task, complete task).",
            {
                "action": {"type": "string", "enum": ["list_lists", "create_list", "show_tasks", "add_task", "claim_task", "complete_task"]},
                "list_id": {"type": "string"},
                "task_id": {"type": "string"},
                "name": {"type": "string"},
                "topic": {"type": "string"},
                "title": {"type": "string"},
                "description": {"type": "string"},
                "fence_token": {"type": "string"},
                "to_agent": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_stores",
            "Manage CRDT key-value stores (list, create, join, keys, get, put, rm, group store legacy imports).",
            {
                "action": {"type": "string", "enum": ["list", "create", "join", "keys", "get", "put", "rm", "legacy_imports", "legacy_download", "legacy_import"]},
                "store_id": {"type": "string"},
                "group_id": {"type": "string"},
                "name": {"type": "string"},
                "topic": {"type": "string"},
                "policy": {"type": "string", "enum": ["signed", "append_only", "self_keyed"]},
                "key": {"type": "string"},
                "value": {"type": "string"},
                "content_type": {"type": "string"},
                "expected_owner": {"type": "string"},
                "app": {"type": "string"},
                "source_id": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_files",
            "Send files to peers or inspect/accept/reject P2P file transfers.",
            {
                "action": {"type": "string", "enum": ["send", "receive", "transfers", "status", "accept", "reject"]},
                "agent_id": {"type": "string"},
                "accept_from": {"type": "string"},
                "file_path": {"type": "string"},
                "transfer_id": {"type": "string"},
                "output_dir": {"type": "string"},
                "reason": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_calls",
            "Initiate, list, inspect, accept, reject, or hang up encrypted audio/video calls (signaling over x0x, media in GUI).",
            {
                "action": {"type": "string", "enum": ["create", "list", "show", "accept", "reject", "hangup"]},
                "agent_id": {"type": "string"},
                "call_id": {"type": "string"},
                "video": {"type": "boolean"},
            },
            ["action"],
        ),
        fn(
            "x0x_gui",
            "Open or focus a view in the embedded x0x GUI (home, discover, people, network, presence, mls, admin, settings, dm/<id>, groups/<id>).",
            {
                "action": {"type": "string", "enum": ["show", "url"]},
                "view": {"type": "string"},
                "target_machine": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_exec_and_forwards",
            "Run or cancel allowlisted remote exec commands, manage TCP port forwards, view active byte streams, or manage connect/exec ACLs.",
            {
                "action": {"type": "string", "enum": ["exec_run", "exec_cancel", "exec_sessions", "forward_add", "forward_list", "forward_rm", "streams", "acl_connect_list", "acl_connect_add", "acl_connect_rm", "acl_exec_list", "acl_exec_add", "acl_exec_rm", "acl_reload"]},
                "agent_id": {"type": "string"},
                "argv": {"type": "array", "items": {"type": "string"}},
                "timeout_ms": {"type": "integer"},
                "cwd": {"type": "string"},
                "stdin_b64": {"type": "string"},
                "request_id": {"type": "string"},
                "local_addr": {"type": "string"},
                "peer_agent": {"type": "string"},
                "target_host": {"type": "string"},
                "target_port": {"type": "integer"},
                "ephemeral": {"type": "boolean"},
                "rule_json": {"type": "object"},
                "rule_id": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_grants",
            "Issue, list, renew, revoke, or access remote data via capability ShareGrants.",
            {
                "action": {"type": "string", "enum": ["list", "issue", "revoke", "renew", "received", "data_keys", "data_get", "data_put", "data_rm"]},
                "grant_id": {"type": "string"},
                "grantee_user": {"type": "string"},
                "agents": {"type": "array", "items": {"type": "string"}},
                "caps": {"type": "array", "items": {"type": "object"}},
                "ttl_secs": {"type": "integer"},
                "deliver_to": {"type": "string"},
                "agent": {"type": "string"},
                "group": {"type": "string"},
                "store": {"type": "string"},
                "key": {"type": "string"},
                "value": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "x0x_harness_and_riders",
            "Manage local AI harnesses, scoped rider tokens, #2516 rider APIs (directory, inbox, ack, events, status, refresh, veto, dm), companion plugins/voice, and local AI models.",
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "harness_list",
                        "harness_enrol",
                        "harness_remove",
                        "harness_foreign_wake",
                        "harness_renew",
                        "harness_who",
                        "harness_send",
                        "harness_setup",
                        "riders_list",
                        "riders_issue",
                        "riders_revoke",
                        "riders_clear_vetoes",
                        "rider_who",
                        "rider_inbox",
                        "rider_ack",
                        "rider_events",
                        "rider_status",
                        "rider_refresh",
                        "rider_dm_send",
                        "rider_veto",
                        "ai_models_list",
                        "ai_models_pull",
                        "ai_models_rm",
                        "ai_models_verify",
                        "plugin_install",
                        "plugin_list",
                        "plugin_status",
                        "plugin_remove",
                        "voice_start",
                        "voice_stop",
                        "voice_status",
                        "fae_control",
                    ],
                },
                "label": {"type": "string"},
                "from_label": {"type": "string"},
                "sub_agent_id": {"type": "string"},
                "target_sub_agent_id": {"type": "string"},
                "daemon_agent_id": {"type": "string"},
                "group_id": {"type": "string"},
                "bin": {"type": "string"},
                "bin_path": {"type": "string"},
                "cwd": {"type": "string"},
                "auto_wake": {"type": "boolean"},
                "allow_foreign_wake": {"type": "boolean"},
                "foreign_wake_profile": {"type": "string", "enum": ["off", "text-only"]},
                "wake_delay_secs": {"type": "integer"},
                "max_wakes_per_hour": {"type": "integer"},
                "max_wakes_per_day": {"type": "integer"},
                "token_id": {"type": "string"},
                "family_id": {"type": "integer"},
                "groups": {"type": "array", "items": {"type": "string"}},
                "scopes": {"type": "array", "items": {"type": "string"}},
                "ttl_secs": {"type": "integer"},
                "ttl_days": {"type": "integer"},
                "delegation": {"type": "object"},
                "after_id": {"type": "integer"},
                "limit": {"type": "integer"},
                "scope": {"type": "string"},
                "include_acked": {"type": "boolean"},
                "up_to_id": {"type": "integer"},
                "msg_ids": {"type": "array", "items": {"type": "string"}},
                "state": {"type": "string", "enum": ["idle", "busy", "error"]},
                "agent_id": {"type": "string"},
                "target": {"type": "string"},
                "payload": {"type": "string"},
                "body": {"type": "string"},
                "message": {"type": "string"},
                "model_id": {"type": "string"},
                "allow_licence": {"type": "boolean"},
                "reason": {"type": "string"},
                "plugin_name": {"type": "string"},
                "repo": {"type": "string"},
                "from_path": {"type": "string"},
                "trigger": {"type": "string", "enum": ["push_to_talk", "wake_word", "always_listening"]},
                "subcommand": {"type": "string", "enum": ["start", "stop", "status"]},
            },
            ["action"],
        ),
        fn(
            "x0x_websocket",
            "Inspect WebSocket endpoints (/ws, /ws/direct, /ws/sessions), active sessions, or frame specs.",
            {
                "action": {"type": "string", "enum": ["sessions", "ws_info", "ws_direct_info", "protocol_spec"]},
                "backfill": {"type": "integer"},
            },
            ["action"],
        ),
        fn(
            "x0x_ai_gateway",
            "Query or invoke the local OpenAI/Anthropic-compatible AI gateway (/v1/models, /v1/chat/completions, /v1/messages, /v1/embeddings).",
            {
                "action": {"type": "string", "enum": ["models", "chat_completions", "messages", "embeddings"]},
                "model": {"type": "string"},
                "messages": {"type": "array", "items": {"type": "object"}},
                "input": {},
                "system": {"type": "string"},
                "temperature": {"type": "number"},
                "max_tokens": {"type": "integer"},
                "stream": {"type": "boolean"},
            },
            ["action"],
        ),
        fn(
            "x0x_mcp",
            "Invoke or inspect bundled stdio MCP tools (x0x_who, x0x_send, x0x_dm_send, x0x_inbox, x0x_ack, x0x_veto) or launch `x0x mcp --as <label>`.",
            {
                "action": {"type": "string", "enum": ["mcp_server_start", "x0x_who", "x0x_send", "x0x_dm_send", "x0x_inbox", "x0x_ack", "x0x_veto"]},
                "label": {"type": "string"},
                "target": {"type": "string"},
                "message": {"type": "string"},
                "group_id": {"type": "string"},
                "daemon_agent_id": {"type": "string"},
                "target_sub_agent_id": {"type": "string"},
                "peek": {"type": "boolean"},
                "limit": {"type": "integer"},
                "up_to_id": {"type": "integer"},
                "msg_ids": {"type": "array", "items": {"type": "string"}},
                "family_id": {"type": "integer"},
                "reason": {"type": "string", "enum": ["anomalous_behavior", "unexpected_scope", "loop_detected", "other"]},
            },
            ["action"],
        ),
        fn(
            "x0x_upgrade_and_autostart",
            "Check, apply, announce, or clear holds on x0x self-upgrades, or inspect/configure autostart.",
            {
                "action": {"type": "string", "enum": ["upgrade_status", "upgrade_apply", "upgrade_announce", "upgrade_clear_hold", "autostart_status", "autostart_configure"]},
                "now": {"type": "boolean"},
                "version": {"type": "string"},
                "manifest_file": {"type": "string"},
                "signature_file": {"type": "string"},
                "remove": {"type": "boolean"},
                "repair": {"type": "boolean"},
                "launcher": {"type": "boolean"},
                "dry_run": {"type": "boolean"},
            },
            ["action"],
        ),
        fn(
            "x0x_config",
            "Inspect, validate, or update x0x configuration files (config.toml, exec-acl.toml, connect-acl.toml, plugins/fae.toml).",
            {
                "action": {"type": "string", "enum": ["get_section", "set_key", "list_sections", "validate", "get_fae_config", "set_fae_config"]},
                "file": {"type": "string", "enum": ["config.toml", "exec-acl.toml", "connect-acl.toml", "fae.toml"]},
                "section": {"type": "string"},
                "key": {"type": "string"},
                "value": {},
            },
            ["action"],
        ),
        fn(
            "fae_diary",
            "Manage personal or shared Fae circle diary/calendar events stored in an x0x CRDT KV store (`fae.diary`).",
            {
                "action": {"type": "string", "enum": ["add_event", "list_events", "check_availability", "update_event", "cancel_event", "share_with_circle"]},
                "event_id": {"type": "string"},
                "title": {"type": "string"},
                "start_iso": {"type": "string"},
                "end_iso": {"type": "string"},
                "notes": {"type": "string"},
                "participants": {"type": "array", "items": {"type": "string"}},
                "group_id": {"type": "string"},
                "date_filter": {"type": "string"},
            },
            ["action"],
        ),
        fn(
            "fae_circle",
            "Coordinate across 'the Fae' — linked peer x0x-Fae helpers in a shared Named Group over gossip/DM/presence/tasks.",
            {
                "action": {"type": "string", "enum": ["circle_status", "circle_broadcast", "delegate_task", "coordinate_meeting", "sync_diary"]},
                "group_id": {"type": "string"},
                "peer_name": {"type": "string"},
                "message": {"type": "string"},
                "task_title": {"type": "string"},
                "start_iso": {"type": "string"},
                "video": {"type": "boolean"},
            },
            ["action"],
        ),
        fn(
            "x0x_api_request",
            "Direct fallback to invoke any canonical x0xd REST endpoint or /v1 gateway route by HTTP method, path, query, and JSON body.",
            {
                "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
                "path": {"type": "string"},
                "query": {"type": "object"},
                "body": {"type": "object"},
            },
            ["method", "path"],
        ),
    ]


def build_full_catalog(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Build 1-to-1 OpenAI tool schemas for every endpoint/MCP/grouped surface in manifest."""
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ep in manifest["rest_endpoints"] + manifest["extra_mounted_routes"]:
        raw_id = ep.get("id") or f"{ep['method'].lower()}_{ep['path'].strip('/').replace('/', '_').replace(':', '').replace('.', '').replace('-', '_') or 'root'}"
        name = f"x0x_{raw_id}".replace("-", "_")
        if name in seen:
            continue
        seen.add(name)
        props: dict[str, Any] = {}
        req: list[str] = []
        for p in ep.get("parameters", []):
            props[p["name"]] = {"type": "string", "description": f"{p['in']} parameter ({p['cli']})"}
            if p.get("required"):
                req.append(p["name"])
        for p in ep.get("path_params", []):
            if p not in props:
                props[p] = {"type": "string"}
                req.append(p)
        for p in ep.get("required_params", []):
            if p not in props:
                props[p] = {"type": "string"}
                req.append(p)
        for p in ep.get("optional_params", []):
            if p not in props:
                props[p] = {"type": "string"}
        area = ep.get("plan_area", ep["category"])
        tools.append(fn(name, f"[{area}] {ep['method']} {ep['path']}: {ep['description']}", props, list(dict.fromkeys(req))))

    for mcp in manifest.get("mcp_tools", []):
        mname = f"mcp_{mcp['name']}"
        if mname in seen:
            continue
        seen.add(mname)
        props = mcp.get("properties", {})
        tools.append(fn(mname, f"[MCP tools] {mcp['name']}: {mcp['description']}", props, mcp.get("required", [])))

    for tool in build_grouped_tools():
        if tool["function"]["name"] not in seen:
            seen.add(tool["function"]["name"])
            tools.append(tool)
    return tools


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OpenAI/ChatML tool schemas from x0x manifest")
    parser.add_argument("--manifest", type=Path, default=Path("schemas/x0x_capability_manifest.json"))
    parser.add_argument("--out-grouped", type=Path, default=Path("schemas/x0x_tools.json"))
    parser.add_argument("--out-full", type=Path, default=Path("schemas/x0x_tools_full.json"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    grouped = build_grouped_tools()
    full = build_full_catalog(manifest)

    args.out_grouped.parent.mkdir(parents=True, exist_ok=True)
    args.out_full.parent.mkdir(parents=True, exist_ok=True)
    args.out_grouped.write_text(json.dumps(grouped, indent=2) + "\n", encoding="utf-8")
    args.out_full.write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(grouped)} grouped tools to {args.out_grouped} and {len(full)} full tools to {args.out_full}")


if __name__ == "__main__":
    main()
