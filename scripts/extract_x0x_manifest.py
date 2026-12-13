#!/usr/bin/env python3
"""Deterministic full-surface capability extractor for x0x -> x0x_capability_manifest.json."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


CONFIG_SECTIONS: dict[str, dict[str, Any]] = {
    "top_level": {
        "file": "config.toml",
        "description": "Root daemon configuration keys in DaemonConfig (src/server/state.rs)",
        "keys": {
            "bind_address": {"type": "socket_addr", "default": "0.0.0.0:0", "description": "QUIC bind address for gossip"},
            "api_address": {"type": "socket_addr", "default": "127.0.0.1:12700", "description": "Loopback HTTP/WS API bind address"},
            "data_dir": {"type": "path", "default": "<OS data_dir>/x0x", "description": "Persistent storage directory"},
            "log_level": {"type": "enum(trace|debug|info|warn|error)", "default": "info"},
            "log_format": {"type": "enum(text|json)", "default": "text"},
            "bootstrap_peers": {"type": "array<socket_addr>|null", "default": None},
            "port_mapping_enabled": {"type": "bool", "default": True},
            "mdns_enabled": {"type": "bool", "default": True},
            "relay_service_enabled": {"type": "bool|null", "default": None},
            "observed_prefix_enabled": {"type": "bool", "default": False},
            "skip_legacy_dm_bus": {"type": "bool", "default": False},
            "heartbeat_interval_secs": {"type": "u64", "default": 30},
            "legacy_announce": {"type": "bool", "default": False},
            "identity_ttl_secs": {"type": "u64", "default": 3600},
            "user_key_path": {"type": "path|null", "default": None},
            "rendezvous_enabled": {"type": "bool", "default": True},
            "rendezvous_validity_ms": {"type": "u64", "default": 7200000},
            "presence_beacon_interval_secs": {"type": "u64|null", "default": None},
            "presence_event_poll_interval_secs": {"type": "u64|null", "default": None},
            "presence_offline_timeout_secs": {"type": "u64|null", "default": None},
            "instance_name": {"type": "string|null", "default": None},
            "identity_dir": {"type": "path|null", "default": None},
            "directory_digest_interval_secs": {"type": "u64|null", "default": None},
            "group_card_republish_interval_secs": {"type": "u64|null", "default": None},
            "directory_resubscribe_jitter_ms": {"type": "u64|null", "default": None},
            "network_id": {"type": "string|null", "default": None, "note": "Plane key — must sit at root of config.toml"},
            "zero_peer_restart_secs": {"type": "u64|null", "default": None},
            "gui_idle_timeout_minutes": {"type": "u64", "default": 60},
        },
    },
    "network": {
        "file": "config.toml",
        "section": "[network]",
        "keys": {
            "max_upload_mbps": {"type": "f64|null", "default": None},
            "relay_forward_mode": {"type": "enum(hybrid|stream)", "default": "hybrid"},
            "auto_migrate": {"type": "bool", "default": True},
            "standby_relay_failover": {"type": "bool", "default": True},
            "nat64_synthesis": {"type": "bool", "default": True},
            "keep_alive_policy": {"type": "enum(path_adaptive|fixed)", "default": "path_adaptive"},
            "auto_promote_public": {"type": "bool", "default": True},
        },
    },
    "gossip": {
        "file": "config.toml",
        "section": "[gossip]",
        "keys": {
            "dispatch_workers": {"type": "usize"},
            "leaf_max_eager_degree": {"type": "usize"},
            "leaf_egress_soft_bytes_per_sec": {"type": "u64"},
            "leaf_egress_hard_bytes_per_sec": {"type": "u64"},
            "leaf_egress_burst_bytes": {"type": "u64"},
            "byte_policy": {"type": "enum(observe_only|shed_normal)"},
            "content_bound_msg_id_policy": {"type": "enum(accept-only|publish-v3|require-v3)"},
            "relay_fanout_budget_msgs_per_sec": {"type": "u64"},
            "relay_fanout_budget_bytes_per_sec": {"type": "u64"},
            "relay": {"type": "table"},
        },
    },
    "peer_relay": {
        "file": "config.toml",
        "section": "[peer_relay]",
        "keys": {
            "enabled": {"type": "bool", "default": False},
            "require_contact_to_relay": {"type": "bool", "default": True},
            "fail_threshold": {"type": "u32"},
            "fail_window_ms": {"type": "u64"},
            "max_forwards_per_sender": {"type": "u32"},
            "max_total_forwards": {"type": "u32"},
            "limit_window_ms": {"type": "u64"},
            "max_forward_bytes_per_window": {"type": "u64"},
            "candidates": {"type": "array<agent_id_hex>"},
        },
    },
    "update": {
        "file": "config.toml",
        "section": "[update]",
        "keys": {
            "enabled": {"type": "bool", "default": True},
            "rollout_window_minutes": {"type": "u64"},
            "stop_on_upgrade": {"type": "bool"},
            "fallback_check_interval_minutes": {"type": "u64"},
            "repo": {"type": "string", "default": "saorsa-labs/x0x"},
            "include_prereleases": {"type": "bool", "default": False},
            "gossip_updates": {"type": "bool", "default": True},
        },
    },
    "history": {
        "file": "config.toml",
        "section": "[history]",
        "keys": {
            "enabled": {"type": "bool", "default": True},
            "max_bytes": {"type": "u64"},
            "max_age_days": {"type": "u64"},
            "db_path": {"type": "path|null"},
            "record_topics": {"type": "bool"},
            "dm_recording": {"type": "enum(inherit|ephemeral)"},
            "scope_limits": {"type": "array<table(scope,max_bytes)>"},
            "class_limits": {"type": "array<table(class,max_bytes,max_age_days)>"},
            "topic_rules": {"type": "array<table(prefix,recording,max_bytes,max_age_days)>"},
        },
    },
    "groups": {
        "file": "config.toml",
        "section": "[groups]",
        "keys": {"mandate_grace_days": {"type": "u64"}},
    },
    "evidence": {
        "file": "config.toml",
        "section": "[evidence]",
        "keys": {"max_age_days": {"type": "u64", "range": "1..=7"}},
    },
    "forward": {
        "file": "config.toml",
        "section": "[forward]",
        "keys": {"require_attestation": {"type": "bool", "default": True}},
    },
    "socks": {
        "file": "config.toml",
        "section": "[socks]",
        "keys": {"listen": {"type": "socket_addr|null", "note": "Must be loopback"}},
    },
    "key_move": {
        "file": "config.toml",
        "section": "[key_move]",
        "keys": {"ceremony_enabled": {"type": "bool", "default": False}},
    },
    "api_watchdog": {
        "file": "config.toml",
        "section": "[api_watchdog]",
        "keys": {
            "enabled": {"type": "bool", "default": True},
            "probe_interval_secs": {"type": "u64"},
            "probe_timeout_secs": {"type": "u64"},
            "miss_threshold": {"type": "u32"},
            "startup_grace_secs": {"type": "u64"},
            "abort_on_stall": {"type": "bool|null"},
        },
    },
    "ws": {
        "file": "config.toml",
        "section": "[ws]",
        "keys": {"slow_close_flush_ms": {"type": "u64"}},
    },
    "gui_show": {
        "file": "config.toml",
        "section": "[gui_show]",
        "keys": {
            "local_enabled": {"type": "bool"},
            "remote_enabled": {"type": "bool"},
        },
    },
    "notify": {
        "file": "config.toml",
        "section": "[[notify.webhook]]",
        "keys": {
            "name": {"type": "string"},
            "url": {"type": "string"},
            "allowed_hosts": {"type": "array<string>"},
            "bearer_token_file": {"type": "path|null"},
            "signing_secret_file": {"type": "path|null"},
            "events": {"type": "array<string>"},
            "dm_allowlist": {"type": "array<string>"},
            "fast_window_ms": {"type": "u64"},
            "batch_window_ms": {"type": "u64"},
            "max_per_hour": {"type": "u32"},
            "max_per_day": {"type": "u32"},
            "body_mode": {"type": "enum(full|metadata)"},
            "max_text_chars": {"type": "usize"},
        },
    },
    "report": {
        "file": "config.toml",
        "section": "[report]",
        "keys": {
            "maintainer_delivery_enabled": {"type": "bool", "default": False},
            "maintainer_agent_id": {"type": "string|null"},
            "accept_third_party_reports": {"type": "bool", "default": False},
        },
    },
    "plugins.fae": {
        "file": "config.toml",
        "section": "[plugins.fae]",
        "aliases": ["[plugins.personal_helper]"],
        "keys": {
            "enabled": {"type": "bool", "default": False},
            "trigger_mode": {"type": "enum(push_to_talk|wake_word|always_listening)", "default": "push_to_talk"},
            "wake_word": {"type": "string", "default": "hey fae"},
            "model": {"type": "string", "default": "Qwen/Qwen3-Omni-30B-A3B-Instruct"},
            "adapter_path": {"type": "path|null", "default": None},
            "quantized_model_path": {"type": "path|null", "default": None},
            "socket_path": {"type": "path|null", "default": "~/.x0x/plugins/fae/fae.sock"},
            "input_device": {"type": "string|null", "default": None},
            "output_device": {"type": "string|null", "default": None},
            "speaker": {"type": "enum(Chelsie|Ethan|Aiden)", "default": "Chelsie"},
            "circle_group_id": {"type": "string|null", "default": None},
            "diary_store_name": {"type": "string", "default": "fae.diary"},
        },
    },
    "exec_acl": {
        "file": "exec-acl.toml",
        "section": "[exec] / [[exec.allow]]",
        "keys": {
            "enabled": {"type": "bool", "default": False},
            "max_stdout_bytes": {"type": "usize"},
            "max_stderr_bytes": {"type": "usize"},
            "max_stdin_bytes": {"type": "usize"},
            "max_duration_secs": {"type": "u64"},
            "max_concurrent_per_agent": {"type": "usize"},
            "max_concurrent_total": {"type": "usize"},
            "default_cwd": {"type": "path|null"},
            "allow": {"type": "array<table(description,principal,agent_id,machine_id,commands)>"},
        },
    },
    "connect_acl": {
        "file": "connect-acl.toml",
        "section": "[connect] / [[connect.allow]]",
        "keys": {
            "enabled": {"type": "bool", "default": False},
            "allow": {"type": "array<table(description,principal,agent_id,machine_id,targets)>"},
        },
    },
}


EXTRA_MOUNTED_ROUTES: list[dict[str, Any]] = [
    {
        "category": "identity",
        "cli_name": None,
        "method": "GET",
        "path": "/.well-known/agent-card.json",
        "description": "A2A (Agent-to-Agent) public agent discovery card",
        "auth": "public",
        "path_params": [],
        "required_params": [],
        "optional_params": [],
        "config_prerequisites": [],
        "expected_return_payload": {"type": "object", "fields": ["name", "description", "url", "capabilities"]},
    },
    {
        "category": "gui",
        "cli_name": "gui",
        "method": "GET",
        "path": "/gui/",
        "description": "Trailing-slash alias serving the embedded single-file x0x web GUI",
        "auth": "public",
        "path_params": [],
        "required_params": [],
        "optional_params": [],
        "config_prerequisites": [],
        "expected_return_payload": {"type": "text/html"},
    },
    {
        "category": "ai_gateway",
        "cli_name": None,
        "method": "GET",
        "path": "/v1/models",
        "description": "List local AI models available through the OpenAI-compatible loopback gateway",
        "auth": "bearer_or_rider(infer:use)",
        "path_params": [],
        "required_params": [],
        "optional_params": [],
        "config_prerequisites": ["local AI sidecar running"],
        "expected_return_payload": {"type": "object", "fields": ["object", "data"]},
    },
    {
        "category": "ai_gateway",
        "cli_name": None,
        "method": "POST",
        "path": "/v1/chat/completions",
        "description": "OpenAI-compatible chat completions routed to local AI sidecar",
        "auth": "bearer_or_rider(infer:use)",
        "path_params": [],
        "required_params": ["model", "messages"],
        "optional_params": ["temperature", "max_tokens", "stream"],
        "config_prerequisites": ["local AI sidecar running"],
        "expected_return_payload": {"type": "object", "fields": ["id", "choices", "usage"]},
    },
    {
        "category": "ai_gateway",
        "cli_name": None,
        "method": "POST",
        "path": "/v1/messages",
        "description": "Anthropic-compatible messages API routed to local AI sidecar",
        "auth": "bearer_or_rider(infer:use)",
        "path_params": [],
        "required_params": ["model", "messages", "max_tokens"],
        "optional_params": ["system", "temperature", "stream"],
        "config_prerequisites": ["local AI sidecar running"],
        "expected_return_payload": {"type": "object", "fields": ["id", "content", "role", "usage"]},
    },
    {
        "category": "ai_gateway",
        "cli_name": None,
        "method": "POST",
        "path": "/v1/embeddings",
        "description": "OpenAI-compatible embeddings API routed to local AI sidecar",
        "auth": "bearer_or_rider(infer:use)",
        "path_params": [],
        "required_params": ["model", "input"],
        "optional_params": [],
        "config_prerequisites": ["local AI sidecar running"],
        "expected_return_payload": {"type": "object", "fields": ["object", "data", "usage"]},
    },
]


DAEMONLESS_CLI_COMMANDS: list[dict[str, Any]] = [
    {"cli": "x0x start", "args": ["--config <PATH>", "--foreground"], "description": "Start the x0xd daemon"},
    {"cli": "x0x autostart", "args": ["--remove", "--repair", "--launcher", "--dry-run"], "description": "Configure systemd/launchd/Windows logon autostart"},
    {"cli": "x0x instances", "args": [], "description": "List running named x0xd instances"},
    {"cli": "x0x doctor", "args": ["--bundle [PATH]"], "description": "Run local pre-flight diagnostics and optionally write redacted bundle"},
    {"cli": "x0x user-id create", "args": ["[PATH]", "--from-seed <HEX>", "--rotate-owner"], "description": "Create or rotate human user identity keypair"},
    {"cli": "x0x user-id inspect", "args": ["[PATH]"], "description": "Inspect user identity keypair"},
    {"cli": "x0x onboard", "args": ["--json", "--no-card", "--inline-card", "--card-file <PATH>"], "description": "Display or export onboarding introduction and card"},
    {"cli": "x0x ai models list", "args": ["--json"], "description": "List curated local AI GGUF models and installation state"},
    {"cli": "x0x ai models pull", "args": ["<ID>", "--allow-licence"], "description": "Download and SHA-256 verify a curated local AI model"},
    {"cli": "x0x ai models rm", "args": ["<ID>"], "description": "Remove a downloaded local AI model"},
    {"cli": "x0x ai models verify", "args": ["[ID]"], "description": "Verify SHA-256 digests in models.lock"},
    {"cli": "x0x harness setup", "args": [], "description": "Inspect or scaffold harness setup"},
    {"cli": "x0x mcp", "args": ["--as <LABEL>"], "description": "Run bundled stdio JSON-RPC 2.0 MCP server scoped to a rider token"},
    {"cli": "x0x plugin install", "args": ["<NAME>", "--repo <REPO>", "--from-path <PATH>", "--skip-venv", "--model <ID>", "--adapter <PATH>"], "description": "Install an out-of-process x0x companion plugin such as fae"},
    {"cli": "x0x plugin list", "args": ["--json"], "description": "List installed x0x plugins"},
    {"cli": "x0x plugin status", "args": ["<NAME>"], "description": "Inspect installation and runtime status of a plugin"},
    {"cli": "x0x plugin remove", "args": ["<NAME>"], "description": "Remove an installed plugin"},
    {"cli": "x0x voice start", "args": ["--trigger <push_to_talk|wake_word|always_listening>", "--foreground"], "description": "Start the Fae local voice assistant sidecar"},
    {"cli": "x0x voice stop", "args": [], "description": "Stop the Fae local voice assistant sidecar"},
    {"cli": "x0x voice status", "args": [], "description": "Show status of the Fae voice sidecar and connected Fae circle"},
    {"cli": "x0x fae", "args": ["start|stop|status"], "description": "Alias for x0x voice controlling the Fae assistant"},
    {"cli": "x0x uninstall", "args": [], "description": "Remove installed x0x binaries"},
    {"cli": "x0x purge", "args": [], "description": "Destructively remove all x0x data and identity keys"},
]


MCP_TOOLS: list[dict[str, Any]] = [
    {"name": "x0x_who", "description": "List enrolled riders in the local harness directory", "required": [], "optional": []},
    {"name": "x0x_send", "description": "Publish a gossip message from a rider", "required": ["topic", "payload"], "optional": []},
    {"name": "x0x_dm_send", "description": "Send a direct message from a rider", "required": ["agent_id", "payload"], "optional": []},
    {"name": "x0x_inbox", "description": "Read unread messages in the rider inbox", "required": [], "optional": ["limit"]},
    {"name": "x0x_ack", "description": "Acknowledge processed rider inbox messages", "required": ["message_ids"], "optional": []},
    {"name": "x0x_veto", "description": "Veto a peer rider token or delegation", "required": ["target_id", "reason"], "optional": []},
]


WEBSOCKET_PROTOCOL: dict[str, Any] = {
    "endpoints": ["/ws", "/ws/direct", "/ws/sessions"],
    "inbound_commands": ["subscribe", "unsubscribe", "publish", "send_direct", "ping", "gui.block", "gui.visible"],
    "outbound_events": [
        "connected", "message", "direct_message", "subscribed", "unsubscribed", "pong",
        "live", "mention", "error", "call.incoming", "call.state",
        "system.health_verdict", "system.upgrade_state", "system.report_received", "gui.show",
    ],
}


FAE_SYNTHETIC_AND_NON_NATIVE_SURFACES: dict[str, Any] = {
    "diary_and_scheduling": {
        "native_x0x_endpoint": False,
        "implementation": "Fae Diary convention stored in an x0x CRDT KV Store (default store name `fae.diary` via `/stores`) paired with optional `/task-lists` reminders and Named Group sharing for the Fae circle.",
        "operations": ["add_event", "list_events", "check_availability", "update_event", "cancel_event", "share_with_circle"],
    },
    "video_and_audio_calls": {
        "native_x0x_endpoint": True,
        "notes": "x0x `/calls` handles encrypted signaling (audio + `video: bool`) and trust/ShareGrant checks; media plays in the embedded GUI (`POST /gui/show` / `x0x gui`).",
        "endpoints": ["POST /calls", "GET /calls", "GET /calls/:id", "POST /calls/:id/accept", "POST /calls/:id/reject", "POST /calls/:id/hangup", "POST /gui/show"],
    },
    "wallet_and_payments": {
        "native_x0x_endpoint": False,
        "honest_behavior": "x0x v0.62.1 does NOT ship a native wallet, balance ledger, or payment transfer endpoint. Only `GET /introduction` carries a static `payment` service-hint placeholder. Fae must honestly explain this gap while offering real x0x primitives such as trusted introductions (`GET /introduction`), ShareGrants (`POST /grants`), or signed attestations (`POST /agent/sign`).",
    },
    "the_fae_circle": {
        "native_x0x_endpoint": False,
        "implementation": "Multi-node cooperation across peer x0x-Fae assistants using x0x Named Groups (`/groups`), Direct Messages (`/direct/send`), Presence (`/presence/*`), Task Lists (`/task-lists`), KV Stores (`/stores`), and Harnesses (`/owner/harnesses`).",
        "operations": ["circle_status", "circle_broadcast", "delegate_task", "coordinate_meeting", "sync_diary"],
    },
}


def extract_path_params(path: str) -> list[str]:
    return re.findall(r":([a-zA-Z0-9_]+)", path)


def infer_auth(path: str, category: str) -> str:
    if path in {"/health", "/constitution", "/constitution/json", "/.well-known/agent-card.json"} or path.startswith("/gui"):
        if path == "/gui/show":
            return "bearer"
        return "public"
    if path.startswith("/owner/") or path in {"/shutdown", "/report", "/upgrade/apply", "/upgrade/announce", "/upgrade/clear-hold", "/identity/revoke", "/agent/move", "/agent/move/export", "/agent/move/import", "/agent/move/activate", "/agent/move/abort", "/agent/move/retire"}:
        return "durable-owner"
    if path.startswith("/rider/"):
        return "rider"
    return "bearer"


def infer_config_prereqs(category: str, path: str) -> list[str]:
    prereqs: list[str] = []
    if category == "exec" or path.startswith("/acl/exec"):
        prereqs.append("exec-acl.toml: [exec].enabled = true and allowlist rule")
    if category == "connect" or path.startswith("/acl/connect"):
        prereqs.append("connect-acl.toml: [connect].enabled = true and allowlist rule")
    if category == "history":
        prereqs.append("config.toml: [history].enabled = true (default)")
    if "/agent/move" in path:
        prereqs.append("config.toml: [key_move].ceremony_enabled = true")
    if category == "upgrade":
        prereqs.append("config.toml: [update].enabled = true (default)")
    if category == "gui":
        prereqs.append("config.toml: [gui_show].local_enabled / remote_enabled")
    return prereqs


def infer_return_payload(method: str, path: str, category: str) -> dict[str, Any]:
    if method == "DELETE":
        return {"type": "object", "fields": ["ok", "deleted"]}
    if path == "/health":
        return {"type": "object", "fields": ["status", "version"]}
    if path == "/status":
        return {"type": "object", "fields": ["agent_id", "machine_id", "uptime_secs", "peers", "addresses"]}
    if path.endswith("/list") or path in {"/peers", "/contacts", "/groups", "/stores", "/task-lists", "/calls", "/grants", "/names", "/forwards", "/streams"}:
        return {"type": "object|array", "summary": f"Collection response for {category}"}
    return {"type": "object", "summary": f"JSON response from {method} {path}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract complete x0x capability manifest")
    parser.add_argument("--x0x-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    api_manifest_path = args.x0x_root / "docs" / "design" / "api-manifest.json"
    raw = json.loads(api_manifest_path.read_text(encoding="utf-8"))
    endpoints_raw = raw["endpoints"]

    rest_endpoints: list[dict[str, Any]] = []
    categories: dict[str, int] = {}

    for ep in endpoints_raw:
        cat = ep["category"]
        categories[cat] = categories.get(cat, 0) + 1
        req = ep.get("request", {})
        fields = req.get("fields", [])
        path_params = extract_path_params(ep["path"])
        required_params = list(path_params)
        optional_params: list[dict[str, Any]] = []
        req_details: list[dict[str, Any]] = [{"name": p, "in": "path", "required": True, "cli": "positional"} for p in path_params]

        for f in fields:
            entry = {
                "name": f["name"],
                "in": f.get("in", "body"),
                "required": bool(f.get("required", False)),
                "cli": f.get("cli", "default"),
            }
            req_details.append(entry)
            if entry["required"]:
                required_params.append(f["name"])
            else:
                optional_params.append(entry)

        rest_endpoints.append({
            "id": f"{ep['method'].lower()}_{ep['path'].strip('/').replace('/', '_').replace(':', '') or 'root'}",
            "category": cat,
            "method": ep["method"],
            "path": ep["path"],
            "cli_name": ep.get("cli_name"),
            "description": ep.get("description", ""),
            "auth": infer_auth(ep["path"], cat),
            "path_params": path_params,
            "request_kind": req.get("kind", "none"),
            "required_params": required_params,
            "optional_params": [f["name"] for f in optional_params],
            "parameters": req_details,
            "config_prerequisites": infer_config_prereqs(cat, ep["path"]),
            "expected_return_payload": infer_return_payload(ep["method"], ep["path"], cat),
        })

    cargo_toml = (args.x0x_root / "Cargo.toml").read_text(encoding="utf-8")
    ver_match = re.search(r'\[workspace\.package\]\s*version\s*=\s*"([^"]+)"', cargo_toml)
    x0x_version = ver_match.group(1) if ver_match else "unknown"

    manifest = {
        "schema_version": "1.0.0",
        "x0x_version": x0x_version,
        "rest_endpoint_count": len(rest_endpoints),
        "extra_mounted_route_count": len(EXTRA_MOUNTED_ROUTES),
        "categories": dict(sorted(categories.items())),
        "rest_endpoints": rest_endpoints,
        "extra_mounted_routes": EXTRA_MOUNTED_ROUTES,
        "daemonless_cli_commands": DAEMONLESS_CLI_COMMANDS,
        "mcp_tools": MCP_TOOLS,
        "websocket_protocol": WEBSOCKET_PROTOCOL,
        "config_sections": CONFIG_SECTIONS,
        "fae_synthetic_and_non_native_surfaces": FAE_SYNTHETIC_AND_NON_NATIVE_SURFACES,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}: {len(rest_endpoints)} canonical endpoints across {len(categories)} categories, "
          f"{len(EXTRA_MOUNTED_ROUTES)} extra routes, {len(DAEMONLESS_CLI_COMMANDS)} daemonless CLI commands, "
          f"{len(CONFIG_SECTIONS)} config sections.")


if __name__ == "__main__":
    main()
