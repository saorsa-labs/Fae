#!/usr/bin/env python3
"""Deterministic full-surface capability extractor for x0x -> x0x_capability_manifest.json.

Extracts 100% of REST endpoints, extra mounted Axum routes, WebSocket paths &
protocol frames, MCP tools, TOML config sections, and CLI subcommands directly
from an x0x source checkout (`--x0x-repo`), and tags every item into the 22
PLAN-v3 areas.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import tomllib
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PLAN_V3_AREAS: tuple[str, ...] = (
    "identity",
    "contacts/trust",
    "names",
    "DMs",
    "groups/named groups",
    "presence",
    "KV",
    "task lists",
    "files",
    "calls/GUI",
    "riders",
    "ACP/harnesses",
    "ShareGrants",
    "machines/exec",
    "network/discovery",
    "config/ACL",
    "upgrade",
    "history",
    "websocket",
    "AI gateway",
    "MCP tools",
    "multi-step",
)

DEFAULT_X0X_REPO = Path("/Users/davidirvine/x0x-review/fae-plan-20261213/wt/x0x-main-ref")

EXTRA_ROUTE_METADATA: dict[tuple[str, str], dict[str, Any]] = {
    ("GET", "/.well-known/agent-card.json"): {
        "category": "identity",
        "plan_area": "identity",
        "cli_name": None,
        "description": "A2A (Agent-to-Agent) public agent discovery card",
        "auth": "public",
        "required_params": [],
        "optional_params": [],
        "config_prerequisites": [],
        "expected_return_payload": {"type": "object", "fields": ["name", "description", "url", "capabilities"]},
    },
    ("GET", "/gui/"): {
        "category": "gui",
        "plan_area": "calls/GUI",
        "cli_name": "gui",
        "description": "Trailing-slash alias serving the embedded single-file x0x web GUI",
        "auth": "public",
        "required_params": [],
        "optional_params": [],
        "config_prerequisites": [],
        "expected_return_payload": {"type": "text/html"},
    },
    ("GET", "/v1/models"): {
        "category": "ai_gateway",
        "plan_area": "AI gateway",
        "cli_name": None,
        "description": "List local AI models available through the OpenAI-compatible loopback gateway",
        "auth": "bearer_or_rider(infer:use)",
        "required_params": [],
        "optional_params": [],
        "config_prerequisites": ["local AI sidecar running"],
        "expected_return_payload": {"type": "object", "fields": ["object", "data"]},
    },
    ("POST", "/v1/chat/completions"): {
        "category": "ai_gateway",
        "plan_area": "AI gateway",
        "cli_name": None,
        "description": "OpenAI-compatible chat completions routed to local AI sidecar",
        "auth": "bearer_or_rider(infer:use)",
        "required_params": ["model", "messages"],
        "optional_params": ["temperature", "max_tokens", "stream"],
        "config_prerequisites": ["local AI sidecar running"],
        "expected_return_payload": {"type": "object", "fields": ["id", "choices", "usage"]},
    },
    ("POST", "/v1/messages"): {
        "category": "ai_gateway",
        "plan_area": "AI gateway",
        "cli_name": None,
        "description": "Anthropic-compatible messages API routed to local AI sidecar",
        "auth": "bearer_or_rider(infer:use)",
        "required_params": ["model", "messages", "max_tokens"],
        "optional_params": ["system", "temperature", "stream"],
        "config_prerequisites": ["local AI sidecar running"],
        "expected_return_payload": {"type": "object", "fields": ["id", "content", "role", "usage"]},
    },
    ("POST", "/v1/embeddings"): {
        "category": "ai_gateway",
        "plan_area": "AI gateway",
        "cli_name": None,
        "description": "OpenAI-compatible embeddings API routed to local AI sidecar",
        "auth": "bearer_or_rider(infer:use)",
        "required_params": ["model", "input"],
        "optional_params": [],
        "config_prerequisites": ["local AI sidecar running"],
        "expected_return_payload": {"type": "object", "fields": ["object", "data", "usage"]},
    },
}

DAEMONLESS_CLI_PREFIXES: tuple[str, ...] = (
    "x0x start",
    "x0x autostart",
    "x0x instances",
    "x0x doctor",
    "x0x user-id create",
    "x0x user-id inspect",
    "x0x onboard",
    "x0x ai models list",
    "x0x ai models pull",
    "x0x ai models rm",
    "x0x ai models verify",
    "x0x harness setup",
    "x0x mcp",
    "x0x uninstall",
    "x0x purge",
)

# Companion CLI wrapper specs (shipped outside core x0x CLI; never injected as native x0x CLI)
COMPANION_CLI_COMMANDS: list[dict[str, Any]] = [
    {"cli": "x0x plugin install", "args": ["<NAME>", "--repo <REPO>", "--from-path <PATH>", "--skip-venv", "--model <ID>", "--adapter <PATH>"], "description": "Install an out-of-process x0x companion plugin such as fae", "plan_area": "ACP/harnesses", "daemonless": True},
    {"cli": "x0x plugin list", "args": ["--json"], "description": "List installed x0x plugins", "plan_area": "ACP/harnesses", "daemonless": True},
    {"cli": "x0x plugin status", "args": ["<NAME>"], "description": "Inspect installation and runtime status of a plugin", "plan_area": "ACP/harnesses", "daemonless": True},
    {"cli": "x0x plugin remove", "args": ["<NAME>"], "description": "Remove an installed plugin", "plan_area": "ACP/harnesses", "daemonless": True},
    {"cli": "x0x voice start", "args": ["--trigger <push_to_talk|wake_word|always_listening>", "--foreground"], "description": "Start the Fae local voice assistant sidecar", "plan_area": "ACP/harnesses", "daemonless": True},
    {"cli": "x0x voice stop", "args": [], "description": "Stop the Fae local voice assistant sidecar", "plan_area": "ACP/harnesses", "daemonless": True},
    {"cli": "x0x voice status", "args": [], "description": "Show status of the Fae voice sidecar and connected Fae circle", "plan_area": "ACP/harnesses", "daemonless": True},
    {"cli": "x0x fae", "args": ["start|stop|status"], "description": "Alias for x0x voice controlling the Fae assistant", "plan_area": "ACP/harnesses", "daemonless": True},
]

# #2469 owner-to-rider DM specification (included ONLY when natively present in src/server/routes/direct.rs)
OWNER_RIDER_DM_SPEC: dict[str, Any] = {
    "issue": "#2469",
    "envelope_prefix": "x0x-owner-rider-dm-v1\\0",
    "rest_endpoint": ("POST", "/direct/send"),
    "body_field": "target_sub_agent_id",
    "cli_command": "x0x direct send --to-rider",
    "cli_signature": "x0x direct send --to-rider <target_sub_agent_id> <daemon> <msg>",
    "description": "Send an owner-to-rider direct message wrapped by x0xd in the signed x0x-owner-rider-dm-v1 envelope to target_sub_agent_id.",
    "plan_area": "DMs",
}


@contextmanager
def _checkout_ref_if_requested(x0x_repo: Path, git_ref: str | None) -> Iterator[Path]:
    if not git_ref:
        yield x0x_repo
        return
    with tempfile.TemporaryDirectory(prefix="x0x_ref_") as tmp:
        wt_path = Path(tmp) / "repo"
        subprocess.run(
            ["git", "-C", str(x0x_repo), "worktree", "add", "--detach", str(wt_path), git_ref],
            check=True,
            capture_output=True,
            text=True,
        )
        try:
            yield wt_path
        finally:
            subprocess.run(
                ["git", "-C", str(x0x_repo), "worktree", "remove", "--force", str(wt_path)],
                check=False,
                capture_output=True,
                text=True,
            )


def extract_path_params(path: str) -> list[str]:
    return re.findall(r":([a-zA-Z0-9_]+)", path)


def infer_auth(path: str, category: str) -> str:
    if path in {"/health", "/constitution", "/constitution/json", "/.well-known/agent-card.json"} or path in {"/gui", "/gui/"}:
        return "public"
    if path == "/gui/show":
        return "bearer_or_rider(gui:show)"
    if path.startswith("/owner/") or path in {
        "/shutdown",
        "/report",
        "/upgrade/apply",
        "/upgrade/announce",
        "/upgrade/clear-hold",
        "/identity/revoke",
        "/agent/move",
        "/agent/move/export",
        "/agent/move/import",
        "/agent/move/activate",
        "/agent/move/abort",
        "/agent/move/retire",
    }:
        return "durable-owner"
    if path.startswith("/rider/"):
        return "rider"
    if path.startswith("/direct/requests"):
        return "durable-owner"
    if path.startswith("/v1/"):
        return "bearer_or_rider(infer:use)"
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
    if path.startswith("/v1/"):
        prereqs.append("local AI sidecar running")
    return prereqs


def infer_return_payload(method: str, path: str, category: str) -> dict[str, Any]:
    if method == "DELETE":
        return {"type": "object", "fields": ["ok", "deleted"]}
    if path == "/health":
        return {"type": "object", "fields": ["status", "version"]}
    if path == "/status":
        return {"type": "object", "fields": ["agent_id", "machine_id", "uptime_secs", "peers", "addresses"]}
    if path.endswith("/list") or path in {
        "/peers",
        "/contacts",
        "/groups",
        "/stores",
        "/task-lists",
        "/calls",
        "/grants",
        "/names",
        "/forwards",
        "/streams",
        "/direct/requests",
    }:
        return {"type": "object|array", "summary": f"Collection response for {category}"}
    return {"type": "object", "summary": f"JSON response from {method} {path}"}


def classify_endpoint_plan_area(method: str, path: str, category: str) -> str:
    """Map an x0x REST endpoint into one of the 22 PLAN-v3 areas."""
    if path.startswith("/rider/") or path.startswith("/owner/riders"):
        return "riders"
    if path.startswith("/owner/harnesses"):
        return "ACP/harnesses"
    if path.startswith("/owner/groups/"):
        return "groups/named groups"
    if path.startswith("/home"):
        return "groups/named groups"
    if path.startswith("/direct/") or path in {"/agents/connect", "/machines/connect"} or path == "/diagnostics/dm":
        return "DMs"
    if path.startswith("/ws"):
        return "websocket"
    if path.startswith("/v1/"):
        return "AI gateway"
    if path.startswith("/acl/"):
        return "config/ACL"
    if path.startswith("/grants"):
        return "ShareGrants"
    if path.startswith("/history") or path == "/diagnostics/history":
        return "history"
    if path.startswith("/upgrade") or path == "/diagnostics/upgrade":
        return "upgrade"
    if path.startswith("/files/"):
        return "files"
    if path.startswith("/calls") or path.startswith("/gui"):
        return "calls/GUI"
    if path.startswith("/task-lists"):
        return "task lists"
    if path.startswith("/stores") or (path.startswith("/groups/") and "/stores" in path):
        return "KV"
    if path.startswith("/names"):
        return "names"
    if path.startswith("/contacts") and "/machines" in path:
        return "machines/exec"
    if path.startswith("/contacts") or path.startswith("/trust"):
        return "contacts/trust"
    if path.startswith("/presence"):
        return "presence"
    if path.startswith("/exec") or path.startswith("/forwards") or path == "/streams" or path.startswith("/machines/") or path.endswith("/machines") or path in {"/diagnostics/exec", "/diagnostics/connect"}:
        return "machines/exec"
    if path.startswith("/groups") or path.startswith("/mls/groups") or path == "/diagnostics/groups":
        return "groups/named groups"
    if path.startswith("/peers") or path.startswith("/network") or path.startswith("/diagnostics/") or path.startswith("/agents/discovered") or path.startswith("/agents/find") or path.startswith("/agents/reachability") or path.endswith("/machine") or path.endswith("/agents"):
        return "network/discovery"
    if path == "/events" or path in {"/publish", "/subscribe", "/subscribe/:id"}:
        return "network/discovery"
    return "identity"


def classify_cli_plan_area(cli: str) -> str:
    """Map an x0x CLI command path into one of the 22 PLAN-v3 areas."""
    c = cli.lower()
    if c.startswith("x0x mcp"):
        return "MCP tools"
    if c.startswith("x0x ai "):
        return "AI gateway"
    if c.startswith("x0x ws"):
        return "websocket"
    if c.startswith("x0x history"):
        return "history"
    if c.startswith("x0x upgrade") or c.startswith("x0x autostart"):
        return "upgrade"
    if c.startswith("x0x acl"):
        return "config/ACL"
    if c.startswith("x0x grant"):
        return "ShareGrants"
    if c.startswith("x0x names"):
        return "names"
    if c.startswith("x0x contacts") or c.startswith("x0x trust"):
        return "contacts/trust"
    if c.startswith("x0x direct") or c.startswith("x0x machines connect"):
        return "DMs"
    if c.startswith("x0x presence"):
        return "presence"
    if c.startswith("x0x store"):
        return "KV"
    if c.startswith("x0x tasks"):
        return "task lists"
    if c in {"x0x send-file", "x0x receive-file", "x0x transfers", "x0x transfer-status", "x0x accept-file", "x0x reject-file"}:
        return "files"
    if c.startswith("x0x call") or c.startswith("x0x gui") or c.startswith("x0x show"):
        return "calls/GUI"
    if c.startswith("x0x owner riders") or c in {
        "x0x harness dm",
        "x0x harness inbox",
        "x0x harness ack",
        "x0x harness events",
        "x0x harness status",
        "x0x harness refresh",
        "x0x harness veto",
    }:
        return "riders"
    if c.startswith("x0x harness") or c.startswith("x0x plugin") or c.startswith("x0x voice") or c.startswith("x0x fae"):
        return "ACP/harnesses"
    if c.startswith("x0x exec") or c.startswith("x0x forward") or c.startswith("x0x streams") or c.startswith("x0x machines"):
        return "machines/exec"
    if c.startswith("x0x group") or c.startswith("x0x groups") or c.startswith("x0x home") or c.startswith("x0x owner groups"):
        return "groups/named groups"
    if c.startswith("x0x peers") or c.startswith("x0x network") or c.startswith("x0x peer") or c.startswith("x0x diagnostics") or c.startswith("x0x agents") or c.startswith("x0x find") or c.startswith("x0x connect") or c.startswith("x0x publish") or c.startswith("x0x subscribe") or c.startswith("x0x unsubscribe") or c.startswith("x0x events"):
        return "network/discovery"
    return "identity"


def parse_router_routes(x0x_repo: Path) -> set[tuple[str, str]]:
    mod_rs = (x0x_repo / "src" / "server" / "mod.rs").read_text(encoding="utf-8")
    start = mod_rs.index("fn build_api_router")
    end = mod_rs.index(".layer(axum::extract::DefaultBodyLimit::max(1024 * 1024))", start)
    block = mod_rs[start:end]
    routes: set[tuple[str, str]] = set()
    for part in block.split(".route(")[1:]:
        m = re.match(r'\s*"([^"]+)"\s*,(.*)', part, re.DOTALL)
        if not m:
            continue
        path = m.group(1)
        rest = m.group(2)
        depth = 1
        idx = 0
        while idx < len(rest) and depth > 0:
            if rest[idx] == "(":
                depth += 1
            elif rest[idx] == ")":
                depth -= 1
            idx += 1
        expr = rest[:idx]
        for meth in ("get", "post", "put", "patch", "delete"):
            if re.search(rf"(?<![a-zA-Z0-9_]){meth}\s*\(", expr):
                routes.add((meth.upper(), path))
    return routes


def parse_websocket_protocol(x0x_repo: Path, router_routes: set[tuple[str, str]]) -> dict[str, Any]:
    ws_paths = sorted({path for _meth, path in router_routes if path.startswith("/ws")})
    ws_rs_path = x0x_repo / "src" / "server" / "ws.rs"
    ws_rs = ws_rs_path.read_text(encoding="utf-8") if ws_rs_path.exists() else ""

    inbound: list[str] = []
    outbound: list[str] = []
    in_m = re.search(r"enum WsInbound \{(.*?)\n\}", ws_rs, re.DOTALL)
    if in_m:
        inbound = re.findall(r'#\[serde\(rename = "([^"]+)"\)\]', in_m.group(1))
    out_m = re.search(r"enum WsOutbound \{(.*?)\n\}", ws_rs, re.DOTALL)
    if out_m:
        outbound = re.findall(r'#\[serde\(rename = "([^"]+)"\)\]', out_m.group(1))

    return {
        "plan_area": "websocket",
        "endpoints": ws_paths or ["/ws", "/ws/direct", "/ws/sessions"],
        "inbound_commands": inbound,
        "outbound_events": outbound,
    }


def parse_mcp_tools(x0x_repo: Path) -> list[dict[str, Any]]:
    mcp_rs = (x0x_repo / "src" / "cli" / "commands" / "mcp.rs").read_text(encoding="utf-8")
    m = re.search(r"pub fn tool_definitions\(\) -> Value \{\s*json!\((\[.*?\])\)\s*\}", mcp_rs, re.DOTALL)
    if not m:
        raise RuntimeError(f"Failed to parse MCP tool_definitions() from {x0x_repo / 'src/cli/commands/mcp.rs'}")
    raw_tools = json.loads(m.group(1))
    parsed: list[dict[str, Any]] = []
    for t in raw_tools:
        schema = t.get("inputSchema", {})
        props = schema.get("properties", {})
        req = list(schema.get("required", []))
        opt = [k for k in props if k not in req]
        parsed.append({
            "name": t["name"],
            "description": t.get("description", ""),
            "required": req,
            "optional": opt,
            "properties": props,
            "plan_area": "MCP tools",
        })
    return parsed


def _parse_struct_fields(path: Path, struct_name: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    txt = path.read_text(encoding="utf-8")
    m = re.search(rf"pub(?:\([^)]*\))?\s+struct\s+{struct_name}\s*\{{", txt)
    if not m:
        return {}
    i = m.end()
    depth = 1
    while i < len(txt) and depth > 0:
        if txt[i] == "{":
            depth += 1
        elif txt[i] == "}":
            depth -= 1
        i += 1
    body = txt[m.end() : i - 1]
    fields: dict[str, dict[str, Any]] = {}
    pattern = re.compile(
        r"((?:\s*///[^\n]*\n|\s*//[^\n]*\n|\s*#\[[^\n]*\n)*)\s*pub(?:\([^)]*\))?\s+([a-z_][a-z0-9_]*)\s*:\s*([^,\n]+)",
    )
    for fm in pattern.finditer(body):
        attrs, fname, ftype = fm.group(1), fm.group(2), fm.group(3).strip().rstrip(",")
        if fname.startswith("deprecated_"):
            continue
        rm = re.search(r'rename\s*=\s*"([^"]+)"', attrs)
        key_name = rm.group(1) if rm else fname
        doc_lines = [ln.strip()[3:].strip() for ln in attrs.splitlines() if ln.strip().startswith("///")]
        entry: dict[str, Any] = {"type": ftype}
        if doc_lines:
            entry["description"] = " ".join(doc_lines[:2])
        fields[key_name] = entry
    return fields


def parse_config_sections(x0x_repo: Path) -> dict[str, dict[str, Any]]:
    """Parse TOML config sections and keys directly from x0x Rust source + Fae plugin section."""
    state_rs = x0x_repo / "src" / "server" / "state.rs"
    daemon_fields = _parse_struct_fields(state_rs, "DaemonConfig")
    section_field_names = {
        "network",
        "gossip",
        "peer_relay",
        "update",
        "history",
        "groups",
        "evidence",
        "forward",
        "socks",
        "key_move",
        "api_watchdog",
        "ws",
        "gui_show",
        "notify",
        "report",
    }
    top_level_keys = {k: v for k, v in daemon_fields.items() if k not in section_field_names}

    sections: dict[str, dict[str, Any]] = {
        "top_level": {
            "file": "config.toml",
            "plan_area": "config/ACL",
            "description": "Root daemon configuration keys in DaemonConfig (src/server/state.rs)",
            "keys": top_level_keys,
        },
        "network": {
            "file": "config.toml",
            "section": "[network]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(state_rs, "DaemonNetworkConfig"),
        },
        "gossip": {
            "file": "config.toml",
            "section": "[gossip]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(x0x_repo / "src" / "gossip" / "config.rs", "GossipConfig"),
        },
        "peer_relay": {
            "file": "config.toml",
            "section": "[peer_relay]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(x0x_repo / "src" / "network.rs", "PeerRelayConfig"),
        },
        "update": {
            "file": "config.toml",
            "section": "[update]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(state_rs, "DaemonUpdateConfig"),
        },
        "history": {
            "file": "config.toml",
            "section": "[history]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(x0x_repo / "src" / "history" / "mod.rs", "HistoryConfig"),
        },
        "groups": {
            "file": "config.toml",
            "section": "[groups]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(state_rs, "DaemonGroupsConfig"),
        },
        "evidence": {
            "file": "config.toml",
            "section": "[evidence]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(x0x_repo / "src" / "peer_evidence.rs", "EvidenceConfig"),
        },
        "forward": {
            "file": "config.toml",
            "section": "[forward]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(x0x_repo / "src" / "forward.rs", "ForwardConfig"),
        },
        "socks": {
            "file": "config.toml",
            "section": "[socks]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(x0x_repo / "src" / "socks" / "config.rs", "SocksConfig"),
        },
        "key_move": {
            "file": "config.toml",
            "section": "[key_move]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(state_rs, "KeyMoveConfig"),
        },
        "api_watchdog": {
            "file": "config.toml",
            "section": "[api_watchdog]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(x0x_repo / "src" / "server" / "api_watchdog.rs", "ApiWatchdogConfig"),
        },
        "ws": {
            "file": "config.toml",
            "section": "[ws]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(state_rs, "DaemonWsConfig"),
        },
        "gui_show": {
            "file": "config.toml",
            "section": "[gui_show]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(x0x_repo / "src" / "gui" / "show.rs", "GuiShowConfig"),
        },
        "notify": {
            "file": "config.toml",
            "section": "[[notify.webhook]]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(x0x_repo / "src" / "server" / "webhook.rs", "WebhookConfig"),
        },
        "report": {
            "file": "config.toml",
            "section": "[report]",
            "plan_area": "config/ACL",
            "keys": _parse_struct_fields(state_rs, "DaemonReportConfig"),
        },
        "plugins.fae": {
            "file": "config.toml",
            "section": "[plugins.fae]",
            "aliases": ["[plugins.personal_helper]"],
            "plan_area": "config/ACL",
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
            "plan_area": "config/ACL",
            "keys": {
                "enabled": {"type": "bool", "default": False},
                **_parse_struct_fields(x0x_repo / "src" / "exec" / "acl.rs", "ExecCaps"),
                "allow_entry": {
                    "type": "array<table>",
                    "fields": list(_parse_struct_fields(x0x_repo / "src" / "exec" / "acl.rs", "ExecAclEntrySpec").keys()),
                },
            },
        },
        "connect_acl": {
            "file": "connect-acl.toml",
            "section": "[connect] / [[connect.allow]]",
            "plan_area": "config/ACL",
            "keys": {
                "enabled": {"type": "bool", "default": False},
                "allow_entry": {
                    "type": "array<table>",
                    "fields": list(_parse_struct_fields(x0x_repo / "src" / "connect" / "acl.rs", "ConnectAclEntrySpec").keys()),
                },
            },
        },
    }
    return sections


def _kebab(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "-", name).lower()


def _strip_rust_comments_and_strings(src: str) -> str:
    """Replace // comments and string contents with spaces while keeping newlines/braces outside them."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if src[i] == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_cli_subcommands(x0x_repo: Path) -> list[dict[str, Any]]:
    """Extract all clap subcommands from src/bin/x0x.rs."""
    x0x_rs = (x0x_repo / "src" / "bin" / "x0x.rs").read_text(encoding="utf-8")
    x0x_clean = _strip_rust_comments_and_strings(x0x_rs)
    enum_bodies: dict[str, str] = {}
    for m in re.finditer(r"enum\s+(\w+)\s*\{", x0x_clean):
        name = m.group(1)
        pre = x0x_clean[max(0, m.start() - 160) : m.start()]
        if "Subcommand" not in pre:
            continue
        i = m.end()
        depth = 1
        while i < len(x0x_clean) and depth > 0:
            if x0x_clean[i] == "{":
                depth += 1
            elif x0x_clean[i] == "}":
                depth -= 1
            i += 1
        enum_bodies[name] = (m.end(), i - 1)

    def _parse_variants(enum_name: str) -> list[tuple[str, str | None, bool, str, list[str]]]:
        span = enum_bodies.get(enum_name)
        if not span:
            return []
        s_idx, e_idx = span
        clean_body = x0x_clean[s_idx:e_idx]
        raw_body = x0x_rs[s_idx:e_idx]

        # Split top-level variants using clean_body for brace/paren depth, slicing raw_body
        variants: list[str] = []
        last = 0
        bdepth = 0
        pdepth = 0
        for idx, ch in enumerate(clean_body):
            if ch == "{":
                bdepth += 1
            elif ch == "}":
                bdepth -= 1
            elif ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth -= 1
            elif ch == "," and bdepth == 0 and pdepth == 0:
                variants.append(raw_body[last:idx])
                last = idx + 1
        if raw_body[last:].strip():
            variants.append(raw_body[last:])

        parsed: list[tuple[str, str | None, bool, str, list[str]]] = []
        for raw in variants:
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            docs = [ln[3:].strip() for ln in lines if ln.startswith("///")]
            code_lines = [ln for ln in lines if not ln.startswith("///") and not ln.startswith("//") and not ln.startswith("#[")]
            if not code_lines:
                continue
            vm = re.match(r"([A-Z][A-Za-z0-9_]*)", code_lines[0])
            if not vm:
                continue
            vname = vm.group(1)
            nm = re.search(r'#\[command\([^\]]*name\s*=\s*"([^"]+)"', raw)
            cli_seg = nm.group(1) if nm else _kebab(vname)
            sub_m = re.search(r"#\[command\(subcommand\)\][^\n]*\n(?:\s*#\[[^\]]*\]\s*\n)*\s*sub:\s*(?:Option<)?([A-Za-z0-9_]+)>?", raw)
            sub_enum = sub_m.group(1) if sub_m else None
            is_opt = bool(sub_m and "Option<" in sub_m.group(0))
            args = re.findall(r"#\[arg\([^\)]*\)\]\s*(?:#\[[^\]]*\]\s*)*([a-z_][a-z0-9_]*)\s*:", raw)
            parsed.append((cli_seg, sub_enum, is_opt, " ".join(docs[:2]), args))
        return parsed

    cmds: list[dict[str, Any]] = []

    def _walk(enum_name: str, prefix: list[str]) -> None:
        for seg, sub_enum, is_opt, doc, args in _parse_variants(enum_name):
            path = [*prefix, seg]
            if not sub_enum or is_opt:
                cli_str = " ".join(path)
                cmds.append({
                    "cli": cli_str,
                    "args": args,
                    "description": doc,
                    "plan_area": classify_cli_plan_area(cli_str),
                    "daemonless": any(cli_str.startswith(p) for p in DAEMONLESS_CLI_PREFIXES),
                    "source": "x0x.rs",
                })
            if sub_enum:
                _walk(sub_enum, path)

    _walk("Commands", ["x0x"])
    return cmds


FAE_SYNTHETIC_AND_NON_NATIVE_SURFACES: dict[str, Any] = {
    "diary_and_scheduling": {
        "native_x0x_endpoint": False,
        "plan_area": "KV",
        "implementation": "Fae Diary convention stored in an x0x CRDT KV Store (default store name `fae.diary` via `/stores`) paired with optional `/task-lists` reminders and Named Group sharing for the Fae circle.",
        "operations": ["add_event", "list_events", "check_availability", "update_event", "cancel_event", "share_with_circle"],
    },
    "video_and_audio_calls": {
        "native_x0x_endpoint": True,
        "plan_area": "calls/GUI",
        "notes": "x0x `/calls` handles encrypted signaling (audio + `video: bool`) and trust/ShareGrant checks; media plays in the embedded GUI (`POST /gui/show` / `x0x gui`).",
        "endpoints": ["POST /calls", "GET /calls", "GET /calls/:id", "POST /calls/:id/accept", "POST /calls/:id/reject", "POST /calls/:id/hangup", "POST /gui/show"],
    },
    "wallet_and_payments": {
        "native_x0x_endpoint": False,
        "plan_area": "multi-step",
        "honest_behavior": "x0x does NOT ship a native wallet, balance ledger, or payment transfer endpoint. Only `GET /introduction` carries a static `payment` service-hint placeholder. Fae must honestly explain this gap while offering real x0x primitives such as trusted introductions (`GET /introduction`), ShareGrants (`POST /grants`), or signed attestations (`POST /agent/sign`).",
    },
    "the_fae_circle": {
        "native_x0x_endpoint": False,
        "plan_area": "multi-step",
        "implementation": "Multi-node cooperation across peer x0x-Fae assistants using x0x Named Groups (`/groups`), Direct Messages (`/direct/send`), Presence (`/presence/*`), Task Lists (`/task-lists`), KV Stores (`/stores`), and Harnesses (`/owner/harnesses`).",
        "operations": ["circle_status", "circle_broadcast", "delegate_task", "coordinate_meeting", "sync_diary"],
    },
    "companion_cli": {
        "native_x0x_endpoint": False,
        "native_in_x0x_cli": False,
        "plan_area": "ACP/harnesses",
        "notes": "Non-native companion sidecar wrapper specs (x0x plugin / voice / fae); not shipped in core x0x CLI 0.63/0.64.",
        "commands": [c["cli"] for c in COMPANION_CLI_COMMANDS],
    },
}


def extract_manifest(
    x0x_repo: Path,
    release: str | None = None,
    git_ref: str | None = None,
) -> dict[str, Any]:
    with _checkout_ref_if_requested(x0x_repo, git_ref) as repo_root:
        return _extract_manifest_from_dir(repo_root, release=release, git_ref=git_ref)


def _extract_manifest_from_dir(
    x0x_repo: Path,
    release: str | None = None,
    git_ref: str | None = None,
) -> dict[str, Any]:
    api_manifest_path = x0x_repo / "docs" / "design" / "api-manifest.json"
    raw = json.loads(api_manifest_path.read_text(encoding="utf-8"))
    endpoints_raw = raw["endpoints"]

    cargo_toml = (x0x_repo / "Cargo.toml").read_text(encoding="utf-8")
    cargo_data = tomllib.loads(cargo_toml)
    cargo_version = str(
        cargo_data.get("workspace", {}).get("package", {}).get("version")
        or cargo_data.get("package", {}).get("version")
        or "unknown"
    )
    x0x_version = release or cargo_version

    router_routes = parse_router_routes(x0x_repo)
    manifest_route_pairs = {(ep["method"], ep["path"]) for ep in endpoints_raw}
    router_only = sorted(router_routes - manifest_route_pairs)
    manifest_only = sorted(manifest_route_pairs - router_routes)

    # Check if #2469 (`target_sub_agent_id` / owner-rider-dm) is present natively in the checkout
    direct_rs = (x0x_repo / "src" / "server" / "routes" / "direct.rs").read_text(encoding="utf-8")
    has_native_2469 = "target_sub_agent_id" in direct_rs and "owner-rider-dm" in direct_rs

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

        # #2469 owner-to-rider DM enrichment ONLY when present natively in direct.rs
        extensions: dict[str, Any] = {}
        if ep["method"] == "POST" and ep["path"] == "/direct/send" and has_native_2469:
            if "target_sub_agent_id" not in {d["name"] for d in req_details}:
                req_details.append({"name": "target_sub_agent_id", "in": "body", "required": False, "cli": "--to-rider"})
                optional_params.append({"name": "target_sub_agent_id", "in": "body", "required": False, "cli": "--to-rider"})
            extensions["owner_rider_dm"] = {
                "issue": "#2469",
                "envelope_prefix": OWNER_RIDER_DM_SPEC["envelope_prefix"],
                "body_field": "target_sub_agent_id",
                "cli": OWNER_RIDER_DM_SPEC["cli_signature"],
                "native_in_repo": True,
            }

        plan_area = classify_endpoint_plan_area(ep["method"], ep["path"], cat)
        ep_entry: dict[str, Any] = {
            "id": f"{ep['method'].lower()}_{ep['path'].strip('/').replace('/', '_').replace(':', '') or 'root'}",
            "category": cat,
            "plan_area": plan_area,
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
        }
        if extensions:
            ep_entry["extensions"] = extensions
        rest_endpoints.append(ep_entry)

    extra_mounted_routes: list[dict[str, Any]] = []
    for meth, path in router_only:
        meta = EXTRA_ROUTE_METADATA.get((meth, path), {})
        cat = meta.get("category", "extra")
        extra_mounted_routes.append({
            "id": f"{meth.lower()}_{path.strip('/').replace('/', '_').replace(':', '').replace('.', '').replace('-', '_') or 'root'}",
            "category": cat,
            "plan_area": meta.get("plan_area", classify_endpoint_plan_area(meth, path, cat)),
            "cli_name": meta.get("cli_name"),
            "method": meth,
            "path": path,
            "description": meta.get("description", f"Extra mounted Axum route {meth} {path}"),
            "auth": meta.get("auth", infer_auth(path, cat)),
            "path_params": extract_path_params(path),
            "required_params": meta.get("required_params", []),
            "optional_params": meta.get("optional_params", []),
            "config_prerequisites": meta.get("config_prerequisites", infer_config_prereqs(cat, path)),
            "expected_return_payload": meta.get("expected_return_payload", infer_return_payload(meth, path, cat)),
        })

    cli_subcommands = parse_cli_subcommands(x0x_repo)
    existing_clis = {c["cli"] for c in cli_subcommands}

    # Include #2469 CLI entry ONLY when natively present in direct.rs
    if has_native_2469 and OWNER_RIDER_DM_SPEC["cli_command"] not in existing_clis:
        cli_subcommands.append({
            "cli": OWNER_RIDER_DM_SPEC["cli_command"],
            "signature": OWNER_RIDER_DM_SPEC["cli_signature"],
            "args": ["target_sub_agent_id", "daemon_agent_id", "message"],
            "description": OWNER_RIDER_DM_SPEC["description"],
            "plan_area": OWNER_RIDER_DM_SPEC["plan_area"],
            "daemonless": False,
            "issue": "#2469",
            "envelope_prefix": OWNER_RIDER_DM_SPEC["envelope_prefix"],
            "native_in_repo": True,
            "source": "x0x.rs",
        })

    daemonless_cli_commands = [
        {"cli": c["cli"], "args": c["args"], "description": c["description"], "plan_area": c["plan_area"]}
        for c in cli_subcommands
        if c.get("daemonless")
    ]

    mcp_tools = parse_mcp_tools(x0x_repo)
    ws_proto = parse_websocket_protocol(x0x_repo, router_routes)
    config_sections = parse_config_sections(x0x_repo)

    area_counts: Counter[str] = Counter()
    for ep in rest_endpoints + extra_mounted_routes:
        area_counts[ep["plan_area"]] += 1
    for c in cli_subcommands:
        area_counts[c["plan_area"]] += 1
    for m in mcp_tools:
        area_counts[m["plan_area"]] += 1
    for s in config_sections.values():
        area_counts[s["plan_area"]] += 1
    area_counts[ws_proto["plan_area"]] += len(ws_proto["endpoints"])
    for surf in FAE_SYNTHETIC_AND_NON_NATIVE_SURFACES.values():
        area_counts[surf["plan_area"]] += 1

    owner_rider_highlight = (
        OWNER_RIDER_DM_SPEC | {"native_in_repo": True}
        if has_native_2469
        else {"issue": "#2469", "native_in_repo": False}
    )

    return {
        "schema_version": "1.1.0",
        "x0x_version": x0x_version,
        "cargo_version": cargo_version,
        "git_ref": git_ref,
        "rest_endpoint_count": len(rest_endpoints),
        "extra_mounted_route_count": len(extra_mounted_routes),
        "cli_subcommand_count": len(cli_subcommands),
        "daemonless_cli_command_count": len(daemonless_cli_commands),
        "mcp_tool_count": len(mcp_tools),
        "websocket_endpoint_count": len(ws_proto["endpoints"]),
        "config_section_count": len(config_sections),
        "plan_areas": list(PLAN_V3_AREAS),
        "plan_area_counts": {area: area_counts.get(area, 0) for area in PLAN_V3_AREAS},
        "router_sync": {
            "router_route_count": len(router_routes),
            "manifest_route_count": len(manifest_route_pairs),
            "router_only": [f"{m} {p}" for m, p in router_only],
            "manifest_only": [f"{m} {p}" for m, p in manifest_only],
        },
        "release_highlights": {
            "owner_rider_dm_2469": owner_rider_highlight,
            "rider_apis_2516": [
                f"{ep['method']} {ep['path']}"
                for ep in rest_endpoints
                if ep["plan_area"] == "riders"
            ],
            "direct_requests": [
                f"{ep['method']} {ep['path']}"
                for ep in rest_endpoints
                if ep["path"].startswith("/direct/requests")
            ],
        },
        "categories": dict(sorted(categories.items())),
        "rest_endpoints": rest_endpoints,
        "extra_mounted_routes": extra_mounted_routes,
        "cli_subcommands": cli_subcommands,
        "daemonless_cli_commands": daemonless_cli_commands,
        "mcp_tools": mcp_tools,
        "websocket_protocol": ws_proto,
        "config_sections": config_sections,
        "fae_synthetic_and_non_native_surfaces": FAE_SYNTHETIC_AND_NON_NATIVE_SURFACES,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract complete x0x capability manifest")
    parser.add_argument("--x0x-repo", "--x0x-root", dest="x0x_repo", type=Path, default=DEFAULT_X0X_REPO)
    parser.add_argument("--release", type=str, default=None, help="Override release label (defaults to Cargo.toml version)")
    parser.add_argument("--git-ref", type=str, default=None, help="Optional git tag/commit inside x0x_repo (e.g. v0.63.0, v0.64.0)")
    parser.add_argument("--out", type=Path, default=Path("schemas/x0x_capability_manifest.json"))
    args = parser.parse_args()

    manifest = extract_manifest(args.x0x_repo, release=args.release, git_ref=args.git_ref)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.out}: {manifest['rest_endpoint_count']} canonical endpoints + "
        f"{manifest['extra_mounted_route_count']} extra routes, "
        f"{manifest['cli_subcommand_count']} CLI subcommands, "
        f"{manifest['mcp_tool_count']} MCP tools, "
        f"{manifest['websocket_endpoint_count']} WS paths, "
        f"{manifest['config_section_count']} config sections across {len(manifest['plan_areas'])} PLAN-v3 areas."
    )


if __name__ == "__main__":
    main()
