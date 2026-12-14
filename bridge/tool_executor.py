"""Intercept <tool_call> blocks before Talker and dispatch to real x0x API/CLI/Diary/Circle."""

from __future__ import annotations

import base64
import json
import re
import uuid
from pathlib import Path
from typing import Any

from bridge.config import FaeConfig
from bridge.fae_circle import FaeCircle
from bridge.x0x_client import X0xClient, X0xClientError


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

DESTRUCTIVE_ACTIONS: set[tuple[str, str]] = {
    ("x0x_owner_and_sync", "lose_device"),
    ("x0x_owner_and_sync", "revoke_agent"),
    ("x0x_owner_and_sync", "sync_revoke"),
    ("x0x_owner_and_sync", "move_abort"),
    ("x0x_owner_and_sync", "move_retire"),
    ("x0x_named_groups", "ban"),
    ("x0x_named_groups", "remove_member"),
    ("x0x_named_groups", "leave"),
    ("x0x_named_groups", "state_withdraw"),
    ("x0x_history", "purge"),
    ("x0x_contacts_and_trust", "revoke"),
    ("x0x_contacts_and_trust", "remove"),
    ("x0x_identity", "revoke"),
    ("x0x_identity", "rebuild_revocation_store"),
    ("x0x_node_status", "uninstall"),
    ("x0x_node_status", "purge"),
    ("x0x_harness_and_riders", "riders_revoke"),
    ("x0x_harness_and_riders", "harness_remove"),
    ("x0x_grants", "revoke"),
    ("x0x_grants", "data_rm"),
    ("x0x_stores", "rm"),
    ("x0x_files", "reject"),
}


def _needs_confirmation(name: str, action: str, args: dict[str, Any]) -> bool:
    if (name, action) in DESTRUCTIVE_ACTIONS:
        return True
    if (name, action) == ("x0x_direct_messaging", "requests_drop") and bool(args.get("block_sender")):
        return True
    if (name, action) == ("x0x_contacts_and_trust", "prune") and not bool(args.get("dry_run", True)):
        return True
    return False


def extract_tool_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for match in TOOL_CALL_RE.finditer(text):
        raw = match.group(1)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "name" in parsed:
            args = parsed.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"name": str(parsed["name"]), "arguments": args if isinstance(args, dict) else {}})
    return calls


def strip_tool_calls(text: str) -> str:
    cleaned = TOOL_CALL_RE.sub("", text)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


class X0xToolExecutor:
    """Executes tool calls produced by Qwen3-Omni Thinker against x0xd / config / CLI."""

    def __init__(self, client: X0xClient, cfg: FaeConfig | None = None) -> None:
        self.client = client
        self.cfg = cfg or client.cfg
        self.circle = FaeCircle(client, self.cfg)
        self._diary_store_id: str | None = None

    async def execute_all(self, calls: list[dict[str, Any]], *, confirmed: bool = False) -> list[dict[str, Any]]:
        results = []
        for c in calls:
            res = await self.execute(c["name"], c.get("arguments", {}), confirmed=confirmed)
            results.append({"name": c["name"], "response": res})
        return results

    async def execute(self, name: str, args: dict[str, Any], *, confirmed: bool = False) -> dict[str, Any]:
        action = str(args.get("action", ""))
        if self.cfg.confirm_destructive and not confirmed and _needs_confirmation(name, action, args):
            return {
                "confirmation_required": True,
                "tool": name,
                "action": action,
                "message": f"Confirmation required before executing destructive action {name}:{action}.",
            }
        try:
            handler = getattr(self, f"_handle_{name}", None)
            if handler is None:
                return {"error": f"Unknown tool: {name}"}
            return await handler(args)
        except X0xClientError as exc:
            return {"error": str(exc)}
        except Exception as exc:
            return {"error": f"Tool execution error ({name}): {exc}"}

    async def _ensure_diary_store(self) -> str:
        if self._diary_store_id:
            return self._diary_store_id
        stores_resp = await self.client.request("GET", "/stores")
        stores = stores_resp if isinstance(stores_resp, list) else stores_resp.get("stores", [])
        for s in stores:
            if isinstance(s, dict) and (s.get("name") == self.cfg.diary_store_name or s.get("topic") == self.cfg.diary_store_topic):
                sid = s.get("id") or s.get("store_id") or s.get("topic")
                if sid:
                    self._diary_store_id = str(sid)
                    return self._diary_store_id
        created = await self.client.request(
            "POST",
            "/stores",
            json_body={"name": self.cfg.diary_store_name, "topic": self.cfg.diary_store_topic, "policy": "signed"},
        )
        sid = created.get("id") or created.get("store_id") or created.get("topic") or self.cfg.diary_store_topic
        self._diary_store_id = str(sid)
        return self._diary_store_id

    async def _handle_x0x_node_status(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "health":
            return await self.client.request("GET", "/health")
        if act == "status":
            return await self.client.request("GET", "/status")
        if act == "stop":
            return await self.client.request("POST", "/shutdown")
        if act == "report_create":
            return await self.client.request("POST", "/report", json_body={
                "deliver_to": a.get("deliver_to"),
                "deliver_to_maintainer": a.get("deliver_to_maintainer"),
            })
        if act == "report_list":
            return await self.client.request("GET", "/reports")
        if act == "report_get":
            return await self.client.request("GET", f"/reports/{a['report_id']}")
        if act == "constitution":
            path = "/constitution" if a.get("format") == "text" else "/constitution/json"
            return await self.client.request("GET", path)
        if act == "routes":
            return await self.client.run_cli("--json", "routes")
        if act == "tree":
            return await self.client.run_cli("tree")
        if act in {"uninstall", "purge"}:
            return await self.client.run_cli(act)
        if act in {"doctor", "instances", "start"}:
            cli_args = [act]
            if act == "doctor" and a.get("bundle_path"):
                cli_args.extend(["--bundle", a["bundle_path"]])
            if act == "start" and a.get("config_path"):
                cli_args.extend(["--config", a["config_path"]])
            if act == "start" and a.get("foreground"):
                cli_args.append("--foreground")
            return await self.client.run_cli("--json", *cli_args)
        raise X0xClientError(f"Unsupported action: {act}")

    async def _handle_x0x_auth_session(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "create":
            return await self.client.request("POST", "/auth/session")
        if act == "refresh":
            return await self.client.request("POST", "/auth/session/refresh", json_body={"idle_ms": a.get("idle_ms")})
        if act == "revoke":
            return await self.client.request("POST", "/auth/session/revoke")
        raise X0xClientError(f"Unsupported auth session action: {act}")

    async def _handle_x0x_identity(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        routes = {
            "agent_info": ("GET", "/agent", None),
            "user_id": ("GET", "/agent/user-id", None),
            "a2a_card": ("GET", "/.well-known/agent-card.json", None),
            "revocations": ("GET", "/identity/revocations", None),
            "profile_get": ("GET", "/profile", None),
        }
        if act in routes:
            m, p, b = routes[act]
            return await self.client.request(m, p, json_body=b)
        if act == "announce":
            return await self.client.request("POST", "/announce", json_body={
                k: a[k] for k in ("include_user_identity", "human_consent", "withdraw_consent") if k in a
            })
        if act == "card":
            return await self.client.request("GET", "/agent/card", params={
                k: a[k] for k in ("display_name", "include_groups", "include_local_addresses") if k in a
            })
        if act == "introduction":
            return await self.client.request("GET", "/introduction", params={"peer": a.get("peer")})
        if act == "onboard":
            return await self.client.request("GET", "/onboard")
        if act == "import_card":
            return await self.client.request("POST", "/agent/card/import", json_body={
                "card": a["card"],
                **({"trust_level": a["trust_level"]} if "trust_level" in a else {}),
            })
        if act == "sign":
            return await self.client.request("POST", "/agent/sign", json_body={
                "context": a["context"],
                "payload_b64": a["payload_b64"],
            })
        if act == "verify":
            return await self.client.request("POST", "/agent/verify", json_body={
                k: a[k] for k in ("payload_b64", "signature_b64", "public_key_b64", "context")
            })
        if act == "profile_set":
            return await self.client.request("PUT", "/profile", json_body={
                k: a[k] for k in ("human_name", "display_name", "machine_name") if k in a
            })
        if act == "revoke":
            return await self.client.request("POST", "/identity/revoke", json_body={
                k: a[k] for k in ("agent_id", "machine_id", "reason") if k in a
            })
        if act == "user_id_create":
            return await self.client.run_cli("user-id", "create")
        if act == "user_id_inspect":
            return await self.client.run_cli("user-id", "inspect")
        if act == "rebuild_revocation_store":
            return await self.client.run_cli("identity", "rebuild-revocation-store")
        raise X0xClientError(f"Unsupported identity action: {act}")

    async def _handle_x0x_owner_and_sync(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        simple = {
            "home_get": ("GET", "/home"),
            "owner_agents": ("GET", "/owner/agents"),
            "owner_machines": ("GET", "/owner/machines"),
            "owner_placement": ("GET", "/owner/placement"),
            "sync_devices": ("GET", "/sync/devices"),
            "move_list": ("GET", "/agent/moves"),
        }
        if act in simple:
            m, p = simple[act]
            return await self.client.request(m, p)
        if act == "home_rename":
            return await self.client.request("POST", "/home/rename", json_body={"name": a["name"]})
        if act == "home_seat":
            return await self.client.request("POST", "/home/seat", json_body={"agent_id": a["agent_id"]})
        if act == "agent_placement":
            return await self.client.request("GET", f"/owner/agents/{a['agent_id']}/placement")
        if act == "issue_agent":
            return await self.client.request("POST", "/owner/agents/issue", json_body={
                k: a[k] for k in ("agent_public_key", "mode", "label") if k in a
            })
        if act == "revoke_agent":
            return await self.client.request("DELETE", f"/owner/agents/{a['agent_id']}", params={"reason": a.get("reason")})
        if act == "lose_device":
            return await self.client.request("POST", f"/owner/devices/{a['machine_id']}/lose", json_body={
                k: a[k] for k in ("reason", "force") if k in a
            })
        if act == "recovery_mandate":
            return await self.client.request("POST", f"/owner/groups/{a['group_id']}/recovery-mandate", json_body={"promoted": a["promoted_agent_id"]})
        if act == "sync_enroll":
            return await self.client.request("POST", "/sync/devices/enroll", json_body={
                k: a[k] for k in ("machine_id", "ttl_secs") if k in a
            })
        if act == "sync_revoke":
            return await self.client.request("DELETE", f"/sync/devices/{a['machine_id']}")
        if act == "move_authorize":
            return await self.client.request("POST", "/agent/move", json_body={
                "agent_id": a["agent_id"], "to_machine": a["to_machine"], "placement": a["placement"]
            })
        if act == "move_export":
            return await self.client.request("POST", "/agent/move/export")
        if act == "move_import":
            return await self.client.request("POST", "/agent/move/import")
        if act == "move_activate":
            return await self.client.request("POST", "/agent/move/activate", json_body={"agent_id": a["agent_id"], "move_epoch": a["move_epoch"]})
        if act == "move_abort":
            return await self.client.request("POST", "/agent/move/abort", json_body={"agent_id": a["agent_id"], "move_epoch": a["move_epoch"], "reason": a.get("reason")})
        if act == "move_retire":
            return await self.client.request("POST", "/agent/move/retire", json_body={"agent_id": a["agent_id"], "move_epoch": a["move_epoch"]})
        raise X0xClientError(f"Unsupported owner/sync action: {act}")

    async def _handle_x0x_network_and_diagnostics(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "peers":
            return await self.client.request("GET", "/peers")
        if act == "network_status":
            return await self.client.request("GET", "/network/status")
        if act == "bootstrap_cache":
            return await self.client.request("GET", "/network/bootstrap-cache")
        if act == "peer_probe":
            return await self.client.request("POST", f"/peers/{a['peer_id']}/probe", json_body={"timeout_ms": a.get("timeout_ms")})
        if act == "peer_health":
            return await self.client.request("GET", f"/peers/{a['peer_id']}/health")
        if act == "peers_events":
            return await self.client.read_sse_events("/peers/events")
        if act == "events":
            return await self.client.read_sse_events("/events")
        if act == "diagnostics":
            sub = a["subsystem"]
            params = {"agent": a["agent_id"]} if sub == "dm" and a.get("agent_id") else None
            return await self.client.request("GET", f"/diagnostics/{sub}", params=params)
        raise X0xClientError(f"Unsupported network action: {act}")

    async def _handle_x0x_presence_and_discovery(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "presence_all":
            return await self.client.request("GET", "/presence")
        if act == "presence_online":
            return await self.client.request("GET", "/presence/online")
        if act == "presence_foaf":
            return await self.client.request("GET", "/presence/foaf", params={"ttl": a.get("ttl"), "timeout_ms": a.get("timeout_ms")})
        if act == "presence_find":
            return await self.client.request("GET", f"/presence/find/{a['agent_id']}", params={"ttl": a.get("ttl"), "timeout_ms": a.get("timeout_ms")})
        if act == "presence_status":
            return await self.client.request("GET", f"/presence/status/{a['agent_id']}")
        if act == "presence_events":
            return await self.client.read_sse_events("/presence/events")
        if act == "agents_list":
            return await self.client.request("GET", "/agents/discovered", params={"unfiltered": a.get("unfiltered")})
        if act == "agents_get":
            return await self.client.request("GET", f"/agents/discovered/{a['agent_id']}", params={"wait": a.get("wait")})
        if act == "agents_find":
            return await self.client.request("POST", f"/agents/find/{a['agent_id']}")
        if act == "agents_reachability":
            return await self.client.request("GET", f"/agents/reachability/{a['agent_id']}")
        if act == "agents_machine":
            return await self.client.request("GET", f"/agents/{a['agent_id']}/machine")
        if act == "agents_by_user":
            return await self.client.request("GET", f"/users/{a['user_id']}/agents")
        if act == "machines_list":
            return await self.client.request("GET", "/machines/discovered", params={"unfiltered": a.get("unfiltered")})
        if act == "machines_get":
            return await self.client.request("GET", f"/machines/discovered/{a['machine_id']}", params={"wait": a.get("wait")})
        if act == "machines_by_user":
            return await self.client.request("GET", f"/users/{a['user_id']}/machines")
        if act == "find_words":
            return await self.client.run_cli("--json", "find", "--", *a["words"].split())
        if act == "connect_words":
            return await self.client.run_cli("--json", "connect", "--", *a["words"].split())
        raise X0xClientError(f"Unsupported presence/discovery action: {act}")

    async def _handle_x0x_contacts_and_trust(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "list":
            return await self.client.request("GET", "/contacts")
        if act == "add":
            return await self.client.request("POST", "/contacts", json_body={k: a[k] for k in ("agent_id", "trust_level", "label") if k in a})
        if act == "update":
            return await self.client.request("PATCH", f"/contacts/{a['agent_id']}", json_body={k: a[k] for k in ("trust_level", "identity_type") if k in a})
        if act == "remove":
            return await self.client.request("DELETE", f"/contacts/{a['agent_id']}")
        if act == "set_trust":
            return await self.client.request("POST", "/contacts/trust", json_body={"agent_id": a["agent_id"], "level": a["trust_level"]})
        if act == "revoke":
            return await self.client.request("POST", f"/contacts/{a['agent_id']}/revoke", json_body={"reason": a["reason"]})
        if act == "revocations":
            return await self.client.request("GET", f"/contacts/{a['agent_id']}/revocations")
        if act == "machines_list":
            return await self.client.request("GET", f"/contacts/{a['agent_id']}/machines")
        if act == "machines_add":
            return await self.client.request("POST", f"/contacts/{a['agent_id']}/machines", json_body={k: a[k] for k in ("machine_id", "label", "pinned") if k in a})
        if act == "machines_remove":
            return await self.client.request("DELETE", f"/contacts/{a['agent_id']}/machines/{a['machine_id']}")
        if act == "machines_pin":
            return await self.client.request("POST", f"/contacts/{a['agent_id']}/machines/{a['machine_id']}/pin")
        if act == "machines_unpin":
            return await self.client.request("DELETE", f"/contacts/{a['agent_id']}/machines/{a['machine_id']}/pin")
        if act == "trust_evaluate":
            return await self.client.request("POST", "/trust/evaluate", json_body={"agent_id": a["agent_id"], "machine_id": a["machine_id"]})
        if act == "prune":
            body: dict[str, Any] = {"dry_run": bool(a.get("dry_run", True))}
            if "limit" in a:
                body["limit"] = a["limit"]
            return await self.client.request("POST", "/contacts/prune", json_body=body)
        raise X0xClientError(f"Unsupported contacts action: {act}")

    async def _handle_x0x_names(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "list":
            return await self.client.request("GET", "/names")
        if act == "resolve":
            return await self.client.request("POST", "/names/resolve", json_body={"name": a["name"]})
        if act == "owner_add":
            return await self.client.request("POST", "/names/owners", json_body={"label": a["label"], "user_id": a["user_id"]})
        if act == "owner_rm":
            return await self.client.request("DELETE", f"/names/owners/{a['label']}")
        if act == "machine_label":
            return await self.client.request("POST", "/names/machines", json_body={"name": a["name"], "machine_id": a["machine_id"]})
        if act == "unpin":
            return await self.client.request("DELETE", f"/names/pins/{a['name']}")
        if act == "accept":
            return await self.client.request("POST", "/names/accept", json_body={"label": a["label"]})
        if act == "dismiss":
            return await self.client.request("DELETE", f"/names/suggestions/{a['label']}")
        raise X0xClientError(f"Unsupported names action: {act}")

    async def _handle_x0x_direct_messaging(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "connect_agent":
            return await self.client.request("POST", "/agents/connect", json_body={"agent_id": a["agent_id"]})
        if act == "connect_machine":
            return await self.client.request("POST", "/machines/connect", json_body={"machine_id": a["machine_id"]})
        if act in {"send", "send_to_rider"}:
            target_sub = a.get("target_sub_agent_id")
            if act == "send_to_rider" and not target_sub:
                raise X0xClientError("target_sub_agent_id is required for send_to_rider")
            body: dict[str, Any] = {"agent_id": a["agent_id"], "payload": a["payload"]}
            if target_sub:
                if not self.cfg.supports_owner_rider_dm:
                    raise X0xClientError(
                        "Owner-to-rider DM (#2469 target_sub_agent_id) is not supported by this x0xd release; "
                        "refusing to fall back to owner DM."
                    )
                body["target_sub_agent_id"] = target_sub
            for k in (
                "logical_id",
                "require_ack_ms",
                "raw_quic_receive_ack_ms",
                "stop_fallback_on_raw_error",
                "require_gossip",
                "require_durable_app_ack",
                "deliver_until_ms",
                "ack_timeout_ms",
                "queue_on_ack_timeout_ms",
            ):
                if k in a:
                    body[k] = a[k]
            if "prefer_raw_quic" in a:
                body["prefer_raw_quic_if_connected"] = a["prefer_raw_quic"]
            return await self.client.request("POST", "/direct/send", json_body=body)
        if act == "connections":
            return await self.client.request("GET", "/direct/connections")
        if act == "receipt":
            return await self.client.request("GET", f"/direct/receipts/{a['logical_id']}", params={"agent_id": a["agent_id"]})
        if act == "cancel":
            return await self.client.request("DELETE", f"/direct/receipts/{a['logical_id']}", params={"agent_id": a["agent_id"]})
        if act == "events":
            params = {k: a[k] for k in ("backfill", "include_protocol") if k in a}
            return await self.client.read_sse_events("/direct/events", params=params or None)
        if act == "requests_list":
            return await self.client.request(
                "GET",
                "/direct/requests",
                params={k: a[k] for k in ("sender_agent_id", "sender_user_id", "limit") if k in a},
            )
        if act == "requests_accept":
            rid = a["request_id"]
            body = {k: a[k] for k in ("trust_sender", "accept_all_from_sender") if k in a}
            return await self.client.request("POST", f"/direct/requests/{rid}/accept", json_body=body)
        if act == "requests_drop":
            rid = a["request_id"]
            body = {k: a[k] for k in ("block_sender",) if k in a}
            return await self.client.request("DELETE", f"/direct/requests/{rid}", json_body=body)
        raise X0xClientError(f"Unsupported direct messaging action: {act}")

    async def _handle_x0x_pubsub(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "publish":
            return await self.client.request("POST", "/publish", json_body={"topic": a["topic"], "payload": a["payload"]})
        if act == "subscribe":
            return await self.client.request("POST", "/subscribe", json_body={"topic": a["topic"]})
        if act == "unsubscribe":
            return await self.client.request("DELETE", f"/subscribe/{a['subscription_id']}")
        raise X0xClientError(f"Unsupported pubsub action: {act}")

    async def _handle_x0x_history(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "list":
            return await self.client.request("GET", "/history", params={k: a[k] for k in ("scope", "since_ms", "until_ms", "limit", "before_id") if k in a})
        if act == "message":
            return await self.client.request("GET", f"/history/message/{a['msg_id']}", params={"scope": a.get("scope")})
        if act == "search":
            return await self.client.request("GET", "/history/search", params={"q": a["query"], **{k: a[k] for k in ("scope", "limit") if k in a}})
        if act == "scopes":
            return await self.client.request("GET", "/history/scopes", params={"limit": a.get("limit")})
        if act == "stats":
            return await self.client.request("GET", "/history/stats")
        if act == "policy":
            return await self.client.request("GET", "/history/policy")
        if act == "retain":
            return await self.client.request("POST", "/history/retain", json_body={k: a[k] for k in ("max_rows", "budget_ms") if k in a})
        if act == "purge":
            return await self.client.request("DELETE", "/history", params={"scope": a["scope"]})
        raise X0xClientError(f"Unsupported history action: {act}")

    async def _handle_x0x_named_groups(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        gid = a.get("group_id")
        if act == "list":
            return await self.client.request("GET", "/groups")
        if act == "create":
            return await self.client.request("POST", "/groups", json_body={k: a[k] for k in ("name", "description", "display_name", "preset") if k in a})
        if act == "info":
            return await self.client.request("GET", f"/groups/{gid}")
        if act == "update":
            return await self.client.request("PATCH", f"/groups/{gid}", json_body={k: a[k] for k in ("name", "description") if k in a})
        if act == "leave":
            return await self.client.request("DELETE", f"/groups/{gid}")
        if act == "policy":
            return await self.client.request("PATCH", f"/groups/{gid}/policy", json_body={k: a[k] for k in ("preset",) if k in a})
        if act == "set_name":
            return await self.client.request("PUT", f"/groups/{gid}/display-name", json_body={"name": a["name"]})
        if act == "members":
            return await self.client.request("GET", f"/groups/{gid}/members")
        if act == "add_member":
            return await self.client.request("POST", f"/groups/{gid}/members", json_body={"agent_id": a["agent_id"], **({"display_name": a["display_name"]} if "display_name" in a else {})})
        if act == "remove_member":
            return await self.client.request("DELETE", f"/groups/{gid}/members/{a['agent_id']}")
        if act == "set_role":
            return await self.client.request("PATCH", f"/groups/{gid}/members/{a['agent_id']}/role", json_body={"role": a["role"]})
        if act == "ban":
            return await self.client.request("POST", f"/groups/{gid}/ban/{a['agent_id']}")
        if act == "unban":
            return await self.client.request("DELETE", f"/groups/{gid}/ban/{a['agent_id']}")
        if act == "invite":
            return await self.client.request("POST", f"/groups/{gid}/invite", json_body={"expiry_secs": a.get("expiry_secs")})
        if act == "join":
            return await self.client.request("POST", "/groups/join", json_body={"invite": a["invite"], **({"display_name": a["display_name"]} if "display_name" in a else {})})
        if act == "open_join":
            return await self.client.request("POST", f"/groups/{gid}/open-join", json_body={k: a[k] for k in ("display_name",) if k in a})
        if act == "join_status":
            return await self.client.request("GET", f"/groups/{gid}/join-status")
        if act == "send":
            return await self.client.request("POST", f"/groups/{gid}/send", json_body={"body": a["body"], **({"thread_root": a["thread_root"]} if "thread_root" in a else {})})
        if act == "messages":
            return await self.client.request("GET", f"/groups/{gid}/messages", params={k: a[k] for k in ("thread_root", "limit") if k in a})
        if act == "delegate":
            return await self.client.request("POST", f"/groups/{gid}/delegate", json_body={"to_agent": a["to_agent"], "scope": a["scope"], "expiry_ms": a["expiry_ms"]})
        if act == "delegations":
            return await self.client.request("GET", f"/groups/{gid}/delegations")
        if act == "requests":
            return await self.client.request("GET", f"/groups/{gid}/requests")
        if act == "request_access":
            return await self.client.request("POST", f"/groups/{gid}/requests", json_body={"message": a.get("body")})
        if act == "approve_request":
            return await self.client.request("POST", f"/groups/{gid}/requests/{a['request_id']}/approve")
        if act == "reject_request":
            return await self.client.request("POST", f"/groups/{gid}/requests/{a['request_id']}/reject")
        if act == "cancel_request":
            return await self.client.request("DELETE", f"/groups/{gid}/requests/{a['request_id']}")
        if act == "discover":
            params: dict[str, Any] = {k: a[k] for k in ("q", "after", "limit") if k in a}
            if "tag" in a:
                params["tag"] = a["tag"]
            return await self.client.request("GET", "/groups/discover", params=params)
        if act == "discover_nearby":
            return await self.client.request("GET", "/groups/discover/nearby")
        if act == "discover_subscriptions":
            return await self.client.request("GET", "/groups/discover/subscriptions")
        if act == "discover_subscribe":
            return await self.client.request("POST", "/groups/discover/subscribe", json_body={"kind": a["kind"], **({"shard": a["shard"]} if "shard" in a else {})})
        if act == "discover_unsubscribe":
            return await self.client.request("DELETE", f"/groups/discover/subscribe/{a['kind']}/{a['shard']}")
        if act == "card":
            return await self.client.request("GET", f"/groups/cards/{gid}")
        if act == "card_import":
            return await self.client.request("POST", "/groups/cards/import", json_body=a.get("body") or {})
        if act == "state":
            return await self.client.request("GET", f"/groups/{gid}/state")
        if act == "state_commits":
            return await self.client.request("GET", f"/groups/{gid}/state/commits", params={"limit": a.get("limit")})
        if act == "state_seal":
            return await self.client.request("POST", f"/groups/{gid}/state/seal")
        if act == "state_withdraw":
            return await self.client.request("POST", f"/groups/{gid}/state/withdraw")
        if act == "recovery":
            return await self.client.request("GET", f"/groups/{gid}/recovery")
        if act == "reseat":
            return await self.client.request("POST", f"/groups/{gid}/members/{a['agent_id']}/reseat")
        if act == "rebind_certificate":
            return await self.client.request("POST", f"/groups/{gid}/members/{a['agent_id']}/certificate/rebind")
        if act == "quarantine_clear":
            return await self.client.request("POST", f"/groups/{gid}/quarantine/clear", json_body={k: a[k] for k in ("force", "reason") if k in a})
        if act == "secure_send":
            return await self.client.request("POST", f"/groups/{gid}/secure/send", json_body={"body": a["body"]})
        if act == "secure_encrypt":
            payload_b64 = a.get("payload_b64") or base64.b64encode(str(a["body"]).encode("utf-8")).decode("ascii")
            return await self.client.request("POST", f"/groups/{gid}/secure/encrypt", json_body={"payload_b64": payload_b64})
        if act == "secure_decrypt":
            body: dict[str, Any] = {"ciphertext_b64": a.get("ciphertext_b64") or a["ciphertext"]}
            if "nonce_b64" in a:
                body["nonce_b64"] = a["nonce_b64"]
            if "secret_epoch" in a:
                body["secret_epoch"] = a["secret_epoch"]
            return await self.client.request("POST", f"/groups/{gid}/secure/decrypt", json_body=body)
        if act == "secure_reseal":
            return await self.client.request("POST", f"/groups/{gid}/secure/reseal")
        if act == "secure_open_envelope":
            if "envelope" not in a:
                raise X0xClientError("envelope is required for secure_open_envelope")
            return await self.client.request("POST", "/groups/secure/open-envelope", json_body=a["envelope"])
        if act == "store_create":
            return await self.client.request("POST", f"/groups/{gid}/stores", json_body={"name": a["name"]})
        raise X0xClientError(f"Unsupported named group action: {act}")

    async def _handle_x0x_mls_groups(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        gid = a.get("group_id")
        if act == "list":
            return await self.client.request("GET", "/mls/groups")
        if act == "create":
            return await self.client.request("POST", "/mls/groups", json_body={"group_id": gid} if gid else {})
        if act == "get":
            return await self.client.request("GET", f"/mls/groups/{gid}")
        if act == "add_member":
            return await self.client.request("POST", f"/mls/groups/{gid}/members", json_body={"agent_id": a["agent_id"]})
        if act == "remove_member":
            return await self.client.request("DELETE", f"/mls/groups/{gid}/members/{a['agent_id']}")
        if act == "encrypt":
            return await self.client.request("POST", f"/mls/groups/{gid}/encrypt", json_body={"payload": a["payload"]})
        if act == "decrypt":
            return await self.client.request("POST", f"/mls/groups/{gid}/decrypt", json_body={"ciphertext": a["ciphertext"], "epoch": a["epoch"]})
        if act == "welcome":
            return await self.client.request("POST", f"/mls/groups/{gid}/welcome", json_body={"agent_id": a["agent_id"]})
        raise X0xClientError(f"Unsupported MLS group action: {act}")

    async def _handle_x0x_tasks(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "list_lists":
            return await self.client.request("GET", "/task-lists")
        if act == "create_list":
            return await self.client.request("POST", "/task-lists", json_body={"name": a["name"], "topic": a["topic"]})
        if act == "show_tasks":
            return await self.client.request("GET", f"/task-lists/{a['list_id']}/tasks")
        if act == "add_task":
            return await self.client.request("POST", f"/task-lists/{a['list_id']}/tasks", json_body={"title": a["title"], **({"description": a["description"]} if "description" in a else {})})
        if act in {"claim_task", "complete_task"}:
            verb = "claim" if act == "claim_task" else "complete"
            body = {"action": verb, **{k: a[k] for k in ("fence_token", "to_agent") if k in a}}
            return await self.client.request("PATCH", f"/task-lists/{a['list_id']}/tasks/{a['task_id']}", json_body=body)
        raise X0xClientError(f"Unsupported tasks action: {act}")

    async def _handle_x0x_stores(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "list":
            return await self.client.request("GET", "/stores")
        if act == "create":
            return await self.client.request("POST", "/stores", json_body={"name": a["name"], "topic": a["topic"], **({"policy": a["policy"]} if "policy" in a else {})})
        if act == "join":
            return await self.client.request("POST", f"/stores/{a['store_id']}/join", json_body={k: a[k] for k in ("expected_owner", "policy") if k in a})
        if act == "keys":
            return await self.client.request("GET", f"/stores/{a['store_id']}/keys")
        if act == "put":
            val_b64 = base64.b64encode(str(a["value"]).encode("utf-8")).decode("ascii")
            return await self.client.request("PUT", f"/stores/{a['store_id']}/{a['key']}", json_body={"value": val_b64, **({"content_type": a["content_type"]} if "content_type" in a else {})})
        if act == "get":
            resp = await self.client.request("GET", f"/stores/{a['store_id']}/{a['key']}")
            if isinstance(resp, dict) and isinstance(resp.get("value"), str):
                try:
                    resp["decoded_value"] = base64.b64decode(resp["value"], validate=True).decode("utf-8")
                except Exception:
                    pass
            return resp
        if act == "rm":
            return await self.client.request("DELETE", f"/stores/{a['store_id']}/{a['key']}")
        if act == "legacy_imports":
            return await self.client.request("GET", f"/groups/{a['group_id']}/stores/{a['app']}/legacy-imports")
        if act == "legacy_download":
            return await self.client.request(
                "GET",
                f"/groups/{a['group_id']}/stores/{a['app']}/legacy-imports/{a['source_id']}",
                params={"idempotency_key": a.get("idempotency_key")},
            )
        if act == "legacy_import":
            return await self.client.request(
                "POST",
                f"/groups/{a['group_id']}/stores/{a['app']}/legacy-imports/{a['source_id']}",
            )
        raise X0xClientError(f"Unsupported stores action: {act}")

    async def _handle_x0x_files(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "send":
            p = Path(a["file_path"]).expanduser()
            data = p.read_bytes()
            return await self.client.request("POST", "/files/send", json_body={
                "agent_id": a["agent_id"],
                "filename": p.name,
                "data_b64": base64.b64encode(data).decode("ascii"),
            })
        if act == "receive":
            cmd = ["receive-file"]
            if a.get("accept_from"):
                cmd.extend(["--accept-from", a["accept_from"]])
            if a.get("output_dir"):
                cmd.extend(["--output-dir", a["output_dir"]])
            return await self.client.run_cli(*cmd)
        if act == "transfers":
            return await self.client.request("GET", "/files/transfers")
        if act == "status":
            return await self.client.request("GET", f"/files/transfers/{a['transfer_id']}")
        if act == "accept":
            return await self.client.request("POST", f"/files/accept/{a['transfer_id']}", json_body={k: a[k] for k in ("output_dir",) if k in a})
        if act == "reject":
            return await self.client.request("POST", f"/files/reject/{a['transfer_id']}", json_body={k: a[k] for k in ("reason",) if k in a})
        raise X0xClientError(f"Unsupported files action: {act}")

    async def _handle_x0x_calls(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "create":
            res = await self.client.request("POST", "/calls", json_body={"agent_id": a["agent_id"], "video": bool(a.get("video", False))})
            return {"call": res, "media_note": "Call signaling started; media plays in the embedded x0x GUI."}
        if act == "list":
            return await self.client.request("GET", "/calls")
        if act == "show":
            return await self.client.request("GET", f"/calls/{a['call_id']}")
        if act in {"accept", "reject", "hangup"}:
            return await self.client.request("POST", f"/calls/{a['call_id']}/{act}")
        raise X0xClientError(f"Unsupported calls action: {act}")

    async def _handle_x0x_gui(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "url":
            base_url, _ = self.client.resolve_connection()
            return {"gui_url": f"{base_url}/gui"}
        if act == "show":
            return await self.client.request("POST", "/gui/show", json_body={"view": a["view"], **({"target_machine": a["target_machine"]} if "target_machine" in a else {})})
        raise X0xClientError(f"Unsupported GUI action: {act}")

    async def _handle_x0x_exec_and_forwards(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "exec_run":
            return await self.client.request("POST", "/exec/run", json_body={k: a[k] for k in ("agent_id", "argv", "timeout_ms", "cwd", "stdin_b64") if k in a})
        if act == "exec_cancel":
            return await self.client.request("POST", "/exec/cancel", json_body={"request_id": a["request_id"], **({"agent_id": a["agent_id"]} if "agent_id" in a else {})})
        if act == "exec_sessions":
            return await self.client.request("GET", "/exec/sessions")
        if act == "forward_add":
            return await self.client.request("POST", "/forwards", json_body={k: a[k] for k in ("local_addr", "peer_agent", "target_host", "target_port", "ephemeral") if k in a})
        if act == "forward_list":
            return await self.client.request("GET", "/forwards")
        if act == "forward_rm":
            return await self.client.request("DELETE", f"/forwards/{a['local_addr']}")
        if act == "streams":
            return await self.client.request("GET", "/streams")
        if act == "acl_connect_list":
            return await self.client.request("GET", "/acl/connect")
        if act == "acl_connect_add":
            return await self.client.request("POST", "/acl/connect", json_body=a.get("rule_json") or {})
        if act == "acl_connect_rm":
            return await self.client.request("DELETE", f"/acl/connect/{a['rule_id']}")
        if act == "acl_exec_list":
            return await self.client.request("GET", "/acl/exec")
        if act == "acl_exec_add":
            return await self.client.request("POST", "/acl/exec", json_body=a.get("rule_json") or {})
        if act == "acl_exec_rm":
            return await self.client.request("DELETE", f"/acl/exec/{a['rule_id']}")
        if act == "acl_reload":
            return await self.client.request("POST", "/acl/reload")
        raise X0xClientError(f"Unsupported exec/forward action: {act}")

    async def _handle_x0x_grants(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "list":
            return await self.client.request("GET", "/grants")
        if act == "issue":
            return await self.client.request("POST", "/grants", json_body={k: a[k] for k in ("grantee_user", "agents", "caps", "ttl_secs", "deliver_to") if k in a})
        if act == "revoke":
            return await self.client.request("DELETE", f"/grants/{a['grant_id']}")
        if act == "renew":
            return await self.client.request("POST", f"/grants/{a['grant_id']}/renew", json_body={k: a[k] for k in ("ttl_secs", "deliver_to") if k in a})
        if act == "received":
            return await self.client.request("GET", "/grants/received")
        if act == "data_keys":
            return await self.client.request("GET", f"/grants/data/{a['agent']}/{a['group']}/{a['store']}")
        if act == "data_get":
            return await self.client.request("GET", f"/grants/data/{a['agent']}/{a['group']}/{a['store']}/{a['key']}")
        if act == "data_put":
            return await self.client.request("PUT", f"/grants/data/{a['agent']}/{a['group']}/{a['store']}/{a['key']}", json_body={"value": a["value"]})
        if act == "data_rm":
            return await self.client.request("DELETE", f"/grants/data/{a['agent']}/{a['group']}/{a['store']}/{a['key']}")
        raise X0xClientError(f"Unsupported grants action: {act}")

    async def _handle_x0x_harness_and_riders(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "harness_list":
            return await self.client.request("GET", "/owner/harnesses")
        if act == "harness_enrol":
            fields = (
                "label",
                "sub_agent_id",
                "group_id",
                "bin",
                "bin_path",
                "cwd",
                "auto_wake",
                "allow_foreign_wake",
                "foreign_wake_profile",
                "wake_delay_secs",
                "max_wakes_per_hour",
                "max_wakes_per_day",
            )
            return await self.client.request("POST", "/owner/harnesses", json_body={k: a[k] for k in fields if k in a})
        if act == "harness_remove":
            return await self.client.request("DELETE", f"/owner/harnesses/{a['label']}")
        if act == "harness_foreign_wake":
            return await self.client.run_cli("--json", "harness", "foreign-wake", "--", a["label"], a["foreign_wake_profile"])
        if act == "harness_renew":
            cmd = ["--json", "harness", "renew"]
            if "ttl_days" in a:
                cmd.extend(["--ttl-days", str(a["ttl_days"])])
            cmd.extend(["--", a["label"]])
            return await self.client.run_cli(*cmd)
        if act == "harness_who":
            return await self.client.run_cli("--json", "harness", "who")
        if act == "harness_send":
            cmd = ["--json", "harness", "send", "--as", a["from_label"]]
            if a.get("group_id"):
                cmd.extend(["--group", a["group_id"]])
            msg = a["message"] if "message" in a else a.get("body", "")
            cmd.extend(["--", a["target"], msg])
            return await self.client.run_cli(*cmd)
        if act == "harness_setup":
            return await self.client.run_cli("--json", "harness", "setup", "--", a.get("target", "all"))
        if act == "riders_list":
            return await self.client.request("GET", "/owner/riders")
        if act == "riders_issue":
            return await self.client.request(
                "POST",
                "/owner/riders",
                json_body={k: a[k] for k in ("sub_agent_id", "delegation", "groups", "scopes", "label", "ttl_secs") if k in a},
            )
        if act == "riders_revoke":
            return await self.client.request("DELETE", f"/owner/riders/{a['token_id']}")
        if act == "riders_clear_vetoes":
            return await self.client.request("DELETE", f"/owner/riders/{a['token_id']}/vetoes")
        if act == "rider_who":
            return await self.client.request("GET", "/rider/directory")
        if act == "rider_inbox":
            return await self.client.request(
                "GET",
                "/rider/inbox",
                params={k: a[k] for k in ("after_id", "limit", "scope", "include_acked") if k in a},
            )
        if act == "rider_ack":
            return await self.client.request(
                "POST",
                "/rider/inbox/ack",
                json_body={k: a[k] for k in ("up_to_id", "msg_ids") if k in a},
            )
        if act == "rider_events":
            return await self.client.read_sse_events("/rider/events", params={"after_id": a.get("after_id")})
        if act == "rider_status":
            return await self.client.request("POST", "/rider/status", json_body={"state": a["state"]})
        if act == "rider_refresh":
            return await self.client.request(
                "POST",
                "/rider/refresh",
                json_body={k: a[k] for k in ("delegation", "groups", "scopes", "ttl_secs") if k in a},
            )
        if act == "rider_dm_send":
            daemon_id = a.get("daemon_agent_id") or a["agent_id"]
            target_sub = a.get("target_sub_agent_id") or a["sub_agent_id"]
            msg_body = a["body"] if "body" in a else a["payload"]
            return await self.client.request(
                "POST",
                "/rider/dm/send",
                json_body={"daemon_agent_id": daemon_id, "target_sub_agent_id": target_sub, "body": msg_body},
            )
        if act == "rider_veto":
            return await self.client.request(
                "POST",
                "/rider/veto",
                json_body={
                    "target_sub_agent_id": a["target_sub_agent_id"],
                    "family_id": a["family_id"],
                    "reason": a["reason"],
                },
            )
        if act == "ai_models_list":
            return await self.client.run_cli("--json", "ai", "models", "list")
        if act == "ai_models_pull":
            cmd = ["--json", "ai", "models", "pull"]
            if a.get("allow_licence"):
                cmd.append("--allow-licence")
            cmd.extend(["--", a["model_id"]])
            return await self.client.run_cli(*cmd, timeout=600.0)
        if act == "ai_models_rm":
            return await self.client.run_cli("--json", "ai", "models", "rm", "--", a["model_id"])
        if act == "ai_models_verify":
            cmd = ["--json", "ai", "models", "verify"]
            if a.get("model_id"):
                cmd.extend(["--", a["model_id"]])
            return await self.client.run_cli(*cmd)
        raise X0xClientError(f"Unsupported harness/ai action: {act}")

    async def _handle_x0x_websocket(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "sessions":
            return await self.client.request("GET", "/ws/sessions")
        base_url, _ = self.client.resolve_connection()
        ws_base = base_url.replace("http://", "ws://").replace("https://", "wss://")
        if act == "ws_info":
            return {"endpoint": "/ws", "url": f"{ws_base}/ws"}
        if act == "ws_direct_info":
            params: list[str] = []
            if "backfill" in a:
                params.append(f"backfill={a['backfill']}")
            if "include_protocol" in a:
                params.append(f"include_protocol={str(bool(a['include_protocol'])).lower()}")
            suffix = f"?{'&'.join(params)}" if params else ""
            return {"endpoint": "/ws/direct", "url": f"{ws_base}/ws/direct{suffix}"}
        if act == "protocol_spec":
            return {
                "endpoints": ["/ws", "/ws/direct", "/ws/sessions"],
                "inbound_commands": ["subscribe", "unsubscribe", "publish", "send_direct", "ping", "gui.block", "gui.visible"],
                "outbound_events": [
                    "connected", "message", "direct_message", "subscribed", "unsubscribed", "pong",
                    "live", "mention", "error", "call.incoming", "call.state",
                    "system.health_verdict", "system.upgrade_state", "system.report_received", "gui.show",
                ],
            }
        raise X0xClientError(f"Unsupported websocket action: {act}")

    async def _handle_x0x_ai_gateway(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "models":
            return await self.client.request("GET", "/v1/models")
        if act == "chat_completions":
            body = {k: a[k] for k in ("model", "messages", "temperature", "max_tokens", "stream") if k in a}
            return await self.client.request("POST", "/v1/chat/completions", json_body=body)
        if act == "messages":
            body = {k: a[k] for k in ("model", "messages", "max_tokens", "system", "temperature", "stream") if k in a}
            return await self.client.request("POST", "/v1/messages", json_body=body)
        if act == "embeddings":
            return await self.client.request("POST", "/v1/embeddings", json_body={"model": a["model"], "input": a["input"]})
        raise X0xClientError(f"Unsupported AI gateway action: {act}")

    async def _handle_x0x_mcp(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "mcp_server_start":
            return {
                "ok": True,
                "stdio": True,
                "command": ["x0x", "mcp", "--as", a["label"]],
                "note": "x0x mcp is a long-running stdio JSON-RPC server; configure this command in your MCP host.",
            }
        if act == "x0x_who":
            return await self.client.request("GET", "/rider/directory")
        if act == "x0x_send":
            gid = a.get("group_id")
            if gid:
                return await self.client.request("POST", f"/groups/{gid}/secure/send", json_body={"body": a["message"]})
            return await self.client.run_cli("--json", "harness", "send", "--as", a["label"], "--", a["target"], a["message"])
        if act == "x0x_dm_send":
            return await self.client.request(
                "POST",
                "/rider/dm/send",
                json_body={"daemon_agent_id": a["daemon_agent_id"], "target_sub_agent_id": a["target_sub_agent_id"], "body": a["message"]},
            )
        if act == "x0x_inbox":
            return await self.client.request("GET", "/rider/inbox", params={k: a[k] for k in ("limit",) if k in a})
        if act == "x0x_ack":
            return await self.client.request("POST", "/rider/inbox/ack", json_body={k: a[k] for k in ("up_to_id", "msg_ids") if k in a})
        if act == "x0x_veto":
            return await self.client.request(
                "POST",
                "/rider/veto",
                json_body={"target_sub_agent_id": a["target_sub_agent_id"], "family_id": a["family_id"], "reason": a["reason"]},
            )
        raise X0xClientError(f"Unsupported MCP action: {act}")

    async def _handle_x0x_upgrade_and_autostart(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "upgrade_status":
            return await self.client.request("GET", "/upgrade")
        if act == "upgrade_apply":
            return await self.client.request("POST", "/upgrade/apply", json_body={"now": bool(a.get("now", False))})
        if act == "upgrade_announce":
            return await self.client.request(
                "POST",
                "/upgrade/announce",
                json_body={k: a[k] for k in ("manifest_file", "signature_file") if k in a},
            )
        if act == "upgrade_clear_hold":
            return await self.client.request("POST", "/upgrade/clear-hold", json_body={"version": a.get("version")})
        if act == "autostart_configure":
            cmd = ["autostart"]
            for flag in ("remove", "repair", "launcher", "dry_run"):
                if a.get(flag):
                    cmd.append(f"--{flag.replace('_', '-')}")
            return await self.client.run_cli(*cmd)
        if act == "autostart_status":
            return await self.client.run_cli("autostart", "--help")
        raise X0xClientError(f"Unsupported upgrade/autostart action: {act}")

    async def _handle_x0x_config(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        filename = a.get("file", "config.toml")
        if act == "get_fae_config":
            return self.cfg.model_dump()
        if act == "set_fae_config":
            path = self.client.update_toml_key("fae.toml", None, a["key"], a["value"])
            return {"updated": str(path), "key": a["key"], "value": a["value"]}
        if act == "list_sections":
            data = self.client.read_toml_config(filename)
            return {"file": filename, "sections": sorted(data.keys())}
        if act == "get_section":
            data = self.client.read_toml_config(filename)
            sec = a.get("section")
            if not sec or sec == "top_level":
                return {k: v for k, v in data.items() if not isinstance(v, dict)}
            return data.get(sec.strip("[]"), {})
        if act == "set_key":
            path = self.client.update_toml_key(filename, a.get("section"), a["key"], a["value"])
            return {"updated": str(path), "section": a.get("section"), "key": a["key"], "value": a["value"]}
        if act == "validate":
            data = self.client.read_toml_config(filename)
            return {"file": filename, "valid": True, "keys_count": len(data)}
        raise X0xClientError(f"Unsupported config action: {act}")

    async def _handle_fae_diary(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        sid = await self._ensure_diary_store()

        def _decode_store_value(raw_val: Any) -> dict[str, Any] | None:
            if isinstance(raw_val, dict):
                return raw_val
            if not isinstance(raw_val, str):
                return None
            for candidate in (raw_val,):
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass
                try:
                    decoded = base64.b64decode(candidate, validate=True).decode("utf-8")
                    return json.loads(decoded)
                except Exception:
                    return None
            return None

        if act == "add_event":
            eid = a.get("event_id") or f"evt_{uuid.uuid4().hex[:8]}"
            payload = {
                "event_id": eid,
                "title": a["title"],
                "start_iso": a["start_iso"],
                "end_iso": a.get("end_iso", a["start_iso"]),
                "notes": a.get("notes", ""),
                "participants": a.get("participants", []),
                "status": "scheduled",
            }
            val_b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
            await self.client.request(
                "PUT",
                f"/stores/{sid}/{eid}",
                json_body={"value": val_b64, "content_type": "application/json"},
            )
            return {"store_id": sid, "event": payload}
        if act in {"list_events", "check_availability"}:
            keys_resp = await self.client.request("GET", f"/stores/{sid}/keys")
            keys = keys_resp if isinstance(keys_resp, list) else keys_resp.get("keys", [])
            events: list[dict[str, Any]] = []
            date_filter = a.get("date_filter") or a.get("start_iso", "")[:10]
            for k in keys:
                key_name = k.get("key") if isinstance(k, dict) else str(k)
                if not key_name.startswith("evt_"):
                    continue
                item = await self.client.request("GET", f"/stores/{sid}/{key_name}")
                raw_val = item.get("value", item) if isinstance(item, dict) else item
                ev = _decode_store_value(raw_val)
                if isinstance(ev, dict) and ev.get("status") != "cancelled":
                    if not date_filter or str(ev.get("start_iso", "")).startswith(date_filter):
                        events.append(ev)
            if act == "check_availability":
                return {"store_id": sid, "date_filter": date_filter, "busy_count": len(events), "events": events}
            return {"store_id": sid, "events": events}
        if act == "update_event":
            eid = a["event_id"]
            item = await self.client.request("GET", f"/stores/{sid}/{eid}")
            raw_val = item.get("value", "{}") if isinstance(item, dict) else "{}"
            ev = _decode_store_value(raw_val) or {}
            for field in ("title", "start_iso", "end_iso", "notes", "participants"):
                if field in a:
                    ev[field] = a[field]
            val_b64 = base64.b64encode(json.dumps(ev).encode("utf-8")).decode("ascii")
            await self.client.request("PUT", f"/stores/{sid}/{eid}", json_body={"value": val_b64, "content_type": "application/json"})
            return {"store_id": sid, "event": ev}
        if act == "cancel_event":
            eid = a["event_id"]
            await self.client.request("DELETE", f"/stores/{sid}/{eid}")
            return {"store_id": sid, "cancelled": eid}
        if act == "share_with_circle":
            return await self.circle.broadcast(f"Shared Fae diary store {sid}: {a.get('title', 'schedule update')}", group_id=a.get("group_id"))
        raise X0xClientError(f"Unsupported diary action: {act}")

    async def _handle_fae_circle(self, a: dict[str, Any]) -> Any:
        act = a["action"]
        if act == "circle_status":
            return await self.circle.circle_status(a.get("group_id"))
        if act == "circle_broadcast":
            return await self.circle.broadcast(a["message"], group_id=a.get("group_id"))
        if act == "delegate_task":
            return await self.circle.delegate_task(a["task_title"], peer_name=a.get("peer_name"), group_id=a.get("group_id"))
        if act == "coordinate_meeting":
            diary_res = await self._handle_fae_diary({
                "action": "add_event",
                "title": a.get("task_title", "Fae Circle Sync"),
                "start_iso": a["start_iso"],
                "participants": [a["peer_name"]] if a.get("peer_name") else [],
            })
            bcast = await self.circle.broadcast(
                f"Meeting scheduled at {a['start_iso']} (video={bool(a.get('video', True))}): {a.get('message', '')}",
                group_id=a.get("group_id"),
            )
            return {"diary": diary_res, "circle_notice": bcast}
        if act == "sync_diary":
            return await self.circle.broadcast("Requesting Fae diary CRDT sync.", group_id=a.get("group_id"))
        raise X0xClientError(f"Unsupported Fae circle action: {act}")

    async def _handle_x0x_api_request(self, a: dict[str, Any]) -> Any:
        return await self.client.request(
            a["method"],
            a["path"],
            params=a.get("query"),
            json_body=a.get("body"),
        )
