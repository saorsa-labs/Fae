"""Tests for <tool_call> interception, Fae Diary CRDT KV ops, Fae Circle, and destructive guards."""

from __future__ import annotations

import json
from typing import Any

import pytest

from bridge.config import FaeConfig
from bridge.omni_engine import OmniEngine
from bridge.tool_executor import X0xToolExecutor, extract_tool_calls, strip_tool_calls


class FakeX0xClient:
    def __init__(self) -> None:
        self.cfg = FaeConfig(backend="mock")
        self.calls: list[tuple[str, str, Any]] = []
        self.kv: dict[str, dict[str, str]] = {}
        self.stores: list[dict[str, Any]] = []
        self.groups: list[dict[str, Any]] = []
        self.task_lists: list[dict[str, Any]] = []
        self.toml_updates: list[tuple[str, str | None, str, Any]] = []

    def resolve_connection(self) -> tuple[str, str | None]:
        return ("http://127.0.0.1:12700", "test-token")

    async def request(self, method: str, path: str, *, params=None, json_body=None) -> Any:
        self.calls.append((method, path, json_body))
        if method == "GET" and path == "/health":
            return {"status": "ok", "version": "0.62.1"}
        if method == "GET" and path == "/agent":
            return {"agent_id": "aa" * 32}
        if method == "GET" and path == "/presence/online":
            return {"agents": ["bb" * 32]}
        if method == "GET" and path == "/stores":
            return {"stores": self.stores}
        if method == "POST" and path == "/stores":
            sid = "store_fae_diary_1"
            self.stores.append({"id": sid, **json_body})
            self.kv[sid] = {}
            return {"id": sid}
        if method == "PUT" and path.startswith("/stores/"):
            _, _, sid, key = path.split("/", 3)
            self.kv.setdefault(sid, {})[key] = json_body["value"]
            return {"ok": True}
        if method == "GET" and path.endswith("/keys") and path.startswith("/stores/"):
            sid = path.split("/")[2]
            return {"keys": list(self.kv.get(sid, {}).keys())}
        if method == "GET" and path.startswith("/stores/"):
            _, _, sid, key = path.split("/", 3)
            return {"value": self.kv[sid][key]}
        if method == "GET" and path == "/groups":
            return {"groups": self.groups}
        if method == "POST" and path == "/groups":
            gid = "grp_the_fae_1"
            self.groups.append({"group_id": gid, **json_body})
            return {"group_id": gid}
        if method == "POST" and path.endswith("/send") and path.startswith("/groups/"):
            return {"sent": True}
        if method == "GET" and path == "/task-lists":
            return {"task_lists": self.task_lists}
        if method == "POST" and path == "/task-lists":
            lid = "tl_fae_1"
            self.task_lists.append({"id": lid, **json_body})
            return {"id": lid}
        if method == "POST" and path.endswith("/tasks"):
            return {"task_id": "t_1", **json_body}
        if method == "POST" and path == "/calls":
            return {"call_id": "call_123", "state": "ringing", **json_body}
        return {"ok": True}

    async def run_cli(self, *args: str, timeout: float = 30.0) -> dict[str, Any]:
        return {"ok": True, "args": list(args)}

    def read_toml_config(self, filename: str = "config.toml") -> dict[str, Any]:
        return {"network": {"auto_migrate": True}, "plugins": {"fae": {"enabled": True}}}

    def update_toml_key(self, filename: str, section: str | None, key: str, value: Any):
        self.toml_updates.append((filename, section, key, value))
        return f"/tmp/{filename}"


def test_extract_and_strip_tool_calls_before_talker():
    raw = '<think>need diary</think>\n<tool_call>\n{"name": "fae_diary", "arguments": {"action": "list_events"}}\n</tool_call>\nChecking now.'
    calls = extract_tool_calls(raw)
    assert len(calls) == 1
    assert calls[0]["name"] == "fae_diary"
    assert calls[0]["arguments"] == {"action": "list_events"}
    assert strip_tool_calls(raw) == "Checking now."


@pytest.mark.asyncio
async def test_fae_diary_and_circle_end_to_end_on_fake_client():
    client = FakeX0xClient()
    ex = X0xToolExecutor(client)  # type: ignore[arg-type]

    add_res = await ex.execute("fae_diary", {"action": "add_event", "title": "Design sync", "start_iso": "2026-12-14T14:00:00Z"})
    assert add_res["event"]["title"] == "Design sync"

    list_res = await ex.execute("fae_diary", {"action": "list_events", "date_filter": "2026-12-14"})
    assert len(list_res["events"]) == 1

    circle_res = await ex.execute("fae_circle", {"action": "delegate_task", "task_title": "Check relays", "peer_name": "Studio Fae"})
    assert circle_res["list_id"] == "tl_fae_1"


@pytest.mark.asyncio
async def test_destructive_action_requires_confirmation():
    client = FakeX0xClient()
    ex = X0xToolExecutor(client)  # type: ignore[arg-type]

    blocked = await ex.execute("x0x_history", {"action": "purge", "scope": "all"}, confirmed=False)
    assert blocked["confirmation_required"] is True

    allowed = await ex.execute("x0x_history", {"action": "purge", "scope": "all"}, confirmed=True)
    assert allowed["ok"] is True


@pytest.mark.asyncio
async def test_mock_omni_engine_honest_wallet_answer():
    client = FakeX0xClient()
    ex = X0xToolExecutor(client)  # type: ignore[arg-type]
    eng = OmniEngine(client.cfg, ex)
    res = await eng.process_audio_turn(b"", hint_text="Check my x0x wallet balance")
    assert res.tool_calls == []
    assert "does not have a native wallet" in res.spoken_text
