"""'the Fae' — cooperative multi-node circle over x0x Named Groups, DMs, Presence, and Tasks."""

from __future__ import annotations

import json
import time
from typing import Any

from bridge.config import FaeConfig
from bridge.x0x_client import X0xClient, X0xClientError


class FaeCircle:
    """Links this node's Fae with peer Fae across the x0x gossip network."""

    def __init__(self, client: X0xClient, cfg: FaeConfig) -> None:
        self.client = client
        self.cfg = cfg

    async def ensure_circle_group(self, group_id: str | None = None) -> str:
        target = group_id or self.cfg.circle_group_id
        if target:
            return target
        groups_resp = await self.client.request("GET", "/groups")
        groups = groups_resp if isinstance(groups_resp, list) else groups_resp.get("groups", [])
        for g in groups:
            if isinstance(g, dict) and g.get("name") == self.cfg.circle_group_name:
                gid = g.get("group_id") or g.get("id")
                if gid:
                    self.cfg.circle_group_id = gid
                    return str(gid)
        created = await self.client.request(
            "POST",
            "/groups",
            json_body={
                "name": self.cfg.circle_group_name,
                "description": "the Fae — cooperative circle of x0x-Fae voice helpers",
                "preset": "private_secure",
            },
        )
        gid = created.get("group_id") or created.get("id") or ""
        if gid:
            self.cfg.circle_group_id = str(gid)
        return str(gid)

    async def circle_status(self, group_id: str | None = None) -> dict[str, Any]:
        agent = await self.client.request("GET", "/agent")
        presence = await self.client.request("GET", "/presence/online")
        online_ids = presence if isinstance(presence, list) else presence.get("agents", [])
        gid = group_id or self.cfg.circle_group_id
        members: list[Any] = []
        if gid:
            try:
                mem_resp = await self.client.request("GET", f"/groups/{gid}/members")
                members = mem_resp if isinstance(mem_resp, list) else mem_resp.get("members", [])
            except X0xClientError:
                members = []
        return {
            "self_agent_id": agent.get("agent_id"),
            "circle_group_id": gid,
            "circle_group_name": self.cfg.circle_group_name,
            "online_peers_count": len(online_ids),
            "circle_members": members,
        }

    async def broadcast(self, message: str, group_id: str | None = None) -> dict[str, Any]:
        gid = await self.ensure_circle_group(group_id)
        envelope = json.dumps({
            "kind": "fae.circle.notice",
            "ts": int(time.time()),
            "message": message,
        })
        if gid:
            res = await self.client.request("POST", f"/groups/{gid}/send", json_body={"body": envelope})
            return {"channel": "named_group", "group_id": gid, "result": res}
        res = await self.client.request("POST", "/publish", json_body={"topic": self.cfg.circle_topic, "payload": envelope})
        return {"channel": "pubsub", "topic": self.cfg.circle_topic, "result": res}

    async def delegate_task(
        self,
        title: str,
        peer_name: str | None = None,
        group_id: str | None = None,
    ) -> dict[str, Any]:
        lists_resp = await self.client.request("GET", "/task-lists")
        lists = lists_resp if isinstance(lists_resp, list) else lists_resp.get("task_lists", [])
        list_id = None
        for tl in lists:
            if isinstance(tl, dict) and tl.get("name") == "the-fae-tasks":
                list_id = tl.get("id") or tl.get("list_id")
                break
        if not list_id:
            created = await self.client.request(
                "POST",
                "/task-lists",
                json_body={"name": "the-fae-tasks", "topic": "fae.tasks.v1"},
            )
            list_id = created.get("id") or created.get("list_id")
        added = await self.client.request(
            "POST",
            f"/task-lists/{list_id}/tasks",
            json_body={"title": title, "description": f"Delegated within the Fae to {peer_name or 'circle'}"},
        )
        notice = f"Task queued for {peer_name or 'the Fae'}: {title}"
        await self.broadcast(notice, group_id=group_id)
        return {"list_id": list_id, "task": added, "assigned_to": peer_name or "circle"}
