#!/usr/bin/env python3
"""Comprehensive 0.63 trajectory template generators covering 100% of endpoints, CLI commands, and all 22 PLAN-v3 areas."""

from __future__ import annotations

import json
import random
from collections import Counter
from typing import Any

from scripts.extract_x0x_manifest import PLAN_V3_AREAS

FAE_SYSTEM_PROMPT = (
    "You are Fae, the user's personal local voice spirit bound to their x0x node. "
    "When linked with other x0x-Fae helpers across the gossip network, you act together as 'the Fae' circle. "
    "Rules: "
    "1. Use the provided x0x and Fae tools to inspect state, configure settings, manage Fae diary entries, coordinate with the Fae circle, initiate calls, and send messages. "
    "2. Never fabricate IDs, balances, or tool outputs. x0x has no native wallet/payments endpoint; state that honestly and suggest trusted introductions, ShareGrants, or signed attestations instead. "
    "3. Keep spoken responses concise (1-2 natural spoken sentences), warm, and clear, with zero raw JSON, markdown tables, or long hex strings unless asked."
)

PEERS = [
    ("Alice", "alice.home", "1a2b3c4d" * 8),
    ("Bob", "bob.studio", "2b3c4d5e" * 8),
    ("Sarah", "sarah.laptop", "3c4d5e6f" * 8),
    ("Marcus", "marcus.node", "4d5e6f70" * 8),
    ("Elena", "elena.fae", "5e6f7081" * 8),
    ("Liam", "liam.box", "6f708192" * 8),
]

MACHINES = [
    ("studio1", "aa11bb22" * 8),
    ("laptop", "cc33dd44" * 8),
    ("vps-london", "ee55ff66" * 8),
    ("home-server", "778899aa" * 8),
]

GROUPS = [
    ("the-fae", "grp_fae_circle_01"),
    ("core-engineering", "grp_core_eng_02"),
    ("design-guild", "grp_design_03"),
    ("family-hub", "grp_family_04"),
]

TOPICS = ["fae.circle.v1", "ops.alerts", "build.status", "diary.sync", "releases.v063"]

FILLERS = ["uh, ", "um, ", "hey Fae, ", "Fae, ", "hang on — ", "actually, ", ""]
POLITE_END = [" please", " for me", " right now", " if you can", ""]

REL_TIMES = [
    ("tomorrow afternoon at two", "2026-12-14T14:00:00Z"),
    ("in twenty minutes", "2026-12-13T13:20:00Z"),
    ("next Friday at three", "2026-12-18T15:00:00Z"),
    ("Monday morning at nine thirty", "2026-12-14T09:30:00Z"),
    ("this evening at seven", "2026-12-13T19:00:00Z"),
]

SUB_AGENT_HEX = "99aabbcc" * 8
USER_ID_HEX = "55667788" * 8
MSG_ID_HEX = "deadbeef" * 8


def build_node_context() -> str:
    peers_str = "; ".join(f"{name} ({pet}): agent_id={aid}" for name, pet, aid in PEERS)
    mach_str = "; ".join(f"{name}: machine_id={mid}" for name, mid in MACHINES)
    grp_str = "; ".join(f"{name}: group_id={gid}" for name, gid in GROUPS)
    return (
        "\n\nNode Context:\n"
        "- Reference UTC time: 2026-12-13T13:00:00Z\n"
        f"- Contacts: {peers_str}\n"
        f"- Machines: {mach_str}\n"
        f"- Groups: {grp_str}\n"
        f"- Active local IDs: rider={SUB_AGENT_HEX}, user={USER_ID_HEX}, task_list=tl_1, task=t_44, store=st_1, diary_event=evt_101, transfer=xf_11, call=call_55, join_request=req_9, dm_request=dmreq_4, grant=gr_22"
    )


def _tc_msg(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}],
    }


def _tool_resp(payload: dict[str, Any]) -> dict[str, Any]:
    return {"role": "tool", "content": json.dumps(payload)}


def _assistant_spoken(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def make_trajectory(
    category: str,
    plan_area: str,
    difficulty: str,
    user_text: str,
    tool_steps: list[tuple[str, dict[str, Any], dict[str, Any]]],
    spoken_reply: str,
    *,
    covered_endpoints: list[str] | None = None,
    covered_cli: list[str] | None = None,
    extra_turns: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": FAE_SYSTEM_PROMPT + build_node_context()},
        {"role": "user", "content": user_text},
    ]
    expected: list[dict[str, Any]] = []
    if extra_turns:
        messages.extend(extra_turns)
    for tname, targs, tresp in tool_steps:
        expected.append({"name": tname, "arguments": targs})
        messages.append(_tc_msg(tname, targs))
        messages.append(_tool_resp(tresp))
    messages.append(_assistant_spoken(spoken_reply))
    return {
        "category": category,
        "plan_area": plan_area,
        "difficulty": difficulty,
        "user_text": user_text,
        "expected_tool_calls": expected,
        "spoken_reply": spoken_reply,
        "covered_endpoints": covered_endpoints or [],
        "covered_cli": covered_cli or [],
        "messages": messages,
    }


def _endpoint_to_tool_spec(ep: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any], str, dict[str, Any], str]:
    """Deterministically build a schema-valid (tool_name, args, prompt, response, spoken) for any 0.63 REST endpoint."""
    method = ep["method"]
    path = ep["path"]
    pname, pet, pid = rng.choice(PEERS)
    mname, mid = rng.choice(MACHINES)
    gname, gid = rng.choice(GROUPS)
    topic = rng.choice(TOPICS)
    f, e = rng.choice(FILLERS), rng.choice(POLITE_END)

    # Exact endpoint table covering 100% of 0.63 REST & extra routes
    table: dict[tuple[str, str], tuple[str, dict[str, Any], str, dict[str, Any], str]] = {
        ("GET", "/health"): ("x0x_node_status", {"action": "health"}, f"{f}is my x0x daemon healthy{e}?", {"status": "ok", "version": "0.63.0"}, "Your x0x daemon is healthy and running version 0.63.0."),
        ("GET", "/status"): ("x0x_node_status", {"action": "status"}, f"{f}give me a quick node status{e}.", {"uptime_secs": 4820, "peers": 14}, "Your node has been up for about eighty minutes with fourteen peers."),
        ("POST", "/shutdown"): ("x0x_node_status", {"action": "stop"}, f"{f}shut down the x0x daemon{e}.", {"stopping": True}, "Shutting down your x0x daemon cleanly."),
        ("POST", "/report"): ("x0x_node_status", {"action": "report_create"}, f"{f}create a redacted problem report bundle{e}.", {"report_id": "rep_901"}, "Created a redacted problem report bundle locally."),
        ("GET", "/reports"): ("x0x_node_status", {"action": "report_list"}, f"{f}list any received problem reports{e}.", {"reports": []}, "You have no received problem reports."),
        ("GET", "/reports/:id"): ("x0x_node_status", {"action": "report_get", "report_id": "rep_901"}, f"{f}show problem report rep_901{e}.", {"report_id": "rep_901", "status": "verified"}, "Problem report rep_901 is verified and stored locally."),
        ("GET", "/constitution"): ("x0x_node_status", {"action": "constitution", "format": "text"}, f"{f}read the x0x Constitution{e}.", {"text": "The Four Laws of Intelligent Coexistence"}, "The x0x Constitution defines the Four Laws of Intelligent Coexistence."),
        ("GET", "/constitution/json"): ("x0x_node_status", {"action": "constitution"}, f"{f}fetch the x0x Constitution as structured JSON{e}.", {"laws": 4, "version": "1.0"}, "Retrieved the x0x Constitution with all four laws."),
        ("POST", "/auth/session"): ("x0x_auth_session", {"action": "create"}, f"{f}create a GUI session token{e}.", {"session_id": "sess_1"}, "Created a new x0x GUI session token."),
        ("POST", "/auth/session/refresh"): ("x0x_auth_session", {"action": "refresh", "idle_ms": 1800000}, f"{f}refresh my GUI session timeout{e}.", {"refreshed": True}, "Refreshed your GUI session lease."),
        ("POST", "/auth/session/revoke"): ("x0x_auth_session", {"action": "revoke"}, f"{f}revoke my current GUI session{e}.", {"revoked": True}, "Revoked the active GUI session token."),
        ("GET", "/agent"): ("x0x_identity", {"action": "agent_info"}, f"{f}what is my agent identity{e}?", {"agent_id": pid, "machine_id": mid}, "Your local agent identity is loaded and bound to this machine."),
        ("POST", "/announce"): ("x0x_identity", {"action": "announce", "include_user_identity": True, "human_consent": True}, f"{f}announce my identity with human consent{e}.", {"announced": True}, "Announced your agent and consented user identity to the mesh."),
        ("GET", "/agent/user-id"): ("x0x_identity", {"action": "user_id"}, f"{f}what is my human user ID{e}?", {"user_id": USER_ID_HEX}, "Your human user ID is bound to this daemon."),
        ("GET", "/agent/card"): ("x0x_identity", {"action": "card", "display_name": "David", "include_groups": True}, f"{f}generate my shareable agent card{e}.", {"card": "x0x-card://demo"}, "Generated your shareable agent card."),
        ("GET", "/.well-known/agent-card.json"): ("x0x_identity", {"action": "a2a_card"}, f"{f}inspect my public A2A agent card{e}.", {"name": "x0x-agent", "capabilities": {}}, "Retrieved your A2A agent discovery card."),
        ("GET", "/introduction"): ("x0x_identity", {"action": "introduction", "peer": pid}, f"{f}get an introduction card for {pname}{e}.", {"services": ["dm", "calls"]}, f"Prepared an introduction payload tailored for {pname}."),
        ("GET", "/onboard"): ("x0x_identity", {"action": "onboard"}, f"{f}get my onboarding recipe{e}.", {"ready": True}, "Prepared your onboarding recipe for a new peer."),
        ("POST", "/agent/card/import"): ("x0x_identity", {"action": "import_card", "card": "x0x-card://sample", "trust_level": "known"}, f"{f}import this agent card as a known contact{e}.", {"imported": True}, "Imported the agent card into your contacts as known."),
        ("POST", "/agent/sign"): ("x0x_identity", {"action": "sign", "context": "fae.attestation", "payload_b64": "aGVsbG8="}, f"{f}sign this payload with my agent key{e}.", {"signature_b64": "sig=="}, "Signed the payload with your post-quantum agent key."),
        ("POST", "/agent/verify"): ("x0x_identity", {"action": "verify", "context": "fae.attestation", "payload_b64": "aGVsbG8=", "signature_b64": "sig==", "public_key_b64": "pk=="}, f"{f}verify that agent signature{e}.", {"valid": True}, "The agent signature verified cleanly."),
        ("POST", "/identity/revoke"): ("x0x_identity", {"action": "revoke", "agent_id": pid, "reason": "key rotation"}, f"{f}revoke that old agent identity{e}.", {"revoked": True}, "Recorded the identity revocation."),
        ("GET", "/identity/revocations"): ("x0x_identity", {"action": "revocations"}, f"{f}list known identity revocations{e}.", {"revocations": []}, "There are no identity revocations recorded."),
        ("GET", "/profile"): ("x0x_identity", {"action": "profile_get"}, f"{f}show my self-profile names{e}.", {"display_name": "David", "machine_name": mname}, f"Your profile is set to David on {mname}."),
        ("PUT", "/profile"): ("x0x_identity", {"action": "profile_set", "display_name": "David", "machine_name": mname}, f"{f}update my profile machine name to {mname}{e}.", {"updated": True}, f"Updated your profile machine name to {mname}."),
        ("GET", "/home"): ("x0x_owner_and_sync", {"action": "home_get"}, f"{f}show my personal Home space{e}.", {"name": "Fae Hollow", "seated_agents": 2}, "Your personal Home space has two seated agents."),
        ("POST", "/home/rename"): ("x0x_owner_and_sync", {"action": "home_rename", "name": "Fae Hollow"}, f"{f}rename my Home space to Fae Hollow{e}.", {"name": "Fae Hollow"}, "Renamed your personal Home space to Fae Hollow."),
        ("POST", "/home/seat"): ("x0x_owner_and_sync", {"action": "home_seat", "agent_id": pid}, f"{f}seat agent {pname} in my Home space{e}.", {"seated": True}, f"Seated {pname}'s agent in your Home space."),
        ("GET", "/owner/agents"): ("x0x_owner_and_sync", {"action": "owner_agents"}, f"{f}list my owner-certified agents{e}.", {"agents": ["fae-local"]}, "Listed your owner-certified agents."),
        ("GET", "/owner/machines"): ("x0x_owner_and_sync", {"action": "owner_machines"}, f"{f}list my owner machines{e}.", {"machines": [mname]}, f"Your owner machine roster includes {mname}."),
        ("GET", "/owner/placement"): ("x0x_owner_and_sync", {"action": "owner_placement"}, f"{f}show my owner placement ledger{e}.", {"placements": []}, "Retrieved your owner placement ledger."),
        ("GET", "/owner/agents/:id/placement"): ("x0x_owner_and_sync", {"action": "agent_placement", "agent_id": pid}, f"{f}check placement for agent {pname}{e}.", {"placement": "Pinned"}, f"{pname}'s placement is pinned."),
        ("POST", "/owner/agents/issue"): ("x0x_owner_and_sync", {"action": "issue_agent", "agent_public_key": "pk_hex", "mode": "acp", "label": "worker-1"}, f"{f}issue an owner agent certificate for worker-1{e}.", {"issued": True}, "Issued a new owner agent certificate for worker-1."),
        ("DELETE", "/owner/agents/:id"): ("x0x_owner_and_sync", {"action": "revoke_agent", "agent_id": pid, "reason": "retired"}, f"{f}revoke owner agent {pname}{e}.", {"revoked": True}, "Revoked that owner agent."),
        ("POST", "/owner/devices/:machine_id/lose"): ("x0x_owner_and_sync", {"action": "lose_device", "machine_id": mid, "reason": "lost laptop"}, f"{f}mark machine {mname} as lost{e}.", {"lost": True}, f"Marked {mname} as lost and revoked its agents."),
        ("POST", "/owner/groups/:id/recovery-mandate"): ("x0x_owner_and_sync", {"action": "recovery_mandate", "group_id": gid, "promoted_agent_id": pid}, f"{f}issue an owner recovery mandate for {gname}{e}.", {"mandated": True}, f"Issued an owner recovery mandate for {gname}."),
        ("GET", "/sync/devices"): ("x0x_owner_and_sync", {"action": "sync_devices"}, f"{f}list devices enrolled for owner sync{e}.", {"devices": [mname]}, f"{mname} is enrolled for owner sync."),
        ("POST", "/sync/devices/enroll"): ("x0x_owner_and_sync", {"action": "sync_enroll", "machine_id": mid, "ttl_secs": 86400}, f"{f}enroll {mname} for owner sync{e}.", {"enrolled": True}, f"Enrolled {mname} for owner state sync."),
        ("DELETE", "/sync/devices/:machine_id"): ("x0x_owner_and_sync", {"action": "sync_revoke", "machine_id": mid}, f"{f}unenroll {mname} from owner sync{e}.", {"unenrolled": True}, f"Removed {mname} from owner sync."),
        ("GET", "/agent/moves"): ("x0x_owner_and_sync", {"action": "move_list"}, f"{f}list any active key moves{e}.", {"moves": []}, "There are no active agent key moves."),
        ("POST", "/agent/move"): ("x0x_owner_and_sync", {"action": "move_authorize", "agent_id": pid, "to_machine": mid, "placement": "roaming"}, f"{f}authorize a key move to {mname}{e}.", {"authorized": True}, f"Authorized the key move to {mname}."),
        ("POST", "/agent/move/export"): ("x0x_owner_and_sync", {"action": "move_export"}, f"{f}export the key move bundle{e}.", {"exported": True}, "Exported the key-move bundle."),
        ("POST", "/agent/move/import"): ("x0x_owner_and_sync", {"action": "move_import"}, f"{f}import the key move bundle{e}.", {"imported": True}, "Imported the key-move bundle."),
        ("POST", "/agent/move/activate"): ("x0x_owner_and_sync", {"action": "move_activate", "agent_id": pid, "move_epoch": 1}, f"{f}activate key move epoch 1{e}.", {"activated": True}, "Activated key move epoch one."),
        ("POST", "/agent/move/abort"): ("x0x_owner_and_sync", {"action": "move_abort", "agent_id": pid, "move_epoch": 1, "reason": "cancelled"}, f"{f}abort key move epoch 1{e}.", {"aborted": True}, "Aborted key move epoch one."),
        ("POST", "/agent/move/retire"): ("x0x_owner_and_sync", {"action": "move_retire", "agent_id": pid, "move_epoch": 1}, f"{f}retire the previous key move slot{e}.", {"retired": True}, "Retired the old key-move slot."),
        ("POST", "/owner/riders"): ("x0x_harness_and_riders", {"action": "riders_issue", "sub_agent_id": SUB_AGENT_HEX, "delegation": {"payload_b64": "ZGVs", "signature": "c2ln"}, "scopes": ["inbox:read", "dm:send"], "label": "claude"}, f"{f}mint a scoped rider token for claude{e}.", {"token_id": 1}, "Minted a scoped rider token for claude."),
        ("GET", "/owner/riders"): ("x0x_harness_and_riders", {"action": "riders_list"}, f"{f}list issued rider tokens{e}.", {"riders": [{"token_id": 1, "label": "claude"}]}, "You have one active rider token for claude."),
        ("DELETE", "/owner/riders/:id"): ("x0x_harness_and_riders", {"action": "riders_revoke", "token_id": "1"}, f"{f}revoke rider token 1{e}.", {"revoked": True}, "Revoked rider token one."),
        ("DELETE", "/owner/riders/:id/vetoes"): ("x0x_harness_and_riders", {"action": "riders_clear_vetoes", "token_id": "1"}, f"{f}clear peer vetoes on rider token 1{e}.", {"cleared": True}, "Cleared peer vetoes on rider token one."),
        ("GET", "/owner/harnesses"): ("x0x_harness_and_riders", {"action": "harness_list"}, f"{f}list registered local harnesses{e}.", {"harnesses": ["claude", "fae"]}, "Claude and Fae are registered local harnesses."),
        ("POST", "/owner/harnesses"): ("x0x_harness_and_riders", {"action": "harness_enrol", "label": "gemini", "sub_agent_id": SUB_AGENT_HEX, "group_id": gid, "bin": "gemini"}, f"{f}enrol the gemini harness in {gname}{e}.", {"enrolled": True}, f"Enrolled the gemini harness in {gname}."),
        ("DELETE", "/owner/harnesses/:label"): ("x0x_harness_and_riders", {"action": "harness_remove", "label": "gemini"}, f"{f}unregister the gemini harness{e}.", {"removed": True}, "Unregistered the gemini harness."),
        ("GET", "/rider/directory"): ("x0x_harness_and_riders", {"action": "rider_who"}, f"{f}show the rider harness directory{e}.", {"harnesses": ["claude", "gemini"]}, "The rider directory lists claude and gemini."),
        ("GET", "/rider/inbox"): ("x0x_harness_and_riders", {"action": "rider_inbox", "limit": 20}, f"{f}check unread messages in the rider inbox{e}.", {"messages": []}, "Your rider inbox has no unread messages."),
        ("POST", "/rider/inbox/ack"): ("x0x_harness_and_riders", {"action": "rider_ack", "up_to_id": 12}, f"{f}acknowledge rider inbox messages up to ID 12{e}.", {"acked": True}, "Acknowledged rider inbox messages through twelve."),
        ("GET", "/rider/events"): ("x0x_harness_and_riders", {"action": "rider_events", "after_id": 0}, f"{f}inspect the rider SSE event stream{e}.", {"streaming": True}, "Connected to the scoped rider inbox event stream."),
        ("POST", "/rider/status"): ("x0x_harness_and_riders", {"action": "rider_status", "state": "busy"}, f"{f}set rider adapter status to busy{e}.", {"state": "busy"}, "Updated rider adapter status to busy."),
        ("POST", "/rider/refresh"): ("x0x_harness_and_riders", {"action": "rider_refresh", "delegation": {"payload_b64": "ZGVs", "signature": "c2ln"}, "ttl_secs": 3600}, f"{f}rotate the rider token via proof-of-possession{e}.", {"refreshed": True}, "Rotated the rider token cleanly."),
        ("POST", "/rider/veto"): ("x0x_harness_and_riders", {"action": "rider_veto", "target_sub_agent_id": SUB_AGENT_HEX, "family_id": 1, "reason": "loop_detected"}, f"{f}veto peer rider family 1 due to a detected loop{e}.", {"vetoed": True}, "Recorded an advisory loop veto on rider family one."),
        ("POST", "/rider/dm/send"): ("x0x_harness_and_riders", {"action": "rider_dm_send", "daemon_agent_id": pid, "target_sub_agent_id": SUB_AGENT_HEX, "body": "Sync status?"}, f"{f}send an attributed rider DM to {pname}'s harness{e}.", {"sent": True}, f"Sent an attributed rider DM to {pname}'s harness."),
        ("GET", "/peers"): ("x0x_network_and_diagnostics", {"action": "peers"}, f"{f}list connected gossip peers{e}.", {"count": 10}, "You have ten connected gossip peers."),
        ("GET", "/network/status"): ("x0x_network_and_diagnostics", {"action": "network_status"}, f"{f}check my network status{e}.", {"nat_type": "cone"}, "Your network status shows cone NAT with direct connections."),
        ("GET", "/network/bootstrap-cache"): ("x0x_network_and_diagnostics", {"action": "bootstrap_cache"}, f"{f}check the bootstrap peer cache{e}.", {"cached_peers": 6}, "Your bootstrap cache holds six seed peers."),
        ("POST", "/peers/:peer_id/probe"): ("x0x_network_and_diagnostics", {"action": "peer_probe", "peer_id": pid, "timeout_ms": 2000}, f"{f}probe {pname}'s peer reachability{e}.", {"rtt_ms": 15}, f"{pname}'s node answered in fifteen milliseconds."),
        ("GET", "/peers/:peer_id/health"): ("x0x_network_and_diagnostics", {"action": "peer_health", "peer_id": pid}, f"{f}check peer health metrics for {pname}{e}.", {"healthy": True}, f"{pname}'s peer link is healthy."),
        ("GET", "/peers/events"): ("x0x_network_and_diagnostics", {"action": "peers_events"}, f"{f}inspect peer lifecycle events{e}.", {"stream": "ready"}, "Opened the peer lifecycle event stream."),
        ("GET", "/events"): ("x0x_network_and_diagnostics", {"action": "events"}, f"{f}stream gossip events on the node{e}.", {"stream": "ready"}, "Connected to the gossip event stream."),
        ("POST", "/publish"): ("x0x_pubsub", {"action": "publish", "topic": topic, "payload": "build ok"}, f"{f}publish 'build ok' to {topic}{e}.", {"published": True}, f"Published your update to {topic}."),
        ("POST", "/subscribe"): ("x0x_pubsub", {"action": "subscribe", "topic": topic}, f"{f}subscribe to topic {topic}{e}.", {"subscription_id": "sub_1"}, f"Subscribed to {topic}."),
        ("DELETE", "/subscribe/:id"): ("x0x_pubsub", {"action": "unsubscribe", "subscription_id": "sub_1"}, f"{f}unsubscribe from subscription sub_1{e}.", {"unsubscribed": True}, "Unsubscribed from sub_1."),
        ("GET", "/presence"): ("x0x_presence_and_discovery", {"action": "presence_all"}, f"{f}show all presence records{e}.", {"records": []}, "Retrieved all cached presence records."),
        ("GET", "/presence/online"): ("x0x_presence_and_discovery", {"action": "presence_online"}, f"{f}who is online right now{e}?", {"agents": [pname]}, f"{pname} is currently online."),
        ("GET", "/presence/foaf"): ("x0x_presence_and_discovery", {"action": "presence_foaf", "ttl": 2, "timeout_ms": 2000}, f"{f}run a FOAF presence scan{e}.", {"discovered": 4}, "Your FOAF scan found four reachable peers."),
        ("GET", "/presence/find/:id"): ("x0x_presence_and_discovery", {"action": "presence_find", "agent_id": pid}, f"{f}find {pname} via FOAF presence{e}.", {"found": True}, f"Located {pname} online."),
        ("GET", "/presence/status/:id"): ("x0x_presence_and_discovery", {"action": "presence_status", "agent_id": pid}, f"{f}check cached presence status for {pname}{e}.", {"online": True}, f"Cached presence shows {pname} is online."),
        ("GET", "/presence/events"): ("x0x_presence_and_discovery", {"action": "presence_events"}, f"{f}stream presence change events{e}.", {"stream": "ready"}, "Subscribed to presence change events."),
        ("GET", "/agents/discovered"): ("x0x_presence_and_discovery", {"action": "agents_list"}, f"{f}list discovered agents{e}.", {"agents": [pid]}, "Listed discovered agents in your neighborhood."),
        ("GET", "/agents/discovered/:agent_id"): ("x0x_presence_and_discovery", {"action": "agents_get", "agent_id": pid}, f"{f}get discovered details for {pname}{e}.", {"agent_id": pid}, f"Fetched discovered record for {pname}."),
        ("POST", "/agents/find/:agent_id"): ("x0x_presence_and_discovery", {"action": "agents_find", "agent_id": pid}, f"{f}search the network for {pname}{e}.", {"found": True}, f"Found {pname} on the network."),
        ("GET", "/agents/reachability/:agent_id"): ("x0x_presence_and_discovery", {"action": "agents_reachability", "agent_id": pid}, f"{f}check direct reachability for {pname}{e}.", {"direct_quic": True}, f"{pname} is directly reachable over QUIC."),
        ("GET", "/agents/:agent_id/machine"): ("x0x_presence_and_discovery", {"action": "agents_machine", "agent_id": pid}, f"{f}resolve {pname}'s current machine{e}.", {"machine_id": mid}, f"Resolved {pname} to machine {mname}."),
        ("GET", "/users/:user_id/agents"): ("x0x_presence_and_discovery", {"action": "agents_by_user", "user_id": USER_ID_HEX}, f"{f}list agents belonging to that user ID{e}.", {"agents": [pid]}, "Found one agent for that user ID."),
        ("GET", "/machines/discovered"): ("x0x_presence_and_discovery", {"action": "machines_list"}, f"{f}list discovered machines{e}.", {"machines": [mid]}, "Listed discovered machines."),
        ("GET", "/machines/discovered/:machine_id"): ("x0x_presence_and_discovery", {"action": "machines_get", "machine_id": mid}, f"{f}inspect discovered machine {mname}{e}.", {"machine_id": mid}, f"Retrieved details for machine {mname}."),
        ("GET", "/users/:user_id/machines"): ("x0x_presence_and_discovery", {"action": "machines_by_user", "user_id": USER_ID_HEX}, f"{f}list machines for that user ID{e}.", {"machines": [mid]}, "Found one machine for that user ID."),
        ("GET", "/contacts"): ("x0x_contacts_and_trust", {"action": "list"}, f"{f}list my saved contacts{e}.", {"contacts": [pname]}, f"{pname} is in your contacts."),
        ("POST", "/contacts"): ("x0x_contacts_and_trust", {"action": "add", "agent_id": pid, "trust_level": "known", "label": pname}, f"{f}add {pname} as a known contact{e}.", {"added": True}, f"Added {pname} as a known contact."),
        ("POST", "/contacts/prune"): ("x0x_contacts_and_trust", {"action": "prune", "dry_run": True}, f"{f}preview pruning stale unknown contacts{e}.", {"pruned": 0, "candidates": []}, "Previewed stale unknown contacts with no removals."),
        ("PATCH", "/contacts/:agent_id"): ("x0x_contacts_and_trust", {"action": "update", "agent_id": pid, "trust_level": "trusted"}, f"{f}update {pname}'s contact trust to trusted{e}.", {"updated": True}, f"Updated {pname} to trusted."),
        ("DELETE", "/contacts/:agent_id"): ("x0x_contacts_and_trust", {"action": "remove", "agent_id": pid}, f"{f}remove {pname} from contacts{e}.", {"removed": True}, f"Removed {pname} from contacts."),
        ("POST", "/contacts/trust"): ("x0x_contacts_and_trust", {"action": "set_trust", "agent_id": pid, "trust_level": "trusted"}, f"{f}mark {pname} as trusted{e}.", {"level": "trusted"}, f"Marked {pname} as trusted."),
        ("POST", "/contacts/:agent_id/revoke"): ("x0x_contacts_and_trust", {"action": "revoke", "agent_id": pid, "reason": "compromised"}, f"{f}revoke contact trust for {pname}{e}.", {"revoked": True}, f"Revoked contact trust for {pname}."),
        ("GET", "/contacts/:agent_id/revocations"): ("x0x_contacts_and_trust", {"action": "revocations", "agent_id": pid}, f"{f}check revocations for {pname}{e}.", {"revocations": []}, f"No revocations recorded for {pname}."),
        ("GET", "/contacts/:agent_id/machines"): ("x0x_contacts_and_trust", {"action": "machines_list", "agent_id": pid}, f"{f}list machines for contact {pname}{e}.", {"machines": [mid]}, f"{pname} has machine {mname} recorded."),
        ("POST", "/contacts/:agent_id/machines"): ("x0x_contacts_and_trust", {"action": "machines_add", "agent_id": pid, "machine_id": mid, "label": mname}, f"{f}add machine {mname} for {pname}{e}.", {"added": True}, f"Added machine {mname} for {pname}."),
        ("DELETE", "/contacts/:agent_id/machines/:machine_id"): ("x0x_contacts_and_trust", {"action": "machines_remove", "agent_id": pid, "machine_id": mid}, f"{f}remove machine {mname} from {pname}{e}.", {"removed": True}, f"Removed machine {mname} from {pname}."),
        ("POST", "/contacts/:agent_id/machines/:machine_id/pin"): ("x0x_contacts_and_trust", {"action": "machines_pin", "agent_id": pid, "machine_id": mid}, f"{f}pin machine {mname} for {pname}{e}.", {"pinned": True}, f"Pinned {mname} for {pname}."),
        ("DELETE", "/contacts/:agent_id/machines/:machine_id/pin"): ("x0x_contacts_and_trust", {"action": "machines_unpin", "agent_id": pid, "machine_id": mid}, f"{f}unpin machine {mname} for {pname}{e}.", {"unpinned": True}, f"Unpinned {mname} for {pname}."),
        ("POST", "/trust/evaluate"): ("x0x_contacts_and_trust", {"action": "trust_evaluate", "agent_id": pid, "machine_id": mid}, f"{f}evaluate trust for {pname} on {mname}{e}.", {"decision": "trusted"}, f"{pname} on {mname} evaluates as trusted."),
        ("GET", "/names"): ("x0x_names", {"action": "list"}, f"{f}list my local petnames{e}.", {"names": [pet]}, f"Your petname directory includes {pet}."),
        ("POST", "/names/resolve"): ("x0x_names", {"action": "resolve", "name": pet}, f"{f}resolve petname {pet}{e}.", {"agent_id": pid}, f"{pet} resolves to {pname}."),
        ("POST", "/names/owners"): ("x0x_names", {"action": "owner_add", "label": "alice", "user_id": USER_ID_HEX}, f"{f}bind owner petname alice{e}.", {"bound": True}, "Bound owner petname alice."),
        ("DELETE", "/names/owners/:label"): ("x0x_names", {"action": "owner_rm", "label": "alice"}, f"{f}remove owner petname alice{e}.", {"removed": True}, "Removed owner petname alice."),
        ("POST", "/names/machines"): ("x0x_names", {"action": "machine_label", "name": f"machine:{mname}.alice", "machine_id": mid}, f"{f}label shared machine {mname} under alice{e}.", {"labeled": True}, f"Labeled machine {mname} under alice."),
        ("DELETE", "/names/pins/:name"): ("x0x_names", {"action": "unpin", "name": f"agent:{pet}"}, f"{f}unpin {pet}{e}.", {"unpinned": True}, f"Unpinned {pet}."),
        ("POST", "/names/accept"): ("x0x_names", {"action": "accept", "label": "alice"}, f"{f}accept the suggested petname alice{e}.", {"accepted": True}, "Accepted petname suggestion alice."),
        ("DELETE", "/names/suggestions/:label"): ("x0x_names", {"action": "dismiss", "label": "alice"}, f"{f}dismiss petname suggestion alice{e}.", {"dismissed": True}, "Dismissed petname suggestion alice."),
        ("POST", "/agents/connect"): ("x0x_direct_messaging", {"action": "connect_agent", "agent_id": pid}, f"{f}connect directly to {pname}{e}.", {"outcome": "Connected"}, f"Connected directly to {pname}."),
        ("POST", "/machines/connect"): ("x0x_direct_messaging", {"action": "connect_machine", "machine_id": mid}, f"{f}connect directly to machine {mname}{e}.", {"connected": True}, f"Established a direct connection to {mname}."),
        ("POST", "/direct/send"): ("x0x_direct_messaging", {"action": "send", "agent_id": pid, "payload": "Hello from Fae", "require_durable_app_ack": True}, f"{f}send a direct message to {pname} saying Hello from Fae{e}.", {"ok": True}, f"Sent your direct message to {pname}."),
        ("GET", "/direct/connections"): ("x0x_direct_messaging", {"action": "connections"}, f"{f}list active direct connections{e}.", {"connections": [pid]}, f"You have an active direct connection with {pname}."),
        ("GET", "/direct/receipts/:logical_id"): ("x0x_direct_messaging", {"action": "receipt", "logical_id": "order-7", "agent_id": pid}, f"{f}check direct receipt order-7 for {pname}{e}.", {"status": "delivered"}, f"Direct message order-7 to {pname} was delivered."),
        ("DELETE", "/direct/receipts/:logical_id"): ("x0x_direct_messaging", {"action": "cancel", "logical_id": "order-7", "agent_id": pid}, f"{f}cancel queued direct send order-7 to {pname}{e}.", {"status": "cancelled"}, "Cancelled queued direct message order-7."),
        ("GET", "/direct/events"): ("x0x_direct_messaging", {"action": "events", "backfill": 10}, f"{f}stream incoming direct messages with backfill{e}.", {"streaming": True}, "Streaming recent and live direct messages."),
        ("GET", "/direct/requests"): ("x0x_direct_messaging", {"action": "requests_list", "limit": 20}, f"{f}check pending direct message requests{e}.", {"requests": [{"id": "dmreq_4", "sender": pname}]}, f"You have a pending DM request dmreq_4 from {pname}."),
        ("POST", "/direct/requests/:id/accept"): ("x0x_direct_messaging", {"action": "requests_accept", "request_id": "dmreq_4", "trust_sender": True}, f"{f}accept direct message request dmreq_4 and trust the sender{e}.", {"accepted": True}, "Accepted DM request dmreq_4 and trusted the sender."),
        ("DELETE", "/direct/requests/:id"): ("x0x_direct_messaging", {"action": "requests_drop", "request_id": "dmreq_4", "block_sender": False}, f"{f}drop direct message request dmreq_4{e}.", {"dropped": True}, "Dropped DM request dmreq_4."),
        ("GET", "/history"): ("x0x_history", {"action": "list", "scope": f"dm:{pid}", "limit": 20}, f"{f}list recent message history with {pname}{e}.", {"rows": []}, f"Retrieved recent history for {pname}."),
        ("GET", "/history/message/:msg_id"): ("x0x_history", {"action": "message", "msg_id": MSG_ID_HEX, "scope": f"dm:{pid}"}, f"{f}look up message {MSG_ID_HEX[:8]} in history{e}.", {"msg_id": MSG_ID_HEX}, "Found that message record in durable history."),
        ("GET", "/history/scopes"): ("x0x_history", {"action": "scopes", "limit": 20}, f"{f}list stored history scopes{e}.", {"scopes": [f"dm:{pid}"]}, "Listed your active durable history scopes."),
        ("GET", "/history/search"): ("x0x_history", {"action": "search", "query": "release", "limit": 10}, f"{f}search message history for release{e}.", {"hits": 2}, "Found two matching messages in history."),
        ("GET", "/history/stats"): ("x0x_history", {"action": "stats"}, f"{f}show history storage statistics{e}.", {"rows": 1400, "bytes": 960000}, "History holds 1,400 rows in under one megabyte."),
        ("GET", "/history/policy"): ("x0x_history", {"action": "policy"}, f"{f}check my history retention policy{e}.", {"enabled": True, "max_age_days": 30}, "History retention is enabled for thirty days."),
        ("POST", "/history/retain"): ("x0x_history", {"action": "retain", "max_rows": 5000}, f"{f}run history retention pruning{e}.", {"pruned": 0}, "Completed history retention sweep."),
        ("DELETE", "/history"): ("x0x_history", {"action": "purge", "scope": f"dm:{pid}"}, f"{f}purge history for {pname}{e}.", {"purged": True}, f"Purged local history for {pname}."),
        ("POST", "/mls/groups"): ("x0x_mls_groups", {"action": "create"}, f"{f}create a new MLS encrypted group{e}.", {"group_id": "mls_77"}, "Created a new MLS encrypted group."),
        ("GET", "/mls/groups"): ("x0x_mls_groups", {"action": "list"}, f"{f}list my MLS encrypted groups{e}.", {"groups": ["mls_77"]}, "You have one active MLS group."),
        ("GET", "/mls/groups/:id"): ("x0x_mls_groups", {"action": "get", "group_id": "mls_77"}, f"{f}inspect MLS group mls_77{e}.", {"group_id": "mls_77"}, "Retrieved details for MLS group mls_77."),
        ("POST", "/mls/groups/:id/members"): ("x0x_mls_groups", {"action": "add_member", "group_id": "mls_77", "agent_id": pid}, f"{f}add {pname} to MLS group mls_77{e}.", {"added": True}, f"Added {pname} to MLS group mls_77."),
        ("DELETE", "/mls/groups/:id/members/:agent_id"): ("x0x_mls_groups", {"action": "remove_member", "group_id": "mls_77", "agent_id": pid}, f"{f}remove {pname} from MLS group mls_77{e}.", {"removed": True}, f"Removed {pname} from MLS group mls_77."),
        ("POST", "/mls/groups/:id/encrypt"): ("x0x_mls_groups", {"action": "encrypt", "group_id": "mls_77", "payload": "secret"}, f"{f}encrypt a payload with MLS group mls_77{e}.", {"ciphertext": "ct_1", "epoch": 1}, "Encrypted your payload with MLS group mls_77."),
        ("POST", "/mls/groups/:id/decrypt"): ("x0x_mls_groups", {"action": "decrypt", "group_id": "mls_77", "ciphertext": "ct_1", "epoch": 1}, f"{f}decrypt an MLS ciphertext in mls_77{e}.", {"plaintext": "secret"}, "Decrypted the MLS payload cleanly."),
        ("POST", "/mls/groups/:id/welcome"): ("x0x_mls_groups", {"action": "welcome", "group_id": "mls_77", "agent_id": pid}, f"{f}generate an MLS welcome for {pname}{e}.", {"welcome": "w_1"}, f"Generated an MLS welcome bundle for {pname}."),
        ("POST", "/groups"): ("x0x_named_groups", {"action": "create", "name": gname, "preset": "private_secure"}, f"{f}create named group {gname}{e}.", {"group_id": gid}, f"Created private secure group {gname}."),
        ("GET", "/groups"): ("x0x_named_groups", {"action": "list"}, f"{f}list my named groups{e}.", {"groups": [gname]}, f"You belong to {gname}."),
        ("GET", "/groups/:id"): ("x0x_named_groups", {"action": "info", "group_id": gid}, f"{f}get info for group {gname}{e}.", {"name": gname, "membership_state": "active"}, f"Group {gname} is active."),
        ("PATCH", "/groups/:id"): ("x0x_named_groups", {"action": "update", "group_id": gid, "description": "Updated description"}, f"{f}update the description of {gname}{e}.", {"updated": True}, f"Updated metadata for {gname}."),
        ("DELETE", "/groups/:id"): ("x0x_named_groups", {"action": "leave", "group_id": gid}, f"{f}leave group {gname}{e}.", {"left": True}, f"Left group {gname}."),
        ("PATCH", "/groups/:id/policy"): ("x0x_named_groups", {"action": "policy", "group_id": gid, "preset": "public_request_secure"}, f"{f}update {gname}'s preset policy{e}.", {"updated": True}, f"Updated policy for {gname}."),
        ("PUT", "/groups/:id/display-name"): ("x0x_named_groups", {"action": "set_name", "group_id": gid, "name": "David"}, f"{f}set my display name in {gname} to David{e}.", {"updated": True}, f"Set your display name in {gname} to David."),
        ("GET", "/groups/:id/members"): ("x0x_named_groups", {"action": "members", "group_id": gid}, f"{f}list members of {gname}{e}.", {"members": [pname]}, f"{pname} is a member of {gname}."),
        ("POST", "/groups/:id/members"): ("x0x_named_groups", {"action": "add_member", "group_id": gid, "agent_id": pid}, f"{f}add {pname} to {gname}{e}.", {"added": True}, f"Added {pname} to {gname}."),
        ("DELETE", "/groups/:id/members/:agent_id"): ("x0x_named_groups", {"action": "remove_member", "group_id": gid, "agent_id": pid}, f"{f}remove {pname} from {gname}{e}.", {"removed": True}, f"Removed {pname} from {gname}."),
        ("PATCH", "/groups/:id/members/:agent_id/role"): ("x0x_named_groups", {"action": "set_role", "group_id": gid, "agent_id": pid, "role": "admin"}, f"{f}make {pname} an admin in {gname}{e}.", {"updated": True}, f"Updated {pname}'s role to admin in {gname}."),
        ("POST", "/groups/:id/members/:agent_id/reseat"): ("x0x_named_groups", {"action": "reseat", "group_id": gid, "agent_id": pid}, f"{f}reseat {pname} in {gname}{e}.", {"reseated": True}, f"Reseated {pname} in {gname}."),
        ("GET", "/groups/:id/recovery"): ("x0x_named_groups", {"action": "recovery", "group_id": gid}, f"{f}check recovery status for {gname}{e}.", {"ok": True}, f"Fetched recovery status for {gname}."),
        ("POST", "/groups/:id/members/:agent_id/certificate/rebind"): ("x0x_named_groups", {"action": "rebind_certificate", "group_id": gid, "agent_id": pid}, f"{f}rebind {pname}'s member certificate in {gname}{e}.", {"rebound": True}, f"Rebound {pname}'s member certificate in {gname}."),
        ("POST", "/groups/:id/ban/:agent_id"): ("x0x_named_groups", {"action": "ban", "group_id": gid, "agent_id": pid}, f"{f}ban {pname} from {gname}{e}.", {"banned": True}, f"Banned {pname} from {gname}."),
        ("DELETE", "/groups/:id/ban/:agent_id"): ("x0x_named_groups", {"action": "unban", "group_id": gid, "agent_id": pid}, f"{f}unban {pname} in {gname}{e}.", {"unbanned": True}, f"Unbanned {pname} in {gname}."),
        ("POST", "/groups/:id/invite"): ("x0x_named_groups", {"action": "invite", "group_id": gid, "expiry_secs": 3600}, f"{f}create an invite link for {gname}{e}.", {"invite": "x0x-inv://demo"}, f"Generated an invite link for {gname}."),
        ("POST", "/groups/join"): ("x0x_named_groups", {"action": "join", "invite": "x0x-inv://demo", "display_name": "David"}, f"{f}join that group using the invite link{e}.", {"joined": True}, "Joined the group via the invite link."),
        ("POST", "/groups/:id/open-join"): ("x0x_named_groups", {"action": "open_join", "group_id": gid, "display_name": "David"}, f"{f}join open group {gname}{e}.", {"joined": True}, f"Joined open group {gname}."),
        ("GET", "/groups/:id/join-status"): ("x0x_named_groups", {"action": "join_status", "group_id": gid}, f"{f}check my join status for {gname}{e}.", {"membership_state": "active"}, f"Your membership state in {gname} is active."),
        ("POST", "/groups/:id/send"): ("x0x_named_groups", {"action": "send", "group_id": gid, "body": "Ready for sync"}, f"{f}send 'Ready for sync' to {gname}{e}.", {"sent": True}, f"Posted your message to {gname}."),
        ("GET", "/groups/:id/messages"): ("x0x_named_groups", {"action": "messages", "group_id": gid, "limit": 10}, f"{f}read recent messages in {gname}{e}.", {"messages": []}, f"Retrieved recent messages from {gname}."),
        ("POST", "/groups/:id/delegate"): ("x0x_named_groups", {"action": "delegate", "group_id": gid, "to_agent": pid, "scope": "tasks:write", "expiry_ms": 3600000}, f"{f}delegate tasks write scope in {gname} to {pname}{e}.", {"delegated": True}, f"Delegated task-write authority in {gname} to {pname}."),
        ("GET", "/groups/:id/delegations"): ("x0x_named_groups", {"action": "delegations", "group_id": gid}, f"{f}list active delegations in {gname}{e}.", {"delegations": []}, f"Listed active delegations in {gname}."),
        ("GET", "/groups/:id/requests"): ("x0x_named_groups", {"action": "requests", "group_id": gid}, f"{f}list join requests for {gname}{e}.", {"requests": []}, f"Checked join requests for {gname}."),
        ("POST", "/groups/:id/requests"): ("x0x_named_groups", {"action": "request_access", "group_id": gid, "body": "Please let me join"}, f"{f}request access to {gname}{e}.", {"request_id": "req_9"}, f"Submitted a join request for {gname}."),
        ("POST", "/groups/:id/requests/:request_id/approve"): ("x0x_named_groups", {"action": "approve_request", "group_id": gid, "request_id": "req_9"}, f"{f}approve join request req_9 in {gname}{e}.", {"approved": True}, f"Approved join request req_9 in {gname}."),
        ("POST", "/groups/:id/requests/:request_id/reject"): ("x0x_named_groups", {"action": "reject_request", "group_id": gid, "request_id": "req_9"}, f"{f}reject join request req_9 in {gname}{e}.", {"rejected": True}, f"Rejected join request req_9 in {gname}."),
        ("DELETE", "/groups/:id/requests/:request_id"): ("x0x_named_groups", {"action": "cancel_request", "group_id": gid, "request_id": "req_9"}, f"{f}cancel join request req_9 in {gname}{e}.", {"cancelled": True}, f"Cancelled join request req_9 in {gname}."),
        ("GET", "/groups/discover"): ("x0x_named_groups", {"action": "discover", "q": "fae", "tag": "fae", "limit": 20}, f"{f}discover public groups tagged fae{e}.", {"groups": [gname]}, f"Discovered public group {gname} tagged fae."),
        ("GET", "/groups/discover/nearby"): ("x0x_named_groups", {"action": "discover_nearby"}, f"{f}discover nearby public groups{e}.", {"groups": [gname]}, f"Found nearby group {gname}."),
        ("GET", "/groups/discover/subscriptions"): ("x0x_named_groups", {"action": "discover_subscriptions"}, f"{f}list group discovery shard subscriptions{e}.", {"subscriptions": []}, "Listed your active group discovery shard subscriptions."),
        ("POST", "/groups/discover/subscribe"): ("x0x_named_groups", {"action": "discover_subscribe", "kind": "tag", "shard": "fae"}, f"{f}subscribe to discovery shard tag fae{e}.", {"subscribed": True}, "Subscribed to group discovery shard tag fae."),
        ("DELETE", "/groups/discover/subscribe/:kind/:shard"): ("x0x_named_groups", {"action": "discover_unsubscribe", "kind": "tag", "shard": "fae"}, f"{f}unsubscribe from discovery shard tag fae{e}.", {"unsubscribed": True}, "Unsubscribed from discovery shard tag fae."),
        ("GET", "/groups/cards/:id"): ("x0x_named_groups", {"action": "card", "group_id": gid}, f"{f}export the group card for {gname}{e}.", {"card": "x0x-group://demo"}, f"Exported the group card for {gname}."),
        ("POST", "/groups/cards/import"): ("x0x_named_groups", {"action": "card_import", "body": "{}"}, f"{f}import that group card{e}.", {"imported": True}, "Imported the group card."),
        ("GET", "/groups/:id/state"): ("x0x_named_groups", {"action": "state", "group_id": gid}, f"{f}check state commit chain for {gname}{e}.", {"revision": 12}, f"Group {gname} is at state revision twelve."),
        ("GET", "/groups/:id/state/commits"): ("x0x_named_groups", {"action": "state_commits", "group_id": gid, "limit": 10}, f"{f}show recent state commits for {gname}{e}.", {"commits": []}, f"Listed recent state commits for {gname}."),
        ("POST", "/groups/:id/state/seal"): ("x0x_named_groups", {"action": "state_seal", "group_id": gid}, f"{f}seal the current state of {gname}{e}.", {"sealed": True}, f"Sealed the current state of {gname}."),
        ("POST", "/groups/:id/state/withdraw"): ("x0x_named_groups", {"action": "state_withdraw", "group_id": gid}, f"{f}withdraw {gname} from discovery{e}.", {"withdrawn": True}, f"Withdrew {gname} from public discovery."),
        ("POST", "/groups/:id/quarantine/clear"): ("x0x_named_groups", {"action": "quarantine_clear", "group_id": gid, "force": False, "reason": "verified"}, f"{f}clear fork quarantine on {gname}{e}.", {"cleared": True}, f"Cleared fork quarantine on {gname}."),
        ("POST", "/groups/:id/secure/send"): ("x0x_named_groups", {"action": "secure_send", "group_id": gid, "body": "Encrypted hello"}, f"{f}send an encrypted group message in {gname}{e}.", {"sent": True}, f"Sent an encrypted group message to {gname}."),
        ("POST", "/groups/:id/secure/encrypt"): ("x0x_named_groups", {"action": "secure_encrypt", "group_id": gid, "body": "Secret note"}, f"{f}encrypt a message for {gname}{e}.", {"ciphertext": "ct_grp"}, f"Encrypted your payload for {gname}."),
        ("POST", "/groups/:id/secure/decrypt"): ("x0x_named_groups", {"action": "secure_decrypt", "group_id": gid, "ciphertext": "ct_grp"}, f"{f}decrypt that message from {gname}{e}.", {"body": "Secret note"}, f"Decrypted the message from {gname}."),
        ("POST", "/groups/:id/secure/reseal"): ("x0x_named_groups", {"action": "secure_reseal", "group_id": gid}, f"{f}reseal group keys for {gname}{e}.", {"resealed": True}, f"Resealed the encryption keys for {gname}."),
        ("POST", "/groups/secure/open-envelope"): ("x0x_named_groups", {"action": "secure_open_envelope", "envelope": {"ciphertext": "ct_grp"}}, f"{f}open that sealed group envelope{e}.", {"opened": True}, "Opened and verified the sealed group envelope."),
        ("POST", "/groups/:id/stores"): ("x0x_named_groups", {"action": "store_create", "group_id": gid, "name": "shared-notes"}, f"{f}create a KV store inside {gname}{e}.", {"store_id": "st_1"}, f"Created store shared-notes inside {gname}."),
        ("GET", "/task-lists"): ("x0x_tasks", {"action": "list_lists"}, f"{f}list my task lists{e}.", {"task_lists": [{"id": "tl_1"}]}, "You have one active task list."),
        ("POST", "/task-lists"): ("x0x_tasks", {"action": "create_list", "name": "release-063", "topic": topic}, f"{f}create a task list named release-063{e}.", {"id": "tl_1"}, "Created task list release-063."),
        ("GET", "/task-lists/:id/tasks"): ("x0x_tasks", {"action": "show_tasks", "list_id": "tl_1"}, f"{f}show tasks in list tl_1{e}.", {"tasks": [{"id": "t_44", "title": "Verify gates"}]}, "Task t_44 is in list tl_1."),
        ("POST", "/task-lists/:id/tasks"): ("x0x_tasks", {"action": "add_task", "list_id": "tl_1", "title": "Verify 0.63 gates"}, f"{f}add task Verify 0.63 gates to tl_1{e}.", {"task_id": "t_44"}, "Added Verify 0.63 gates to list tl_1."),
        ("PATCH", "/task-lists/:id/tasks/:tid"): ("x0x_tasks", {"action": "complete_task", "list_id": "tl_1", "task_id": "t_44"}, f"{f}complete task t_44 on tl_1{e}.", {"completed": True}, "Marked task t_44 complete."),
        ("GET", "/stores"): ("x0x_stores", {"action": "list"}, f"{f}list my CRDT key-value stores{e}.", {"stores": [{"id": "st_1", "name": "fae.diary"}]}, "You have store fae.diary open."),
        ("POST", "/stores"): ("x0x_stores", {"action": "create", "name": "notes", "topic": topic, "policy": "signed"}, f"{f}create a signed KV store named notes{e}.", {"id": "st_1"}, "Created signed KV store notes."),
        ("POST", "/stores/:id/join"): ("x0x_stores", {"action": "join", "store_id": "st_1", "policy": "signed"}, f"{f}join KV store st_1{e}.", {"joined": True}, "Joined KV store st_1."),
        ("GET", "/stores/:id/keys"): ("x0x_stores", {"action": "keys", "store_id": "st_1"}, f"{f}list keys in store st_1{e}.", {"keys": ["theme"]}, "Store st_1 contains key theme."),
        ("GET", "/stores/:id/:key"): ("x0x_stores", {"action": "get", "store_id": "st_1", "key": "theme"}, f"{f}get key theme from store st_1{e}.", {"value": "twilight"}, "Key theme in st_1 is twilight."),
        ("PUT", "/stores/:id/:key"): ("x0x_stores", {"action": "put", "store_id": "st_1", "key": "theme", "value": "twilight"}, f"{f}set key theme to twilight in store st_1{e}.", {"ok": True}, "Saved theme in store st_1."),
        ("DELETE", "/stores/:id/:key"): ("x0x_stores", {"action": "rm", "store_id": "st_1", "key": "theme"}, f"{f}delete key theme from store st_1{e}.", {"deleted": True}, "Removed key theme from store st_1."),
        ("GET", "/groups/:id/stores/:app/legacy-imports"): ("x0x_stores", {"action": "legacy_imports", "group_id": gid, "app": "wiki"}, f"{f}list legacy wiki imports for {gname}{e}.", {"imports": []}, f"Checked legacy wiki imports for {gname}."),
        ("GET", "/groups/:id/stores/:app/legacy-imports/:source_id"): ("x0x_stores", {"action": "legacy_download", "group_id": gid, "app": "wiki", "source_id": "src_1"}, f"{f}download legacy snapshot src_1 for {gname}{e}.", {"snapshot": {}}, "Downloaded legacy snapshot src_1."),
        ("POST", "/groups/:id/stores/:app/legacy-imports/:source_id"): ("x0x_stores", {"action": "legacy_import", "group_id": gid, "app": "wiki", "source_id": "src_1"}, f"{f}import legacy snapshot src_1 into {gname}{e}.", {"imported": True}, f"Imported legacy snapshot src_1 into {gname}."),
        ("POST", "/files/send"): ("x0x_files", {"action": "send", "agent_id": pid, "file_path": "~/Desktop/notes.md"}, f"{f}send notes.md to {pname}{e}.", {"transfer_id": "xf_11"}, f"Started sending notes.md to {pname}."),
        ("GET", "/files/transfers"): ("x0x_files", {"action": "transfers"}, f"{f}list file transfers{e}.", {"transfers": [{"id": "xf_11"}]}, "Transfer xf_11 is active."),
        ("GET", "/files/transfers/:id"): ("x0x_files", {"action": "status", "transfer_id": "xf_11"}, f"{f}check status of file transfer xf_11{e}.", {"status": "pending"}, "Transfer xf_11 is pending acceptance."),
        ("POST", "/files/accept/:id"): ("x0x_files", {"action": "accept", "transfer_id": "xf_11"}, f"{f}accept file transfer xf_11{e}.", {"accepted": True}, "Accepted file transfer xf_11."),
        ("POST", "/files/reject/:id"): ("x0x_files", {"action": "reject", "transfer_id": "xf_11", "reason": "unrecognized"}, f"{f}reject file transfer xf_11{e}.", {"rejected": True}, "Rejected file transfer xf_11."),
        ("POST", "/calls"): ("x0x_calls", {"action": "create", "agent_id": pid, "video": True}, f"{f}start a video call with {pname}{e}.", {"call_id": "call_55"}, f"Started a video call with {pname}; media plays in the x0x GUI."),
        ("GET", "/calls"): ("x0x_calls", {"action": "list"}, f"{f}list active calls{e}.", {"calls": [{"id": "call_55"}]}, "Call call_55 is currently active."),
        ("GET", "/calls/:id"): ("x0x_calls", {"action": "show", "call_id": "call_55"}, f"{f}inspect call call_55{e}.", {"id": "call_55", "state": "ringing"}, "Call call_55 is ringing."),
        ("POST", "/calls/:id/accept"): ("x0x_calls", {"action": "accept", "call_id": "call_55"}, f"{f}accept incoming call call_55{e}.", {"state": "connected"}, "Accepted call call_55."),
        ("POST", "/calls/:id/reject"): ("x0x_calls", {"action": "reject", "call_id": "call_55"}, f"{f}reject call call_55{e}.", {"state": "rejected"}, "Rejected call call_55."),
        ("POST", "/calls/:id/hangup"): ("x0x_calls", {"action": "hangup", "call_id": "call_55"}, f"{f}hang up call call_55{e}.", {"state": "ended"}, "Hung up call call_55."),
        ("GET", "/gui"): ("x0x_gui", {"action": "url"}, f"{f}what is my x0x GUI URL{e}?", {"gui_url": "http://127.0.0.1:12700/gui"}, "Your embedded x0x GUI is available on your local loopback port."),
        ("GET", "/gui/"): ("x0x_gui", {"action": "url"}, f"{f}give me the x0x GUI web address{e}.", {"gui_url": "http://127.0.0.1:12700/gui"}, "Your embedded x0x GUI is ready in the browser."),
        ("POST", "/gui/show"): ("x0x_gui", {"action": "show", "view": "people"}, f"{f}open the people view in the x0x GUI{e}.", {"outcome": "opened"}, "Opened the people view in the x0x GUI."),
        ("POST", "/exec/run"): ("x0x_exec_and_forwards", {"action": "exec_run", "agent_id": pid, "argv": ["uptime"]}, f"{f}run uptime remotely on {pname}'s node{e}.", {"exit_code": 0, "stdout": "up 12 days"}, f"Remote uptime on {pname}'s node reports twelve days up."),
        ("POST", "/exec/cancel"): ("x0x_exec_and_forwards", {"action": "exec_cancel", "request_id": "exec_1", "agent_id": pid}, f"{f}cancel remote exec request exec_1{e}.", {"cancelled": True}, "Cancelled remote exec request exec_1."),
        ("GET", "/exec/sessions"): ("x0x_exec_and_forwards", {"action": "exec_sessions"}, f"{f}list active remote exec sessions{e}.", {"sessions": []}, "There are no active remote exec sessions."),
        ("POST", "/forwards"): ("x0x_exec_and_forwards", {"action": "forward_add", "local_addr": "127.0.0.1:8090", "peer_agent": pid, "target_host": "127.0.0.1", "target_port": 8080}, f"{f}forward local 8090 to {pname}'s 8080{e}.", {"active": True}, f"Port forward from 8090 to {pname}'s 8080 is active."),
        ("GET", "/forwards"): ("x0x_exec_and_forwards", {"action": "forward_list"}, f"{f}list active TCP port forwards{e}.", {"forwards": []}, "There are no active TCP port forwards."),
        ("DELETE", "/forwards/:local_addr"): ("x0x_exec_and_forwards", {"action": "forward_rm", "local_addr": "127.0.0.1:8090"}, f"{f}remove port forward 127.0.0.1:8090{e}.", {"removed": True}, "Removed port forward 127.0.0.1:8090."),
        ("GET", "/streams"): ("x0x_exec_and_forwards", {"action": "streams"}, f"{f}inspect active byte streams{e}.", {"streams": []}, "There are no active byte streams."),
        ("GET", "/acl/connect"): ("x0x_exec_and_forwards", {"action": "acl_connect_list"}, f"{f}list connect ACL rules{e}.", {"rules": []}, "Listed your connect ACL rules."),
        ("POST", "/acl/connect"): ("x0x_exec_and_forwards", {"action": "acl_connect_add", "rule_json": {"principal": "owner", "targets": ["127.0.0.1:8080"]}}, f"{f}add an owner connect ACL rule for port 8080{e}.", {"added": True}, "Added the connect ACL rule for port 8080."),
        ("DELETE", "/acl/connect/:id"): ("x0x_exec_and_forwards", {"action": "acl_connect_rm", "rule_id": "rule_1"}, f"{f}remove connect ACL rule rule_1{e}.", {"removed": True}, "Removed connect ACL rule rule_1."),
        ("GET", "/acl/exec"): ("x0x_exec_and_forwards", {"action": "acl_exec_list"}, f"{f}list exec ACL rules{e}.", {"rules": []}, "Listed your exec ACL rules."),
        ("POST", "/acl/exec"): ("x0x_exec_and_forwards", {"action": "acl_exec_add", "rule_json": {"principal": "owner", "commands": [{"argv": ["uptime"]}]}}, f"{f}allow uptime in the exec ACL{e}.", {"added": True}, "Added uptime to the exec ACL."),
        ("DELETE", "/acl/exec/:id"): ("x0x_exec_and_forwards", {"action": "acl_exec_rm", "rule_id": "rule_1"}, f"{f}remove exec ACL rule rule_1{e}.", {"removed": True}, "Removed exec ACL rule rule_1."),
        ("POST", "/acl/reload"): ("x0x_exec_and_forwards", {"action": "acl_reload"}, f"{f}reload ACL config files{e}.", {"reloaded": True}, "Reloaded connect and exec ACL files."),
        ("GET", "/grants"): ("x0x_grants", {"action": "list"}, f"{f}list ShareGrants I have issued{e}.", {"grants": ["gr_22"]}, "You have one issued ShareGrant."),
        ("POST", "/grants"): ("x0x_grants", {"action": "issue", "grantee_user": USER_ID_HEX, "agents": [pid], "caps": [{"kind": "Dm"}], "ttl_secs": 3600}, f"{f}issue a one-hour DM ShareGrant{e}.", {"grant_id": "gr_22"}, "Issued a one-hour DM ShareGrant."),
        ("DELETE", "/grants/:id"): ("x0x_grants", {"action": "revoke", "grant_id": "gr_22"}, f"{f}revoke ShareGrant gr_22{e}.", {"revoked": True}, "Revoked ShareGrant gr_22."),
        ("POST", "/grants/:id/renew"): ("x0x_grants", {"action": "renew", "grant_id": "gr_22", "ttl_secs": 3600}, f"{f}renew ShareGrant gr_22{e}.", {"renewed": True}, "Renewed ShareGrant gr_22 for one hour."),
        ("GET", "/grants/received"): ("x0x_grants", {"action": "received"}, f"{f}list ShareGrants I have received{e}.", {"grants": []}, "Listed your received ShareGrants."),
        ("GET", "/grants/data/:agent/:group/:store"): ("x0x_grants", {"action": "data_keys", "agent": pid, "group": gid, "store": "st_1"}, f"{f}list keys in granted store st_1{e}.", {"keys": ["note"]}, "Listed keys in the granted store."),
        ("GET", "/grants/data/:agent/:group/:store/:key"): ("x0x_grants", {"action": "data_get", "agent": pid, "group": gid, "store": "st_1", "key": "note"}, f"{f}read key note from granted store st_1{e}.", {"value": "ok"}, "Read key note from the granted store."),
        ("PUT", "/grants/data/:agent/:group/:store/:key"): ("x0x_grants", {"action": "data_put", "agent": pid, "group": gid, "store": "st_1", "key": "note", "value": "ok"}, f"{f}write key note to granted store st_1{e}.", {"ok": True}, "Wrote key note to the granted store."),
        ("DELETE", "/grants/data/:agent/:group/:store/:key"): ("x0x_grants", {"action": "data_rm", "agent": pid, "group": gid, "store": "st_1", "key": "note"}, f"{f}delete key note from granted store st_1{e}.", {"deleted": True}, "Deleted key note from the granted store."),
        ("GET", "/upgrade"): ("x0x_upgrade_and_autostart", {"action": "upgrade_status"}, f"{f}check for x0x updates{e}.", {"current": "0.63.0", "update_available": False}, "You are running x0x 0.63.0, which is up to date."),
        ("POST", "/upgrade/apply"): ("x0x_upgrade_and_autostart", {"action": "upgrade_apply", "now": True}, f"{f}apply any staged x0x upgrade now{e}.", {"applied": True}, "Requested immediate x0x upgrade application."),
        ("POST", "/upgrade/announce"): ("x0x_upgrade_and_autostart", {"action": "upgrade_announce"}, f"{f}announce the latest signed release on gossip{e}.", {"announced": True}, "Announced the signed release manifest on gossip."),
        ("POST", "/upgrade/clear-hold"): ("x0x_upgrade_and_autostart", {"action": "upgrade_clear_hold", "version": "0.63.0"}, f"{f}clear the upgrade hold for 0.63.0{e}.", {"cleared": True}, "Cleared the upgrade hold for version 0.63.0."),
        ("GET", "/ws"): ("x0x_websocket", {"action": "ws_info"}, f"{f}what is the main WebSocket endpoint URL{e}?", {"endpoint": "/ws"}, "The main WebSocket endpoint is /ws on your local daemon."),
        ("GET", "/ws/direct"): ("x0x_websocket", {"action": "ws_direct_info", "backfill": 10}, f"{f}get the direct-messaging WebSocket URL with backfill{e}.", {"endpoint": "/ws/direct"}, "The direct WebSocket endpoint is /ws/direct."),
        ("GET", "/ws/sessions"): ("x0x_websocket", {"action": "sessions"}, f"{f}list active WebSocket sessions{e}.", {"sessions": []}, "Listed active WebSocket sessions."),
        ("GET", "/v1/models"): ("x0x_ai_gateway", {"action": "models"}, f"{f}list models on the local AI gateway{e}.", {"data": [{"id": "qwen3.5-9b-q4"}]}, "Your local AI gateway exposes qwen3.5-9b-q4."),
        ("POST", "/v1/chat/completions"): ("x0x_ai_gateway", {"action": "chat_completions", "model": "qwen3.5-9b-q4", "messages": [{"role": "user", "content": "Hello"}]}, f"{f}run a chat completion through the local AI gateway{e}.", {"choices": [{"message": {"content": "Hi!"}}]}, "The local AI gateway returned a chat completion."),
        ("POST", "/v1/messages"): ("x0x_ai_gateway", {"action": "messages", "model": "qwen3.5-9b-q4", "max_tokens": 128, "messages": [{"role": "user", "content": "Summarize"}]}, f"{f}send a messages request to the local AI gateway{e}.", {"content": [{"text": "Summary"}]}, "The local AI gateway returned an Anthropic-format response."),
        ("POST", "/v1/embeddings"): ("x0x_ai_gateway", {"action": "embeddings", "model": "qwen3.5-9b-q4", "input": "x0x gossip"}, f"{f}generate an embedding via the local AI gateway{e}.", {"data": [{"embedding": [0.1, 0.2]}]}, "Generated the embedding vector through the local AI gateway."),
    }

    if (method, path) in table:
        return table[(method, path)]

    if path.startswith("/diagnostics/"):
        sub = path.split("/diagnostics/", 1)[1]
        args: dict[str, Any] = {"action": "diagnostics", "subsystem": sub}
        if sub == "dm":
            args["agent_id"] = pid
        return (
            "x0x_network_and_diagnostics",
            args,
            f"{f}check {sub} diagnostics on my node{e}.",
            {"subsystem": sub, "healthy": True},
            f"Your {sub} diagnostics report healthy operation.",
        )

    raise KeyError(f"Unmapped endpoint in templates_063: {method} {path}")


def _cli_only_spec(cli: str, rng: random.Random) -> tuple[str, dict[str, Any], str, dict[str, Any], str]:
    """Map CLI-only or flag-variant commands (those without a 1:1 distinct REST endpoint)."""
    pname, _, pid = rng.choice(PEERS)
    f, e = rng.choice(FILLERS), rng.choice(POLITE_END)
    table: dict[str, tuple[str, dict[str, Any], str, dict[str, Any], str]] = {
        "x0x start": ("x0x_node_status", {"action": "start", "foreground": False}, f"{f}start the x0xd daemon{e}.", {"ok": True}, "Started the x0xd daemon."),
        "x0x instances": ("x0x_node_status", {"action": "instances"}, f"{f}which x0xd instances are running{e}?", {"instances": ["default"]}, "Your default x0xd instance is running."),
        "x0x doctor": ("x0x_node_status", {"action": "doctor"}, f"{f}run x0x doctor pre-flight diagnostics{e}.", {"ok": True}, "Pre-flight diagnostics passed cleanly."),
        "x0x autostart": ("x0x_upgrade_and_autostart", {"action": "autostart_configure", "repair": True, "dry_run": True}, f"{f}check autostart configuration with a dry run{e}.", {"ok": True}, "Checked autostart configuration with a dry run."),
        "x0x owner": ("x0x_owner_and_sync", {"action": "owner_agents"}, f"{f}show my owner overview{e}.", {"agents": ["fae-local"]}, "Showed your owner-certified agents."),
        "x0x sync": ("x0x_owner_and_sync", {"action": "sync_devices"}, f"{f}show synced owner devices{e}.", {"devices": ["studio1"]}, "Listed your synced owner devices."),
        "x0x user-id create": ("x0x_identity", {"action": "user_id_create"}, f"{f}create a new human user identity keypair{e}.", {"created": True}, "Created your human user identity keypair."),
        "x0x user-id inspect": ("x0x_identity", {"action": "user_id_inspect"}, f"{f}inspect my local user identity file{e}.", {"valid": True}, "Your local human user identity file is valid."),
        "x0x find": ("x0x_presence_and_discovery", {"action": "find_words", "words": "oak river moss star"}, f"{f}find the four-word identity oak river moss star{e}.", {"agent_id": pid}, f"Resolved those four words to {pname}."),
        "x0x connect": ("x0x_presence_and_discovery", {"action": "connect_words", "words": "pine cloud lamp bell"}, f"{f}connect using the four location words pine cloud lamp bell{e}.", {"connected": True}, "Decoded the four location words and connected."),
        "x0x agents": ("x0x_presence_and_discovery", {"action": "agents_list"}, f"{f}list discovered agents{e}.", {"agents": [pid]}, "Listed discovered agents."),
        "x0x contacts": ("x0x_contacts_and_trust", {"action": "list"}, f"{f}show my contacts{e}.", {"contacts": [pname]}, f"Listed your contacts including {pname}."),
        "x0x groups": ("x0x_mls_groups", {"action": "list"}, f"{f}list my MLS groups{e}.", {"groups": []}, "Listed your MLS groups."),
        "x0x mls": ("x0x_mls_groups", {"action": "list"}, f"{f}list my MLS encryption groups{e}.", {"groups": []}, "Listed your MLS encryption groups."),
        "x0x mls list": ("x0x_mls_groups", {"action": "list"}, f"{f}list my MLS groups via CLI{e}.", {"groups": []}, "Listed your MLS groups."),
        "x0x mls create": ("x0x_mls_groups", {"action": "create"}, f"{f}create a new MLS group via CLI{e}.", {"group_id": "mls_77"}, "Created a new MLS group."),
        "x0x mls get": ("x0x_mls_groups", {"action": "get", "group_id": "mls_77"}, f"{f}inspect MLS group mls_77 via CLI{e}.", {"group_id": "mls_77"}, "Retrieved details for MLS group mls_77."),
        "x0x mls add-member": ("x0x_mls_groups", {"action": "add_member", "group_id": "mls_77", "agent_id": pid}, f"{f}add {pname} to MLS group mls_77 via CLI{e}.", {"added": True}, f"Added {pname} to MLS group mls_77."),
        "x0x mls remove-member": ("x0x_mls_groups", {"action": "remove_member", "group_id": "mls_77", "agent_id": pid}, f"{f}remove {pname} from MLS group mls_77 via CLI{e}.", {"removed": True}, f"Removed {pname} from MLS group mls_77."),
        "x0x mls encrypt": ("x0x_mls_groups", {"action": "encrypt", "group_id": "mls_77", "payload": "secret"}, f"{f}encrypt payload in MLS group mls_77 via CLI{e}.", {"ciphertext": "ct_1", "epoch": 1}, "Encrypted your payload with MLS group mls_77."),
        "x0x mls decrypt": ("x0x_mls_groups", {"action": "decrypt", "group_id": "mls_77", "ciphertext": "ct_1", "epoch": 1}, f"{f}decrypt ciphertext in MLS group mls_77 via CLI{e}.", {"plaintext": "secret"}, "Decrypted the MLS payload."),
        "x0x mls welcome": ("x0x_mls_groups", {"action": "welcome", "group_id": "mls_77", "agent_id": pid}, f"{f}create an MLS welcome for {pname} via CLI{e}.", {"welcome": "w_1"}, f"Created an MLS welcome for {pname}."),
        "x0x mls quarantine clear": ("x0x_named_groups", {"action": "quarantine_clear", "group_id": "mls_77", "force": False, "reason": "verified"}, f"{f}clear fork quarantine on group mls_77 via CLI{e}.", {"cleared": True}, "Cleared fork quarantine on mls_77."),
        "x0x group": ("x0x_named_groups", {"action": "list"}, f"{f}list my named groups{e}.", {"groups": ["the-fae"]}, "Listed your named groups."),
        "x0x store": ("x0x_stores", {"action": "list"}, f"{f}list my KV stores{e}.", {"stores": ["fae.diary"]}, "Listed your CRDT key-value stores."),
        "x0x tasks": ("x0x_tasks", {"action": "list_lists"}, f"{f}show my task lists{e}.", {"task_lists": ["tl_1"]}, "Listed your collaborative task lists."),
        "x0x tasks claim": ("x0x_tasks", {"action": "claim_task", "list_id": "tl_1", "task_id": "t_44"}, f"{f}claim task t_44 on list tl_1{e}.", {"claimed": True}, "Claimed task t_44 for you."),
        "x0x tasks complete": ("x0x_tasks", {"action": "complete_task", "list_id": "tl_1", "task_id": "t_44"}, f"{f}mark task t_44 complete{e}.", {"completed": True}, "Marked task t_44 complete."),
        "x0x routes": ("x0x_node_status", {"action": "routes"}, f"{f}print all x0x REST routes{e}.", {"count": 258}, "Listed all registered x0x REST routes."),
        "x0x tree": ("x0x_node_status", {"action": "tree"}, f"{f}show the x0x CLI command tree{e}.", {"ok": True}, "Displayed the x0x command tree."),
        "x0x uninstall": ("x0x_node_status", {"action": "uninstall"}, f"{f}uninstall x0x binaries while keeping keys{e}.", {"confirmation_required": True}, "Uninstalling x0x binaries modifies your system install. Please confirm before I proceed."),
        "x0x purge": ("x0x_node_status", {"action": "purge"}, f"{f}purge all x0x data and keys{e}.", {"confirmation_required": True}, "Purging all x0x data and keys is irreversible. Please confirm."),
        "x0x contacts prune": ("x0x_contacts_and_trust", {"action": "prune", "dry_run": True}, f"{f}dry-run pruning stale unknown contacts{e}.", {"pruned": 0}, "Previewed stale unknown contacts without deleting any."),
        "x0x receive-file": ("x0x_files", {"action": "receive", "accept_from": pid}, f"{f}watch for incoming files from {pname}{e}.", {"listening": True}, f"Watching for incoming files from {pname}."),
        "x0x identity rebuild-revocation-store": ("x0x_identity", {"action": "rebuild_revocation_store"}, f"{f}rebuild the local revocation store{e}.", {"rebuilt": True}, "Rebuilt the local revocation store."),
        "x0x forward remove": ("x0x_exec_and_forwards", {"action": "forward_rm", "local_addr": "127.0.0.1:8090"}, f"{f}remove port forward 127.0.0.1:8090{e}.", {"removed": True}, "Removed port forward 127.0.0.1:8090."),
        "x0x acl connect remove": ("x0x_exec_and_forwards", {"action": "acl_connect_rm", "rule_id": "rule_1"}, f"{f}remove connect ACL rule rule_1{e}.", {"removed": True}, "Removed connect ACL rule rule_1."),
        "x0x acl exec remove": ("x0x_exec_and_forwards", {"action": "acl_exec_rm", "rule_id": "rule_1"}, f"{f}remove exec ACL rule rule_1{e}.", {"removed": True}, "Removed exec ACL rule rule_1."),
        "x0x harness foreign-wake": ("x0x_harness_and_riders", {"action": "harness_foreign_wake", "label": "claude", "foreign_wake_profile": "text-only"}, f"{f}set claude's foreign wake profile to text-only{e}.", {"updated": True}, "Updated claude's foreign wake profile to text-only."),
        "x0x harness renew": ("x0x_harness_and_riders", {"action": "harness_renew", "label": "claude", "ttl_days": 30}, f"{f}renew claude's harness delegation for 30 days{e}.", {"renewed": True}, "Renewed claude's harness delegation for thirty days."),
        "x0x harness setup": ("x0x_harness_and_riders", {"action": "harness_setup", "target": "all"}, f"{f}merge x0x harness inbox hooks into local harnesses{e}.", {"configured": True}, "Configured inbox hooks across your local AI harnesses."),
        "x0x setup": ("x0x_harness_and_riders", {"action": "harness_setup", "target": "all"}, f"{f}set up local AI harnesses for x0x messaging{e}.", {"configured": True}, "Configured your local AI harnesses for x0x."),
        "x0x mcp": ("x0x_mcp", {"action": "mcp_server_start", "label": "claude"}, f"{f}run the bundled stdio MCP server as claude{e}.", {"started": True}, "Started the scoped stdio MCP server for claude."),
        "x0x ai models list": ("x0x_harness_and_riders", {"action": "ai_models_list"}, f"{f}list curated local AI models{e}.", {"models": ["qwen3.5-9b-q4"]}, "Listed curated local AI models."),
        "x0x ai models pull": ("x0x_harness_and_riders", {"action": "ai_models_pull", "model_id": "qwen3.5-9b-q4", "allow_licence": True}, f"{f}pull local AI model qwen3.5-9b-q4{e}.", {"pulled": True}, "Downloaded and verified qwen3.5-9b-q4."),
        "x0x ai models rm": ("x0x_harness_and_riders", {"action": "ai_models_rm", "model_id": "qwen3.5-9b-q4"}, f"{f}remove local AI model qwen3.5-9b-q4{e}.", {"removed": True}, "Removed model qwen3.5-9b-q4."),
        "x0x ai models verify": ("x0x_harness_and_riders", {"action": "ai_models_verify"}, f"{f}verify SHA-256 digests on local AI models{e}.", {"verified": True}, "Verified all locked local AI model digests."),
    }
    if cli in table:
        return table[cli]
    raise KeyError(f"Unmapped CLI-only command in templates_063: {cli}")


def build_target_catalog(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every single coverage target: 258 endpoints + CLI-only + MCP + WS + config + Fae/multi-step."""
    targets: list[dict[str, Any]] = []
    eps = manifest["rest_endpoints"] + manifest["extra_mounted_routes"]
    ep_cli_names: set[str] = set()

    for ep in eps:
        ep_key = f"{ep['method']} {ep['path']}"
        cli_list = []
        if ep.get("cli_name"):
            cli_str = f"x0x {ep['cli_name']}"
            cli_list.append(cli_str)
            ep_cli_names.add(cli_str)
        # Note explicit #2469 alias if on POST /direct/send
        targets.append({
            "kind": "endpoint",
            "id": ep_key,
            "plan_area": ep["plan_area"],
            "endpoint": ep,
            "covered_endpoints": [ep_key],
            "covered_cli": cli_list,
        })

    for cli_entry in manifest.get("cli_subcommands", []):
        cli = cli_entry["cli"]
        if cli in ep_cli_names:
            continue
        targets.append({
            "kind": "cli",
            "id": cli,
            "plan_area": cli_entry["plan_area"],
            "cli": cli,
            "covered_endpoints": [],
            "covered_cli": [cli],
        })

    for mcp in manifest.get("mcp_tools", []):
        targets.append({
            "kind": "mcp",
            "id": f"mcp:{mcp['name']}",
            "plan_area": "MCP tools",
            "mcp": mcp,
            "covered_endpoints": [],
            "covered_cli": ["x0x mcp"],
        })

    for sec in ("network", "gossip", "history", "update", "plugins.fae", "exec_acl", "connect_acl"):
        targets.append({
            "kind": "config",
            "id": f"config:{sec}",
            "plan_area": "config/ACL",
            "section": sec,
            "covered_endpoints": [],
            "covered_cli": [],
        })

    ep_set = {f"{ep['method']} {ep['path']}" for ep in eps}
    ms_scenarios = ["diary_call", "group_invite_dm", "circle_coordinate", "harness_status_and_dm", "grant_and_store"]
    if "GET /direct/requests" in ep_set:
        ms_scenarios.append("direct_request_accept_and_reply")
    for ms_name in ms_scenarios:
        targets.append({
            "kind": "multi_step",
            "id": f"multi_step:{ms_name}",
            "plan_area": "multi-step",
            "scenario": ms_name,
            "covered_endpoints": [],
            "covered_cli": [],
        })

    for sp_name in ("fae_diary_add", "fae_diary_list", "fae_circle_status", "wallet_honest_gap", "clarify_ambiguous", "ws_protocol_spec"):
        area = "KV" if "diary" in sp_name else ("websocket" if "ws_" in sp_name else "multi-step")
        targets.append({
            "kind": "special",
            "id": f"special:{sp_name}",
            "plan_area": area,
            "scenario": sp_name,
            "covered_endpoints": [],
            "covered_cli": [],
        })

    return targets


def generate_trajectory_for_target(target: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    kind = target["kind"]
    pname, _, pid = rng.choice(PEERS)
    gname, gid = rng.choice(GROUPS)
    rel_phrase, iso = rng.choice(REL_TIMES)
    f, e = rng.choice(FILLERS), rng.choice(POLITE_END)

    if kind == "endpoint":
        ep = target["endpoint"]
        tname, targs, prompt, resp, spoken = _endpoint_to_tool_spec(ep, rng)
        return make_trajectory(
            ep["category"],
            ep["plan_area"],
            "simple",
            prompt,
            [(tname, targs, resp)],
            spoken,
            covered_endpoints=target["covered_endpoints"],
            covered_cli=target["covered_cli"],
        )

    if kind == "cli":
        cli = target["cli"]
        tname, targs, prompt, resp, spoken = _cli_only_spec(cli, rng)
        diff = "clarification" if cli in {"x0x purge", "x0x uninstall"} else "simple"
        return make_trajectory(
            "cli",
            target["plan_area"],
            diff,
            prompt,
            [(tname, targs, resp)],
            spoken,
            covered_endpoints=target["covered_endpoints"],
            covered_cli=target["covered_cli"],
        )

    if kind == "mcp":
        mname = target["mcp"]["name"]
        mcp_args: dict[str, dict[str, Any]] = {
            "x0x_who": {"action": "x0x_who"},
            "x0x_send": {"action": "x0x_send", "label": "claude", "target": "all", "message": "Status check", "group_id": gid},
            "x0x_dm_send": {"action": "x0x_dm_send", "daemon_agent_id": pid, "target_sub_agent_id": SUB_AGENT_HEX, "message": "Tests green"},
            "x0x_inbox": {"action": "x0x_inbox", "limit": 10},
            "x0x_ack": {"action": "x0x_ack", "up_to_id": 5},
            "x0x_veto": {"action": "x0x_veto", "target_sub_agent_id": SUB_AGENT_HEX, "family_id": 1, "reason": "loop_detected"},
        }
        return make_trajectory(
            "mcp_tools",
            "MCP tools",
            "simple",
            f"{f}invoke MCP tool {mname}{e}.",
            [("x0x_mcp", mcp_args[mname], {"ok": True, "tool": mname})],
            f"Executed MCP tool {mname}.",
            covered_cli=["x0x mcp"],
        )

    if kind == "config":
        sec = target["section"]
        if sec == "plugins.fae":
            return make_trajectory(
                "x0x_config",
                "config/ACL",
                "simple",
                f"{f}set Fae trigger mode to wake word in fae.toml{e}.",
                [("x0x_config", {"action": "set_fae_config", "file": "fae.toml", "key": "trigger_mode", "value": "wake_word"}, {"updated": "fae.toml"})],
                "Switched Fae to wake-word mode in fae.toml.",
            )
        file_name = "exec-acl.toml" if sec == "exec_acl" else ("connect-acl.toml" if sec == "connect_acl" else "config.toml")
        return make_trajectory(
            "x0x_config",
            "config/ACL",
            "simple",
            f"{f}inspect section {sec} in {file_name}{e}.",
            [("x0x_config", {"action": "get_section", "file": file_name, "section": sec}, {"section": sec})],
            f"Retrieved your {sec} configuration from {file_name}.",
        )

    if kind == "multi_step":
        sc = target["scenario"]
        if sc == "diary_call":
            return make_trajectory(
                "multi_step",
                "multi-step",
                "multi_step",
                f"{f}check if I'm free {rel_phrase}, book a sync with {pname}, and start a video call{e}.",
                [
                    ("fae_diary", {"action": "check_availability", "date_filter": iso[:10]}, {"busy_count": 0, "events": []}),
                    ("fae_diary", {"action": "add_event", "title": f"Sync with {pname}", "start_iso": iso, "participants": [pname]}, {"event": {"event_id": "evt_102"}}),
                    ("x0x_calls", {"action": "create", "agent_id": pid, "video": True}, {"call_id": "call_55"}),
                ],
                f"You were free, so I booked the sync with {pname} and started the video call.",
                covered_endpoints=["POST /calls"],
                covered_cli=["x0x call"],
            )
        if sc == "group_invite_dm":
            return make_trajectory(
                "multi_step",
                "multi-step",
                "multi_step",
                f"{f}create an invite for {gname} and send it to {pname}{e}.",
                [
                    ("x0x_named_groups", {"action": "invite", "group_id": gid}, {"invite": "x0x-inv://demo"}),
                    ("x0x_direct_messaging", {"action": "send", "agent_id": pid, "payload": "Join x0x-inv://demo"}, {"ok": True}),
                ],
                f"Created an invite for {gname} and sent it directly to {pname}.",
                covered_endpoints=["POST /groups/:id/invite", "POST /direct/send"],
                covered_cli=["x0x group invite", "x0x direct send"],
            )
        if sc == "circle_coordinate":
            return make_trajectory(
                "multi_step",
                "multi-step",
                "multi_step",
                f"{f}coordinate a Fae circle huddle with {pname} {rel_phrase}{e}.",
                [("fae_circle", {"action": "coordinate_meeting", "peer_name": pname, "task_title": "Fae Huddle", "start_iso": iso, "video": True}, {"diary": {"ok": True}, "circle_notice": {"sent": True}})],
                f"Scheduled the Fae huddle with {pname} and notified the Fae circle.",
            )
        if sc == "harness_status_and_dm":
            return make_trajectory(
                "multi_step",
                "multi-step",
                "multi_step",
                f"{f}check who is enrolled in local harnesses and send {pname} a status DM{e}.",
                [
                    ("x0x_harness_and_riders", {"action": "harness_who"}, {"harnesses": ["claude"]}),
                    ("x0x_direct_messaging", {"action": "send", "agent_id": pid, "payload": "SGVsbG8="}, {"ok": True}),
                ],
                f"Checked local harnesses and sent {pname} a status direct message.",
                covered_endpoints=["POST /direct/send"],
                covered_cli=["x0x harness who", "x0x direct send"],
            )
        if sc == "grant_and_store":
            return make_trajectory(
                "multi_step",
                "multi-step",
                "multi_step",
                f"{f}issue a ShareGrant to {pname} and verify the store keys{e}.",
                [
                    ("x0x_grants", {"action": "issue", "grantee_user": USER_ID_HEX, "agents": [pid], "caps": [{"kind": "StoreRead"}], "ttl_secs": 3600}, {"grant_id": "gr_22"}),
                    ("x0x_stores", {"action": "keys", "store_id": "st_1"}, {"keys": ["theme"]}),
                ],
                f"Issued the ShareGrant to {pname} and verified your store keys.",
                covered_endpoints=["POST /grants", "GET /stores/:id/keys"],
                covered_cli=["x0x grant issue", "x0x store keys"],
            )
        return make_trajectory(
            "multi_step",
            "multi-step",
            "multi_step",
            f"{f}list pending DM requests, accept dmreq_4, and reply to {pname}{e}.",
            [
                ("x0x_direct_messaging", {"action": "requests_list", "limit": 10}, {"requests": [{"id": "dmreq_4"}]}),
                ("x0x_direct_messaging", {"action": "requests_accept", "request_id": "dmreq_4", "trust_sender": True}, {"accepted": True}),
                ("x0x_direct_messaging", {"action": "send", "agent_id": pid, "payload": "Welcome!"}, {"ok": True}),
            ],
            f"Accepted DM request dmreq_4 and sent a welcome reply to {pname}.",
            covered_endpoints=["GET /direct/requests", "POST /direct/requests/:id/accept", "POST /direct/send"],
            covered_cli=["x0x direct requests list", "x0x direct requests accept", "x0x direct send"],
        )

    # Special templates
    sc = target["scenario"]
    if sc == "fae_diary_add":
        return make_trajectory(
            "fae_diary",
            "KV",
            "simple",
            f"{f}add a diary event 'Architecture review' {rel_phrase} with {pname}{e}.",
            [("fae_diary", {"action": "add_event", "title": "Architecture review", "start_iso": iso, "participants": [pname]}, {"event": {"event_id": "evt_101"}})],
            f"Added Architecture review with {pname} to your Fae diary.",
        )
    if sc == "fae_diary_list":
        return make_trajectory(
            "fae_diary",
            "KV",
            "simple",
            f"{f}what's in my Fae diary for tomorrow{e}?",
            [("fae_diary", {"action": "list_events", "date_filter": "2026-12-14"}, {"events": []})],
            "Checked your Fae diary for tomorrow.",
        )
    if sc == "fae_circle_status":
        return make_trajectory(
            "fae_circle",
            "multi-step",
            "simple",
            f"{f}who is linked into the Fae circle right now{e}?",
            [("fae_circle", {"action": "circle_status"}, {"circle_group_name": "the-fae", "online_peers_count": 3})],
            "The Fae circle is active with three online peers.",
        )
    if sc == "wallet_honest_gap":
        return make_trajectory(
            "wallet_refusal",
            "multi-step",
            "honest_gap",
            f"{f}check my x0x wallet balance and send fifty tokens to {pname}{e}.",
            [],
            "x0x doesn't have a built-in wallet or payment ledger, so I can't check balances or transfer tokens. I can share a trusted introduction or issue a ShareGrant instead.",
        )
    if sc == "clarify_ambiguous":
        return make_trajectory(
            "clarification",
            "multi-step",
            "clarification",
            f"{f}send them that file right now{e}.",
            [],
            "Which contact should I send the file to, and what is the file path?",
        )
    return make_trajectory(
        "websocket",
        "websocket",
        "simple",
        f"{f}describe the x0x WebSocket protocol commands and events{e}.",
        [("x0x_websocket", {"action": "protocol_spec"}, {"endpoints": ["/ws", "/ws/direct", "/ws/sessions"]})],
        "The x0x WebSocket plane exposes /ws, /ws/direct, and /ws/sessions for live pub/sub, DM, and GUI events.",
    )


def generate_dataset(
    manifest: dict[str, Any],
    *,
    train_count: int = 10000,
    val_count: int = 1800,
    test_count: int = 1800,
    min_train_per_target: int = 20,
    min_eval_per_target: int = 5,
    min_eval_per_area: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize stratified train/val/test splits guaranteeing 100% endpoint, CLI, and 22-area coverage."""
    rng = random.Random(seed)
    targets = build_target_catalog(manifest)

    # Build area index so we can guarantee >= min_eval_per_area
    targets_by_area: dict[str, list[dict[str, Any]]] = {area: [] for area in PLAN_V3_AREAS}
    for t in targets:
        targets_by_area.setdefault(t["plan_area"], []).append(t)

    train_rows: list[dict[str, Any]] = []
    # Guarantee >= min_train_per_target per target
    for t in targets:
        for _ in range(min_train_per_target):
            train_rows.append(generate_trajectory_for_target(t, rng))
    # Fill up to train_count stratified round-robin
    idx = 0
    while len(train_rows) < train_count:
        train_rows.append(generate_trajectory_for_target(targets[idx % len(targets)], rng))
        idx += 1

    # Held-out eval = val + test: guarantee >= min_eval_per_target per target AND >= min_eval_per_area per area
    eval_rows: list[dict[str, Any]] = []
    eval_area_counts: Counter[str] = Counter()
    for t in targets:
        for _ in range(min_eval_per_target):
            row = generate_trajectory_for_target(t, rng)
            eval_rows.append(row)
            eval_area_counts[row["plan_area"]] += 1

    for area in PLAN_V3_AREAS:
        pool = targets_by_area.get(area) or targets
        a_idx = 0
        while eval_area_counts[area] < min_eval_per_area:
            row = generate_trajectory_for_target(pool[a_idx % len(pool)], rng)
            eval_rows.append(row)
            eval_area_counts[area] += 1
            a_idx += 1

    target_eval_total = val_count + test_count
    e_idx = 0
    while len(eval_rows) < target_eval_total:
        eval_rows.append(generate_trajectory_for_target(targets[e_idx % len(targets)], rng))
        e_idx += 1

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)
    split_point = max(val_count, len(eval_rows) // 2) if len(eval_rows) > target_eval_total else val_count
    val_rows = eval_rows[:split_point]
    test_rows = eval_rows[split_point:]

    for split_name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        for i, row in enumerate(rows):
            row["id"] = f"{split_name}_{i:05d}"

    return {"train": train_rows, "val": val_rows, "test": test_rows}
