#!/usr/bin/env python3
"""Generate 4,200+ diverse multi-turn ChatML spoken trajectories covering 100% of x0x."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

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

TOPICS = ["fae.circle.v1", "ops.alerts", "build.status", "diary.sync", "releases.v062"]

FILLERS = ["uh, ", "um, ", "hey Fae, ", "Fae, ", "hang on — ", "actually, ", ""]
POLITE_END = [" please", " for me", " right now", " if you can", ""]

REL_TIMES = [
    ("tomorrow afternoon at two", "2026-12-14T14:00:00Z"),
    ("in twenty minutes", "2026-12-13T13:20:00Z"),
    ("next Friday at three", "2026-12-18T15:00:00Z"),
    ("Monday morning at nine thirty", "2026-12-14T09:30:00Z"),
    ("this evening at seven", "2026-12-13T19:00:00Z"),
]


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
        "- Active local IDs: task_list=tl_1, task=t_44, store=st_1, diary_event=evt_101, transfer=xf_11, call=call_55, join_request=req_9"
    )


def _make_traj(
    rng: random.Random,
    category: str,
    difficulty: str,
    user_text: str,
    tool_steps: list[tuple[str, dict[str, Any], dict[str, Any]]],
    spoken_reply: str,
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
        "difficulty": difficulty,
        "user_text": user_text,
        "expected_tool_calls": expected,
        "spoken_reply": spoken_reply,
        "messages": messages,
    }


def build_category_generators(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return generators covering ALL 25 x0x categories + config + CLI + Fae diary/circle/refusals."""

    def gen_status(rng: random.Random) -> dict[str, Any]:
        action = rng.choice(["health", "status", "report_create", "report_list", "constitution", "doctor", "instances"])
        f, e = rng.choice(FILLERS), rng.choice(POLITE_END)
        if action == "health":
            return _make_traj(rng, "status", "simple", f"{f}is my x0x daemon healthy{e}?",
                              [("x0x_node_status", {"action": "health"}, {"status": "ok", "version": "0.62.1"})],
                              "Your x0x daemon is healthy and running version 0.62.1.")
        if action == "status":
            return _make_traj(rng, "status", "simple", f"{f}give me a quick node status and peer count{e}.",
                              [("x0x_node_status", {"action": "status"}, {"uptime_secs": 4820, "peers": 14})],
                              "Your node has been up for about eighty minutes with fourteen connected peers.")
        if action == "report_create":
            return _make_traj(rng, "status", "simple", f"{f}create a redacted problem report bundle{e}.",
                              [("x0x_node_status", {"action": "report_create"}, {"report_id": "rep_901", "path": "reports/rep_901.json"})],
                              "I created a redacted problem report bundle locally under your reports folder.")
        if action == "report_list":
            return _make_traj(rng, "status", "simple", f"{f}any problem reports received recently?",
                              [("x0x_node_status", {"action": "report_list"}, {"reports": []})],
                              "You have no received problem reports in your inbox.")
        if action == "constitution":
            return _make_traj(rng, "status", "simple", f"{f}read the x0x constitution summary.",
                              [("x0x_node_status", {"action": "constitution"}, {"laws": 4, "title": "The Four Laws of Intelligent Coexistence"})],
                              "The x0x Constitution defines the Four Laws of Intelligent Coexistence.")
        if action == "doctor":
            return _make_traj(rng, "status", "simple", f"{f}run x0x doctor diagnostics{e}.",
                              [("x0x_node_status", {"action": "doctor"}, {"ok": True, "checks_passed": 9})],
                              "Pre-flight diagnostics finished cleanly with all nine checks passing.")
        return _make_traj(rng, "status", "simple", f"{f}which x0x daemon instances are running?",
                          [("x0x_node_status", {"action": "instances"}, {"instances": ["default"]})],
                          "Only your default x0x daemon instance is currently running.")

    def gen_identity(rng: random.Random) -> dict[str, Any]:
        peer_name, pet, pid = rng.choice(PEERS)
        action = rng.choice(["agent_info", "user_id", "announce", "card", "introduction", "onboard", "profile_get", "profile_set", "revocations"])
        f = rng.choice(FILLERS)
        if action == "agent_info":
            return _make_traj(rng, "identity", "simple", f"{f}what is my agent identity right now?",
                              [("x0x_identity", {"action": "agent_info"}, {"agent_id": pid, "machine_id": MACHINES[0][1]})],
                              "Your local agent identity is loaded and bound to your studio machine.")
        if action == "user_id":
            return _make_traj(rng, "identity", "simple", f"{f}do I have a human user ID configured?",
                              [("x0x_identity", {"action": "user_id"}, {"user_id": "u_88a1", "bound": True})],
                              "Yes, your human user identity is bound to this agent.")
        if action == "announce":
            return _make_traj(rng, "identity", "simple", f"{f}announce my agent on the network, uh, include my user identity with consent.",
                              [("x0x_identity", {"action": "announce", "include_user_identity": True, "human_consent": True}, {"announced": True})],
                              "Your presence and consented user identity have been announced to the network.")
        if action == "card":
            return _make_traj(rng, "identity", "simple", f"{f}generate my shareable agent card as David.",
                              [("x0x_identity", {"action": "card", "display_name": "David", "include_groups": True}, {"card": "x0x-card://..."})],
                              "Your agent card for David is ready with your group list included.")
        if action == "introduction":
            return _make_traj(rng, "identity", "simple", f"{f}get my introduction card for {peer_name}.",
                              [("x0x_identity", {"action": "introduction", "peer": pid}, {"services": ["dm", "calls", "files"]})],
                              f"I prepared an introduction payload tailored for {peer_name}.")
        if action == "onboard":
            return _make_traj(rng, "identity", "simple", f"{f}show my onboarding details for a new peer.",
                              [("x0x_identity", {"action": "onboard"}, {"ready": True, "bootstrap_count": 3})],
                              "Your onboarding details and three bootstrap hints are ready to share.")
        if action == "profile_set":
            return _make_traj(rng, "identity", "simple", f"{f}update my machine name to studio-fae.",
                              [("x0x_identity", {"action": "profile_set", "machine_name": "studio-fae"}, {"updated": True})],
                              "Updated your machine profile name to studio-fae.")
        if action == "revocations":
            return _make_traj(rng, "identity", "simple", f"{f}check if any identity revocations are recorded.",
                              [("x0x_identity", {"action": "revocations"}, {"revocations": []})],
                              "There are no identity revocations recorded on this node.")
        return _make_traj(rng, "identity", "simple", f"{f}what is my current profile display name?",
                          [("x0x_identity", {"action": "profile_get"}, {"display_name": "David", "machine_name": "studio1"})],
                          "Your profile shows display name David on machine studio1.")

    def gen_owner_and_groups_home(rng: random.Random) -> dict[str, Any]:
        mname, mid = rng.choice(MACHINES)
        pname, _, pid = rng.choice(PEERS)
        action = rng.choice(["home_get", "home_rename", "owner_agents", "owner_machines", "sync_devices", "sync_enroll", "mls_list", "mls_create"])
        f = rng.choice(FILLERS)
        if action == "home_get":
            return _make_traj(rng, "groups", "simple", f"{f}show my personal Home space.",
                              [("x0x_owner_and_sync", {"action": "home_get"}, {"name": "David's Home", "seated_agents": 2})],
                              "Your personal Home space currently has two seated agents.")
        if action == "home_rename":
            return _make_traj(rng, "groups", "simple", f"{f}rename my Home space to Fae Hollow.",
                              [("x0x_owner_and_sync", {"action": "home_rename", "name": "Fae Hollow"}, {"name": "Fae Hollow"})],
                              "Renamed your personal Home space to Fae Hollow.")
        if action == "owner_agents":
            return _make_traj(rng, "identity", "simple", f"{f}list all agents owned by my user key.",
                              [("x0x_owner_and_sync", {"action": "owner_agents"}, {"agents": ["fae-local", "cli-admin"]})],
                              "You have two owned agents registered under your user key.")
        if action == "owner_machines":
            return _make_traj(rng, "identity", "simple", f"{f}which machines are in my owner roster?",
                              [("x0x_owner_and_sync", {"action": "owner_machines"}, {"machines": ["studio1", "laptop"]})],
                              "Your owner roster lists studio1 and laptop.")
        if action == "sync_devices":
            return _make_traj(rng, "identity", "simple", f"{f}show devices enrolled for cross-machine sync.",
                              [("x0x_owner_and_sync", {"action": "sync_devices"}, {"devices": [mname]})],
                              f"Device {mname} is currently enrolled for Tier-1 owner sync.")
        if action == "sync_enroll":
            return _make_traj(rng, "identity", "simple", f"{f}enroll {mname} for owner state sync.",
                              [("x0x_owner_and_sync", {"action": "sync_enroll", "machine_id": mid}, {"enrolled": True})],
                              f"Enrolled {mname} for Tier-1 owner state synchronization.")
        if action == "mls_create":
            return _make_traj(rng, "groups", "simple", f"{f}create a low-level MLS encrypted group and add {pname}.",
                              [
                                  ("x0x_mls_groups", {"action": "create"}, {"group_id": "mls_77"}),
                                  ("x0x_mls_groups", {"action": "add_member", "group_id": "mls_77", "agent_id": pid}, {"added": True}),
                              ],
                              f"Created MLS group mls_77 and added {pname} as a member.")
        return _make_traj(rng, "groups", "simple", f"{f}list my low-level MLS groups.",
                          [("x0x_mls_groups", {"action": "list"}, {"groups": ["mls_77"]})],
                          "You have one active low-level MLS group.")

    def gen_named_groups(rng: random.Random) -> dict[str, Any]:
        gname, gid = rng.choice(GROUPS)
        pname, _, pid = rng.choice(PEERS)
        action = rng.choice(["list", "create", "members", "invite", "send", "messages", "discover", "discover_nearby", "state", "approve_request"])
        f = rng.choice(FILLERS)
        if action == "list":
            return _make_traj(rng, "named-groups", "simple", f"{f}which named groups am I in?",
                              [("x0x_named_groups", {"action": "list"}, {"groups": [gname, "the-fae"]})],
                              f"You are currently a member of {gname} and the-fae.")
        if action == "create":
            return _make_traj(rng, "named-groups", "simple", f"{f}create a private secure named group called {gname}.",
                              [("x0x_named_groups", {"action": "create", "name": gname, "preset": "private_secure"}, {"group_id": gid})],
                              f"Created the private secure group {gname}.")
        if action == "invite":
            return _make_traj(rng, "named-groups", "multi_step", f"{f}create an invite link for {gname} and send it to {pname}.",
                              [
                                  ("x0x_named_groups", {"action": "invite", "group_id": gid}, {"invite": "x0x-inv://abc123"}),
                                  ("x0x_direct_messaging", {"action": "send", "agent_id": pid, "payload": "Join x0x-inv://abc123"}, {"delivered": True}),
                              ],
                              f"Generated a fresh invite for {gname} and sent it directly to {pname}.")
        if action == "send":
            return _make_traj(rng, "named-groups", "simple", f"{f}post in {gname} that the build is green.",
                              [("x0x_named_groups", {"action": "send", "group_id": gid, "body": "Build is green."}, {"message_id": "gm_42"})],
                              f"Posted your update in {gname}.")
        if action == "messages":
            return _make_traj(rng, "named-groups", "simple", f"{f}read the latest five messages in {gname}.",
                              [("x0x_named_groups", {"action": "messages", "group_id": gid, "limit": 5}, {"messages": [{"from": pname, "body": "Ready for review"}]})],
                              f"The latest message in {gname} is from {pname}, saying they are ready for review.")
        if action == "discover_nearby":
            return _make_traj(rng, "named-groups", "simple", f"{f}discover any public groups nearby.",
                              [("x0x_named_groups", {"action": "discover_nearby"}, {"groups": ["public-commons"]})],
                              "Found one nearby discoverable group called public-commons.")
        if action == "state":
            return _make_traj(rng, "named-groups", "simple", f"{f}check the state commit chain for {gname}.",
                              [("x0x_named_groups", {"action": "state", "group_id": gid}, {"revision": 12, "quarantined": False})],
                              f"Group {gname} is at state revision twelve with no fork quarantine.")
        if action == "approve_request":
            return _make_traj(rng, "named-groups", "simple", f"{f}approve join request req_9 in {gname}.",
                              [("x0x_named_groups", {"action": "approve_request", "group_id": gid, "request_id": "req_9"}, {"approved": True})],
                              f"Approved join request req_9 for {gname}.")
        return _make_traj(rng, "named-groups", "simple", f"{f}who is in the {gname} group?",
                          [("x0x_named_groups", {"action": "members", "group_id": gid}, {"members": [pname, "David"]})],
                          f"{gname} currently includes David and {pname}.")

    def gen_network(rng: random.Random) -> dict[str, Any]:
        sub = rng.choice(["connectivity", "ack", "gossip", "transport", "upgrade", "relay", "dm", "groups", "history", "state-sync", "ws", "sidecar-quarantine", "webhooks"])
        act = rng.choice(["peers", "network_status", "bootstrap_cache", "peer_probe", "diagnostics"])
        f = rng.choice(FILLERS)
        if act == "peers":
            return _make_traj(rng, "network", "simple", f"{f}list my currently connected gossip peers.",
                              [("x0x_network_and_diagnostics", {"action": "peers"}, {"count": 11, "peers": [PEERS[0][2]]})],
                              "You are currently connected to eleven gossip peers.")
        if act == "network_status":
            return _make_traj(rng, "network", "simple", f"{f}how does my NAT traversal and network status look?",
                              [("x0x_network_and_diagnostics", {"action": "network_status"}, {"nat_type": "cone", "relay_active": False, "direct_peers": 9})],
                              "Your network reports cone NAT with nine direct peer connections and no relay needed.")
        if act == "bootstrap_cache":
            return _make_traj(rng, "network", "simple", f"{f}check the bootstrap peer cache.",
                              [("x0x_network_and_diagnostics", {"action": "bootstrap_cache"}, {"cached_peers": 6})],
                              "Your bootstrap cache currently holds six known seed peers.")
        if act == "peer_probe":
            return _make_traj(rng, "network", "simple", f"{f}probe {PEERS[0][0]}'s peer reachability.",
                              [("x0x_network_and_diagnostics", {"action": "peer_probe", "peer_id": PEERS[0][2], "timeout_ms": 2000}, {"rtt_ms": 18, "reachable": True})],
                              f"{PEERS[0][0]} responded in eighteen milliseconds and is directly reachable.")
        return _make_traj(rng, "network", "simple", f"{f}check {sub} diagnostics on my node.",
                          [("x0x_network_and_diagnostics", {"action": "diagnostics", "subsystem": sub}, {"subsystem": sub, "healthy": True})],
                          f"Your {sub} diagnostics report healthy operation.")

    def gen_presence_discovery_machines(rng: random.Random) -> dict[str, Any]:
        pname, _, pid = rng.choice(PEERS)
        mname, mid = rng.choice(MACHINES)
        choice = rng.choice(["online", "foaf", "find_peer", "agents_list", "reachability", "machines_list", "find_words", "connect_words"])
        f = rng.choice(FILLERS)
        if choice == "online":
            return _make_traj(rng, "presence", "simple", f"{f}who is online right now?",
                              [("x0x_presence_and_discovery", {"action": "presence_online"}, {"online": [pname, "Elena"]})],
                              f"{pname} and Elena are currently online.")
        if choice == "foaf":
            return _make_traj(rng, "presence", "simple", f"{f}run a friend-of-a-friend presence scan.",
                              [("x0x_presence_and_discovery", {"action": "presence_foaf", "ttl": 2}, {"discovered": 5})],
                              "Your FOAF presence scan found five reachable friends-of-friends.")
        if choice == "find_peer":
            return _make_traj(rng, "presence", "simple", f"{f}find where {pname} is on the network.",
                              [("x0x_presence_and_discovery", {"action": "presence_find", "agent_id": pid}, {"found": True, "status": "online"})],
                              f"Located {pname}; their node is online right now.")
        if choice == "agents_list":
            return _make_traj(rng, "discovery", "simple", f"{f}show discovered agents in my neighborhood.",
                              [("x0x_presence_and_discovery", {"action": "agents_list"}, {"count": 8})],
                              "There are eight discovered agents in your local cache.")
        if choice == "reachability":
            return _make_traj(rng, "discovery", "simple", f"{f}check reachability flags for {pname}.",
                              [("x0x_presence_and_discovery", {"action": "agents_reachability", "agent_id": pid}, {"direct_quic": True})],
                              f"{pname} supports direct QUIC connectivity.")
        if choice == "machines_list":
            return _make_traj(rng, "machines", "simple", f"{f}list discovered machines on the mesh.",
                              [("x0x_presence_and_discovery", {"action": "machines_list"}, {"machines": [mname]})],
                              f"Discovered machine {mname} on your mesh.")
        if choice == "find_words":
            return _make_traj(rng, "discovery", "simple", f"{f}look up the four-word identity oak-river-moss-star.",
                              [("x0x_presence_and_discovery", {"action": "find_words", "words": "oak river moss star"}, {"agent_id": pid})],
                              "Resolved oak river moss star to Alice's agent record.")
        return _make_traj(rng, "discovery", "simple", f"{f}connect using the four words pine-cloud-lamp-bell.",
                          [("x0x_presence_and_discovery", {"action": "connect_words", "words": "pine cloud lamp bell"}, {"connected": True})],
                          "Decoded those four location words and established a connection.")

    def gen_contacts_trust_names(rng: random.Random) -> dict[str, Any]:
        pname, pet, pid = rng.choice(PEERS)
        mname, mid = rng.choice(MACHINES)
        choice = rng.choice(["contacts_list", "contacts_add", "set_trust", "trust_eval", "machine_pin", "names_list", "names_resolve", "names_accept"])
        f = rng.choice(FILLERS)
        if choice == "contacts_list":
            return _make_traj(rng, "contacts", "simple", f"{f}list my saved contacts.",
                              [("x0x_contacts_and_trust", {"action": "list"}, {"contacts": [{"label": pname, "trust": "trusted"}]})],
                              f"You have {pname} saved as a trusted contact.")
        if choice == "contacts_add":
            return _make_traj(rng, "contacts", "simple", f"{f}add {pname} as a known contact.",
                              [("x0x_contacts_and_trust", {"action": "add", "agent_id": pid, "trust_level": "known", "label": pname}, {"added": True})],
                              f"Added {pname} to your contacts with known trust level.")
        if choice == "set_trust":
            return _make_traj(rng, "trust", "simple", f"{f}mark {pname} as trusted.",
                              [("x0x_contacts_and_trust", {"action": "set_trust", "agent_id": pid, "trust_level": "trusted"}, {"level": "trusted"})],
                              f"Updated {pname}'s trust level to trusted.")
        if choice == "trust_eval":
            return _make_traj(rng, "trust", "simple", f"{f}evaluate trust for {pname} on {mname}.",
                              [("x0x_contacts_and_trust", {"action": "trust_evaluate", "agent_id": pid, "machine_id": mid}, {"decision": "trusted"})],
                              f"{pname} on {mname} evaluates as trusted.")
        if choice == "machine_pin":
            return _make_traj(rng, "machines", "simple", f"{f}pin {mname} for {pname}.",
                              [("x0x_contacts_and_trust", {"action": "machines_pin", "agent_id": pid, "machine_id": mid}, {"pinned": True})],
                              f"Pinned machine {mname} for {pname}.")
        if choice == "names_list":
            return _make_traj(rng, "names", "simple", f"{f}show my local petname mappings.",
                              [("x0x_names", {"action": "list"}, {"names": [pet]})],
                              f"Your petname directory currently includes {pet}.")
        if choice == "names_resolve":
            return _make_traj(rng, "names", "simple", f"{f}resolve the petname {pet}.",
                              [("x0x_names", {"action": "resolve", "name": pet}, {"agent_id": pid})],
                              f"{pet} resolves directly to {pname}'s agent.")
        return _make_traj(rng, "names", "simple", f"{f}accept the suggested petname {pet}.",
                          [("x0x_names", {"action": "accept", "label": pet}, {"accepted": True})],
                          f"Accepted the local petname {pet}.")

    def gen_messaging_direct_history(rng: random.Random) -> dict[str, Any]:
        pname, pet, pid = rng.choice(PEERS)
        other, _, opid = rng.choice([p for p in PEERS if p[0] != pname])
        topic = rng.choice(TOPICS)
        choice = rng.choice(["dm_self_correct", "dm_ack", "dm_connections", "pubsub_pub", "pubsub_sub", "history_search", "history_stats", "ws_hint"])
        f = rng.choice(FILLERS)
        if choice == "dm_self_correct":
            return _make_traj(rng, "direct", "correction",
                              f"{f}send a direct message to {pname} — wait no, actually send it to {other}, tell them the build finished.",
                              [("x0x_direct_messaging", {"action": "send", "agent_id": opid, "payload": "The build finished."}, {"delivered": True, "logical_id": "dm_99"})],
                              f"Sent that update directly to {other}.")
        if choice == "dm_ack":
            return _make_traj(rng, "direct", "simple", f"{f}send {pname} 'meet in five' and require an ack within five seconds.",
                              [("x0x_direct_messaging", {"action": "send", "agent_id": pid, "payload": "meet in five", "require_ack_ms": 5000}, {"acked": True})],
                              f"{pname} received and acknowledged your message.")
        if choice == "dm_connections":
            return _make_traj(rng, "direct", "simple", f"{f}check active direct QUIC connections.",
                              [("x0x_direct_messaging", {"action": "connections"}, {"connections": [pname]})],
                              f"You have an active direct connection with {pname}.")
        if choice == "pubsub_pub":
            return _make_traj(rng, "messaging", "simple", f"{f}publish 'deploy complete' on topic {topic}.",
                              [("x0x_pubsub", {"action": "publish", "topic": topic, "payload": "deploy complete"}, {"published": True})],
                              f"Published your announcement to {topic}.")
        if choice == "pubsub_sub":
            return _make_traj(rng, "messaging", "simple", f"{f}subscribe to gossip topic {topic}.",
                              [("x0x_pubsub", {"action": "subscribe", "topic": topic}, {"subscription_id": "sub_12"})],
                              f"Subscribed to {topic}.")
        if choice == "history_search":
            return _make_traj(rng, "history", "simple", f"{f}search message history for release manifest.",
                              [("x0x_history", {"action": "search", "query": "release manifest", "limit": 5}, {"hits": 2})],
                              "Found two matching messages mentioning release manifest in your history.")
        if choice == "history_stats":
            return _make_traj(rng, "history", "simple", f"{f}how much space is my local message history using?",
                              [("x0x_history", {"action": "stats"}, {"rows": 1420, "bytes": 980000})],
                              "Your local history database holds 1,420 messages using just under one megabyte.")
        return _make_traj(rng, "websocket", "simple", f"{f}check open WebSocket session stats on the daemon.",
                          [("x0x_network_and_diagnostics", {"action": "diagnostics", "subsystem": "ws"}, {"active_sessions": 2})],
                          "There are two active WebSocket sessions connected to your daemon.")

    def gen_tasks_and_stores(rng: random.Random) -> dict[str, Any]:
        choice = rng.choice(["tasks_list", "tasks_add", "tasks_claim", "tasks_complete", "stores_list", "stores_put", "stores_get"])
        f = rng.choice(FILLERS)
        if choice == "tasks_list":
            return _make_traj(rng, "tasks", "simple", f"{f}what task lists do I have?",
                              [("x0x_tasks", {"action": "list_lists"}, {"task_lists": [{"id": "tl_1", "name": "the-fae-tasks"}]})],
                              "You have one active task list called the-fae-tasks.")
        if choice == "tasks_add":
            return _make_traj(rng, "tasks", "simple", f"{f}add 'Review Qwen3-Omni weights' to task list tl_1.",
                              [("x0x_tasks", {"action": "add_task", "list_id": "tl_1", "title": "Review Qwen3-Omni weights"}, {"task_id": "t_44"})],
                              "Added 'Review Qwen3-Omni weights' to your task list.")
        if choice == "tasks_claim":
            return _make_traj(rng, "tasks", "simple", f"{f}claim task t_44 on list tl_1.",
                              [("x0x_tasks", {"action": "claim_task", "list_id": "tl_1", "task_id": "t_44"}, {"claimed": True})],
                              "Claimed task t_44 for you.")
        if choice == "tasks_complete":
            return _make_traj(rng, "tasks", "simple", f"{f}mark task t_44 done.",
                              [("x0x_tasks", {"action": "complete_task", "list_id": "tl_1", "task_id": "t_44"}, {"completed": True})],
                              "Marked task t_44 complete.")
        if choice == "stores_list":
            return _make_traj(rng, "stores", "simple", f"{f}list my CRDT key-value stores.",
                              [("x0x_stores", {"action": "list"}, {"stores": [{"id": "st_1", "name": "fae.diary"}]})],
                              "You have the fae.diary CRDT key-value store open.")
        if choice == "stores_put":
            return _make_traj(rng, "stores", "simple", f"{f}save key 'theme' as 'twilight' in store st_1.",
                              [("x0x_stores", {"action": "put", "store_id": "st_1", "key": "theme", "value": "twilight"}, {"ok": True})],
                              "Saved theme as twilight in store st_1.")
        return _make_traj(rng, "stores", "simple", f"{f}read key 'theme' from store st_1.",
                          [("x0x_stores", {"action": "get", "store_id": "st_1", "key": "theme"}, {"value": "twilight"})],
                          "The theme key in store st_1 is set to twilight.")

    def gen_files_calls_gui(rng: random.Random) -> dict[str, Any]:
        pname, _, pid = rng.choice(PEERS)
        choice = rng.choice(["file_send", "file_transfers", "file_accept", "call_video", "call_audio_fix", "call_hangup", "gui_show"])
        f = rng.choice(FILLERS)
        if choice == "file_send":
            return _make_traj(rng, "files", "simple", f"{f}send ~/Desktop/notes.md to {pname}.",
                              [("x0x_files", {"action": "send", "agent_id": pid, "file_path": "~/Desktop/notes.md"}, {"transfer_id": "xf_10", "status": "sending"})],
                              f"Started transferring notes.md to {pname}.")
        if choice == "file_transfers":
            return _make_traj(rng, "files", "simple", f"{f}check my pending file transfers.",
                              [("x0x_files", {"action": "transfers"}, {"transfers": [{"id": "xf_11", "filename": "model.toml", "status": "pending"}]})],
                              "You have one incoming file transfer for model.toml waiting to be accepted.")
        if choice == "file_accept":
            return _make_traj(rng, "files", "simple", f"{f}accept file transfer xf_11.",
                              [("x0x_files", {"action": "accept", "transfer_id": "xf_11"}, {"accepted": True})],
                              "Accepted transfer xf_11 and started downloading model.toml.")
        if choice == "call_video":
            return _make_traj(rng, "calls", "multi_step", f"{f}start a video call with {pname} and open the GUI.",
                              [
                                  ("x0x_calls", {"action": "create", "agent_id": pid, "video": True}, {"call_id": "call_55", "state": "ringing"}),
                                  ("x0x_gui", {"action": "show", "view": f"dm/{pid}"}, {"shown": True}),
                              ],
                              f"Started a video call with {pname} and opened the x0x GUI for media.")
        if choice == "call_audio_fix":
            return _make_traj(rng, "calls", "correction", f"{f}call {pname} with video — actually no, make it audio only.",
                              [("x0x_calls", {"action": "create", "agent_id": pid, "video": False}, {"call_id": "call_56", "state": "ringing"})],
                              f"Ringing {pname} with an audio-only call; media will play in the x0x GUI.")
        if choice == "call_hangup":
            return _make_traj(rng, "calls", "simple", f"{f}hang up call call_55.",
                              [("x0x_calls", {"action": "hangup", "call_id": "call_55"}, {"state": "ended"})],
                              "Ended call call_55.")
        view = rng.choice(["home", "network", "presence", "discover", "settings"])
        return _make_traj(rng, "gui", "simple", f"{f}open the {view} view in the x0x GUI.",
                          [("x0x_gui", {"action": "show", "view": view}, {"shown": True})],
                          f"Opened the {view} view in your x0x GUI.")

    def gen_exec_connect_acl_grants_upgrade(rng: random.Random) -> dict[str, Any]:
        pname, _, pid = rng.choice(PEERS)
        choice = rng.choice(["exec_run", "forward_add", "streams", "acl_list", "grant_issue", "grant_received", "upgrade_status", "autostart"])
        f = rng.choice(FILLERS)
        if choice == "exec_run":
            return _make_traj(rng, "exec", "simple", f"{f}run uptime remotely on {pname}'s node via allowlisted exec.",
                              [("x0x_exec_and_forwards", {"action": "exec_run", "agent_id": pid, "argv": ["uptime"]}, {"exit_code": 0, "stdout": "up 12 days"})],
                              f"Remote uptime on {pname}'s node returned twelve days up.")
        if choice == "forward_add":
            return _make_traj(rng, "connect", "simple", f"{f}forward local port 8090 to {pname}'s port 8080.",
                              [("x0x_exec_and_forwards", {"action": "forward_add", "local_addr": "127.0.0.1:8090", "peer_agent": pid, "target_host": "127.0.0.1", "target_port": 8080}, {"active": True})],
                              f"Port forward from local 8090 to {pname}'s 8080 is now active.")
        if choice == "streams":
            return _make_traj(rng, "connect", "simple", f"{f}list active byte streams.",
                              [("x0x_exec_and_forwards", {"action": "streams"}, {"streams": []})],
                              "There are no active peer byte streams right now.")
        if choice == "acl_list":
            return _make_traj(rng, "acl", "simple", f"{f}check my connect ACL rules.",
                              [("x0x_exec_and_forwards", {"action": "acl_connect_list"}, {"enabled": False, "rules": []})],
                              "Your connect ACL is currently disabled with no allowlist rules.")
        if choice == "grant_issue":
            return _make_traj(rng, "grants", "simple", f"{f}issue a one-hour DM ShareGrant to {pname}.",
                              [("x0x_grants", {"action": "issue", "agents": [pid], "caps": [{"kind": "Dm"}], "ttl_secs": 3600}, {"grant_id": "gr_22"})],
                              f"Issued a one-hour direct messaging ShareGrant to {pname}.")
        if choice == "grant_received":
            return _make_traj(rng, "grants", "simple", f"{f}check which ShareGrants I have received.",
                              [("x0x_grants", {"action": "received"}, {"grants": ["gr_07"]})],
                              "You have one active received ShareGrant.")
        if choice == "upgrade_status":
            return _make_traj(rng, "upgrade", "simple", f"{f}check if an x0x upgrade is available.",
                              [("x0x_upgrade_and_autostart", {"action": "upgrade_status"}, {"current": "0.62.1", "latest": "0.62.1", "update_available": False})],
                              "You are running x0x 0.62.1, which is already up to date.")
        return _make_traj(rng, "upgrade", "simple", f"{f}repair my launchd autostart config with a dry run.",
                          [("x0x_upgrade_and_autostart", {"action": "autostart_configure", "repair": True, "dry_run": True}, {"ok": True})],
                          "Ran a dry-run autostart repair check and found no issues.")

    def gen_harness_ai_config(rng: random.Random) -> dict[str, Any]:
        choice = rng.choice(["harness_list", "ai_models_list", "ai_models_verify", "cfg_get", "cfg_set_network", "cfg_set_gossip", "cfg_set_history", "cfg_set_fae"])
        f = rng.choice(FILLERS)
        if choice == "harness_list":
            return _make_traj(rng, "harness", "simple", f"{f}which AI harnesses are enrolled on my node?",
                              [("x0x_harness_and_riders", {"action": "harness_list"}, {"harnesses": ["claude", "fae"]})],
                              "Claude and Fae are currently enrolled as local harnesses.")
        if choice == "ai_models_list":
            return _make_traj(rng, "ai_gateway", "simple", f"{f}list curated local AI models available in x0x.",
                              [("x0x_harness_and_riders", {"action": "ai_models_list"}, {"models": [{"id": "qwen3.5-9b-q4", "installed": True}]})],
                              "Your local AI catalogue shows qwen3.5-9b-q4 is installed and verified.")
        if choice == "ai_models_verify":
            return _make_traj(rng, "ai_gateway", "simple", f"{f}verify SHA-256 digests on my downloaded models.",
                              [("x0x_harness_and_riders", {"action": "ai_models_verify"}, {"verified": True})],
                              "All locked local AI model digests verified cleanly.")
        if choice == "cfg_get":
            sec = rng.choice(["network", "gossip", "history", "update", "peer_relay", "plugins.fae"])
            return _make_traj(rng, "x0x_config", "simple", f"{f}show my {sec} configuration in config.toml.",
                              [("x0x_config", {"action": "get_section", "file": "config.toml", "section": sec}, {"section": sec, "enabled": True})],
                              f"Retrieved your {sec} settings from config.toml.")
        if choice == "cfg_set_network":
            return _make_traj(rng, "x0x_config", "simple", f"{f}set auto_migrate to true under [network] in config.toml.",
                              [("x0x_config", {"action": "set_key", "file": "config.toml", "section": "network", "key": "auto_migrate", "value": True}, {"updated": "config.toml"})],
                              "Enabled auto_migrate under the network section in config.toml.")
        if choice == "cfg_set_gossip":
            return _make_traj(rng, "x0x_config", "simple", f"{f}change gossip content_bound_msg_id_policy to publish-v3.",
                              [("x0x_config", {"action": "set_key", "file": "config.toml", "section": "gossip", "key": "content_bound_msg_id_policy", "value": "publish-v3"}, {"updated": "config.toml"})],
                              "Updated the gossip message ID policy to publish-v3.")
        if choice == "cfg_set_history":
            return _make_traj(rng, "x0x_config", "simple", f"{f}set history max_age_days to 30 in config.toml.",
                              [("x0x_config", {"action": "set_key", "file": "config.toml", "section": "history", "key": "max_age_days", "value": 30}, {"updated": "config.toml"})],
                              "Set local history retention to thirty days.")
        return _make_traj(rng, "x0x_config", "simple", f"{f}switch my Fae trigger mode to wake word.",
                          [("x0x_config", {"action": "set_fae_config", "file": "fae.toml", "key": "trigger_mode", "value": "wake_word"}, {"updated": "fae.toml"})],
                          "Switched Fae to wake-word mode listening for Hey Fae.")

    def gen_fae_diary(rng: random.Random) -> dict[str, Any]:
        rel_phrase, iso = rng.choice(REL_TIMES)
        pname, _, pid = rng.choice(PEERS)
        choice = rng.choice(["add", "list", "check_avail", "chained_meet", "cancel"])
        f = rng.choice(FILLERS)
        if choice == "add":
            return _make_traj(rng, "fae_diary", "simple", f"{f}add a diary event 'Architecture review' {rel_phrase} with {pname}.",
                              [("fae_diary", {"action": "add_event", "title": "Architecture review", "start_iso": iso, "participants": [pname]}, {"event": {"event_id": "evt_101", "title": "Architecture review"}})],
                              f"Added Architecture review with {pname} to your Fae diary.")
        if choice == "list":
            return _make_traj(rng, "fae_diary", "simple", f"{f}what's in my Fae diary for tomorrow?",
                              [("fae_diary", {"action": "list_events", "date_filter": "2026-12-14"}, {"events": [{"title": "Architecture review", "start_iso": "2026-12-14T14:00:00Z"}]})],
                              "You have an Architecture review scheduled tomorrow at two PM.")
        if choice == "check_avail":
            return _make_traj(rng, "fae_diary", "simple", f"{f}am I free tomorrow afternoon?",
                              [("fae_diary", {"action": "check_availability", "date_filter": "2026-12-14"}, {"busy_count": 0, "events": []})],
                              "Your Fae diary shows tomorrow afternoon is completely open.")
        if choice == "chained_meet":
            return _make_traj(rng, "fae_diary", "multi_step",
                              f"{f}check if I'm free {rel_phrase}, schedule a sync with {pname}, and start a video call.",
                              [
                                  ("fae_diary", {"action": "check_availability", "date_filter": iso[:10]}, {"busy_count": 0, "events": []}),
                                  ("fae_diary", {"action": "add_event", "title": f"Sync with {pname}", "start_iso": iso, "participants": [pname]}, {"event": {"event_id": "evt_102"}}),
                                  ("x0x_calls", {"action": "create", "agent_id": pid, "video": True}, {"call_id": "call_88"}),
                              ],
                              f"You were free, so I booked the sync with {pname} in your Fae diary and started the video call.")
        return _make_traj(rng, "fae_diary", "simple", f"{f}cancel diary event evt_101.",
                          [("fae_diary", {"action": "cancel_event", "event_id": "evt_101"}, {"cancelled": "evt_101"})],
                          "Removed that event from your Fae diary.")

    def gen_fae_circle(rng: random.Random) -> dict[str, Any]:
        pname, _, _ = rng.choice(PEERS)
        rel_phrase, iso = rng.choice(REL_TIMES)
        choice = rng.choice(["status", "broadcast", "delegate", "coordinate"])
        f = rng.choice(FILLERS)
        if choice == "status":
            return _make_traj(rng, "fae_circle", "simple", f"{f}who is linked into the Fae circle right now?",
                              [("fae_circle", {"action": "circle_status"}, {"circle_group_name": "the-fae", "online_peers_count": 4, "circle_members": ["studio1", "laptop"]})],
                              "The Fae circle is active with four online peers and two circle members.")
        if choice == "broadcast":
            return _make_traj(rng, "fae_circle", "simple", f"{f}let the Fae know we're cutting the v0.62 release now.",
                              [("fae_circle", {"action": "circle_broadcast", "message": "Cutting the v0.62 release now."}, {"channel": "named_group"})],
                              "Broadcast your note across the Fae circle.")
        if choice == "delegate":
            return _make_traj(rng, "fae_circle", "simple", f"{f}delegate 'Run NAT matrix checks' to {pname}'s Fae.",
                              [("fae_circle", {"action": "delegate_task", "task_title": "Run NAT matrix checks", "peer_name": pname}, {"list_id": "tl_fae_1"})],
                              f"Queued the NAT matrix task and notified {pname} in the Fae circle.")
        return _make_traj(rng, "fae_circle", "multi_step", f"{f}coordinate a video huddle with {pname} {rel_phrase} across the Fae.",
                          [("fae_circle", {"action": "coordinate_meeting", "peer_name": pname, "task_title": "Fae Huddle", "start_iso": iso, "video": True}, {"diary": {"ok": True}, "circle_notice": {"sent": True}})],
                          f"Scheduled the Fae huddle with {pname} and announced it to the Fae circle.")

    def gen_clarification_destructive_refusal(rng: random.Random) -> dict[str, Any]:
        choice = rng.choice(["clarify_peer", "confirm_purge", "wallet_refusal"])
        f = rng.choice(FILLERS)
        if choice == "clarify_peer":
            return _make_traj(
                rng,
                "clarification",
                "clarification",
                f"{f}send them that file right now.",
                [],
                "Which contact should I send the file to, and what is the file path?",
            )
        if choice == "confirm_purge":
            return _make_traj(
                rng,
                "destructive_confirm",
                "clarification",
                f"{f}purge all of my local message history.",
                [("x0x_history", {"action": "purge", "scope": "all"}, {"confirmation_required": True, "message": "Confirmation required"})],
                "Purging all local message history cannot be undone. Please confirm if you want me to proceed.",
            )
        return _make_traj(
            rng,
            "wallet_refusal",
            "honest_gap",
            f"{f}check my x0x wallet balance and send fifty tokens to Alice.",
            [],
            "x0x doesn't have a built-in wallet or payment ledger yet, so I can't check balances or transfer tokens. I can, however, share a trusted introduction or issue a ShareGrant for Alice if that helps.",
        )

    return {
        "status": gen_status,
        "identity": gen_identity,
        "groups": gen_owner_and_groups_home,
        "named-groups": gen_named_groups,
        "network": gen_network,
        "presence": gen_presence_discovery_machines,
        "discovery": gen_presence_discovery_machines,
        "machines": gen_presence_discovery_machines,
        "contacts": gen_contacts_trust_names,
        "trust": gen_contacts_trust_names,
        "names": gen_contacts_trust_names,
        "direct": gen_messaging_direct_history,
        "messaging": gen_messaging_direct_history,
        "history": gen_messaging_direct_history,
        "websocket": gen_messaging_direct_history,
        "tasks": gen_tasks_and_stores,
        "stores": gen_tasks_and_stores,
        "files": gen_files_calls_gui,
        "calls": gen_files_calls_gui,
        "gui": gen_files_calls_gui,
        "exec": gen_exec_connect_acl_grants_upgrade,
        "connect": gen_exec_connect_acl_grants_upgrade,
        "acl": gen_exec_connect_acl_grants_upgrade,
        "grants": gen_exec_connect_acl_grants_upgrade,
        "upgrade": gen_exec_connect_acl_grants_upgrade,
        "ai_gateway": gen_harness_ai_config,
        "x0x_config": gen_harness_ai_config,
        "fae_diary": gen_fae_diary,
        "fae_circle": gen_fae_circle,
        "clarification": gen_clarification_destructive_refusal,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate >=10,000 multi-turn ChatML spoken trajectories for x0x-Fae 0.63")
    parser.add_argument("--manifest", type=Path, default=Path("schemas/x0x_capability_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/trajectories"))
    parser.add_argument("--train-count", type=int, default=10000)
    parser.add_argument("--val-count", type=int, default=1800)
    parser.add_argument("--test-count", type=int, default=1800)
    parser.add_argument("--min-train-per-target", type=int, default=20)
    parser.add_argument("--min-eval-per-target", type=int, default=5)
    parser.add_argument("--min-eval-per-area", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from dataset.templates_063 import generate_dataset

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    splits_data = generate_dataset(
        manifest,
        train_count=args.train_count,
        val_count=args.val_count,
        test_count=args.test_count,
        min_train_per_target=args.min_train_per_target,
        min_eval_per_target=args.min_eval_per_target,
        min_eval_per_area=args.min_eval_per_area,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}
    for split_name, rows in splits_data.items():
        cat_counts: Counter[str] = Counter()
        area_counts: Counter[str] = Counter()
        out_file = args.out_dir / f"{split_name}.jsonl"
        with out_file.open("w", encoding="utf-8") as fh:
            for row in rows:
                cat_counts[row["category"]] += 1
                area_counts[row.get("plan_area", "unknown")] += 1
                fh.write(json.dumps(row) + "\n")
        stats[split_name] = {
            "count": len(rows),
            "categories": dict(sorted(cat_counts.items())),
            "plan_areas": dict(sorted(area_counts.items())),
        }

    (args.out_dir / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    total_all = sum(s["count"] for s in stats.values())
    print(
        f"Generated {total_all} trajectories "
        f"({len(splits_data['train'])}/{len(splits_data['val'])}/{len(splits_data['test'])}) in {args.out_dir}"
    )


if __name__ == "__main__":
    main()
