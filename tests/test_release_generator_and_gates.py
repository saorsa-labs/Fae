"""Tests for per-release regeneration, real replay coverage gates, confirmation guards, and executor contracts."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from bridge.config import FaeConfig
from bridge.tool_executor import X0xToolExecutor
from dataset.templates_063 import generate_dataset
from scripts.check_coverage_gates import check_gates
from scripts.extract_x0x_manifest import PLAN_V3_AREAS
from scripts.regenerate_release import regenerate_release

ROOT = Path(__file__).resolve().parent.parent
X0X_REF = Path("/Users/davidirvine/x0x-review/fae-plan-20261213/wt/x0x-main-ref")


class RecordingFakeClient:
    def __init__(self, *, confirm_destructive: bool = True, supports_owner_rider_dm: bool = False) -> None:
        self.cfg = FaeConfig(
            backend="mock",
            confirm_destructive=confirm_destructive,
            supports_owner_rider_dm=supports_owner_rider_dm,
        )
        self.calls: list[tuple[str, str, Any, Any]] = []
        self.sse_calls: list[tuple[str, Any]] = []
        self.cli_calls: list[tuple[str, ...]] = []

    def resolve_connection(self) -> tuple[str, str | None]:
        return ("http://127.0.0.1:19999", "fake-token")

    async def request(self, method: str, path: str, *, params=None, json_body=None) -> Any:
        self.calls.append((method, path, params, json_body))
        return {"ok": True, "method": method, "path": path}

    async def read_sse_events(self, path: str, *, params=None, max_events: int = 20, timeout_secs: float = 1.5) -> dict[str, Any]:
        self.sse_calls.append((path, params))
        return {"ok": True, "events": [], "count": 0, "timed_out": False}

    async def run_cli(self, *args: str, timeout: float = 30.0) -> dict[str, Any]:
        self.cli_calls.append(args)
        return {"ok": True, "args": list(args)}


def test_coverage_gates_pass_on_committed_schemas():
    report = check_gates(
        manifest_path=ROOT / "schemas" / "x0x_capability_manifest.json",
        tools_path=ROOT / "schemas" / "x0x_tools.json",
    )
    assert report["passed"] is True, report["failures"]
    assert report["x0x_version"] == "0.63.0"
    assert report["gates"]["plan_v3_22_areas"]["passed"] is True
    assert report["gates"]["executor_schema_alignment"]["passed"] is True
    cov = report["gates"]["endpoint_and_cli_template_coverage"]
    assert cov["unmapped_endpoints"] == []
    assert cov["unmapped_cli"] == []
    assert cov["replay_failures"] == 0
    assert cov["schema_mismatches"] == 0


def test_synthetic_unmapped_endpoint_causes_gate_to_fail(tmp_path: Path):
    manifest_src = json.loads((ROOT / "schemas" / "x0x_capability_manifest.json").read_text(encoding="utf-8"))
    manifest_src["rest_endpoints"].append({
        "id": "post_synthetic_unmapped",
        "category": "status",
        "plan_area": "identity",
        "method": "POST",
        "path": "/synthetic/unmapped",
        "cli_name": "synthetic unmapped",
        "description": "Synthetic endpoint to verify gate failure",
        "auth": "bearer",
        "path_params": [],
        "request_kind": "none",
        "required_params": [],
        "optional_params": [],
        "parameters": [],
        "config_prerequisites": [],
        "expected_return_payload": {"type": "object"},
    })
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps(manifest_src), encoding="utf-8")

    report = check_gates(
        manifest_path=bad_manifest,
        tools_path=ROOT / "schemas" / "x0x_tools.json",
    )
    assert report["passed"] is False
    assert "POST /synthetic/unmapped" in report["gates"]["endpoint_and_cli_template_coverage"]["unmapped_endpoints"]

    report_out = tmp_path / "gate_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "check_coverage_gates.py"),
            "--manifest",
            str(bad_manifest),
            "--tools",
            str(ROOT / "schemas" / "x0x_tools.json"),
            "--report-out",
            str(report_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert report_out.exists()
    assert json.loads(report_out.read_text(encoding="utf-8"))["passed"] is False


def test_regenerate_release_063_and_064_from_git_tags(tmp_path: Path):
    if not X0X_REF.exists():
        pytest.skip("x0x-main-ref checkout not present")

    out_063 = tmp_path / "out_063"
    res_063 = regenerate_release(X0X_REF, None, None, out_063, git_ref="v0.63.0", prev_git_ref="v0.62.1")
    diff_063 = res_063["diff"]
    assert diff_063["prev_release"] == "0.62.1"
    assert diff_063["new_release"] == "0.63.0"
    assert diff_063["counts"]["rest_endpoints"]["new"] == 249

    out_064 = tmp_path / "out_064"
    res_064 = regenerate_release(
        X0X_REF,
        None,
        Path(res_063["manifest_path"]),
        out_064,
        git_ref="v0.64.0",
    )
    diff_064 = res_064["diff"]
    assert diff_064["prev_release"] == "0.63.0"
    assert diff_064["new_release"] == "0.64.0"
    added_064 = {e["endpoint"] for e in diff_064["endpoints_added"]}
    assert added_064 == {
        "GET /direct/requests",
        "POST /direct/requests/:id/accept",
        "DELETE /direct/requests/:id",
        "POST /contacts/prune",
    }
    assert Path(res_064["diff_json_path"]).exists()
    assert Path(res_064["diff_md_path"]).exists()

    gate_064 = check_gates(
        manifest_path=Path(res_064["manifest_path"]),
        tools_path=Path(res_064["tools_grouped_path"]),
    )
    assert gate_064["passed"] is True, gate_064["failures"]


def test_dataset_generation_satisfies_all_gates_in_temp_dir(tmp_path: Path):
    manifest = json.loads((ROOT / "schemas" / "x0x_capability_manifest.json").read_text(encoding="utf-8"))
    splits = generate_dataset(
        manifest,
        train_count=7000,
        val_count=1500,
        test_count=1500,
        min_train_per_target=20,
        min_eval_per_target=5,
        min_eval_per_area=40,
        seed=123,
    )
    assert sum(len(v) for v in splits.values()) >= 10000
    for name, rows in splits.items():
        (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )

    report = check_gates(
        manifest_path=ROOT / "schemas" / "x0x_capability_manifest.json",
        tools_path=ROOT / "schemas" / "x0x_tools.json",
        dataset_dir=tmp_path,
        min_train_per_item=20,
        min_eval_per_item=5,
        min_eval_per_area=40,
        min_total_trajectories=10000,
    )
    assert report["passed"] is True, report["failures"]
    ds_gate = report["gates"]["dataset_coverage_and_schema"]
    assert ds_gate["min_train_endpoint"] >= 20
    assert ds_gate["min_eval_endpoint"] >= 5
    assert ds_gate["min_train_cli"] >= 20
    assert ds_gate["min_eval_cli"] >= 5
    assert ds_gate["min_eval_area"] >= 40
    assert set(ds_gate["eval_area_counts"].keys()) == set(PLAN_V3_AREAS)


@pytest.mark.asyncio
async def test_executor_wire_contracts_sse_and_confirmation_gates():
    # 1. Fail-closed on unmerged #2469 owner-to-rider DM by default
    client_default = RecordingFakeClient(confirm_destructive=True, supports_owner_rider_dm=False)
    ex_default = X0xToolExecutor(client_default)  # type: ignore[arg-type]
    r_unavail = await ex_default.execute(
        "x0x_direct_messaging",
        {"action": "send_to_rider", "agent_id": "aa" * 32, "target_sub_agent_id": "bb" * 32, "payload": "UGluZw=="},
    )
    assert "error" in r_unavail
    assert client_default.calls == []

    # 2. When #2469 is enabled, send target_sub_agent_id + raw payload (no bogus JSON envelope)
    client = RecordingFakeClient(confirm_destructive=True, supports_owner_rider_dm=True)
    ex = X0xToolExecutor(client)  # type: ignore[arg-type]
    r_dm = await ex.execute(
        "x0x_direct_messaging",
        {"action": "send_to_rider", "agent_id": "aa" * 32, "target_sub_agent_id": "bb" * 32, "payload": "UGluZw=="},
    )
    assert r_dm["ok"] is True
    method, path, _params, body = client.calls[-1]
    assert (method, path) == ("POST", "/direct/send")
    assert body == {"agent_id": "aa" * 32, "target_sub_agent_id": "bb" * 32, "payload": "UGluZw=="}

    # 3. 0.64 /direct/requests* and /contacts/prune
    await ex.execute("x0x_direct_messaging", {"action": "requests_list", "limit": 10})
    assert client.calls[-1][:2] == ("GET", "/direct/requests")
    await ex.execute("x0x_direct_messaging", {"action": "requests_accept", "request_id": "dmreq_4", "trust_sender": True})
    assert client.calls[-1][:2] == ("POST", "/direct/requests/dmreq_4/accept")
    await ex.execute("x0x_direct_messaging", {"action": "requests_drop", "request_id": "dmreq_4", "block_sender": False})
    assert client.calls[-1][:2] == ("DELETE", "/direct/requests/dmreq_4")
    await ex.execute("x0x_contacts_and_trust", {"action": "prune", "dry_run": True})
    assert client.calls[-1][:2] == ("POST", "/contacts/prune")

    # 4. Conditional & unconditional confirmation gates
    for tool_name, args in (
        ("x0x_node_status", {"action": "uninstall"}),
        ("x0x_identity", {"action": "rebuild_revocation_store"}),
        ("x0x_harness_and_riders", {"action": "riders_revoke", "token_id": "1"}),
        ("x0x_harness_and_riders", {"action": "harness_remove", "label": "claude"}),
        ("x0x_grants", {"action": "revoke", "grant_id": "gr_1"}),
        ("x0x_grants", {"action": "data_rm", "agent": "aa" * 32, "group": "g1", "store": "s1", "key": "k1"}),
        ("x0x_direct_messaging", {"action": "requests_drop", "request_id": "dmreq_4", "block_sender": True}),
        ("x0x_contacts_and_trust", {"action": "prune", "dry_run": False}),
    ):
        res = await ex.execute(tool_name, args, confirmed=False)
        assert res.get("confirmation_required") is True, (tool_name, args, res)

    # 5. Query param parity: discover uses `tag` (not `tags`), diagnostics/dm uses `agent`
    await ex.execute("x0x_named_groups", {"action": "discover", "q": "fae", "tag": "voice"})
    assert client.calls[-1][:3] == ("GET", "/groups/discover", {"q": "fae", "tag": "voice"})
    await ex.execute("x0x_network_and_diagnostics", {"action": "diagnostics", "subsystem": "dm", "agent_id": "aa" * 32})
    assert client.calls[-1][:3] == ("GET", "/diagnostics/dm", {"agent": "aa" * 32})

    # 6. SSE endpoints use bounded read_sse_events
    await ex.execute("x0x_network_and_diagnostics", {"action": "events"})
    await ex.execute("x0x_network_and_diagnostics", {"action": "peers_events"})
    await ex.execute("x0x_presence_and_discovery", {"action": "presence_events"})
    await ex.execute("x0x_direct_messaging", {"action": "events", "backfill": 5, "include_protocol": True})
    await ex.execute("x0x_harness_and_riders", {"action": "rider_events", "after_id": 0})
    assert [p for p, _ in client.sse_calls] == ["/events", "/peers/events", "/presence/events", "/direct/events", "/rider/events"]
    assert client.sse_calls[3][1] == {"backfill": 5, "include_protocol": True}

    # 7. MCP stdio start returns launch config immediately instead of blocking
    mcp_res = await ex.execute("x0x_mcp", {"action": "mcp_server_start", "label": "claude"})
    assert mcp_res["stdio"] is True
    assert mcp_res["command"] == ["x0x", "mcp", "--as", "claude"]

    # 8. Named-group secure encrypt / decrypt payload_b64 & ciphertext_b64 mapping
    await ex.execute("x0x_named_groups", {"action": "secure_encrypt", "group_id": "grp_1", "body": "hello"})
    assert client.calls[-1][:2] == ("POST", "/groups/grp_1/secure/encrypt")
    assert client.calls[-1][3] == {"payload_b64": base64.b64encode(b"hello").decode("ascii")}
    await ex.execute("x0x_named_groups", {"action": "secure_decrypt", "group_id": "grp_1", "ciphertext": "abc=="})
    assert client.calls[-1][:2] == ("POST", "/groups/grp_1/secure/decrypt")
    assert client.calls[-1][3] == {"ciphertext_b64": "abc=="}
