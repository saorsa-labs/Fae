"""Tests for per-release regeneration, coverage gates, unmapped-endpoint failure, and 0.63 executor actions."""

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
    def __init__(self) -> None:
        self.cfg = FaeConfig(backend="mock")
        self.calls: list[tuple[str, str, Any, Any]] = []
        self.cli_calls: list[tuple[str, ...]] = []

    def resolve_connection(self) -> tuple[str, str | None]:
        return ("http://127.0.0.1:19999", "fake-token")

    async def request(self, method: str, path: str, *, params=None, json_body=None) -> Any:
        self.calls.append((method, path, params, json_body))
        return {"ok": True, "method": method, "path": path}

    async def run_cli(self, *args: str, timeout: float = 30.0) -> dict[str, Any]:
        self.cli_calls.append(args)
        return {"ok": True, "args": list(args)}


def test_coverage_gates_pass_on_committed_schemas():
    report = check_gates(
        manifest_path=ROOT / "schemas" / "x0x_capability_manifest.json",
        tools_path=ROOT / "schemas" / "x0x_tools.json",
    )
    assert report["passed"] is True, report["failures"]
    assert report["gates"]["plan_v3_22_areas"]["passed"] is True
    assert report["gates"]["executor_schema_alignment"]["passed"] is True
    assert report["gates"]["endpoint_and_cli_template_coverage"]["unmapped_endpoints"] == []
    assert report["gates"]["endpoint_and_cli_template_coverage"]["unmapped_cli"] == []
    assert report["gates"]["endpoint_and_cli_template_coverage"]["schema_mismatches"] == 0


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


def test_regenerate_release_and_diff_report(tmp_path: Path):
    if not X0X_REF.exists():
        pytest.skip("x0x-main-ref checkout not present")
    prev_manifest = json.loads((ROOT / "schemas" / "x0x_capability_manifest.json").read_text(encoding="utf-8"))
    prev_manifest["x0x_version"] = "0.62.1"
    prev_manifest["rest_endpoints"] = [
        ep for ep in prev_manifest["rest_endpoints"] if not ep["path"].startswith("/direct/requests")
    ]
    prev_path = tmp_path / "prev_0.62.1.json"
    prev_path.write_text(json.dumps(prev_manifest), encoding="utf-8")

    out_dir = tmp_path / "out_schemas"
    res = regenerate_release(X0X_REF, "0.63", prev_path, out_dir)
    diff = res["diff"]
    assert diff["prev_release"] == "0.62.1"
    assert diff["new_release"] == "0.63"
    added = {e["endpoint"] for e in diff["endpoints_added"]}
    assert added == {
        "GET /direct/requests",
        "POST /direct/requests/:id/accept",
        "DELETE /direct/requests/:id",
    }
    assert Path(res["diff_json_path"]).exists()
    assert Path(res["diff_md_path"]).exists()
    assert "#2469" in Path(res["diff_md_path"]).read_text(encoding="utf-8")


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
async def test_executor_063_actions_owner_rider_dm_and_rider_apis():
    client = RecordingFakeClient()
    ex = X0xToolExecutor(client)  # type: ignore[arg-type]

    # #2469 owner-to-rider DM envelope
    r_dm = await ex.execute(
        "x0x_direct_messaging",
        {"action": "send_to_rider", "agent_id": "aa" * 32, "to_rider": "bb" * 32, "payload": "Ping rider"},
    )
    assert r_dm["ok"] is True
    method, path, _params, body = client.calls[-1]
    assert (method, path) == ("POST", "/direct/send")
    assert body["to_rider"] == "bb" * 32
    decoded_env = json.loads(base64.b64decode(body["payload"]).decode("utf-8"))
    assert decoded_env["content_type"] == "application/x0x-owner-rider-dm+json"
    assert decoded_env["version"] == 1
    assert decoded_env["target_sub_agent_id"] == "bb" * 32

    # 0.63 /direct/requests*
    await ex.execute("x0x_direct_messaging", {"action": "requests_list", "limit": 10})
    assert client.calls[-1][:2] == ("GET", "/direct/requests")
    await ex.execute("x0x_direct_messaging", {"action": "requests_accept", "request_id": "dmreq_4", "trust_sender": True})
    assert client.calls[-1][:2] == ("POST", "/direct/requests/dmreq_4/accept")
    await ex.execute("x0x_direct_messaging", {"action": "requests_drop", "request_id": "dmreq_4", "block_sender": False})
    assert client.calls[-1][:2] == ("DELETE", "/direct/requests/dmreq_4")

    # #2516 rider APIs + new grouped tools
    await ex.execute("x0x_harness_and_riders", {"action": "rider_ack", "up_to_id": 5})
    assert client.calls[-1][:2] == ("POST", "/rider/inbox/ack")
    await ex.execute("x0x_harness_and_riders", {"action": "rider_status", "state": "busy"})
    assert client.calls[-1][:2] == ("POST", "/rider/status")
    await ex.execute("x0x_harness_and_riders", {"action": "rider_veto", "target_sub_agent_id": "cc" * 32, "family_id": 2, "reason": "loop_detected"})
    assert client.calls[-1][:2] == ("POST", "/rider/veto")
    await ex.execute("x0x_websocket", {"action": "sessions"})
    assert client.calls[-1][:2] == ("GET", "/ws/sessions")
    await ex.execute("x0x_ai_gateway", {"action": "models"})
    assert client.calls[-1][:2] == ("GET", "/v1/models")
    await ex.execute("x0x_mcp", {"action": "x0x_who"})
    assert client.calls[-1][:2] == ("GET", "/rider/directory")

    # Named-group secure encrypt / decrypt payload_b64 & ciphertext_b64 mapping
    await ex.execute("x0x_named_groups", {"action": "secure_encrypt", "group_id": "grp_1", "body": "hello"})
    assert client.calls[-1][:2] == ("POST", "/groups/grp_1/secure/encrypt")
    assert client.calls[-1][3] == {"payload_b64": base64.b64encode(b"hello").decode("ascii")}
    await ex.execute("x0x_named_groups", {"action": "secure_decrypt", "group_id": "grp_1", "ciphertext": "abc=="})
    assert client.calls[-1][:2] == ("POST", "/groups/grp_1/secure/decrypt")
    assert client.calls[-1][3] == {"ciphertext_b64": "abc=="}
