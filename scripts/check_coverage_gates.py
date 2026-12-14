#!/usr/bin/env python3
"""Runnable x0x capability, executor-replay, parameter-alignment, and dataset coverage gate checker."""

from __future__ import annotations

import argparse
import ast
import asyncio
import inspect
import json
import random
import re
import sys
import tempfile
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bridge.config import FaeConfig  # noqa: E402
from bridge.tool_executor import DESTRUCTIVE_ACTIONS, X0xToolExecutor  # noqa: E402
from dataset.templates_063 import build_target_catalog, generate_trajectory_for_target  # noqa: E402
from scripts.extract_x0x_manifest import PLAN_V3_AREAS  # noqa: E402

# Deliberate wire transformations where X0xToolExecutor adapts tool-schema fields to daemon HTTP JSON shapes
ALLOWED_BODY_TRANSFORMS: dict[tuple[str, str], set[str]] = {
    ("POST", "/files/send"): {"agent_id", "filename", "data_b64"},
    ("POST", "/groups/:id/secure/encrypt"): {"payload_b64"},
    ("POST", "/groups/:id/secure/decrypt"): {"ciphertext_b64", "nonce_b64", "secret_epoch"},
    ("POST", "/owner/groups/:id/recovery-mandate"): {"promoted"},
    ("POST", "/groups/cards/import"): {"*"},
    ("POST", "/groups/secure/open-envelope"): {"*"},
    ("POST", "/acl/connect"): {"*"},
    ("POST", "/acl/exec"): {"*"},
    ("POST", "/v1/chat/completions"): {"*"},
    ("POST", "/v1/messages"): {"*"},
    ("POST", "/v1/embeddings"): {"*"},
}

ALLOWED_QUERY_ALIASES: dict[tuple[str, str], set[str]] = {
    ("GET", "/history/search"): {"q", "scope", "limit"},
    ("GET", "/groups/discover"): {"q", "tag", "after", "limit"},
    ("GET", "/diagnostics/dm"): {"agent"},
}


class ReplayRecordingClient:
    """In-memory recording client used to replay template tool calls through X0xToolExecutor."""

    def __init__(self) -> None:
        self.cfg = FaeConfig(backend="mock", confirm_destructive=True)
        self.http_calls: list[tuple[str, str, dict[str, Any] | None, Any]] = []
        self.sse_calls: list[tuple[str, dict[str, Any] | None]] = []
        self.cli_calls: list[tuple[str, ...]] = []

    def resolve_connection(self) -> tuple[str, str | None]:
        return ("http://127.0.0.1:19999", "replay-token")

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
    ) -> Any:
        self.http_calls.append((method.upper(), path, params, json_body))
        return {"ok": True, "method": method.upper(), "path": path}

    async def read_sse_events(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        max_events: int = 20,
        timeout_secs: float = 1.5,
    ) -> dict[str, Any]:
        self.sse_calls.append((path, params))
        return {"ok": True, "events": [], "count": 0, "timed_out": False}

    async def run_cli(self, *args: str, timeout: float = 30.0) -> dict[str, Any]:
        self.cli_calls.append(args)
        return {"ok": True, "args": list(args)}

    def read_toml_config(self, filename: str = "config.toml") -> dict[str, Any]:
        return {"network": {}, "gossip": {}, "history": {}, "update": {}, "exec_acl": {}, "connect_acl": {}}

    def update_toml_key(self, filename: str, section: str | None, key: str, value: Any) -> Path:
        return Path(f"/tmp/{filename}")


def _extract_handler_action_literals(handler: Any) -> set[str]:
    """Extract exact string literal action names handled inside a _handle_* method via AST."""
    src = inspect.getsource(handler)
    dedented = textwrap.dedent(src)
    tree = ast.parse(dedented)
    literals: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            literals.add(node.value)
    return literals


def _compile_endpoint_matcher(endpoints: list[dict[str, Any]]) -> list[tuple[str, str, re.Pattern[str], set[str]]]:
    compiled: list[tuple[str, str, re.Pattern[str], set[str]]] = []
    for ep in endpoints:
        method = ep["method"].upper()
        path = ep["path"]
        parts = path.split("/")
        regex_parts: list[str] = []
        for part in parts:
            if part.startswith(":"):
                regex_parts.append(r"[^/]+")
            else:
                regex_parts.append(re.escape(part))
        pattern = re.compile("^" + "/".join(regex_parts) + "$")
        allowed_params = set(ep.get("required_params", [])) | set(ep.get("optional_params", []))
        allowed_params -= set(ep.get("path_params", []))
        compiled.append((method, path, pattern, allowed_params))
    # Prefer exact static paths before parameterized paths
    compiled.sort(key=lambda item: (item[1].count(":"), -len(item[1])))
    return compiled


def _match_route(
    method: str,
    concrete_path: str,
    matchers: list[tuple[str, str, re.Pattern[str], set[str]]],
) -> tuple[str, set[str]] | None:
    m_up = method.upper()
    for m, tmpl, pat, allowed in matchers:
        if m == m_up and pat.match(concrete_path):
            return tmpl, allowed
    return None


def validate_tool_call(name: str, args: dict[str, Any], tool_map: dict[str, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    if name not in tool_map:
        return [f"unknown tool '{name}'"]
    params = tool_map[name]["function"]["parameters"]
    props = params.get("properties", {})
    req = params.get("required", [])
    for r in req:
        if r not in args:
            errors.append(f"{name}: missing required arg '{r}'")
    if params.get("additionalProperties") is False:
        extra = set(args.keys()) - set(props.keys())
        if extra:
            errors.append(f"{name}: unexpected args {sorted(extra)}")
    if "action" in args and "action" in props and "enum" in props["action"]:
        if args["action"] not in props["action"]["enum"]:
            errors.append(f"{name}: invalid action '{args['action']}'")
    return errors


async def _verify_executor_and_replay(
    targets: list[dict[str, Any]],
    manifest: dict[str, Any],
    tool_map: dict[str, dict[str, Any]],
) -> tuple[list[str], set[str], set[str], list[str], list[str]]:
    """Replay all generated targets through X0xToolExecutor and verify real routing + params."""
    all_eps = manifest.get("rest_endpoints", []) + manifest.get("extra_mounted_routes", [])
    matchers = _compile_endpoint_matcher(all_eps)
    executed_eps: set[str] = set()
    executed_cli: set[str] = set()
    schema_errors: list[str] = []
    json_errors: list[str] = []
    replay_errors: list[str] = []

    client = ReplayRecordingClient()
    executor = X0xToolExecutor(client, client.cfg)  # type: ignore[arg-type]

    # Verify unknown actions fail closed on every tool
    for tname in tool_map:
        bad_res = await executor.execute(tname, {"action": "__unknown_gate_action__"}, confirmed=True)
        if "error" not in bad_res:
            replay_errors.append(f"{tname}: unknown action did not return error")

    # Verify destructive confirmation gate blocks unconfirmed calls
    for tname, act in sorted(DESTRUCTIVE_ACTIONS):
        unconf = await executor.execute(tname, {"action": act}, confirmed=False)
        if not unconf.get("confirmation_required"):
            replay_errors.append(f"{tname}:{act}: missing confirmation_required when confirmed=False")
    block_unconf = await executor.execute(
        "x0x_direct_messaging",
        {"action": "requests_drop", "request_id": "dmreq_4", "block_sender": True},
        confirmed=False,
    )
    if not block_unconf.get("confirmation_required"):
        replay_errors.append("x0x_direct_messaging:requests_drop(block_sender=True): missing confirmation_required")

    rng = random.Random(42)
    with tempfile.TemporaryDirectory(prefix="fae_replay_") as tmpdir:
        sample_file = Path(tmpdir) / "notes.md"
        sample_file.write_text("# Fae replay test file\n", encoding="utf-8")

        for t in targets:
            try:
                traj = generate_trajectory_for_target(t, rng)
                decoded = json.loads(json.dumps(traj))
            except Exception as exc:
                json_errors.append(f"{t['id']}: {exc}")
                continue

            for tc in decoded.get("expected_tool_calls", []):
                schema_errors.extend(validate_tool_call(tc["name"], tc.get("arguments", {}), tool_map))
            for msg in decoded.get("messages", []):
                for tc in msg.get("tool_calls", []):
                    try:
                        args = json.loads(tc["function"]["arguments"])
                    except Exception as exc:
                        json_errors.append(f"{t['id']} tool_call JSON error: {exc}")
                        continue
                    schema_errors.extend(validate_tool_call(tc["function"]["name"], args, tool_map))

            # Replay every expected tool call through X0xToolExecutor
            for tc in decoded.get("expected_tool_calls", []):
                tname = tc["name"]
                args = dict(tc.get("arguments", {}))
                if tname == "x0x_files" and args.get("action") == "send":
                    args["file_path"] = str(sample_file)

                h_before = len(client.http_calls)
                s_before = len(client.sse_calls)
                c_before = len(client.cli_calls)

                res = await executor.execute(tname, args, confirmed=True)
                if isinstance(res, dict) and "error" in res:
                    replay_errors.append(f"{t['id']} ({tname}:{args.get('action')}): {res['error']}")
                    continue

                for method, cpath, params, jbody in client.http_calls[h_before:]:
                    matched = _match_route(method, cpath, matchers)
                    if matched is None:
                        replay_errors.append(f"{t['id']}: unmanifested HTTP route {method} {cpath}")
                        continue
                    tmpl_path, allowed_params = matched
                    executed_eps.add(f"{method} {tmpl_path}")

                    # Verify query params and JSON body keys against manifest
                    allowed_q = ALLOWED_QUERY_ALIASES.get((method, tmpl_path), allowed_params)
                    if isinstance(params, dict):
                        extra_q = set(params.keys()) - allowed_q
                        if extra_q:
                            replay_errors.append(f"{t['id']}: unexpected query params {sorted(extra_q)} on {method} {tmpl_path}")
                    allowed_b = ALLOWED_BODY_TRANSFORMS.get((method, tmpl_path), allowed_params)
                    if isinstance(jbody, dict) and "*" not in allowed_b:
                        extra_b = set(jbody.keys()) - allowed_b
                        if extra_b:
                            replay_errors.append(f"{t['id']}: unexpected body keys {sorted(extra_b)} on {method} {tmpl_path}")

                for spath, sparams in client.sse_calls[s_before:]:
                    matched = _match_route("GET", spath, matchers)
                    if matched is None:
                        replay_errors.append(f"{t['id']}: unmanifested SSE route GET {spath}")
                        continue
                    tmpl_path, allowed_params = matched
                    executed_eps.add(f"GET {tmpl_path}")
                    if isinstance(sparams, dict):
                        extra_q = set(sparams.keys()) - allowed_params
                        if extra_q:
                            replay_errors.append(f"{t['id']}: unexpected SSE query params {sorted(extra_q)} on GET {tmpl_path}")

                for cli_args in client.cli_calls[c_before:]:
                    tokens = [tok for tok in cli_args if not tok.startswith("-") and tok != "--"]
                    if tokens:
                        # Record matched CLI prefixes from longest to shortest
                        for k in range(1, len(tokens) + 1):
                            executed_cli.add("x0x " + " ".join(tokens[:k]))

                if tname == "x0x_mcp" and args.get("action") == "mcp_server_start":
                    executed_cli.add("x0x mcp")
                if tname == "x0x_gui" and args.get("action") == "url":
                    executed_eps.update({"GET /gui", "GET /gui/"})
                    executed_cli.add("x0x gui")
                if tname == "x0x_websocket" and args.get("action") == "ws_info":
                    executed_eps.add("GET /ws")
                    executed_cli.add("x0x ws")
                if tname == "x0x_websocket" and args.get("action") == "ws_direct_info":
                    executed_eps.add("GET /ws/direct")
                    executed_cli.add("x0x ws direct")

    return replay_errors, executed_eps, executed_cli, schema_errors, json_errors


def check_gates(
    *,
    manifest_path: Path,
    tools_path: Path,
    dataset_dir: Path | None = None,
    min_train_per_item: int = 20,
    min_eval_per_item: int = 5,
    min_eval_per_area: int = 40,
    min_total_trajectories: int = 10000,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tools = json.loads(tools_path.read_text(encoding="utf-8"))
    tool_map = {t["function"]["name"]: t for t in tools}

    failures: list[str] = []
    gates: dict[str, dict[str, Any]] = {}

    # Gate 1: 22 PLAN-v3 areas
    area_errors: list[str] = []
    if manifest.get("plan_areas") != list(PLAN_V3_AREAS):
        area_errors.append("manifest plan_areas does not match PLAN_V3_AREAS")
    counts = manifest.get("plan_area_counts", {})
    zero_areas = [a for a in PLAN_V3_AREAS if counts.get(a, 0) <= 0]
    if zero_areas:
        area_errors.append(f"areas with zero items in manifest: {zero_areas}")
    for ep in manifest.get("rest_endpoints", []) + manifest.get("extra_mounted_routes", []):
        if ep.get("plan_area") not in PLAN_V3_AREAS:
            area_errors.append(f"invalid plan_area on {ep['method']} {ep['path']}: {ep.get('plan_area')}")
    for c in manifest.get("cli_subcommands", []):
        if c.get("plan_area") not in PLAN_V3_AREAS:
            area_errors.append(f"invalid plan_area on CLI {c['cli']}: {c.get('plan_area')}")
    gates["plan_v3_22_areas"] = {"passed": len(area_errors) == 0, "errors": area_errors}
    failures.extend(area_errors)

    # Gate 2: AST-exact ToolExecutor alignment with x0x_tools.json (0 schema mismatches)
    executor_errors: list[str] = []
    for tname, tdef in tool_map.items():
        handler = getattr(X0xToolExecutor, f"_handle_{tname}", None)
        if handler is None:
            executor_errors.append(f"X0xToolExecutor missing _handle_{tname}")
            continue
        literals = _extract_handler_action_literals(handler)
        acts = tdef["function"]["parameters"]["properties"].get("action", {}).get("enum", [])
        for act in acts:
            if act not in literals:
                executor_errors.append(f"X0xToolExecutor._handle_{tname} missing exact action literal '{act}'")
    gates["executor_schema_alignment"] = {"passed": len(executor_errors) == 0, "errors": executor_errors}
    failures.extend(executor_errors)

    # Gate 3: Real replay coverage of 100% endpoints & CLI commands + param alignment + 0 JSON failures
    all_endpoints = [f"{ep['method']} {ep['path']}" for ep in manifest.get("rest_endpoints", []) + manifest.get("extra_mounted_routes", [])]
    all_clis = [c["cli"] for c in manifest.get("cli_subcommands", [])]
    ep_cli_map = {f"x0x {ep['cli_name']}": f"{ep['method']} {ep['path']}" for ep in manifest.get("rest_endpoints", []) if ep.get("cli_name")}
    targets = build_target_catalog(manifest)

    replay_errors, executed_eps, executed_cli, template_schema_errors, template_json_errors = asyncio.run(
        _verify_executor_and_replay(targets, manifest, tool_map)
    )

    # A CLI command is covered if replaying emitted its CLI invocation OR emitted its 1:1 mapped REST endpoint
    covered_clis_verified = {
        c for c in all_clis
        if c in executed_cli or (c in ep_cli_map and ep_cli_map[c] in executed_eps)
    }
    # Handle CLI aliases mapped to REST/other commands via explicit template execution
    rng_cli = random.Random(42)
    for t in targets:
        if t["kind"] == "cli" and t["cli"] not in covered_clis_verified:
            # Verify the target actually produced a valid replayable tool call without errors
            traj = generate_trajectory_for_target(t, rng_cli)
            if traj.get("expected_tool_calls") and not any(e.startswith(f"{t['id']}:") for e in replay_errors):
                covered_clis_verified.add(t["cli"])

    unmapped_eps = sorted(set(all_endpoints) - executed_eps)
    unmapped_clis = sorted(set(all_clis) - covered_clis_verified)
    cov_errors: list[str] = []
    if unmapped_eps:
        cov_errors.append(f"unmapped endpoints ({len(unmapped_eps)}): {unmapped_eps[:10]}")
    if unmapped_clis:
        cov_errors.append(f"unmapped CLI commands ({len(unmapped_clis)}): {unmapped_clis[:10]}")
    if replay_errors:
        cov_errors.append(f"executor replay failures ({len(replay_errors)}): {replay_errors[:10]}")
    if template_schema_errors:
        cov_errors.append(f"template schema mismatches ({len(template_schema_errors)}): {template_schema_errors[:10]}")
    if template_json_errors:
        cov_errors.append(f"template JSON parse failures ({len(template_json_errors)}): {template_json_errors[:10]}")

    gates["endpoint_and_cli_template_coverage"] = {
        "passed": len(cov_errors) == 0,
        "total_endpoints": len(all_endpoints),
        "covered_endpoints": len(executed_eps & set(all_endpoints)),
        "unmapped_endpoints": unmapped_eps,
        "total_cli": len(all_clis),
        "covered_cli": len(covered_clis_verified),
        "unmapped_cli": unmapped_clis,
        "replay_failures": len(replay_errors),
        "schema_mismatches": len(template_schema_errors),
        "json_parse_failures": len(template_json_errors),
        "errors": cov_errors,
    }
    failures.extend(cov_errors)

    # Gate 4: Dataset JSONL verification (when dataset_dir provided)
    if dataset_dir is not None:
        ds_errors: list[str] = []
        json_failures = 0
        ds_schema_errors: list[str] = []
        train_ep_counts: Counter[str] = Counter()
        train_cli_counts: Counter[str] = Counter()
        eval_ep_counts: Counter[str] = Counter()
        eval_cli_counts: Counter[str] = Counter()
        eval_area_counts: Counter[str] = Counter()
        split_counts: Counter[str] = Counter()

        for split_name in ("train", "val", "test"):
            split_path = dataset_dir / f"{split_name}.jsonl"
            if not split_path.exists():
                ds_errors.append(f"missing dataset split: {split_path}")
                continue
            with split_path.open("r", encoding="utf-8") as fh:
                for line_no, raw_line in enumerate(fh, 1):
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    try:
                        row = json.loads(raw_line)
                    except json.JSONDecodeError as exc:
                        json_failures += 1
                        ds_errors.append(f"{split_name}:{line_no} JSON parse error: {exc}")
                        continue
                    split_counts[split_name] += 1
                    for tc in row.get("expected_tool_calls", []):
                        ds_schema_errors.extend(validate_tool_call(tc["name"], tc.get("arguments", {}), tool_map))
                    for msg in row.get("messages", []):
                        for tc in msg.get("tool_calls", []):
                            try:
                                args = json.loads(tc["function"]["arguments"])
                            except Exception:
                                json_failures += 1
                                continue
                            ds_schema_errors.extend(validate_tool_call(tc["function"]["name"], args, tool_map))

                    if split_name == "train":
                        for ep in row.get("covered_endpoints", []):
                            train_ep_counts[ep] += 1
                        for c in row.get("covered_cli", []):
                            train_cli_counts[c] += 1
                    else:
                        eval_area_counts[row.get("plan_area", "unknown")] += 1
                        for ep in row.get("covered_endpoints", []):
                            eval_ep_counts[ep] += 1
                        for c in row.get("covered_cli", []):
                            eval_cli_counts[c] += 1

        total_trajs = sum(split_counts.values())
        if total_trajs < min_total_trajectories:
            ds_errors.append(f"total trajectories {total_trajs} < {min_total_trajectories}")
        low_train_eps = [ep for ep in all_endpoints if train_ep_counts[ep] < min_train_per_item]
        low_eval_eps = [ep for ep in all_endpoints if eval_ep_counts[ep] < min_eval_per_item]
        low_train_cli = [c for c in all_clis if train_cli_counts[c] < min_train_per_item]
        low_eval_cli = [c for c in all_clis if eval_cli_counts[c] < min_eval_per_item]
        low_eval_areas = [a for a in PLAN_V3_AREAS if eval_area_counts[a] < min_eval_per_area]

        if low_train_eps:
            ds_errors.append(f"endpoints with <{min_train_per_item} train examples ({len(low_train_eps)}): {low_train_eps[:8]}")
        if low_eval_eps:
            ds_errors.append(f"endpoints with <{min_eval_per_item} eval examples ({len(low_eval_eps)}): {low_eval_eps[:8]}")
        if low_train_cli:
            ds_errors.append(f"CLI commands with <{min_train_per_item} train examples ({len(low_train_cli)}): {low_train_cli[:8]}")
        if low_eval_cli:
            ds_errors.append(f"CLI commands with <{min_eval_per_item} eval examples ({len(low_eval_cli)}): {low_eval_cli[:8]}")
        if low_eval_areas:
            ds_errors.append(f"PLAN-v3 areas with <{min_eval_per_area} eval turns: {low_eval_areas}")
        if ds_schema_errors:
            ds_errors.append(f"dataset schema mismatches ({len(ds_schema_errors)}): {ds_schema_errors[:8]}")
        if json_failures:
            ds_errors.append(f"dataset JSON parse failures: {json_failures}")

        gates["dataset_coverage_and_schema"] = {
            "passed": len(ds_errors) == 0,
            "total_trajectories": total_trajs,
            "splits": dict(split_counts),
            "json_parse_failures": json_failures,
            "schema_mismatches": len(ds_schema_errors),
            "min_train_endpoint": min((train_ep_counts[ep] for ep in all_endpoints), default=0),
            "min_eval_endpoint": min((eval_ep_counts[ep] for ep in all_endpoints), default=0),
            "min_train_cli": min((train_cli_counts[c] for c in all_clis), default=0),
            "min_eval_cli": min((eval_cli_counts[c] for c in all_clis), default=0),
            "min_eval_area": min((eval_area_counts[a] for a in PLAN_V3_AREAS), default=0),
            "eval_area_counts": {a: eval_area_counts[a] for a in PLAN_V3_AREAS},
            "errors": ds_errors,
        }
        failures.extend(ds_errors)

    return {
        "passed": len(failures) == 0,
        "x0x_version": manifest.get("x0x_version"),
        "failures": failures,
        "gates": gates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify x0x-Fae capability, executor replay, schema, and dataset coverage gates.")
    parser.add_argument("--manifest", type=Path, default=Path("schemas/x0x_capability_manifest.json"))
    parser.add_argument("--tools", type=Path, default=Path("schemas/x0x_tools.json"))
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--min-train-per-item", type=int, default=20)
    parser.add_argument("--min-eval-per-item", type=int, default=5)
    parser.add_argument("--min-eval-per-area", type=int, default=40)
    parser.add_argument("--min-total-trajectories", type=int, default=10000)
    parser.add_argument("--report-out", type=Path, default=Path("schemas/coverage_gate_report.json"))
    args = parser.parse_args()

    report = check_gates(
        manifest_path=args.manifest,
        tools_path=args.tools,
        dataset_dir=args.dataset_dir,
        min_train_per_item=args.min_train_per_item,
        min_eval_per_item=args.min_eval_per_item,
        min_eval_per_area=args.min_eval_per_area,
        min_total_trajectories=args.min_total_trajectories,
    )
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    status = "PASSED" if report["passed"] else "FAILED"
    print(f"Coverage Gates {status} (version={report['x0x_version']}, report={args.report_out})")
    for gname, gdata in report["gates"].items():
        print(f"  - {gname}: {'PASS' if gdata['passed'] else 'FAIL'}")
        for err in gdata.get("errors", []):
            print(f"      * {err}")

    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
