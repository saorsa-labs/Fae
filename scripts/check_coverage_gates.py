#!/usr/bin/env python3
"""Runnable 0.63 coverage and schema alignment gate checker."""

from __future__ import annotations

import argparse
import inspect
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bridge.tool_executor import X0xToolExecutor  # noqa: E402
from dataset.templates_063 import build_target_catalog, generate_trajectory_for_target  # noqa: E402
from scripts.extract_x0x_manifest import PLAN_V3_AREAS  # noqa: E402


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

    # Gate 2: Tool executor alignment with x0x_tools.json (0 schema mismatches)
    executor_errors: list[str] = []
    for tname, tdef in tool_map.items():
        handler = getattr(X0xToolExecutor, f"_handle_{tname}", None)
        if handler is None:
            executor_errors.append(f"X0xToolExecutor missing _handle_{tname}")
            continue
        src = inspect.getsource(handler)
        acts = tdef["function"]["parameters"]["properties"].get("action", {}).get("enum", [])
        for act in acts:
            if act not in src:
                executor_errors.append(f"X0xToolExecutor._handle_{tname} does not reference action '{act}'")
    gates["executor_schema_alignment"] = {"passed": len(executor_errors) == 0, "errors": executor_errors}
    failures.extend(executor_errors)

    # Gate 3: 100% Endpoint & CLI template coverage + schema validation + 0 JSON parse failures
    all_endpoints = [f"{ep['method']} {ep['path']}" for ep in manifest.get("rest_endpoints", []) + manifest.get("extra_mounted_routes", [])]
    all_clis = [c["cli"] for c in manifest.get("cli_subcommands", [])]
    targets = build_target_catalog(manifest)

    rng = random.Random(42)
    covered_eps: set[str] = set()
    covered_clis: set[str] = set()
    template_schema_errors: list[str] = []
    template_json_errors: list[str] = []

    for t in targets:
        try:
            traj = generate_trajectory_for_target(t, rng)
            encoded = json.dumps(traj)
            decoded = json.loads(encoded)
        except Exception as exc:
            template_json_errors.append(f"{t['id']}: {exc}")
            continue
        covered_eps.update(decoded.get("covered_endpoints", []))
        covered_clis.update(decoded.get("covered_cli", []))
        for tc in decoded.get("expected_tool_calls", []):
            template_schema_errors.extend(validate_tool_call(tc["name"], tc.get("arguments", {}), tool_map))
        for msg in decoded.get("messages", []):
            for tc in msg.get("tool_calls", []):
                try:
                    args = json.loads(tc["function"]["arguments"])
                except Exception as exc:
                    template_json_errors.append(f"{t['id']} tool_call JSON error: {exc}")
                    continue
                template_schema_errors.extend(validate_tool_call(tc["function"]["name"], args, tool_map))

    unmapped_eps = sorted(set(all_endpoints) - covered_eps)
    unmapped_clis = sorted(set(all_clis) - covered_clis)
    cov_errors: list[str] = []
    if unmapped_eps:
        cov_errors.append(f"unmapped endpoints ({len(unmapped_eps)}): {unmapped_eps[:10]}")
    if unmapped_clis:
        cov_errors.append(f"unmapped CLI commands ({len(unmapped_clis)}): {unmapped_clis[:10]}")
    if template_schema_errors:
        cov_errors.append(f"template schema mismatches ({len(template_schema_errors)}): {template_schema_errors[:10]}")
    if template_json_errors:
        cov_errors.append(f"template JSON parse failures ({len(template_json_errors)}): {template_json_errors[:10]}")

    gates["endpoint_and_cli_template_coverage"] = {
        "passed": len(cov_errors) == 0,
        "total_endpoints": len(all_endpoints),
        "covered_endpoints": len(covered_eps & set(all_endpoints)),
        "unmapped_endpoints": unmapped_eps,
        "total_cli": len(all_clis),
        "covered_cli": len(covered_clis & set(all_clis)),
        "unmapped_cli": unmapped_clis,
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
    parser = argparse.ArgumentParser(description="Verify x0x-Fae 0.63 capability, schema, and dataset coverage gates.")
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
