#!/usr/bin/env python3
"""Per-release regeneration CLI for x0x-Fae manifests, tool schemas, templates, and release diffs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_tool_schemas import build_full_catalog, build_grouped_tools  # noqa: E402
from scripts.extract_x0x_manifest import DEFAULT_X0X_REPO, extract_manifest  # noqa: E402


def _endpoint_key(ep: dict[str, Any]) -> str:
    return f"{ep['method']} {ep['path']}"


def _endpoint_params(ep: dict[str, Any]) -> set[str]:
    return set(ep.get("required_params", [])) | set(ep.get("optional_params", []))


def compute_release_diff(prev: dict[str, Any], curr: dict[str, Any]) -> dict[str, Any]:
    prev_ver = str(prev.get("x0x_version", "unknown"))
    curr_ver = str(curr.get("x0x_version", "unknown"))

    prev_eps = {_endpoint_key(ep): ep for ep in prev.get("rest_endpoints", [])}
    curr_eps = {_endpoint_key(ep): ep for ep in curr.get("rest_endpoints", [])}

    added_ep_keys = sorted(set(curr_eps) - set(prev_eps))
    removed_ep_keys = sorted(set(prev_eps) - set(curr_eps))
    modified_eps: list[dict[str, Any]] = []
    for k in sorted(set(curr_eps) & set(prev_eps)):
        p_old, p_new = _endpoint_params(prev_eps[k]), _endpoint_params(curr_eps[k])
        ext_old, ext_new = prev_eps[k].get("extensions", {}), curr_eps[k].get("extensions", {})
        if p_old != p_new or ext_old != ext_new:
            modified_eps.append({
                "endpoint": k,
                "params_added": sorted(p_new - p_old),
                "params_removed": sorted(p_old - p_new),
                "extensions_added": sorted(set(ext_new) - set(ext_old)),
            })

    prev_extra = {_endpoint_key(ep) for ep in prev.get("extra_mounted_routes", [])}
    curr_extra = {_endpoint_key(ep) for ep in curr.get("extra_mounted_routes", [])}

    prev_cli = {c["cli"] for c in prev.get("cli_subcommands", prev.get("daemonless_cli_commands", []))}
    curr_cli = {c["cli"] for c in curr.get("cli_subcommands", curr.get("daemonless_cli_commands", []))}

    prev_mcp = {m["name"] for m in prev.get("mcp_tools", [])}
    curr_mcp = {m["name"] for m in curr.get("mcp_tools", [])}

    prev_ws = prev.get("websocket_protocol", {})
    curr_ws = curr.get("websocket_protocol", {})

    config_added: dict[str, list[str]] = {}
    config_removed: dict[str, list[str]] = {}
    prev_cfg = prev.get("config_sections", {})
    curr_cfg = curr.get("config_sections", {})
    for sec in sorted(set(prev_cfg) | set(curr_cfg)):
        old_keys = set(prev_cfg.get(sec, {}).get("keys", {}).keys())
        new_keys = set(curr_cfg.get(sec, {}).get("keys", {}).keys())
        if new_keys - old_keys:
            config_added[sec] = sorted(new_keys - old_keys)
        if old_keys - new_keys:
            config_removed[sec] = sorted(old_keys - new_keys)

    return {
        "prev_release": prev_ver,
        "new_release": curr_ver,
        "counts": {
            "rest_endpoints": {"prev": len(prev_eps), "new": len(curr_eps), "delta": len(curr_eps) - len(prev_eps)},
            "extra_mounted_routes": {"prev": len(prev_extra), "new": len(curr_extra), "delta": len(curr_extra) - len(prev_extra)},
            "cli_subcommands": {"prev": len(prev_cli), "new": len(curr_cli), "delta": len(curr_cli) - len(prev_cli)},
            "daemonless_cli_commands": {
                "prev": len(prev.get("daemonless_cli_commands", [])),
                "new": len(curr.get("daemonless_cli_commands", [])),
                "delta": len(curr.get("daemonless_cli_commands", [])) - len(prev.get("daemonless_cli_commands", [])),
            },
            "mcp_tools": {"prev": len(prev_mcp), "new": len(curr_mcp), "delta": len(curr_mcp) - len(prev_mcp)},
            "websocket_endpoints": {
                "prev": len(prev_ws.get("endpoints", [])),
                "new": len(curr_ws.get("endpoints", [])),
                "delta": len(curr_ws.get("endpoints", [])) - len(prev_ws.get("endpoints", [])),
            },
            "config_sections": {"prev": len(prev_cfg), "new": len(curr_cfg), "delta": len(curr_cfg) - len(prev_cfg)},
            "plan_areas": {"prev": len(prev.get("plan_areas", [])), "new": len(curr.get("plan_areas", []))},
        },
        "endpoints_added": [{"endpoint": k, "plan_area": curr_eps[k].get("plan_area"), "cli_name": curr_eps[k].get("cli_name"), "description": curr_eps[k].get("description")} for k in added_ep_keys],
        "endpoints_removed": removed_ep_keys,
        "endpoints_modified": modified_eps,
        "extra_routes_added": sorted(curr_extra - prev_extra),
        "extra_routes_removed": sorted(prev_extra - curr_extra),
        "cli_added": sorted(curr_cli - prev_cli),
        "cli_removed": sorted(prev_cli - curr_cli),
        "mcp_tools_added": sorted(curr_mcp - prev_mcp),
        "mcp_tools_removed": sorted(prev_mcp - curr_mcp),
        "ws_endpoints_added": sorted(set(curr_ws.get("endpoints", [])) - set(prev_ws.get("endpoints", []))),
        "ws_inbound_added": sorted(set(curr_ws.get("inbound_commands", [])) - set(prev_ws.get("inbound_commands", []))),
        "ws_outbound_added": sorted(set(curr_ws.get("outbound_events", [])) - set(prev_ws.get("outbound_events", []))),
        "config_keys_added": config_added,
        "config_keys_removed": config_removed,
        "plan_area_counts": curr.get("plan_area_counts", {}),
        "release_highlights": curr.get("release_highlights", curr.get("release_063_highlights", {})),
    }


def render_diff_markdown(diff: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# x0x Release Diff: `{diff['prev_release']}` -> `{diff['new_release']}`",
        "",
        "## Surface Counts",
        "",
        "| Surface | Previous | New | Delta |",
        "|---|---:|---:|---:|",
    ]
    for name, vals in diff["counts"].items():
        delta = vals.get("delta", vals["new"] - vals["prev"])
        sign = "+" if delta > 0 else ""
        lines.append(f"| `{name}` | {vals['prev']} | {vals['new']} | {sign}{delta} |")

    lines.extend(["", "## Added REST Endpoints", ""])
    if diff["endpoints_added"]:
        for ep in diff["endpoints_added"]:
            lines.append(f"- `{ep['endpoint']}` (`{ep['plan_area']}`, CLI: `{ep.get('cli_name')}`): {ep.get('description', '')}")
    else:
        lines.append("- None")

    lines.extend(["", "## Modified REST Endpoints", ""])
    if diff["endpoints_modified"]:
        for mod in diff["endpoints_modified"]:
            lines.append(
                f"- `{mod['endpoint']}`: +params={mod['params_added']}, -params={mod['params_removed']}, +extensions={mod['extensions_added']}"
            )
    else:
        lines.append("- None")

    lines.extend(["", "## Removed REST Endpoints", ""])
    if diff["endpoints_removed"]:
        for ep in diff["endpoints_removed"]:
            lines.append(f"- `{ep}`")
    else:
        lines.append("- None")

    lines.extend(["", "## Config Keys Added", ""])
    if diff["config_keys_added"]:
        for sec, keys in sorted(diff["config_keys_added"].items()):
            lines.append(f"- `[{sec}]`: {', '.join(f'`{k}`' for k in keys)}")
    else:
        lines.append("- None")

    lines.extend(["", "## Release Highlights", ""])
    hl = diff.get("release_highlights", {})
    dm = hl.get("owner_rider_dm_2469") or {}
    if dm.get("native_in_repo"):
        lines.append(f"- **#2469 Owner-to-Rider DM**: `{dm.get('envelope_prefix')}` (`{dm.get('cli_signature')}`, field=`{dm.get('body_field')}`)")
    if hl.get("rider_apis_2516"):
        lines.append(f"- **#2516 Rider APIs ({len(hl['rider_apis_2516'])})**: {', '.join(f'`{r}`' for r in hl['rider_apis_2516'])}")
    if hl.get("direct_requests"):
        lines.append(f"- **Direct DM Requests ({len(hl['direct_requests'])})**: {', '.join(f'`{r}`' for r in hl['direct_requests'])}")

    lines.extend(["", "## PLAN-v3 22 Area Coverage Counts", ""])
    for area, count in diff.get("plan_area_counts", {}).items():
        lines.append(f"- `{area}`: {count}")
    lines.append("")
    return "\n".join(lines)


def regenerate_release(
    x0x_repo: Path,
    release: str | None,
    prev_manifest_path: Path | None,
    out_dir: Path,
    *,
    git_ref: str | None = None,
    prev_git_ref: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if prev_git_ref:
        prev_manifest = extract_manifest(x0x_repo, git_ref=prev_git_ref)
    elif prev_manifest_path and prev_manifest_path.exists():
        prev_manifest = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
    else:
        prev_manifest = {}

    manifest = extract_manifest(x0x_repo, release=release, git_ref=git_ref)
    resolved_release = str(manifest.get("x0x_version", release or "unknown"))
    manifest_path = out_dir / "x0x_capability_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    grouped = build_grouped_tools()
    full = build_full_catalog(manifest)
    (out_dir / "x0x_tools.json").write_text(json.dumps(grouped, indent=2) + "\n", encoding="utf-8")
    (out_dir / "x0x_tools_full.json").write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")

    prev_label = str(prev_manifest.get("x0x_version", "none"))
    diff = compute_release_diff(prev_manifest, manifest)
    diff["tools_grouped_count"] = len(grouped)
    diff["tools_full_count"] = len(full)

    diff_json_path = out_dir / f"release_diff_{prev_label}_to_{resolved_release}.json"
    diff_md_path = out_dir / f"release_diff_{prev_label}_to_{resolved_release}.md"
    diff_json_path.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
    diff_md_path.write_text(render_diff_markdown(diff), encoding="utf-8")

    return {
        "manifest_path": str(manifest_path),
        "tools_grouped_path": str(out_dir / "x0x_tools.json"),
        "tools_full_path": str(out_dir / "x0x_tools_full.json"),
        "diff_json_path": str(diff_json_path),
        "diff_md_path": str(diff_md_path),
        "diff": diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate x0x-Fae capability manifest, schemas, and release diff.")
    parser.add_argument("--x0x-repo", type=Path, default=DEFAULT_X0X_REPO)
    parser.add_argument("--release", type=str, default=None, help="Optional release label override (defaults to Cargo.toml version)")
    parser.add_argument("--git-ref", type=str, default=None, help="Optional git tag/commit in --x0x-repo (e.g. v0.63.0, v0.64.0)")
    parser.add_argument("--prev-manifest", type=Path, default=None)
    parser.add_argument("--prev-git-ref", type=str, default=None, help="Optional previous git tag/commit to extract diff baseline from")
    parser.add_argument("--out-dir", type=Path, default=Path("schemas"))
    args = parser.parse_args()

    res = regenerate_release(
        args.x0x_repo,
        args.release,
        args.prev_manifest,
        args.out_dir,
        git_ref=args.git_ref,
        prev_git_ref=args.prev_git_ref,
    )
    diff = res["diff"]
    print(
        f"Regenerated {diff['new_release']} in {args.out_dir}: "
        f"{diff['counts']['rest_endpoints']['new']} REST endpoints "
        f"(+{len(diff['endpoints_added'])} / -{len(diff['endpoints_removed'])}), "
        f"{diff['tools_grouped_count']} grouped tools, {diff['tools_full_count']} full tools. "
        f"Diff: {res['diff_json_path']} & {res['diff_md_path']}"
    )


if __name__ == "__main__":
    main()
