"""Schema and manifest completeness tests for x0x 0.63."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_capability_manifest_covers_063_and_all_22_plan_areas():
    m = json.loads((ROOT / "schemas" / "x0x_capability_manifest.json").read_text(encoding="utf-8"))
    assert m["x0x_version"] == "0.63.0"
    assert m["cargo_version"] == "0.63.0"
    assert m["rest_endpoint_count"] == 249
    assert len(m["categories"]) == 25
    assert m["extra_mounted_route_count"] == 6
    assert len(m["config_sections"]) == 19
    assert len(m["plan_areas"]) == 22
    assert all(m["plan_area_counts"][a] > 0 for a in m["plan_areas"])
    assert m["release_highlights"]["owner_rider_dm_2469"]["native_in_repo"] is False
    assert len(m["release_highlights"]["rider_apis_2516"]) == 12
    assert m["fae_synthetic_and_non_native_surfaces"]["companion_cli"]["native_in_x0x_cli"] is False
    assert m["fae_synthetic_and_non_native_surfaces"]["wallet_and_payments"]["native_x0x_endpoint"] is False


def test_grouped_tools_schema_is_valid_openai_format():
    tools = json.loads((ROOT / "schemas" / "x0x_tools.json").read_text(encoding="utf-8"))
    assert len(tools) == 29
    names = set()
    for t in tools:
        assert t["type"] == "function"
        fn = t["function"]
        assert fn["name"] not in names
        names.add(fn["name"])
        assert fn["parameters"]["type"] == "object"
        assert "properties" in fn["parameters"]
    assert {
        "fae_diary",
        "fae_circle",
        "x0x_config",
        "x0x_calls",
        "x0x_direct_messaging",
        "x0x_harness_and_riders",
        "x0x_websocket",
        "x0x_ai_gateway",
        "x0x_mcp",
        "x0x_api_request",
    } <= names
