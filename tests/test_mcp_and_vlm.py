"""Tests for zero-dependency MCP JSON-RPC protocol and mocked VLM critic."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import (  # noqa: E402
    apply_attack,
    build_synthetic_pdf,
    compose_figure_grid,
    generate_microscopy_panel,
)

from figsleuth.mcp_server import handle_jsonrpc_message  # noqa: E402
from figsleuth.models import AuditConfig, Severity  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402


def test_mcp_initialize_list_and_scan_paper(tmp_path: Path):
    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "figsleuth"

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert "scan_paper" in tool_names
    assert "scan_folder" in tool_names

    base = generate_microscopy_panel(777, style="fluorescence")
    pdf = build_synthetic_pdf(
        tmp_path / "mcp_test.pdf",
        [[compose_figure_grid([base, apply_attack(base, "rot_180")], cols=2)]],
        add_repeated_logo=False,
    )
    call_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "scan_paper",
                "arguments": {
                    "path": str(pdf),
                    "html_report_path": str(tmp_path / "mcp_report.html"),
                },
            },
        }
    )
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["summary"]["total_matches"] == 1
    assert (tmp_path / "mcp_report.html").exists()


def test_mocked_vlm_critic_attaches_verdict(tmp_path: Path):
    base = generate_microscopy_panel(888, style="fluorescence")
    pdf = build_synthetic_pdf(
        tmp_path / "vlm_test.pdf",
        [[compose_figure_grid([base, apply_attack(base, "flip_vertical")], cols=2)]],
        add_repeated_logo=False,
    )
    fake_json = json.dumps(
        {
            "verdict": "likely_reuse",
            "confidence": 0.96,
            "explanation": "Identical cellular constellation vertically mirrored.",
        }
    )
    cfg = AuditConfig(vlm_provider="gemini", vlm_api_key="test-key", min_severity=Severity.MEDIUM)
    with patch("figsleuth.vlm_critic._call_provider", return_value=fake_json):
        report, _ = audit_paths([pdf], cfg)

    assert len(report.matches) == 1
    assert report.matches[0].vlm_verdict is not None
    assert report.matches[0].vlm_verdict.verdict == "likely_reuse"
    assert report.matches[0].vlm_verdict.confidence == 0.96
