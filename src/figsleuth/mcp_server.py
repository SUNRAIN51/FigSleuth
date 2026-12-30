"""Zero-dependency Model Context Protocol (MCP) stdio server for FigSleuth.

Allows Antigravity, Claude Code, Cursor, and other MCP-compatible agents to run
local offline biomedical PDF figure duplication checks directly in chat.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from figsleuth.models import AuditConfig, Severity
from figsleuth.pipeline import audit_paths
from figsleuth.report import export_html_report

PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC = [
    {
        "name": "scan_paper",
        "description": (
            "Run FigSleuth offline forensic figure-duplication screening on a biomedical PDF "
            "or figure image. Detects cropped, rotated, flipped, scaled, and contrast-adjusted "
            "panel reuse, and optionally writes an interactive Blink Comparator HTML report."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute path to a PDF manuscript or image file.",
                },
                "html_report_path": {
                    "type": "string",
                    "description": "Optional path to save an interactive offline HTML forensic report.",
                },
                "enable_copy_move": {
                    "type": "boolean",
                    "description": "Enable experimental high-texture intra-panel copy-move detection.",
                    "default": False,
                },
                "include_charts": {
                    "type": "boolean",
                    "description": "Include bar/line charts instead of focusing on bio-photos and blots.",
                    "default": False,
                },
                "min_severity": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "default": "medium",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "scan_folder",
        "description": (
            "Scan a directory of biomedical PDFs or figures for both within-paper and "
            "cross-paper image panel reuse (offline, zero upload)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "folder_path": {
                    "type": "string",
                    "description": "Absolute path to directory containing PDFs or image files.",
                },
                "html_report_path": {
                    "type": "string",
                    "description": "Optional path to save an interactive HTML report.",
                },
                "min_severity": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "default": "medium",
                },
            },
            "required": ["folder_path"],
        },
    },
    {
        "name": "get_engine_info",
        "description": "Return FigSleuth version, forensic check capabilities, and disclaimers.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _handle_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    from figsleuth import __version__

    if name == "get_engine_info":
        payload = {
            "tool": "FigSleuth",
            "version": __version__,
            "mode": "local-first CPU deterministic geometric verification",
            "supported_transforms": [
                "exact reuse",
                "partial crop",
                "90/180/270 & arbitrary rotation",
                "horizontal & vertical flip",
                "scale & aspect shift",
                "brightness/contrast/gamma adjustment",
                "experimental high-texture intra-panel copy-move",
            ],
            "vlm_providers": ["gemini", "openai", "anthropic", "ollama"],
        }
        return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}

    if name == "scan_paper":
        target = Path(arguments["path"])
        cfg = AuditConfig(
            enable_copy_move=bool(arguments.get("enable_copy_move", False)),
            include_charts=bool(arguments.get("include_charts", False)),
            min_severity=Severity(arguments.get("min_severity", "medium")),
        )
        report, panel_map = audit_paths([target], cfg)
        html_out = arguments.get("html_report_path")
        saved_html = None
        if html_out:
            saved_html = str(export_html_report(report, panel_map, html_out))
        result = {
            "summary": report.summary,
            "matches": [m.to_dict() for m in report.matches],
            "copy_moves": [c.to_dict() for c in report.copy_moves],
            "html_report": saved_html,
            "warnings": report.warnings,
            "disclaimer": report.disclaimer,
        }
        return {"content": [{"type": "text", "text": json.dumps(result, indent=2)}]}

    if name == "scan_folder":
        folder = Path(arguments["folder_path"])
        cfg = AuditConfig(
            min_severity=Severity(arguments.get("min_severity", "medium")),
        )
        report, panel_map = audit_paths([folder], cfg)
        html_out = arguments.get("html_report_path")
        saved_html = None
        if html_out:
            saved_html = str(export_html_report(report, panel_map, html_out))
        result = {
            "summary": report.summary,
            "matches": [m.to_dict() for m in report.matches],
            "html_report": saved_html,
            "warnings": report.warnings,
            "disclaimer": report.disclaimer,
        }
        return {"content": [{"type": "text", "text": json.dumps(result, indent=2)}]}

    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single MCP JSON-RPC 2.0 request and return response dict (or None for notifications)."""
    from figsleuth import __version__

    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "figsleuth", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS_SPEC}}
    if method == "tools/call":
        try:
            res = _handle_tool_call(str(params.get("name", "")), params.get("arguments") or {})
            return {"jsonrpc": "2.0", "id": msg_id, "result": res}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    if msg_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> None:
    """Run MCP server over line-delimited JSON-RPC stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_jsonrpc_message(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
