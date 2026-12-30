"""Command-line interface for FigSleuth."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import pymupdf

from figsleuth.mcp_server import serve_stdio
from figsleuth.models import AuditConfig, Severity
from figsleuth.pipeline import audit_paths
from figsleuth.report import export_csv_report, export_html_report
from figsleuth.webui import serve_webui


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="figsleuth",
        description="Local-first open-source biomedical PDF figure duplication forensic screener.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser(
        "scan",
        help="Scan one or more PDFs, images, or folders for figure panel reuse.",
    )
    scan.add_argument(
        "paths",
        nargs="+",
        help="PDF files, image files, or folders to scan.",
    )
    scan.add_argument(
        "-o",
        "--html",
        dest="html_out",
        default="figsleuth_report.html",
        help="Path for self-contained interactive HTML report (pass 'none' to disable).",
    )
    scan.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional path to write machine-readable JSON report.",
    )
    scan.add_argument(
        "--csv",
        dest="csv_out",
        default=None,
        help="Optional path to write flat CSV summary table.",
    )
    scan.add_argument(
        "--copy-move",
        action="store_true",
        help="Enable experimental intra-panel copy-move detection on high-texture bio-photos.",
    )
    scan.add_argument(
        "--include-charts",
        action="store_true",
        help="Also scan charts/diagrams (disabled by default to suppress plot-axis false positives).",
    )
    scan.add_argument(
        "--include-multichannel",
        action="store_true",
        help="Report same-figure fluorescence channel splits (e.g., DAPI vs Merged), suppressed by default.",
    )
    scan.add_argument(
        "--include-zoom-insets",
        action="store_true",
        help="Report same-figure magnified zoom-in insets, suppressed by default.",
    )
    scan.add_argument(
        "--no-wb-dense",
        action="store_true",
        help="Disable keypoint-free dense Western blot NCC matching.",
    )
    scan.add_argument(
        "--tier1-only",
        action="store_true",
        help="Only report Tier-1 high-suspicion anomalies (hide Tier-2 same-figure full-frame overlaps).",
    )
    scan.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker threads for parallel CPU processing (0 = auto, 1 = single-threaded).",
    )
    scan.add_argument(
        "--min-severity",
        choices=["high", "medium", "low"],
        default="medium",
        help="Minimum severity tier to report (default: medium).",
    )
    scan.add_argument(
        "--vlm",
        dest="vlm_provider",
        choices=["gemini", "openai", "anthropic", "zhipu", "ollama"],
        default=None,
        help="Optional VLM critic provider for surgical false-positive filtering on flagged pairs.",
    )
    scan.add_argument("--vlm-model", default=None, help="Override default VLM model name.")
    scan.add_argument("--vlm-base-url", default=None, help="Custom VLM endpoint base URL.")
    scan.add_argument(
        "--fail-on-high",
        action="store_true",
        help="Exit with status code 2 if any Tier-1 HIGH severity anomalies are detected (useful for CI).",
    )

    ui_cmd = sub.add_parser(
        "ui",
        help="Launch zero-dependency local drag-and-drop Web UI (100% offline, localhost only).",
    )
    ui_cmd.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    ui_cmd.add_argument("--port", type=int, default=8785, help="Port number (default: 8785).")
    ui_cmd.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser tab on startup.",
    )

    sub.add_parser(
        "mcp",
        help="Start FigSleuth stdio MCP server (for Antigravity / Claude Code / Cursor).",
    )
    sub.add_parser(
        "doctor",
        help="Inspect local runtime dependencies, OpenCV MAGSAC support, and VLM environment keys.",
    )
    return parser


def _run_scan(args: argparse.Namespace) -> int:
    cfg = AuditConfig(
        include_charts=bool(args.include_charts),
        include_multichannel_splits=bool(args.include_multichannel),
        include_zoom_insets=bool(args.include_zoom_insets),
        enable_wb_dense=not bool(args.no_wb_dense),
        tier1_only=bool(args.tier1_only),
        enable_copy_move=bool(args.copy_move),
        max_workers=int(args.workers),
        min_severity=Severity(args.min_severity),
        vlm_provider=args.vlm_provider,
        vlm_model=args.vlm_model,
        vlm_base_url=args.vlm_base_url,
    )

    report, panel_map = audit_paths(args.paths, cfg)
    s = report.summary

    print(
        f"[FigSleuth] Scanned {s['files_scanned']} file(s) -> "
        f"{s['panels_segmented']} panels ({s['panels_screened']} bio-panels screened, "
        f"{s['panels_skipped_charts']} charts filtered) in {s['timing_ms']['total']:.0f} ms"
    )
    print(
        f"[FigSleuth] Cross-panel matches: {s['total_matches']} "
        f"(Tier-1 Anomalies={s['tier1_anomaly_matches']} [HIGH={s['tier1_high_matches']}], "
        f"Tier-2 Same-Field={s['tier2_same_field_matches']}, "
        f"cross-paper={s['cross_paper_matches']})"
    )
    if cfg.enable_copy_move:
        print(f"[FigSleuth] Experimental copy-move hits: {s['copy_move_findings']}")

    for m in report.matches[:10]:
        tier_tag = "T1" if m.alert_tier == "tier1_anomaly" else "T2"
        extra = []
        if m.detection_method == "wb_dense_ncc":
            extra.append("WB-Dense")
        if m.context_hint:
            extra.append(f"hint={m.context_hint}")
        extra_str = f" [{' | '.join(extra)}]" if extra else ""
        print(
            f"  - {m.finding_id} [{tier_tag} {m.severity.value.upper():6s} | score={m.score:.2f}] "
            f"{m.panel_a_id} <-> {m.panel_b_id} | {m.transform_label}{extra_str} "
            f"(inliers={m.inliers}, ZNCC={m.warped_zncc:.3f}, gradNCC={m.warped_grad_ncc:.3f})"
        )

    if args.html_out and str(args.html_out).lower() != "none":
        html_path = export_html_report(report, panel_map, args.html_out)
        print(f"[FigSleuth] Interactive HTML report saved: {html_path.resolve()}")
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[FigSleuth] JSON report saved: {jp.resolve()}")
    if args.csv_out:
        cp = export_csv_report(report, args.csv_out)
        print(f"[FigSleuth] CSV report saved: {cp.resolve()}")

    if args.fail_on_high and s["tier1_high_matches"] > 0:
        return 2
    return 0


def _run_doctor() -> int:
    from figsleuth import __version__

    info = {
        "figsleuth_version": __version__,
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "pymupdf": pymupdf.__doc__.splitlines()[0] if pymupdf.__doc__ else "installed",
        "sift_available": hasattr(cv2, "SIFT_create"),
        "ransac_affine_available": hasattr(cv2, "estimateAffinePartial2D"),
        "vlm_keys_detected": {
            "GEMINI_API_KEY": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
            "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
            "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "ZHIPU_STANDARD_API_KEY": bool(
                os.environ.get("ZHIPU_STANDARD_API_KEY") or os.environ.get("ZHIPU_API_KEY")
            ),
        },
    }
    print(json.dumps(info, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "scan":
        return _run_scan(args)
    if args.command == "ui":
        return serve_webui(host=args.host, port=args.port, open_browser=not args.no_browser)
    if args.command == "mcp":
        serve_stdio()
        return 0
    if args.command == "doctor":
        return _run_doctor()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
