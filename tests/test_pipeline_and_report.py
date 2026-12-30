"""End-to-end PDF pipeline, HTML Blink Comparator report, CSV export, and CLI tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import (  # noqa: E402
    apply_attack,
    build_synthetic_pdf,
    compose_figure_grid,
    generate_bar_chart_panel,
    generate_microscopy_panel,
)

from figsleuth.cli import main as cli_main  # noqa: E402
from figsleuth.models import AuditConfig  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402
from figsleuth.report import export_csv_report, export_html_report  # noqa: E402


def test_end_to_end_pdf_scan_and_reports(tmp_path: Path):
    base = generate_microscopy_panel(901, style="fluorescence")
    flipped = apply_attack(base, "flip_horizontal")

    fig1 = compose_figure_grid([base, generate_bar_chart_panel(902)], cols=2)
    fig2 = compose_figure_grid([generate_microscopy_panel(903, style="fluorescence"), flipped], cols=2)
    fig3 = compose_figure_grid([generate_microscopy_panel(904, style="histology"), generate_bar_chart_panel(905)], cols=2)

    pdf = build_synthetic_pdf(tmp_path / "sample_paper.pdf", [[fig1], [fig2], [fig3]], add_repeated_logo=True)

    report, panel_map = audit_paths([pdf], AuditConfig())
    assert report.summary["files_scanned"] == 1
    assert report.summary["panels_skipped_charts"] >= 2
    assert len(report.matches) == 1
    assert report.matches[0].flipped_horizontal is True

    html_file = export_html_report(report, panel_map, tmp_path / "out.html")
    csv_file = export_csv_report(report, tmp_path / "out.csv")
    html_text = html_file.read_text(encoding="utf-8")
    assert "Auto-Blink" in html_text
    assert "Horizontally Flipped" in html_text
    assert csv_file.exists() and "M-001" in csv_file.read_text(encoding="utf-8-sig")


def test_cli_scan_and_fail_on_high_exit_code(tmp_path: Path):
    base = generate_microscopy_panel(950, style="histology")
    rot = apply_attack(base, "rot_90")
    pdf = build_synthetic_pdf(
        tmp_path / "cli_paper.pdf",
        [[compose_figure_grid([base, rot], cols=2)]],
        add_repeated_logo=False,
    )
    json_out = tmp_path / "report.json"
    html_out = tmp_path / "report.html"

    rc = cli_main(["scan", str(pdf), "-o", str(html_out), "--json", str(json_out), "--fail-on-high"])
    assert rc == 2
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["summary"]["high_severity_matches"] == 1
    assert html_out.exists()
