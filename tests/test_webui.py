"""End-to-end tests for the zero-dependency local drag-and-drop Web UI (`figsleuth ui`)."""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import (  # noqa: E402
    apply_attack,
    build_synthetic_pdf,
    compose_figure_grid,
    generate_microscopy_panel,
)

from figsleuth.webui import _safe_filename, create_webui_server  # noqa: E402


def test_safe_filename_sanitizes_traversal_and_blocks_bad_extensions():
    assert _safe_filename("../../evil/paper 1.pdf", 1) == "paper_1.pdf"
    assert _safe_filename("图1_实验.png", 1) == "图1_实验.png"
    try:
        _safe_filename("malware.exe", 1)
        raise AssertionError("Expected ValueError for unsupported suffix")
    except ValueError:
        pass


def test_webui_health_scan_job_and_report_artifacts(tmp_path: Path):
    base = generate_microscopy_panel(881, style="histology")
    rot = apply_attack(base, "rot_90")
    pdf_path = build_synthetic_pdf(
        tmp_path / "ui_demo.pdf",
        [[compose_figure_grid([base, rot], cols=2)]],
        add_repeated_logo=False,
    )

    server, store = create_webui_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"

        # 1) Index page serves bilingual drag-and-drop studio HTML
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as r:
            assert r.status == 200
            html_txt = r.read().decode("utf-8")
            assert "FigSleuth Local Studio" in html_txt
            assert "切换中文" in html_txt

        # 2) Health endpoint reports version and boolean VLM availability
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert "zhipu" in health["vlm_configured"]

        # 3) Submit a PDF scan via POST /api/scan
        payload = {
            "files": [
                {
                    "name": "ui_demo.pdf",
                    "data_b64": base64.b64encode(pdf_path.read_bytes()).decode("ascii"),
                }
            ],
            "options": {"enable_wb_dense": True, "tier1_only": False},
        }
        req = urllib.request.Request(
            f"{base_url}/api/scan",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 202
            job_id = json.loads(r.read().decode("utf-8"))["job_id"]

        # 4) Poll until finished
        job_data = None
        for _ in range(40):
            with urllib.request.urlopen(f"{base_url}/api/jobs/{job_id}", timeout=5) as r:
                job_data = json.loads(r.read().decode("utf-8"))
            if job_data["status"] != "running":
                break
            time.sleep(0.15)
        assert job_data is not None and job_data["status"] == "done"
        assert job_data["summary"]["tier1_high_matches"] == 1

        # 5) Fetch HTML, CSV, and JSON report artifacts
        with urllib.request.urlopen(f"{base_url}/api/jobs/{job_id}/report.html", timeout=5) as r:
            rep_html = r.read().decode("utf-8")
            assert "Auto-Blink" in rep_html
            assert "Original PDF Page" in rep_html
        with urllib.request.urlopen(f"{base_url}/api/jobs/{job_id}/report.csv", timeout=5) as r:
            rep_csv = r.read().decode("utf-8-sig")
            assert "M-001" in rep_csv
        with urllib.request.urlopen(f"{base_url}/api/jobs/{job_id}/report.json", timeout=5) as r:
            rep_json = json.loads(r.read().decode("utf-8"))
            assert len(rep_json["matches"]) == 1
    finally:
        server.shutdown()
        server.server_close()
        store.cleanup()
