"""Build sanitized CC-BY interactive live demo pages for GitHub Pages (`docs/demo/`).

Generates two 100% static, self-contained interactive forensic HTML reports from official
CC-BY open-access retracted manuscripts (zero local machine paths leaked):
  - `docs/demo/index.html`      : Within-paper retracted demo (`PMC4019472`, PLoS ONE CC-BY)
  - `docs/demo/crosspaper.html` : Cross-paper aspect-stretched demo (`PMC4896442` x `PMC4962080`)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from figsleuth.models import AuditConfig, Severity  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402
from figsleuth.report import export_html_report  # noqa: E402

REPO_URL = "https://github.com/SUNRAIN51/FigSleuth"


def _sanitize_public_html(
    html_text: str,
    active_demo: str,
    citation_label: str,
) -> str:
    """Strip local filesystem paths and inject a sleek top demo switcher banner."""
    # Replace Windows/POSIX raw or JSON-escaped absolute paths with clean basenames
    cleaned = re.sub(
        r'[A-Za-z]:(?:\\\\|\\|/)[^"\'<>\n]+?([A-Za-z0-9._-]+\.(?:pdf|jpg|png))',
        r"\1",
        html_text,
    )
    cleaned = re.sub(r'data-pdf-path="[^"]*"', 'data-pdf-path=""', cleaned)

    btn_within_cls = "demo-nav-link active" if active_demo == "within" else "demo-nav-link"
    btn_cross_cls = "demo-nav-link active" if active_demo == "cross" else "demo-nav-link"
    banner_css = """
  .demo-topbar { position: sticky; top: 0; z-index: 500; background: rgba(11, 17, 32, 0.94); backdrop-filter: blur(8px); border-bottom: 1px solid #1e293b; padding: 9px 18px; display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; font-size: 0.82rem; }
  .demo-topbar-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; color: #cbd5e1; }
  .demo-badge { background: linear-gradient(135deg, #0284c7, #7c3aed); color: #fff; font-weight: 700; padding: 2px 9px; border-radius: 999px; font-size: 0.74rem; }
  .demo-nav { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .demo-nav-link { color: #bae6fd; background: rgba(56,189,248,0.1); border: 1px solid rgba(56,189,248,0.35); border-radius: 999px; padding: 4px 11px; text-decoration: none; font-weight: 600; font-size: 0.78rem; }
  .demo-nav-link:hover, .demo-nav-link.active { background: rgba(56,189,248,0.28); color: #fff; border-color: #38bdf8; }
"""
    banner_html = f"""<nav class="demo-topbar">
  <div class="demo-topbar-left">
    <span class="demo-badge">LIVE INTERACTIVE DEMO</span>
    <span>{citation_label}</span>
  </div>
  <div class="demo-nav">
    <a class="{btn_within_cls}" href="index.html">&#128300; Within-Paper Demo (PMC4019472)</a>
    <a class="{btn_cross_cls}" href="crosspaper.html">&#128279; Cross-Paper Demo (PMC4896442 &times; PMC4962080)</a>
    <a class="demo-nav-link" href="{REPO_URL}" target="_blank" rel="noopener">&#11088; GitHub Repo &#8599;</a>
  </div>
</nav>
"""
    cleaned = cleaned.replace("</style>", banner_css + "</style>", 1)
    cleaned = cleaned.replace("<body>", "<body>\n" + banner_html, 1)
    return cleaned


def main() -> int:
    dl_dir = ROOT / "benchmarks" / "pmc_downloads"
    demo_dir = ROOT / "docs" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    cfg = AuditConfig(min_severity=Severity.MEDIUM)

    # 1) Within-paper retracted showcase (PMC4019472)
    p1 = dl_dir / "retracted_positive_PMC4019472.pdf"
    if not p1.is_file():
        raise FileNotFoundError(f"Missing {p1}. Run benchmarks/fetch_pmc_benchmark.py first.")
    rep1, map1 = audit_paths([p1], cfg)
    out1 = demo_dir / "index.html"
    export_html_report(rep1, map1, out1)
    out1.write_text(
        _sanitize_public_html(
            out1.read_text(encoding="utf-8"),
            active_demo="within",
            citation_label="CC-BY 4.0 Retracted Manuscript: PLoS ONE PMC4019472 (Retraction Notice PMC10990211)",
        ),
        encoding="utf-8",
    )
    print(f"[Demo] Built {out1} ({out1.stat().st_size / 1024:.1f} KB)")

    # 2) Real Cross-Paper Aspect-Stretched showcase (PMC4896442 x PMC4962080)
    p2a = dl_dir / "retracted_positive_PMC4896442.pdf"
    p2b = dl_dir / "cross_paper_companion_PMC4962080_Fig11.jpg"
    if p2a.is_file() and p2b.is_file():
        rep2, map2 = audit_paths([p2a, p2b], cfg)
        out2 = demo_dir / "crosspaper.html"
        export_html_report(rep2, map2, out2)
        out2.write_text(
            _sanitize_public_html(
                out2.read_text(encoding="utf-8"),
                active_demo="cross",
                citation_label="CC-BY 4.0 Cross-Paper Reuse: PLoS ONE PMC4896442 Fig 4c &harr; Sci Rep PMC4962080 Fig 11c (Retraction PMC10637638)",
            ),
            encoding="utf-8",
        )
        print(f"[Demo] Built {out2} ({out2.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
