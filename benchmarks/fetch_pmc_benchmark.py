"""Download and evaluate FigSleuth on real CC-BY open-access PMC papers from pmc_manifest.json.

No PDFs are committed to the repository; papers are fetched on demand from official
Europe PMC / PLOS open-access endpoints under CC-BY licensing.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from figsleuth.models import AuditConfig, Severity  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402
from figsleuth.report import export_html_report  # noqa: E402

HEADERS = {"User-Agent": "FigSleuth-Benchmark/0.3 (Research Integrity Open-Source Tool)"}
TIER1 = "tier1_anomaly"


def _download_companion_figure(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 20_000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) FigSleuth-Benchmark/0.4"
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        if len(data) > 20_000 and (data[:2] == b"\xff\xd8" or data[:4] in {b"\x89PNG", b"%PDF"}):
            dest.write_bytes(data)
            return True
    except Exception as exc:
        print(f"  [warn] companion download failed from {url}: {exc}")
    return False


def _download_pdf(pmcid: str, doi: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 20_000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)

    urls: list[str] = []
    if doi.startswith("10.1371/journal.pone."):
        urls.append(f"https://journals.plos.org/plosone/article/file?id={doi}&type=printable")
    elif doi.startswith("10.1371/journal.pbio."):
        urls.append(f"https://journals.plos.org/plosbiology/article/file?id={doi}&type=printable")
    urls.append(f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf")

    for url in urls:
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if data[:4] == b"%PDF" and len(data) > 20_000:
                dest.write_bytes(data)
                return True
        except Exception as exc:
            print(f"  [warn] {pmcid} failed from {url}: {exc}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch & benchmark FigSleuth on real CC-BY PMC papers.")
    parser.add_argument("--manifest", default=str(ROOT / "benchmarks" / "pmc_manifest.json"))
    parser.add_argument("--download-dir", default=str(ROOT / "benchmarks" / "pmc_downloads"))
    parser.add_argument("--out-dir", default=str(ROOT / "benchmarks" / "out" / "pmc_eval"))
    parser.add_argument("--limit", type=int, default=0, help="Optional per-group limit (0 = all).")
    parser.add_argument("--save-html", action="store_true", help="Export HTML reports for flagged papers.")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    dl_dir = Path(args.download_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pos_list = manifest["retracted_positives"]
    neg_list = manifest["clean_controls"]
    if args.limit > 0:
        pos_list = pos_list[: args.limit]
        neg_list = neg_list[: args.limit]

    cfg = AuditConfig(min_severity=Severity.MEDIUM)
    results: list[dict] = []

    for group_name, items in [("retracted_positive", pos_list), ("clean_control", neg_list)]:
        print(f"\n=== Group: {group_name} ({len(items)} papers) ===")
        for item in items:
            pmcid = item["pmcid"]
            doi = item["doi"]
            pdf_path = dl_dir / f"{group_name}_{pmcid}.pdf"
            ok = _download_pdf(pmcid, doi, pdf_path)
            if not ok:
                print(f"  [SKIP] Could not download {pmcid} ({doi})")
                results.append({"pmcid": pmcid, "group": group_name, "status": "download_failed"})
                continue

            scan_inputs: list[Path] = [pdf_path]
            cp_ref = item.get("cross_paper_reference")
            if isinstance(cp_ref, dict) and cp_ref.get("figure_url") and cp_ref.get("local_filename"):
                comp_path = dl_dir / str(cp_ref["local_filename"])
                if _download_companion_figure(str(cp_ref["figure_url"]), comp_path):
                    scan_inputs.append(comp_path)

            report, panel_map = audit_paths(scan_inputs, cfg)
            s = report.summary
            t1 = [m for m in report.matches if m.alert_tier == TIER1]
            t2 = [m for m in report.matches if m.alert_tier != TIER1]
            top = t1[0] if t1 else (report.matches[0] if report.matches else None)
            row = {
                "pmcid": pmcid,
                "doi": doi,
                "journal": item.get("journal", ""),
                "group": group_name,
                "status": "evaluated",
                "panels_segmented": s["panels_segmented"],
                "panels_screened": s["panels_screened"],
                "charts_filtered": s["panels_skipped_charts"],
                "total_matches": s["total_matches"],
                "high_matches": s["high_severity_matches"],
                "medium_matches": s["medium_severity_matches"],
                "tier1_matches": len(t1),
                "tier1_high_matches": sum(1 for m in t1 if m.severity == Severity.HIGH),
                "tier2_matches": len(t2),
                "tier2_with_context_hint": sum(1 for m in t2 if m.context_hint),
                "wb_dense_matches": s.get("wb_dense_matches", 0),
                "context_hints": sorted({m.context_hint for m in report.matches if m.context_hint}),
                "top_tier": top.alert_tier if top else "-",
                "top_method": top.detection_method if top else "-",
                "top_pages": [top.page_a, top.page_b] if top else [],
                "top_transform": top.transform_label if top else "-",
                "top_inliers": top.inliers if top else 0,
                "top_zncc": top.warped_zncc if top else 0.0,
                "tier1_findings": [
                    {
                        "pages": [m.page_a, m.page_b],
                        "panels": [m.panel_a_id.split("::")[-1], m.panel_b_id.split("::")[-1]],
                        "method": m.detection_method,
                        "transform": m.transform_label,
                        "severity": m.severity.value,
                        "inliers": m.inliers,
                        "zncc": round(m.warped_zncc, 3),
                    }
                    for m in t1[:8]
                ],
                "runtime_ms": s["timing_ms"]["total"],
            }
            results.append(row)
            print(
                f"  {pmcid:<12} | panels={s['panels_segmented']:>3} (screened={s['panels_screened']:>3}, "
                f"charts={s['panels_skipped_charts']:>2}) | matches={s['total_matches']:>2} "
                f"(H={s['high_severity_matches']}, M={s['medium_severity_matches']}) "
                f"T1={row['tier1_matches']} (T1-H={row['tier1_high_matches']}) T2={row['tier2_matches']} "
                f"WB={row['wb_dense_matches']} | top={row['top_transform']} [{row['top_method']}] "
                f"(in={row['top_inliers']}, zncc={row['top_zncc']:.3f}) | "
                f"{row['runtime_ms']:.0f} ms"
            )
            if args.save_html and report.matches:
                export_html_report(report, panel_map, out_dir / f"{pmcid}_report.html")

    eval_pos = [r for r in results if r["group"] == "retracted_positive" and r["status"] == "evaluated"]
    eval_neg = [r for r in results if r["group"] == "clean_control" and r["status"] == "evaluated"]
    pos_hit = sum(1 for r in eval_pos if r["total_matches"] > 0)
    pos_hit_t1 = sum(1 for r in eval_pos if r["tier1_matches"] > 0)
    neg_fp = sum(1 for r in eval_neg if r["total_matches"] > 0)
    neg_fp_t1 = sum(1 for r in eval_neg if r["tier1_matches"] > 0)
    neg_fp_t1_high = sum(1 for r in eval_neg if r["tier1_high_matches"] > 0)

    summary = {
        "evaluated_retracted": len(eval_pos),
        "retracted_detected": pos_hit,
        "retracted_detected_tier1": pos_hit_t1,
        "paper_level_recall": round(pos_hit / max(len(eval_pos), 1), 4),
        "paper_level_recall_tier1": round(pos_hit_t1 / max(len(eval_pos), 1), 4),
        "evaluated_clean_controls": len(eval_neg),
        "clean_controls_with_fp": neg_fp,
        "clean_controls_with_tier1": neg_fp_t1,
        "clean_controls_with_tier1_high": neg_fp_t1_high,
        "clean_total_alerts": sum(r["total_matches"] for r in eval_neg),
        "clean_tier1_alerts": sum(r["tier1_matches"] for r in eval_neg),
        "clean_tier1_high_alerts": sum(r["tier1_high_matches"] for r in eval_neg),
        "paper_level_fpr": round(neg_fp / max(len(eval_neg), 1), 4),
        "paper_level_fpr_tier1": round(neg_fp_t1 / max(len(eval_neg), 1), 4),
        "results": results,
    }
    (out_dir / "pmc_benchmark_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Real-World CC-BY PMC Summary ===")
    print(
        f"Retracted Detected: any={pos_hit}/{len(eval_pos)} ({summary['paper_level_recall']:.1%}), "
        f"Tier-1={pos_hit_t1}/{len(eval_pos)} ({summary['paper_level_recall_tier1']:.1%}) | "
        f"Clean Paper FPR: any={neg_fp}/{len(eval_neg)} ({summary['paper_level_fpr']:.1%}), "
        f"Tier-1={neg_fp_t1}/{len(eval_neg)} ({summary['paper_level_fpr_tier1']:.1%}), "
        f"Tier-1 HIGH={neg_fp_t1_high}/{len(eval_neg)} | "
        f"Clean alerts total={summary['clean_total_alerts']} Tier-1={summary['clean_tier1_alerts']} "
        f"(T1-HIGH={summary['clean_tier1_high_alerts']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
