"""Run quantitative anti-FP ablation & multithreading speedup study on real CC-BY PMC PDFs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from figsleuth.models import AuditConfig, Severity  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402


def main() -> int:
    manifest = json.loads((ROOT / "benchmarks" / "pmc_manifest.json").read_text(encoding="utf-8"))
    dl_dir = ROOT / "benchmarks" / "pmc_downloads"
    out_dir = ROOT / "benchmarks" / "out" / "pmc_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    pos_pdfs = [
        (item["pmcid"], dl_dir / f"retracted_positive_{item['pmcid']}.pdf")
        for item in manifest["retracted_positives"]
        if (dl_dir / f"retracted_positive_{item['pmcid']}.pdf").exists()
    ]
    neg_pdfs = [
        (item["pmcid"], dl_dir / f"clean_control_{item['pmcid']}.pdf")
        for item in manifest["clean_controls"]
        if (dl_dir / f"clean_control_{item['pmcid']}.pdf").exists()
    ]

    variants = [
        (
            "1_raw_cv_baseline",
            "Raw CV (No biomedical filters)",
            AuditConfig(
                include_charts=True,
                include_multichannel_splits=True,
                include_zoom_insets=True,
                suppress_text_keypoints=False,
                min_severity=Severity.MEDIUM,
            ),
        ),
        (
            "2_plus_chart_and_text",
            "+ Chart & Text-Label Guards",
            AuditConfig(
                include_charts=False,
                include_multichannel_splits=True,
                include_zoom_insets=True,
                suppress_text_keypoints=True,
                min_severity=Severity.MEDIUM,
            ),
        ),
        (
            "3_full_v02_default",
            "+ Multichannel & Zoom-Inset Guards (v0.2 Default)",
            AuditConfig(
                include_charts=False,
                include_multichannel_splits=False,
                include_zoom_insets=False,
                suppress_text_keypoints=True,
                min_severity=Severity.MEDIUM,
            ),
        ),
    ]

    ablation_rows: list[dict] = []
    for key, label, cfg in variants:
        pos_hit = pos_high_hit = 0
        neg_total_alerts = neg_high_alerts = neg_papers_with_high = neg_papers_with_any = 0
        total_panels = 0
        total_ms = 0.0

        for _, pdf in pos_pdfs:
            rep, _ = audit_paths([pdf], cfg)
            total_panels += rep.summary["panels_segmented"]
            total_ms += rep.summary["timing_ms"]["total"]
            if rep.summary["total_matches"] > 0:
                pos_hit += 1
            if rep.summary["high_severity_matches"] > 0:
                pos_high_hit += 1

        for _, pdf in neg_pdfs:
            rep, _ = audit_paths([pdf], cfg)
            total_panels += rep.summary["panels_segmented"]
            total_ms += rep.summary["timing_ms"]["total"]
            m_tot = rep.summary["total_matches"]
            m_hi = rep.summary["high_severity_matches"]
            neg_total_alerts += m_tot
            neg_high_alerts += m_hi
            if m_tot > 0:
                neg_papers_with_any += 1
            if m_hi > 0:
                neg_papers_with_high += 1

        row = {
            "variant": key,
            "label": label,
            "retracted_evaluated": len(pos_pdfs),
            "retracted_detected": pos_hit,
            "retracted_recall": round(pos_hit / max(len(pos_pdfs), 1), 4),
            "clean_evaluated": len(neg_pdfs),
            "clean_total_alerts": neg_total_alerts,
            "clean_high_alerts": neg_high_alerts,
            "clean_papers_with_high_fp": neg_papers_with_high,
            "clean_high_paper_fpr": round(neg_papers_with_high / max(len(neg_pdfs), 1), 4),
            "clean_any_paper_fpr": round(neg_papers_with_any / max(len(neg_pdfs), 1), 4),
            "total_panels": total_panels,
            "avg_ms_per_paper": round(total_ms / max(len(pos_pdfs) + len(neg_pdfs), 1), 1),
        }
        ablation_rows.append(row)
        print(
            f"{label:<50} | Retracted: {pos_hit:>2}/{len(pos_pdfs)} ({row['retracted_recall']:5.1%}) | "
            f"Clean Alerts: {neg_total_alerts:>3} (HIGH={neg_high_alerts:>2}, "
            f"HIGH-FPR={row['clean_high_paper_fpr']:5.1%}) | {row['avg_ms_per_paper']:.0f} ms/paper",
            flush=True,
        )

    # Speedup check: single-thread vs auto multi-thread on the largest clean paper
    speedup = {}
    giant = dl_dir / "clean_control_PMC12674569.pdf"
    if giant.exists():
        rep_1, _ = audit_paths([giant], AuditConfig(max_workers=1))
        rep_mt, _ = audit_paths([giant], AuditConfig(max_workers=0))
        t1 = rep_1.summary["timing_ms"]["total"]
        tmt = rep_mt.summary["timing_ms"]["total"]
        speedup = {
            "paper": "PMC12674569",
            "panels": rep_1.summary["panels_segmented"],
            "single_thread_ms": t1,
            "multi_thread_ms": tmt,
            "speedup_factor": round(t1 / max(tmt, 1.0), 2),
            "matches_identical": len(rep_1.matches) == len(rep_mt.matches),
        }
        print(
            f"\n[Speedup] {speedup['paper']} ({speedup['panels']} panels): "
            f"1-thread={t1:.0f} ms -> multi-thread={tmt:.0f} ms ({speedup['speedup_factor']}x faster, "
            f"exact_match={speedup['matches_identical']})"
        )

    out_path = out_dir / "ablation_results.json"
    out_path.write_text(
        json.dumps({"ablation": ablation_rows, "speedup": speedup}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved ablation summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
