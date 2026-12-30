"""Run the quantitative anti-FP ablation & multithreading speedup study on real CC-BY PMC PDFs.

Stages (each stage adds one layer on top of the previous one):
  1. Raw CV baseline (no biomedical filters, no WB dense matcher, no PDF context)
  2. + Chart & dual-polarity text-label guards
  3. + Multichannel & zoom-inset guards (equivalent to the v0.2 default engine)
  4. v0.3 default: + keypoint-free WB dense matcher + PDF caption/label context + Two-Tier triage

For every stage we report BOTH total alerts and Tier-1 (high-suspicion anomaly) alerts, so the
effect of Two-Tier triage is visible without hiding any raw alert counts.

Usage:
  uv run python benchmarks/run_ablation.py                 # full 4-stage ablation + speedup
  uv run python benchmarks/run_ablation.py --export-assets # also regenerate assets/ablation_real_pmc.png
  uv run python benchmarks/run_ablation.py --plot-only --export-assets  # re-plot from saved JSON
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from figsleuth.models import AuditConfig, Severity  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402

TIER1 = "tier1_anomaly"


def _variants(vlm_provider: str | None = None, vlm_model: str | None = None) -> list[tuple[str, str, str, AuditConfig]]:
    variants = [
        (
            "1_raw_cv_baseline",
            "1. Raw CV Baseline (no biomedical filters)",
            "1. Raw CV",
            AuditConfig(
                include_charts=True,
                include_multichannel_splits=True,
                include_zoom_insets=True,
                suppress_text_keypoints=False,
                enable_wb_dense=False,
                extract_context=False,
                min_severity=Severity.MEDIUM,
            ),
        ),
        (
            "2_plus_chart_and_text",
            "2. + Chart & Dual-Polarity Text-Label Guards",
            "2. +Chart/Text",
            AuditConfig(
                include_charts=False,
                include_multichannel_splits=True,
                include_zoom_insets=True,
                suppress_text_keypoints=True,
                enable_wb_dense=False,
                extract_context=False,
                min_severity=Severity.MEDIUM,
            ),
        ),
        (
            "3_plus_multichannel_zoom_v02",
            "3. + Multichannel & Zoom-Inset Guards (v0.2-equivalent)",
            "3. +Multi/Zoom",
            AuditConfig(
                include_charts=False,
                include_multichannel_splits=False,
                include_zoom_insets=False,
                suppress_text_keypoints=True,
                enable_wb_dense=False,
                extract_context=False,
                min_severity=Severity.MEDIUM,
            ),
        ),
        (
            "4_v04_offline_default",
            "4. v0.4 Offline (+WB Dense +Lite-ASIFT +Context +Two-Tier)",
            "4. v0.4 Offline",
            AuditConfig(min_severity=Severity.MEDIUM),
        ),
    ]
    if vlm_provider:
        lbl_m = vlm_model or vlm_provider
        variants.append(
            (
                "5_v04_plus_live_vlm",
                f"5. v0.4 + Live Surgical VLM Critic ({lbl_m}, Tier-1 only)",
                "5. +Live VLM",
                AuditConfig(
                    min_severity=Severity.MEDIUM,
                    tier1_only=True,
                    vlm_provider=vlm_provider,
                    vlm_model=vlm_model,
                    vlm_max_pairs=25,
                ),
            )
        )
    return variants


def _paper_row(pmcid: str, group: str, rep) -> dict:
    s = rep.summary
    t1 = [m for m in rep.matches if m.alert_tier == TIER1]
    t2 = [m for m in rep.matches if m.alert_tier != TIER1]
    top = t1[0] if t1 else (rep.matches[0] if rep.matches else None)
    return {
        "pmcid": pmcid,
        "group": group,
        "panels_segmented": s["panels_segmented"],
        "panels_screened": s["panels_screened"],
        "charts_filtered": s["panels_skipped_charts"],
        "total_matches": s["total_matches"],
        "high_matches": s["high_severity_matches"],
        "tier1_matches": len(t1),
        "tier1_high_matches": sum(1 for m in t1 if m.severity == Severity.HIGH),
        "tier2_matches": len(t2),
        "tier2_with_context_hint": sum(1 for m in t2 if m.context_hint),
        "wb_dense_matches": s.get("wb_dense_matches", 0),
        "context_hints": sorted({m.context_hint for m in rep.matches if m.context_hint}),
        "top_finding": (
            {
                "tier": top.alert_tier,
                "method": top.detection_method,
                "pages": [top.page_a, top.page_b],
                "panels": [top.panel_a_id.split("::")[-1], top.panel_b_id.split("::")[-1]],
                "transform": top.transform_label,
                "inliers": top.inliers,
                "zncc": round(top.warped_zncc, 3),
                "severity": top.severity.value,
            }
            if top
            else None
        ),
        "runtime_ms": s["timing_ms"]["total"],
    }


def run_ablation(
    dl_dir: Path,
    manifest: dict,
    vlm_provider: str | None = None,
    vlm_model: str | None = None,
) -> dict:
    pos_cases: list[tuple[str, list[Path]]] = []
    for item in manifest["retracted_positives"]:
        pdf = dl_dir / f"retracted_positive_{item['pmcid']}.pdf"
        if not pdf.exists():
            continue
        paths = [pdf]
        cp_ref = item.get("cross_paper_reference")
        if isinstance(cp_ref, dict) and cp_ref.get("local_filename"):
            comp = dl_dir / str(cp_ref["local_filename"])
            if comp.exists():
                paths.append(comp)
        pos_cases.append((item["pmcid"], paths))

    neg_cases: list[tuple[str, list[Path]]] = [
        (item["pmcid"], [dl_dir / f"clean_control_{item['pmcid']}.pdf"])
        for item in manifest["clean_controls"]
        if (dl_dir / f"clean_control_{item['pmcid']}.pdf").exists()
    ]

    ablation_rows: list[dict] = []
    per_paper: dict[str, list[dict]] = {}
    for key, label, short, cfg in _variants(vlm_provider=vlm_provider, vlm_model=vlm_model):
        rows: list[dict] = []
        total_ms = 0.0
        vlm_calls = 0
        vlm_prompt_tokens = 0
        vlm_completion_tokens = 0
        for group, items in (("retracted_positive", pos_cases), ("clean_control", neg_cases)):
            for pmcid, paths in items:
                rep, _ = audit_paths(paths, cfg)
                total_ms += rep.summary["timing_ms"]["total"]
                for m in rep.matches:
                    if m.vlm_verdict is not None:
                        vlm_calls += 1
                        vlm_prompt_tokens += int(getattr(m.vlm_verdict, "prompt_tokens", 0))
                        vlm_completion_tokens += int(getattr(m.vlm_verdict, "completion_tokens", 0))
                rows.append(_paper_row(pmcid, group, rep))
        per_paper[key] = rows

        pos = [r for r in rows if r["group"] == "retracted_positive"]
        neg = [r for r in rows if r["group"] == "clean_control"]
        n_pos, n_neg = max(len(pos), 1), max(len(neg), 1)
        row = {
            "variant": key,
            "label": label,
            "short_label": short,
            "retracted_evaluated": len(pos),
            "retracted_detected": sum(1 for r in pos if r["total_matches"] > 0),
            "retracted_detected_tier1": sum(1 for r in pos if r["tier1_matches"] > 0),
            "retracted_missed": [r["pmcid"] for r in pos if r["total_matches"] == 0],
            "retracted_missed_tier1": [r["pmcid"] for r in pos if r["tier1_matches"] == 0],
            "vlm_calls": vlm_calls,
            "vlm_prompt_tokens": vlm_prompt_tokens,
            "vlm_completion_tokens": vlm_completion_tokens,
            "clean_evaluated": len(neg),
            "clean_total_alerts": sum(r["total_matches"] for r in neg),
            "clean_high_alerts": sum(r["high_matches"] for r in neg),
            "clean_tier1_alerts": sum(r["tier1_matches"] for r in neg),
            "clean_tier1_high_alerts": sum(r["tier1_high_matches"] for r in neg),
            "clean_tier2_alerts": sum(r["tier2_matches"] for r in neg),
            "clean_tier2_with_context_hint": sum(r["tier2_with_context_hint"] for r in neg),
            "clean_papers_with_any": sum(1 for r in neg if r["total_matches"] > 0),
            "clean_papers_with_tier1": sum(1 for r in neg if r["tier1_matches"] > 0),
            "clean_papers_with_tier1_high": sum(1 for r in neg if r["tier1_high_matches"] > 0),
            "total_panels": sum(r["panels_segmented"] for r in rows),
            "clean_panels": sum(r["panels_segmented"] for r in neg),
            "avg_ms_per_paper": round(total_ms / max(len(rows), 1), 1),
        }
        row["retracted_recall"] = round(row["retracted_detected"] / n_pos, 4)
        row["retracted_recall_tier1"] = round(row["retracted_detected_tier1"] / n_pos, 4)
        row["clean_any_paper_fpr"] = round(row["clean_papers_with_any"] / n_neg, 4)
        row["clean_tier1_paper_fpr"] = round(row["clean_papers_with_tier1"] / n_neg, 4)
        row["clean_tier1_high_paper_fpr"] = round(row["clean_papers_with_tier1_high"] / n_neg, 4)
        ablation_rows.append(row)
        print(
            f"{label:<62} | Retracted any={row['retracted_detected']:>2}/{len(pos)} "
            f"T1={row['retracted_detected_tier1']:>2}/{len(pos)} | Clean total={row['clean_total_alerts']:>3} "
            f"(HIGH={row['clean_high_alerts']:>3}) T1={row['clean_tier1_alerts']:>3} "
            f"(T1-HIGH={row['clean_tier1_high_alerts']:>3}) T1-paper-FPR={row['clean_tier1_paper_fpr']:5.1%} "
            f"| {row['avg_ms_per_paper']:.0f} ms/paper | panels={row['total_panels']}",
            flush=True,
        )
        print(f"    missed(any)={row['retracted_missed']} missed(T1)={row['retracted_missed_tier1']}", flush=True)

    # Speedup check: single-thread vs auto multi-thread on the largest clean paper
    speedup: dict = {}
    giant = dl_dir / "clean_control_PMC12674569.pdf"
    if giant.exists():
        rep_1, _ = audit_paths([giant], AuditConfig(max_workers=1))
        rep_mt, _ = audit_paths([giant], AuditConfig(max_workers=0))
        t1 = rep_1.summary["timing_ms"]["total"]
        tmt = rep_mt.summary["timing_ms"]["total"]
        sig_1 = [(m.panel_a_id, m.panel_b_id, m.alert_tier, m.severity.value) for m in rep_1.matches]
        sig_mt = [(m.panel_a_id, m.panel_b_id, m.alert_tier, m.severity.value) for m in rep_mt.matches]
        speedup = {
            "paper": "PMC12674569",
            "panels": rep_1.summary["panels_segmented"],
            "single_thread_ms": t1,
            "multi_thread_ms": tmt,
            "speedup_factor": round(t1 / max(tmt, 1.0), 2),
            "matches_identical": sig_1 == sig_mt,
        }
        print(
            f"\n[Speedup] {speedup['paper']} ({speedup['panels']} panels): "
            f"1-thread={t1:.0f} ms -> multi-thread={tmt:.0f} ms ({speedup['speedup_factor']}x faster, "
            f"exact_match={speedup['matches_identical']})"
        )

    return {"ablation": ablation_rows, "speedup": speedup, "per_paper": per_paper}


def plot_ablation(results: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = results["ablation"]
    labels = [r["short_label"] for r in rows]
    total = [r["clean_total_alerts"] for r in rows]
    tier1 = [r["clean_tier1_alerts"] for r in rows]
    tier1_high = [r["clean_tier1_high_alerts"] for r in rows]
    n_pos = rows[0]["retracted_evaluated"]
    rec_any = [r["retracted_detected"] for r in rows]
    rec_t1 = [r["retracted_detected_tier1"] for r in rows]
    total_panels = rows[-1]["total_panels"]
    clean_panels = rows[-1]["clean_panels"]
    n_papers = rows[0]["retracted_evaluated"] + rows[0]["clean_evaluated"]

    bg, ax_bg, grid, txt, sub = "#0b1120", "#111827", "#334155", "#f8fafc", "#cbd5e1"
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.4), dpi=150, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor(bg)
    for ax in (ax1, ax2):
        ax.set_facecolor(ax_bg)
        for spine in ax.spines.values():
            spine.set_color(grid)
        ax.tick_params(colors=sub)

    x = list(range(len(labels)))
    w = 0.27
    b1 = ax1.bar([i - w for i in x], total, w, color="#f59e0b", label="Total clean-control alerts")
    b2 = ax1.bar(x, tier1, w, color="#f43f5e", label="Tier-1 anomaly alerts")
    b3 = ax1.bar([i + w for i in x], tier1_high, w, color="#a855f7", label="Tier-1 HIGH alerts")
    ymax = max(total + [1])
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + ymax * 0.012,
                f"{int(h)}",
                ha="center",
                va="bottom",
                color=txt,
                fontsize=8.5,
                fontweight="bold",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl.replace(" ", "\n", 1) for lbl in labels], color=sub, fontsize=9)
    ax1.set_ylim(0, ymax * 1.15)
    ax1.set_ylabel(f"Alerts across {rows[0]['clean_evaluated']} clean PLoS Biol papers ({clean_panels:,} panels)", color=sub, fontsize=9)
    t1_drop = 100.0 * (1.0 - tier1[-1] / max(total[0], 1))
    ax1.set_title(
        f"Clean-Control Alerts: Raw CV {total[0]} total -> v0.4 Tier-1 {tier1[-1]} ({-t1_drop:+.1f}%)",
        color=txt,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(facecolor="#1e293b", edgecolor=grid, labelcolor=txt, fontsize=8.5, loc="upper right")

    w2 = 0.36
    r1 = ax2.bar([i - w2 / 2 for i in x], [100.0 * v / max(n_pos, 1) for v in rec_any], w2, color="#22c55e", label="Any alert")
    r2 = ax2.bar([i + w2 / 2 for i in x], [100.0 * v / max(n_pos, 1) for v in rec_t1], w2, color="#38bdf8", label="Tier-1 alert")
    for bars, vals in ((r1, rec_any), (r2, rec_t1)):
        for bar, v in zip(bars, vals, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.5,
                f"{v}/{n_pos}",
                ha="center",
                va="bottom",
                color=txt,
                fontsize=8.5,
                fontweight="bold",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl.replace(" ", "\n", 1) for lbl in labels], color=sub, fontsize=9)
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Retracted paper recall (%)", color=sub, fontsize=9)
    ax2.set_title(f"Recall on {n_pos} Real Retracted PLoS ONE PDFs", color=txt, fontsize=11, fontweight="bold", pad=10)
    ax2.legend(facecolor="#1e293b", edgecolor=grid, labelcolor=txt, fontsize=8.5, loc="upper center", ncol=2)

    fig.suptitle(
        f"FigSleuth v0.4 Real-World CC-BY Ablation ({n_papers} Published Papers, {total_panels:,} Segmented Panels)",
        color="#38bdf8",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved ablation chart to {out_png}")


def main() -> int:
    parser = argparse.ArgumentParser(description="FigSleuth real-world CC-BY ablation study.")
    parser.add_argument("--manifest", default=str(ROOT / "benchmarks" / "pmc_manifest.json"))
    parser.add_argument("--download-dir", default=str(ROOT / "benchmarks" / "pmc_downloads"))
    parser.add_argument("--out-dir", default=str(ROOT / "benchmarks" / "out" / "pmc_eval"))
    parser.add_argument("--export-assets", action="store_true", help="Write chart to assets/ablation_real_pmc.png.")
    parser.add_argument("--plot-only", action="store_true", help="Re-plot from saved ablation_results.json.")
    parser.add_argument(
        "--vlm-provider",
        default=None,
        choices=["gemini", "openai", "anthropic", "zhipu", "ollama"],
        help="Optional Stage-5 live VLM critic provider (e.g., zhipu for free glm-4v-flash).",
    )
    parser.add_argument("--vlm-model", default=None, help="Optional Stage-5 VLM model override.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ablation_results.json"

    if args.plot_only:
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        results = run_ablation(
            Path(args.download_dir),
            manifest,
            vlm_provider=args.vlm_provider,
            vlm_model=args.vlm_model,
        )
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved ablation summary to {out_path}")

    png = (ROOT / "assets" / "ablation_real_pmc.png") if args.export_assets else (out_dir / "ablation_real_pmc.png")
    plot_ablation(results, png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
