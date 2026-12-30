"""Run the FigSleuth controlled synthetic benchmark and export metrics + sensitivity chart."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import generate_benchmark_suite  # noqa: E402

from figsleuth.models import AuditConfig, Severity  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402
from figsleuth.report import export_html_report, render_match_visuals  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FigSleuth synthetic benchmark suite.")
    parser.add_argument("--out-dir", default=str(ROOT / "benchmarks" / "out"))
    parser.add_argument("--quick", action="store_true", help="Run a smaller subset for fast CI.")
    parser.add_argument("--no-plot", action="store_true", help="Skip matplotlib PNG chart generation.")
    parser.add_argument(
        "--export-assets",
        action="store_true",
        help="Also export showcase visuals and chart into assets/ for README.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cases = generate_benchmark_suite(out_dir / "pdfs", quick=args.quick)

    tp = fp = fn = tn = 0
    per_case: list[dict] = []
    showcase_saved = False

    for case in cases:
        cfg = AuditConfig(
            enable_copy_move=(case.category == "copy_move"),
            min_severity=Severity.MEDIUM,
        )
        report, panel_map = audit_paths(case.paths, cfg)
        detected = (
            len(report.copy_moves) if case.category == "copy_move" else len(report.matches)
        )
        runtime_ms = report.summary["timing_ms"]["total"]

        if case.expected_matches > 0:
            hit = detected >= 1
            if hit:
                tp += 1
            else:
                fn += 1
            extra_fp = max(0, detected - case.expected_matches)
            fp += extra_fp
            status = "PASS" if hit and extra_fp == 0 else ("TP+FP" if hit else "MISS")
        else:
            if detected == 0:
                tn += 1
                status = "CLEAN"
            else:
                fp += detected
                status = f"FP({detected})"

        top_zncc = (
            report.copy_moves[0].patch_zncc
            if case.category == "copy_move" and report.copy_moves
            else (report.matches[0].warped_zncc if report.matches else 0.0)
        )
        top_inliers = (
            report.copy_moves[0].inliers
            if case.category == "copy_move" and report.copy_moves
            else (report.matches[0].inliers if report.matches else 0)
        )
        label = (
            "Intra-Panel Copy-Move"
            if case.category == "copy_move" and report.copy_moves
            else (report.matches[0].transform_label if report.matches else "-")
        )

        per_case.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "attack": case.attack,
                "expected": case.expected_matches,
                "detected": detected,
                "status": status,
                "inliers": top_inliers,
                "warped_zncc": round(top_zncc, 4),
                "detected_label": label,
                "runtime_ms": runtime_ms,
                "charts_filtered": report.summary["panels_skipped_charts"],
            }
        )

        # Save an interactive HTML demo + README showcase visual from a crisp rotated/cropped match
        if (
            args.export_assets
            and not showcase_saved
            and case.attack in {"rot_90", "cross_paper_rot90_crop"}
            and report.matches
        ):
            m0 = report.matches[0]
            vis = render_match_visuals(panel_map[m0.panel_a_id], panel_map[m0.panel_b_id], m0)
            import cv2
            from PIL import Image

            assets_dir = ROOT / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            # Compose a crisp 3-column showcase strip: Annotated A | Annotated B | Keypoint Match Lines
            pa, pb = vis["ann_a"], vis["ann_b"]
            overlay = cv2.addWeighted(vis["panel_a"], 0.5, vis["warped_b"], 0.5, 0)
            th = 320
            tiles = []
            for img, title in [
                (pa, "Panel A (Original + Green ROI)"),
                (pb, f"Panel B ({m0.transform_label})"),
                (overlay, f"Aligned 50/50 Overlay (ZNCC={m0.warped_zncc:.3f})"),
            ]:
                ih, iw = img.shape[:2]
                nw = max(80, int(round(iw * (th / float(ih)))))
                r = cv2.resize(img, (nw, th), interpolation=cv2.INTER_AREA)
                header = cv2.copyMakeBorder(r, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(15, 23, 42))
                cv2.putText(header, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA)
                tiles.append(header)
            sep = cv2.copyMakeBorder(tiles[0][:, :1] * 0, 0, 0, 0, 11, cv2.BORDER_CONSTANT, value=(11, 17, 32))
            strip = cv2.hconcat([tiles[0], sep, tiles[1], sep, tiles[2]])
            Image.fromarray(strip).save(assets_dir / "forensic_showcase.png")
            Image.fromarray(vis["matches_canvas"]).save(assets_dir / "keypoint_matches_demo.png")
            export_html_report(report, panel_map, out_dir / "demo_forensic_report.html")
            showcase_saved = True

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    n_neg = sum(1 for c in cases if c.category == "negative")
    neg_fp_cases = sum(1 for r in per_case if r["category"] == "negative" and r["detected"] > 0)
    fpr = neg_fp_cases / max(n_neg, 1)
    avg_ms = sum(r["runtime_ms"] for r in per_case) / max(len(per_case), 1)

    metrics = {
        "total_cases": len(cases),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "negative_paper_fpr": round(fpr, 4),
        "avg_runtime_ms": round(avg_ms, 1),
        "cases": per_case,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "synthetic_benchmark_results.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== FigSleuth Synthetic Forensic Benchmark ===")
    print(
        f"Precision: {precision:.1%} | Recall: {recall:.1%} | F1: {f1:.1%} | "
        f"Clean-Control Paper FPR: {fpr:.1%} | Avg Runtime: {avg_ms:.0f} ms/case"
    )
    print(f"{'Case':<26} {'Status':<8} {'Inliers':>7} {'ZNCC':>7} {'ms':>7}  Detected Label")
    for r in per_case:
        print(
            f"{r['case_id']:<26} {r['status']:<8} {r['inliers']:>7} "
            f"{r['warped_zncc']:>7.3f} {r['runtime_ms']:>7.0f}  {r['detected_label']}"
        )

    if not args.no_plot:
        import matplotlib.pyplot as plt

        pos_rows = [r for r in per_case if r["expected"] > 0]
        labels = [r["attack"].replace("_", "\n") for r in pos_rows]
        znccs = [r["warped_zncc"] for r in pos_rows]
        colors = ["#22c55e" if r["status"] == "PASS" else "#f43f5e" for r in pos_rows]

        fig, ax = plt.subplots(figsize=(11, 4.4), dpi=160)
        fig.patch.set_facecolor("#0b1120")
        ax.set_facecolor("#111827")
        bars = ax.bar(range(len(labels)), znccs, color=colors, width=0.62, edgecolor="#1e293b")
        ax.axhline(0.62, color="#38bdf8", linestyle="--", linewidth=1.2, label="HIGH ZNCC threshold (0.62)")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8, color="#cbd5e1")
        ax.set_ylabel("Warped ROI ZNCC", color="#e2e8f0", fontsize=10)
        ax.set_ylim(0, 1.08)
        ax.tick_params(axis="y", colors="#cbd5e1")
        ax.set_title(
            f"FigSleuth Controlled Perturbation Stress Suite — Recall {recall:.0%} | Precision {precision:.0%} | Clean-Control FPR {fpr:.0%}",
            color="#f8fafc",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        for bar, val in zip(bars, znccs, strict=False):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.025,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                color="#e2e8f0",
                fontsize=8,
            )
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", loc="lower right")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        plt.tight_layout()
        plot_path = (ROOT / "assets" / "benchmark_sensitivity.png") if args.export_assets else (out_dir / "benchmark_sensitivity.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[FigSleuth] Saved sensitivity chart: {plot_path}")

    return 0 if (recall >= 0.90 and fpr == 0.0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
