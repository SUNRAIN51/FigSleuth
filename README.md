<div align="center">

# 🔍 FigSleuth

**Local-First, Open-Source Biomedical PDF Figure Duplication & Research Integrity Screener**

*Detect cropped, rotated, mirrored, scaled, brightness-adjusted, and smooth Western-blot panel reuse across manuscripts — 100% offline on multi-core CPU, with Two-Tier forensic triage, PDF caption/label context, an interactive Blink + Curtain Wipe HTML report, and optional VLM critic.*

[![Version](https://img.shields.io/badge/version-0.3.0-0ea5e9.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-59%20tests%20%2B%20ruff-38bdf8.svg)](.github/workflows/ci.yml)
[![MCP Ready](https://img.shields.io/badge/MCP-Stdio%20Server-a855f7.svg)](#4-mcp-server-antigravity--claude-code--cursor)

**English** | [简体中文](README_zh.md)

<br />

<img src="assets/figsleuth_blink_demo.gif" width="88%" alt="FigSleuth interactive Curtain Wipe and Auto-Blink demo on real CC-BY retracted paper PMC4019472" />

*Live forensic walkthrough on real CC-BY retracted paper `PMC4019472` (Retraction Notice `PMC10990211`): FigSleuth automatically split 76 panels, filtered 29 charts, and exposed a 180° rotated + cropped IHC reuse (`317` verified geometric inliers, `Warped ZNCC = 0.932`) alongside 3 additional Tier-1 overlaps in **5.3 seconds on CPU**, completely offline.*

</div>

---

## Why FigSleuth?

Commercial image-duplication screeners (e.g., ImageTwin, Proofig) are expensive closed-source cloud SaaS tools requiring upload of unpublished manuscripts. Meanwhile, open-source scripts on GitHub either handle only pre-cropped single images, fail on smooth low-texture Western blots and gray-canvas composite figures, or drown reviewers in false alarms from bar charts, protein labels, legitimate fluorescence splits, and grayscale colocalization controls.

**FigSleuth v0.3** solves these real-world biomedical failure modes locally on CPU:

| Capability | Commercial Cloud SaaS | Naive Hash Scripts | **FigSleuth v0.3** |
| :--- | :---: | :---: | :---: |
| **100% Local & Air-Gapped (Zero Cloud Upload)** | ❌ | ✅ | ✅ |
| **End-to-End PDF → Adaptive Gray/Dark/White + T-Junction Splitter** | ✅ | ❌ | ✅ |
| **Crop + Arbitrary Rotation + H/V Flip + Gamma Invariant** | ✅ | ❌ | ✅ |
| **Keypoint-Free Dense Western Blot Strip Matcher (0°, 180°, H/V Flip)** | ✅ | ❌ | ✅ |
| **Chart / Dual-Polarity Text / Multichannel / Zoom Guards** | ✅ | ❌ | ✅ |
| **PDF Caption & Panel-Label Context + Two-Tier Forensic Triage** | Proprietary | ❌ | ✅ |
| **Offline HTML Report (Auto-Blink + Curtain Wipe + Tier Filters)** | Proprietary UI | ❌ | ✅ (Single HTML file) |
| **Multi-Threaded CPU Engine + Context-Aware `--vlm` Critic + MCP** | ❌ | ❌ | ✅ |
| **Install Footprint (No PyTorch / No GPU Required)** | Cloud | Light | **Pure CPU (`< 120 MB`)** |

---

## What's New in v0.3.0

- **Adaptive Gray-Canvas, Outer-Frame & Zero-Gutter T-Junction Splitter (`segment.py`)**: Strips rectangular outer figure borders, detects uniform gray/off-white/black gutters and crisp 1–3 px divider lines across light, dark, and gray canvases, and breaks borderless T-junction abutting composites while strictly protecting single Western blots and fluorescence micrographs from over-splitting (e.g., cleanly splitting gray-canvas `PMC4896442` from `7 → 30` sub-panels while preserving `PMC4658131` and `PMC4583418`).
- **Keypoint-Free Dense Western Blot Matcher (`wb_matcher.py`)**: Smooth low-texture gel strips often have too few SIFT corners once protein label text is masked. FigSleuth v0.3 adds a pure-CPU sliding dense NCC + Sobel gradient + fine membrane-grain matcher across 4 orientations (`0°`, `180°`, H-flip, V-flip) and mild scales — catching **both** retracted Fig. 9A & 9B blot duplications in `PMC3595257` (`Warped ZNCC = 0.999` & `0.996`) with **0 false positives across 1,794 real clean panels**!
- **Scholarly PDF Caption & Nearby Panel-Label Context (`context.py`)**: Uses PyMuPDF geometry (`page.get_text("blocks")` + fine-grained spans) to associate each panel with its figure caption and nearby header/side labels (e.g., `Phalloidin`, `IntAct-Actin`, `0 min`, `GFAP`) without cross-gutter bleed, emitting deterministic zero-LLM context cues (`colocalization`, `timelapse`, `spatial_multigene`, `multichannel`, `zoom_inset`) strictly on benign same-figure overlaps (never on rotated, flipped, cross-figure, partial-crop, or WB-dense anomalies!).
- **Principled Two-Tier Forensic Triage (`matcher.py`, `pipeline.py`, `report.py`, `cli.py`)**:
  - **Tier 1 (`tier1_anomaly` — High-Suspicion Anomaly)**: Cross-paper, cross-figure, rotated (`|rot| > 5°`), horizontally/vertically flipped, partial cropped/shifted (`overlap_ratio < 0.78`), scale-divergent (`scale < 0.85` or `> 1.18`), or keypoint-free WB dense matches.
  - **Tier 2 (`tier2_same_field_review` — Same-Figure Identical Field, Verify Caption)**: Same-figure, unrotated, unflipped near-1:1 full-frame overlaps (such as legitimate grayscale colocalization controls or time-lapse frames), annotated with extracted caption/label context cues.
  - `--fail-on-high` triggers strictly on **Tier-1 HIGH anomalies**, cutting clean-paper CI false triggers to **1/10 (10%)** on giant *PLoS Biology* PDFs while preserving full review visibility in the interactive HTML report.
- **Upgraded Interactive HTML Report & Context-Aware VLM Critic (`report.py`, `vlm_critic.py`)**: Adds **Original PDF Page Locator** (deduplicated embedded full journal page previews with crisp vector SVG highlights for Panel A/B + matched ROI polygons, click-to-zoom lightbox, and direct `Open PDF p.X ↗` `#page=N` jump links), a **1-click Bilingual EN / 中文 Toggle**, a collapsible 30-second Quick Guide, instant plain-language hover tooltips on all metrics & badges, Tier-1 vs Tier-2 KPI cards and filter pills, `RootSIFT Affine` vs `WB Dense NCC` method badges, extracted `Panel Labels` chips, collapsible `Figure Caption Excerpt`, updated CSV exports (`alert_tier`, `detection_method`, `context_hint`), and 6 structured semantic VLM verdicts injected with caption + label context.

---

## Quickstart

### 1. Install (Pure CPU, ~2 seconds with `uv`)

```bash
git clone https://github.com/sumarilkkxx/FigSleuth.git
cd FigSleuth
uv sync
```

*(Or `pip install -e .`; install optional `httpx` for `--vlm` via `uv sync --extra vlm`.)*

### 2. CLI Usage

```bash
# Scan a single PDF (100% offline, generates interactive HTML report with Tier-1/Tier-2 triage)
uv run figsleuth scan manuscript.pdf -o report.html --json report.json --csv report.csv

# Scan an entire folder for both within-paper and cross-paper panel reuse
uv run figsleuth scan ./lab_manuscripts/ -o lab_audit.html

# Focus strictly on Tier-1 high-suspicion anomalies (hide Tier-2 same-figure full-frame overlaps)
uv run figsleuth scan manuscript.pdf --tier1-only -o report.html

# Disable keypoint-free WB dense matching or opt into suppressed categories
uv run figsleuth scan manuscript.pdf --no-wb-dense --include-multichannel --include-zoom-insets

# Enable experimental high-texture intra-panel copy-move detection
uv run figsleuth scan manuscript.pdf --copy-move -o report.html

# CI / pre-submission gate (exit code 2 if any Tier-1 HIGH severity anomalies exist)
uv run figsleuth scan manuscript.pdf --fail-on-high -o none

# Optional: context-aware VLM critic ONLY on flagged candidate triptychs (Gemini / OpenAI / Anthropic / local Ollama)
uv run figsleuth scan manuscript.pdf --vlm ollama --vlm-model qwen2.5vl:7b -o report.html
```

### 3. Python API

```python
from figsleuth import AuditConfig, Severity, audit_paths
from figsleuth.report import export_html_report

report, panel_map = audit_paths(
    ["manuscript.pdf"],
    AuditConfig(enable_wb_dense=True, extract_context=True, min_severity=Severity.MEDIUM),
)
print(report.summary)
export_html_report(report, panel_map, "forensic_report.html")
```

### 4. MCP Server (Antigravity / Claude Code / Cursor)

```json
{
  "mcpServers": {
    "figsleuth": {
      "command": "uv",
      "args": ["--directory", "/path/to/FigSleuth", "run", "figsleuth", "mcp"]
    }
  }
}
```

Exposed tools: `scan_paper`, `scan_folder`, `get_engine_info` (all supporting `enable_wb_dense`, `tier1_only`, and returning explicit `triage_counts`).

---

## Benchmarks & Quantitative Ablation

FigSleuth ships with a **two-layer reproducible benchmark suite** (zero copyrighted PDFs committed; CC-BY papers are fetched on demand from official OA endpoints).

### Layer 1: Controlled Perturbation Stress Suite (`benchmarks/run_benchmark.py`)

22 synthetic multi-panel biomedical PDFs (10 within-paper controlled attacks + 1 cross-paper rotated-crop reuse + 1 intra-panel copy-move + 10 clean hard-negative controls packed with same-style fluorescence/H&E/Western blots, bar charts, and 3-page repeated journal logos):

<p align="center">
  <img src="assets/benchmark_sensitivity.png" width="95%" alt="FigSleuth controlled perturbation stress benchmark sensitivity chart" />
</p>

| Metric | Measured Result (v0.3.0 · Pure Offline CPU) |
| :--- | :---: |
| **Precision / Recall / F1** | **100.0% / 100.0% / 100.0%** (`12 / 12` attacks caught) |
| **Clean Hard-Negative Paper FPR** | **0.0%** (`0 / 10` PDFs) |
| **Average Runtime** | **557 ms / case** |

<details>
<summary>View per-attack synthetic stress breakdown (12/12 PASS, 10/10 CLEAN)</summary>

| Case | Attack Type | Status | Inliers | Warped ZNCC | Runtime | Detected Transform Label |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `pos_exact_reuse` | Exact copy | PASS | 345 | 1.000 | 490 ms | Exact / Near-Exact Reuse |
| `pos_crop_55pct` | 55% partial crop | PASS | 213 | 0.908 | 520 ms | Scaled 0.73× + Cropped (52% overlap) |
| `pos_rot_90` | 90° CW rotation | PASS | 262 | 0.990 | 455 ms | Rotated 90° |
| `pos_rot_180` | 180° rotation | PASS | 602 | 0.943 | 515 ms | Rotated 180° |
| `pos_rot_270` | 270° CW rotation | PASS | 293 | 0.988 | 460 ms | Rotated 270° |
| `pos_rot_arbitrary_17deg` | 17° arbitrary tilt | PASS | 316 | 0.995 | 512 ms | Rotated -17° + Scaled 0.85× + Cropped (69% overlap) |
| `pos_flip_horizontal` | Horizontal mirror | PASS | 300 | 1.000 | 472 ms | Horizontally Flipped |
| `pos_flip_vertical` | Vertical mirror | PASS | 619 | 0.971 | 535 ms | Vertically Flipped |
| `pos_brightness_contrast_gamma` | Gamma 0.72 + exposure | PASS | 228 | 0.986 | 484 ms | Contrast/Gamma Adjusted |
| `pos_scale_075_jpeg_q45` | 0.75× scale + JPEG Q45 | PASS | 281 | 0.979 | 502 ms | Scaled 1.33× |
| `cross_paper_rot90_crop` | Cross-PDF rot90 + crop | PASS | 76 | 0.959 | 679 ms | Rotated 90° + Scaled 0.73× + Cropped (51% overlap) |
| `pos_intra_copymove` | Feathered clone patch | PASS | 13 | 0.953 | 234 ms | Intra-Panel Copy-Move |
| `neg_control_01..10` | 10 clean hard-negative PDFs | **CLEAN (10/10)** | 0 | 0.000 | ~602 ms | — |

</details>

---

### Layer 2: 20-Paper Real-World CC-BY Evaluation & 4-Stage Ablation (`2,588` Panels)

Reproduce directly on **20 live CC-BY open-access papers** (**10 officially retracted *PLoS ONE* image-duplication papers** with published retraction notices + **10 clean 2024–2025 *PLoS Biology* microscopy/WB hard-negative papers** containing **1,794 clean panels**):

```bash
uv run python benchmarks/fetch_pmc_benchmark.py --save-html
uv run python benchmarks/run_ablation.py --export-assets
```

<p align="center">
  <img src="assets/ablation_real_pmc.png" width="95%" alt="FigSleuth v0.3 4-stage ablation chart across 20 real CC-BY papers showing Tier-1 alert collapse and retracted recall leap" />
</p>

| Ablation Stage (20 Real CC-BY Papers · 2,588 Panels) | Retracted Recall (All / Within-Paper) | Clean Total Alerts (HIGH) | Clean Tier-1 Alerts (T1-HIGH) | Clean Tier-1 Paper FPR (T1-HIGH FPR) | Avg Speed / Paper |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Raw CV Baseline** *(no biomedical filters)* | 10/10\* (9/9) | 684 (355) | 351 (137) | 100.0% (90.0%) | 8,427 ms |
| **2. + Chart & Dual-Polarity Text-Label Guards** | 9/10 (9/9) | 233 (131) | 39 (6) | 70.0% (30.0%) | 6,296 ms |
| **3. + Multichannel & Zoom-Inset Guards (`v0.2-equiv`)** | 8/10 (8/9) | 115 (67) | 28 (4) | 30.0% (10.0%) | 6,313 ms |
| **4. `v0.3 Default` (+ WB Dense + PDF Context + Two-Tier)** | **9/10 (9/9 = 100%)** | **115** *(87 T2 · 71 w/ hint)* | **28 *(-95.9% vs Raw)* (4 *(-98.9%)*)** | **30.0% (10.0%)** | **7,602 ms** |

*\*Note on Retracted Recall & Ground Truth*:
- **100% Within-Paper Retracted Recall (`9 / 9`)**: v0.3 catches all 9 retracted papers that have documented within-paper image overlaps — including **`PMC3595257`** (previously missed in v0.2, now caught by keypoint-free `wb_dense_ncc` on both Fig. 9A & 9B with `ZNCC = 0.996` and `0.999`!) and **`PMC4658131`**. Seven of the 9 trigger **Tier-1 Anomalies** (`PMC4019472`, `PMC4583418`, `PMC3585338`, `PMC4023980`, `PMC3595257`, `PMC5411067`, `PMC4658131`), while the remaining 2 (`PMC3585331`, `PMC7870153`) are unrotated 1:1 same-figure overlaps cleanly surfaced in **Tier-2** with **no benign context hint**.
- **Cross-Paper Ground-Truth Case (`PMC4896442`)**: Per official *PLoS ONE* retraction notice `PMC10637638`, `PMC4896442` Fig. 4c overlaps Fig. 11c of a separate *Scientific Reports* (2016) article (`doi:10.1038/srep29646`, `PMC4962080`) and Fig. 7c overlaps a separate 2012 paper — there is no documented within-paper duplication. (Raw CV's `10/10` included a coincidental text/chart false positive on `PMC4896442`.) v0.3's gray-canvas splitter now isolates all **30** sub-panels (`7 → 30`), ready for cross-paper folder screening.
- **Zero WB-Dense False Positives**: Keypoint-free dense Western blot matching produced **0 false positives across all 10 clean control PDFs (`1,794` panels)** and **0 false positives across 10 synthetic clean blots**.
- **Two-Tier Triage & Context Impact**:
  - **`PMC10957077`** (cytoskeletal colocalization methods paper with 52 same-cell grayscale pairs) dropped from **41 flat HIGH alerts → 0 Tier-1 alerts**, with **52 / 52 (100%)** triaged to Tier 2 and deterministically labeled `colocalization` / `timelapse` from PDF captions!
  - Across all 10 clean controls, **71 / 87 (81.6%)** Tier-2 pairs carry deterministic PDF context hints, **7 / 10** papers have **0 Tier-1 alerts of any severity**, and **9 / 10** papers have **0 Tier-1 HIGH alerts** (`--fail-on-high` CI passes on 9/10!).
  - **24 / 28** remaining clean Tier-1 alerts (and all **4 / 4** clean Tier-1 HIGH alerts) come from a single Visium spatial transcriptomics paper (`PMC12539703`) showing the exact same brain tissue section across **4 different figures** (Figs. 3–6) colored by different genes. Excluding `PMC12539703`, the remaining **9 giant *PLoS Biology* controls (`1,656` panels)** average **0.44 Tier-1 alerts** and **0.00 Tier-1 HIGH alerts** per paper!
- **Parallel CPU Speedup**: On `PMC12674569` (**313 segmented panels**), single-thread `27,298 ms` → auto multi-thread **`12,632 ms` (`2.16×` faster, `exact_match = True`)**.

<details>
<summary>View full 20-paper real-world CC-BY breakdown (10 Retracted PLoS ONE + 10 Clean PLoS Biology)</summary>

| Paper (CC-BY) | Group | Panels (Screened / Charts) | Matches (T1 [T1-H] / T2) | Method & Top Verified Signal | Context Hints | Runtime |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| `PMC4019472` *(Notice `PMC10990211`)* | Retracted *PLoS ONE* | 76 (46 / 29) | **4 (4 [3] / 0)** | RootSIFT · Cropped 39% (`in=165, ZNCC=0.990`) & Rot 180° (`ZNCC=0.932`) | — | 5.3 s |
| `PMC4583418` *(Notice `PMC10863867`)* | Retracted *PLoS ONE* | 90 (40 / 50) | **6 (6 [6] / 0)** | RootSIFT · T-junction split! Cropped 18% (`in=84, ZNCC=0.995`) | — | 5.0 s |
| `PMC4023980` *(Notice `PMC10986959`)* | Retracted *PLoS ONE* | 80 (48 / 31) | **3 (2 [2] / 1)** | RootSIFT · V-Flipped + Cropped 38% (`in=111, ZNCC=0.884`) | — | 5.7 s |
| `PMC3595257` *(Notice `PMC11185450`)* | Retracted *PLoS ONE* | 51 (40 / 11) | **2 (2 [2] / 0)** | **WB Dense NCC** · Fig 9B H-Flip (`ZNCC=0.999`) & Fig 9A Exact (`ZNCC=0.996`) | — | 11.6 s |
| `PMC5411067` *(Notice `PMC10631659`)* | Retracted *PLoS ONE* | 64 (36 / 27) | **1 (1 [1] / 0)** | RootSIFT · Rotated 180° + Cropped 43% (`in=137, ZNCC=0.635`) | — | 8.8 s |
| `PMC3585338` *(Notice `PMC10986984`)* | Retracted *PLoS ONE* | 31 (27 / 4) | **2 (1 [1] / 1)** | RootSIFT · Cropped 17% (`in=65, ZNCC=0.683`) | — | 3.1 s |
| `PMC4658131` *(Notice `PMC10662744`)* | Retracted *PLoS ONE* | 156 (101 / 54) | **1 (1 [0] / 0)** | RootSIFT · Cropped 15% (`in=54, ZNCC=0.835`) | — | 10.7 s |
| `PMC7870153` *(Notice `PMC10249793`)* | Retracted *PLoS ONE* | 117 (46 / 69) | **5 (0 [0] / 5)** | RootSIFT · Same-figure Exact/Near-Exact (`in=43, ZNCC=0.742`) | — | 8.6 s |
| `PMC3585331` *(Notice `PMC10538698`)* | Retracted *PLoS ONE* | 99 (51 / 48) | **1 (0 [0] / 1)** | RootSIFT · Same-figure Exact/Near-Exact (`in=46, ZNCC=0.451`) | — | 3.4 s |
| `PMC4896442` *(Notice `PMC10637638`)* | Retracted *(Cross-Paper)* | **30** (30 / 0) | 0 (0 [0] / 0) | Gray-canvas split (`7→30` panels); reuse is cross-paper (*Sci Rep* `PMC4962080`) | — | 6.5 s |
| `PMC11530026` | Clean *PLoS Biol* 2024 | 103 (56 / 47) | **0 (0 [0] / 0)** | Clean ✅ | — | 6.0 s |
| `PMC12416842` | Clean *PLoS Biol* 2025 | 161 (93 / 68) | 1 (**0 [0]** / 1) | 0 Tier-1 ✅ (1 Tier-2 same-field) | `colocalization` | 5.4 s |
| `PMC12674569` | Clean *PLoS Biol* 2025 | 313 (158 / 153) | 5 (**0 [0]** / 5) | 0 Tier-1 ✅ (5 Tier-2 same-field) | — | 12.2 s |
| `PMC12716710` | Clean *PLoS Biol* 2025 | 213 (125 / 88) | 3 (**0 [0]** / 3) | 0 Tier-1 ✅ (3/3 Tier-2 hinted) | `multichannel` | 10.8 s |
| `PMC11602027` | Clean *PLoS Biol* 2024 | 138 (80 / 56) | 4 (**0 [0]** / 4) | 0 Tier-1 ✅ (4/4 Tier-2 hinted) | `colocalization` | 7.0 s |
| `PMC11343613` | Clean *PLoS Biol* 2024 | 219 (176 / 42) | 10 (**0 [0]** / 10) | 0 Tier-1 ✅ (3/10 Tier-2 hinted) | `multichannel` | 9.4 s |
| `PMC10957077` | Clean *PLoS Biol* 2024 | 178 (147 / 31) | 52 (**0 [0]** / 52) | 0 Tier-1 ✅ (**52/52** actin colocalization pairs hinted!) | `colocalization`, `timelapse` | 8.5 s |
| `PMC11421793` | Clean *PLoS Biol* 2024 | 169 (110 / 58) | 3 (1 [**0**] / 2) | 1 Tier-1 MEDIUM (Cropped 76% overlap) | — | 6.4 s |
| `PMC12671742` | Clean *PLoS Biol* 2025 | 162 (117 / 45) | 5 (3 [**0**] / 2) | 3 Tier-1 MEDIUM (shaded BioRender / montage) | — | 8.7 s |
| `PMC12539703` | Clean *PLoS Biol* 2025 | 138 (107 / 30) | 32 (24 [4] / 8) | Same Visium slice plotted across 4 separate figures (Figs. 3–6) | `spatial_multigene` (8/8 T2) | 10.1 s |

</details>

<p align="center">
  <img src="assets/real_ccby_pmc4019472_showcase.png" width="92%" alt="Static breakdown of PMC4019472 180-degree rotated overlap" />
</p>

---

## Honest Limitations & Roadmap

1. **Cross-Figure Spatial Transcriptomics Maps (`PMC12539703`)**: When a paper renders the exact same Visium tissue section across *multiple separate figures* (e.g., Figs. 3, 4, 5, and 6) colored by different marker genes, FigSleuth intentionally keeps cross-figure matches in **Tier 1** so real cross-figure reuse can never hide behind a benign heuristic; pass `--vlm` (which receives the extracted captions and panel labels) or use the Blink Comparator for rapid verification.
2. **Same-Figure Unrotated Exact Reuse (`PMC7870153`, `PMC3585331`)**: Identical unrotated 1:1 panels inside the same figure are geometrically indistinguishable from grayscale colocalization controls without reading labels/captions. FigSleuth places them in **Tier 2 (`Verify Caption`)** — notably, legitimate controls receive deterministic `Context` hints (`71/87` clean Tier-2 pairs), whereas `PMC7870153` and `PMC3585331` show **no benign context hint**, highlighting them immediately during Tier-2 review.
3. **No External Web Index**: Unlike commercial publisher hubs, FigSleuth screens only local PDFs and folders you supply (guaranteeing 100% manuscript privacy). Cross-paper overlaps (like `PMC4896442` vs `PMC4962080`) require scanning both PDFs together in a local directory.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for mathematical details.

---

## Research Integrity Disclaimer

> **FigSleuth is an automated anomaly-screening aid for human reviewers — NOT an automated finding of scientific misconduct.**
> Flagged visual overlaps may stem from legitimate colocalization controls, multi-channel microscopy merges, spatial multi-gene maps, time-lapse series, zoomed insets, or benign figure-assembly mistakes. Always verify flagged pairs visually with the Blink Comparator and inspect original raw data before drawing conclusions.

---

## License

MIT License — see [LICENSE](LICENSE).
