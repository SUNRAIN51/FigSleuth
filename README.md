<div align="center">

# 🔍 FigSleuth

**Local-First, Open-Source Biomedical PDF Figure Duplication & Research Integrity Screener**

*Detect cropped, rotated, mirrored, scaled, and brightness-adjusted panel reuse across manuscripts — 100% offline on multi-core CPU, with an interactive Blink + Curtain Wipe HTML report and optional VLM critic.*

[![Version](https://img.shields.io/badge/version-0.2.0-0ea5e9.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-27%20tests%20%2B%20ruff-38bdf8.svg)](.github/workflows/ci.yml)
[![MCP Ready](https://img.shields.io/badge/MCP-Stdio%20Server-a855f7.svg)](#4-mcp-server-antigravity--claude-code--cursor)

**English** | [简体中文](README_zh.md)

<br />

<img src="assets/figsleuth_blink_demo.gif" width="88%" alt="FigSleuth interactive Curtain Wipe and Auto-Blink demo on real CC-BY retracted paper PMC4019472" />

*Live forensic walkthrough on real CC-BY retracted paper `PMC4019472` (Retraction Notice `PMC10990211`): FigSleuth automatically split 72 panels, filtered 29 charts, and exposed a 180° rotated + 75% cropped IHC reuse (`321` verified geometric inliers, `Warped ZNCC = 0.932`) in **3.4 seconds on CPU**, completely offline.*

</div>

---

## Why FigSleuth?

Commercial image-duplication screeners (e.g., ImageTwin, Proofig) are expensive closed-source cloud SaaS tools requiring upload of unpublished manuscripts. Meanwhile, open-source scripts on GitHub either handle only pre-cropped single images or drown users in false alarms from bar charts, printed protein labels (`c-Myc`, `Tubulin`, white-on-black `Phase | Merge` fluorescence text), legitimate multi-channel fluorescence splits (`GFP` vs `Merged`), and magnified zoom insets.

**FigSleuth v0.2** solves these real-world biomedical failure modes locally on CPU:

| Capability | Commercial Cloud SaaS | Naive Hash Scripts | **FigSleuth v0.2** |
| :--- | :---: | :---: | :---: |
| **100% Local & Air-Gapped (Zero Cloud Upload)** | ❌ | ✅ | ✅ |
| **End-to-End PDF → Guillotine + T-Junction Pinwheel Panel Split** | ✅ | ❌ | ✅ |
| **Crop + Arbitrary Rotation + H/V Flip + Gamma Invariant** | ✅ | ❌ | ✅ |
| **Chart / BioRender / Dual-Polarity Text-Label Masking** | ✅ | ❌ | ✅ |
| **Legitimate Fluorescence Channel Split & Zoom-Inset Filter** | ✅ | ❌ | ✅ |
| **Offline HTML Report (Auto-Blink + Curtain Wipe + Diff Map)** | Proprietary UI | ❌ | ✅ (Single HTML file) |
| **Multi-Threaded CPU Engine + Optional `--vlm` Critic + MCP** | ❌ | ❌ | ✅ |
| **Install Footprint (No PyTorch / No GPU Required)** | Cloud | Light | **Pure CPU (`< 120 MB`)** |

---

## Key Features (v0.2.0)

- **Multi-Threaded End-to-End PDF & Folder Screening**: Scan a single PDF (`paper.pdf`), loose figures, or an entire lab directory (`./lab_papers/`) for **within-paper + cross-paper** reuse. Multi-threaded CPU execution achieves **1.79× speedup** on giant 285-panel papers (`12.3s → 6.8s`) with **bit-for-bit identical deterministic results**.
- **T-Junction / Pinwheel Composite Panel Splitter (`segment.py`)**: Combines polarity-aware recursive gutter projection (both light-canvas brightfield and dark-canvas fluorescence) with a **morphological connected-component fallback** and nested-bbox deduplication — breaking complex multi-column *PLoS* / *Nature* / *Cell* T-junction layouts (e.g., `PMC4583418` Fig. 2B).
- **Biomedical-Aware Anti-False-Positive Stack (`-85.1%` clean-paper alerts on 20 real PDFs)**:
  - Deduplicates multi-page journal headers/logos (`>= 3` pages).
  - Filters bar/line charts, bimodal black-on-white rotated axis text labels, and flat-fill vector schematics (`modality.py`).
  - Suppresses keypoints on **both black-on-white labels** (`c-Myc`, `Tubulin`) and **achromatic white-on-black fluorescence overlay text** (`Phase`, `Merge`, `IMC6`) before matching (`features.py`).
  - Suppresses legitimate same-figure **multi-channel fluorescence splits** (`DAPI` / `GFP` / `Merged` via warped-ROI RGB channel-drop physics) and **same-figure magnified zoom insets** (`matcher.py`), both toggleable via CLI flags.
- **Full 2D Similarity + Reflection Geometric Verification**: CLAHE + RootSIFT (with low-contrast & ORB fallbacks) matched across normal & horizontally flipped orientations, verified via well-conditioned RANSAC affine geometry, spatial spread entropy, warped-ROI **ZNCC**, **Sobel Gradient NCC**, and local **SSIM**.
- **Interactive Offline HTML Forensic Report (`report.py`)**: Zero CDN dependencies — features **Auto-Blink Comparator** (with live Green ↔ Red frame flash & HUD badges + 3 speed presets), **Curtain Split Wipe**, **50/50 Opacity Slider**, **Original Unwarped Panel B Reference**, **Aligned Structural Diff Heatmap**, **Keypoint Match Lines**, and **JSON / CSV export**.
- **Optional Surgical VLM Critic (`--vlm`) & Zero-Dependency MCP Server (`figsleuth mcp`)**: Run Gemini / OpenAI-compatible / Anthropic / local Ollama *only* on top flagged triptychs, or connect FigSleuth directly into Antigravity, Claude Code, or Cursor via stdio MCP.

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
# Scan a single PDF (100% offline, generates interactive HTML report)
uv run figsleuth scan manuscript.pdf -o report.html --json report.json --csv report.csv

# Scan an entire folder for both within-paper and cross-paper panel reuse
uv run figsleuth scan ./lab_manuscripts/ -o lab_audit.html

# Enable experimental high-texture intra-panel copy-move detection
uv run figsleuth scan manuscript.pdf --copy-move -o report.html

# Control CPU threads or opt into suppressed categories
uv run figsleuth scan manuscript.pdf --workers 4 --include-multichannel --include-zoom-insets

# CI / pre-submission gate (exit code 2 if any HIGH severity overlaps exist)
uv run figsleuth scan manuscript.pdf --fail-on-high -o none

# Optional: surgical VLM critic ONLY on flagged candidate pairs (Gemini / OpenAI / Anthropic / local Ollama)
uv run figsleuth scan manuscript.pdf --vlm ollama --vlm-model qwen2.5vl:7b -o report.html
```

### 3. Python API

```python
from figsleuth import AuditConfig, Severity, audit_paths
from figsleuth.report import export_html_report

report, panel_map = audit_paths(
    ["manuscript.pdf"],
    AuditConfig(enable_copy_move=False, min_severity=Severity.MEDIUM),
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

Exposed tools: `scan_paper`, `scan_folder`, `get_engine_info`.

---

## Benchmarks & Quantitative Ablation

FigSleuth ships with a **two-layer reproducible benchmark suite** (zero copyrighted PDFs committed; CC-BY papers are fetched on demand from official OA endpoints).

### Layer 1: Controlled Perturbation Stress Suite (`benchmarks/run_benchmark.py`)

22 synthetic multi-panel biomedical PDFs (10 within-paper controlled attacks + 1 cross-paper rotated-crop reuse + 1 intra-panel copy-move + 10 clean hard-negative controls packed with same-style fluorescence/H&E/Western blots, bar charts, and 3-page repeated journal logos):

<p align="center">
  <img src="assets/benchmark_sensitivity.png" width="95%" alt="FigSleuth controlled perturbation stress benchmark sensitivity chart" />
</p>

| Metric | Measured Result (Pure Offline CPU) |
| :--- | :---: |
| **Precision / Recall / F1** | **100.0% / 100.0% / 100.0%** (`12 / 12` attacks caught) |
| **Clean Hard-Negative Paper FPR** | **0.0%** (`0 / 10` PDFs) |
| **Average Runtime** | **446 ms / case** |

<details>
<summary>View per-attack synthetic stress breakdown (12/12 PASS, 10/10 CLEAN)</summary>

| Case | Attack Type | Status | Inliers | Warped ZNCC | Runtime | Detected Transform Label |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `pos_exact_reuse` | Exact copy | PASS | 345 | 1.000 | 477 ms | Exact / Near-Exact Reuse |
| `pos_crop_55pct` | 55% partial crop | PASS | 213 | 0.908 | 512 ms | Scaled 0.73× + Cropped (52% overlap) |
| `pos_rot_90` | 90° CW rotation | PASS | 262 | 0.990 | 471 ms | Rotated 90° |
| `pos_rot_180` | 180° rotation | PASS | 602 | 0.943 | 522 ms | Rotated 180° |
| `pos_rot_270` | 270° CW rotation | PASS | 293 | 0.988 | 456 ms | Rotated 270° |
| `pos_rot_arbitrary_17deg` | 17° arbitrary tilt | PASS | 316 | 0.995 | 494 ms | Rotated -17° + Scaled 0.85× + Cropped |
| `pos_flip_horizontal` | Horizontal mirror | PASS | 300 | 1.000 | 467 ms | Horizontally Flipped |
| `pos_flip_vertical` | Vertical mirror | PASS | 619 | 0.971 | 532 ms | Vertically Flipped |
| `pos_brightness_contrast_gamma` | Gamma 0.72 + exposure | PASS | 228 | 0.986 | 481 ms | Contrast/Gamma Adjusted |
| `pos_scale_075_jpeg_q45` | 0.75× scale + JPEG Q45 | PASS | 281 | 0.979 | 489 ms | Scaled 1.33× |
| `cross_paper_rot90_crop` | Cross-PDF rot90 + crop | PASS | 76 | 0.959 | 346 ms | Rotated 90° + Scaled 0.73× + Cropped |
| `pos_intra_copymove` | Feathered clone patch | PASS | 13 | 0.953 | 137 ms | Intra-Panel Copy-Move |
| `neg_control_01..10` | 10 clean hard-negative PDFs | **CLEAN (10/10)** | 0 | 0.000 | ~444 ms | — |

</details>

---

### Layer 2: 20-Paper Real-World CC-BY Evaluation & 3-Stage Ablation (`2,397` Panels)

Reproduce directly on **20 live CC-BY open-access papers** (**10 officially retracted *PLoS ONE* image-duplication papers** with published retraction notices + **10 clean 2024–2025 *PLoS Biology* microscopy/WB hard-negative papers** containing **1,664 clean panels**):

```bash
uv run python benchmarks/fetch_pmc_benchmark.py --save-html
uv run python benchmarks/run_ablation.py
```

<p align="center">
  <img src="assets/ablation_real_pmc.png" width="95%" alt="FigSleuth 3-stage anti-FP ablation chart across 20 real CC-BY papers" />
</p>

| Ablation Stage (20 Real CC-BY Papers · 2,397 Panels) | Retracted Recall | Clean-Control Total Alerts | Clean-Control HIGH Alerts | Avg Speed / Paper |
| :--- | :---: | :---: | :---: | :---: |
| **1. Raw CV Baseline** *(no biomedical filters)* | 9 / 10 (90.0%) | 651 | 322 | 6,550 ms |
| **2. + Chart & Dual-Polarity Text-Label Guards** | 9 / 10 (90.0%) | 200 *(-69.3%)* | 121 *(-62.4%)* | 4,228 ms |
| **3. + Multichannel & Zoom-Inset Guards (`v0.2 Default`)** | **8 / 10 (80.0%)** | **97 *(-85.1%)*** | **63 *(-80.4%)*** | **4,236 ms** |

- **Parallel CPU Speedup**: On `PMC12674569` (**285 segmented panels**), single-thread `12,274 ms` → auto multi-thread **`6,851 ms` (`1.79×` faster, `exact_match = True`)**.
- **Notable Boundary Case (`PMC10957077`)**: Nearly half of all remaining clean-control alerts (**48/97** total, **41/63** HIGH) come from a single cytoskeletal colocalization methods paper (*IntAct*, *PLoS Biol* 2024) showing 40+ side-by-side **grayscale-vs-grayscale colocalization pairs** of the exact same actin cell (endogenous Phalloidin vs IntAct-tagged actin, `ZNCC = 0.954`). Excluding this colocalization benchmark paper, the remaining **9 giant *PLoS Biology* controls (1,487 panels)** average only **5.4 total alerts / 2.4 HIGH alerts per paper**, with `PMC12416842` (145 panels) and `PMC11530026` (97 panels) achieving **0 false alarms** completely offline!

<details>
<summary>View full 20-paper real-world CC-BY breakdown (10 Retracted PLoS ONE + 10 Clean PLoS Biology)</summary>

| Paper (CC-BY) | Group | Panels (Screened / Charts) | Matches (H / M) | Top Verified Signal | Runtime |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `PMC4019472` *(Notice `PMC10990211`)* | Retracted *PLoS ONE* | 72 (42 / 29) | **4 (3 / 1)** | Cropped 39% (`in=165, ZNCC=0.990`) & Rot 180° (`ZNCC=0.932`) | 3.4 s |
| `PMC4583418` *(Notice `PMC10863867`)* | Retracted *PLoS ONE* | 89 (40 / 49) | **6 (5 / 1)** | T-junction split! Cropped 19% (`in=84, ZNCC=0.995`) | 2.8 s |
| `PMC4023980` *(Notice `PMC10986959`)* | Retracted *PLoS ONE* | 78 (46 / 31) | **2 (2 / 0)** | Exact/Near-Exact (`ZNCC=0.992`) & V-Flipped Transwell (`ZNCC=0.870`) | 3.8 s |
| `PMC5411067` *(Notice `PMC10631659`)* | Retracted *PLoS ONE* | 57 (33 / 23) | **1 (1 / 0)** | Rotated 180° + Cropped 43% (`in=137, ZNCC=0.635`) | 4.7 s |
| `PMC7870153` *(Notice `PMC10249793`)* | Retracted *PLoS ONE* | 109 (42 / 66) | **3 (1 / 2)** | Exact/Near-Exact (`in=45, ZNCC=0.741`) | 4.2 s |
| `PMC4658131` *(Notice `PMC10662744`)* | Retracted *PLoS ONE* | 145 (98 / 46) | **1 (0 / 1)** | Cropped 15% (`in=51, ZNCC=0.834`) | 6.9 s |
| `PMC3585338` *(Notice `PMC10986984`)* | Retracted *PLoS ONE* | 28 (25 / 3) | **1 (0 / 1)** | Partial Overlap (`in=36, ZNCC=0.471`) | 1.5 s |
| `PMC3585331` *(Notice `PMC10538698`)* | Retracted *PLoS ONE* | 97 (51 / 46) | **1 (0 / 1)** | Partial Overlap (`in=46, ZNCC=0.451`) | 1.6 s |
| `PMC3595257` *(Notice `PMC11185450`)* | Retracted *PLoS ONE* | 51 (40 / 11) | 0 | Low-texture WB similarity *(missed after strict text mask)* | 2.8 s |
| `PMC4896442` *(Notice `PMC10637638`)* | Retracted *PLoS ONE* | 7 (7 / 0) | 0 | Very few raster panels extracted | 1.7 s |
| `PMC12416842` | Clean *PLoS Biol* 2025 | 145 (84 / 61) | **0 (0 / 0)** | Clean ✅ | 2.9 s |
| `PMC11530026` | Clean *PLoS Biol* 2024 | 97 (45 / 52) | **0 (0 / 0)** | Clean ✅ | 4.0 s |
| `PMC11421793` | Clean *PLoS Biol* 2024 | 147 (91 / 56) | 1 (1 / 0) | Down from 75 → 1 after dark-bg text masking! | 4.1 s |
| `PMC12674569` | Clean *PLoS Biol* 2025 | 285 (140 / 143) | 4 (3 / 1) | Complex montage panels | 6.5 s |
| `PMC12716710` | Clean *PLoS Biol* 2025 | 176 (105 / 71) | 4 (3 / 1) | Complex montage panels | 6.7 s |
| `PMC11602027` | Clean *PLoS Biol* 2024 | 135 (75 / 58) | 4 (2 / 2) | Time-lapse yeast microscopy frames | 4.2 s |
| `PMC12671742` | Clean *PLoS Biol* 2025 | 146 (106 / 40) | 6 (1 / 5) | Shaded BioRender schematic / montage | 5.3 s |
| `PMC11343613` | Clean *PLoS Biol* 2024 | 231 (188 / 42) | 9 (7 / 2) | Grayscale channel / time-series | 6.9 s |
| `PMC12539703` | Clean *PLoS Biol* 2025 | 125 (97 / 27) | 21 (5 / 16) | Spatial transcriptomics maps (same tissue, diff genes) | 6.4 s |
| `PMC10957077` | Clean *PLoS Biol* 2024 | 177 (145 / 32) | 48 (41 / 7) | Grayscale actin colocalization validation paper | 5.5 s |

</details>

<p align="center">
  <img src="assets/real_ccby_pmc4019472_showcase.png" width="92%" alt="Static breakdown of PMC4019472 180-degree rotated overlap with 321 verified inliers" />
</p>

---

## Honest Limitations & Roadmap

1. **Grayscale Colocalization Pairs & Spatial Transcriptomics Maps (`PMC10957077`, `PMC12539703`)**: Two grayscale images of the exact same cell imaged in two colocalizing channels — or the same spatial tissue slice colored by two different marker genes — are *geometrically identical by design*. Pure pixel geometry cannot distinguish them without reading figure captions; use `--vlm` or the interactive Blink Comparator for rapid human triage.
2. **Smooth Low-Texture Western Blot Single-Band Splicing (`PMC3595257`)**: Removing printed label text (`c-Myc`, `Tubulin`) eliminated massive false positives on blots, while making smooth low-contrast gel bands harder for classical SIFT alone. *(v0.3 roadmap: optional lightweight ONNX DINOv2 / SuperPoint descriptor plugin.)*
3. **No External Web Index**: Unlike commercial publisher hubs, FigSleuth screens only local PDFs and folders you supply (guaranteeing 100% manuscript privacy).

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for mathematical details.

---

## Research Integrity Disclaimer

> **FigSleuth is an automated anomaly-screening aid for human reviewers — NOT an automated finding of scientific misconduct.**
> Flagged visual overlaps may stem from legitimate colocalization controls, multi-channel microscopy merges, spatial multi-gene maps, time-lapse series, zoomed insets, or benign figure-assembly mistakes. Always verify flagged pairs visually with the Blink Comparator and inspect original raw data before drawing conclusions.

---

## License

MIT License — see [LICENSE](LICENSE).
