<div align="center">

# 🔍 FigSleuth

**Local-First, Open-Source Biomedical PDF Figure Duplication & Research Integrity Screener**

*Detect cropped, rotated, mirrored, scaled, brightness-adjusted, and smooth Western-blot panel reuse across manuscripts — 100% offline on multi-core CPU, with Two-Tier forensic triage, PDF caption/label context, an interactive Blink + Curtain Wipe HTML report, and optional VLM critic.*

[![Version](https://img.shields.io/badge/version-0.4.0-0ea5e9.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-63%20tests%20%2B%20ruff-38bdf8.svg)](.github/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-f43f5e.svg)](https://sunrain51.github.io/FigSleuth/)
[![MCP Ready](https://img.shields.io/badge/MCP-Stdio%20Server-a855f7.svg)](#5-mcp-server-antigravity--claude-code--cursor)

**English** | [简体中文](README_zh.md) | [**🚀 Try Live Interactive Demo (Zero Install)**](https://sunrain51.github.io/FigSleuth/)

<br />

<img src="assets/figsleuth_blink_demo.gif" width="88%" alt="FigSleuth interactive Curtain Wipe and Auto-Blink demo on real CC-BY retracted paper PMC4019472" />

*Live forensic walkthrough on real CC-BY retracted paper `PMC4019472` (Retraction Notice `PMC10990211`): FigSleuth automatically split 76 panels, filtered 29 charts, and exposed a 180° rotated + cropped IHC reuse (`317` verified geometric inliers, `Warped ZNCC = 0.932`) alongside 3 additional Tier-1 overlaps in **5.3 seconds on CPU**, completely offline.*

</div>

---

## Why FigSleuth?

Commercial image-duplication screeners (e.g., ImageTwin, Proofig) are expensive closed-source cloud SaaS tools requiring upload of unpublished manuscripts. Meanwhile, open-source scripts on GitHub either handle only pre-cropped single images, fail on smooth low-texture Western blots and gray-canvas composite figures, or drown reviewers in false alarms from bar charts, protein labels, legitimate fluorescence splits, and grayscale colocalization controls.

**FigSleuth v0.4** solves these real-world biomedical failure modes locally on CPU:

| Capability | Commercial Cloud SaaS | Naive Hash Scripts | **FigSleuth v0.4** |
| :--- | :---: | :---: | :---: |
| **100% Local & Air-Gapped (Zero Cloud Upload)** | ❌ | ✅ | ✅ |
| **End-to-End PDF → Adaptive Gray/Dark/White + T-Junction Splitter** | ✅ | ❌ | ✅ |
| **Crop + Arbitrary Rotation + H/V Flip + Aspect-Stretch (`Lite-ASIFT`)** | ✅ | ❌ | ✅ |
| **Keypoint-Free Dense Western Blot Strip Matcher (0°, 180°, H/V Flip)** | ✅ | ❌ | ✅ |
| **Chart / Dual-Polarity Text / Multichannel / Zoom / Spatial Guards** | ✅ | ❌ | ✅ |
| **PDF Caption & Panel-Label Context + Two-Tier Forensic Triage** | Proprietary | ❌ | ✅ |
| **Offline HTML Report (Auto-Blink + Curtain Wipe + Original PDF SVG + EN/中文)** | Proprietary UI | ❌ | ✅ (Single HTML file) |
| **Zero-Dependency Local Drag-and-Drop Web UI (`figsleuth ui`) + MCP + `--vlm`** | Cloud UI | ❌ | ✅ |
| **Install Footprint (No PyTorch / No GPU Required)** | Cloud | Light | **Pure CPU (`< 120 MB`)** |

---

## What's New in v0.4.0

- **2-Pass Aspect-Rectification Refinement (`Lite-ASIFT` in `matcher.py`) → `10/10 (100%)` Real Retracted Recall**: Real authors frequently stretch or squash figures non-uniformly when laying out panels in PowerPoint/Word, starving isotropic RootSIFT of matches. FigSleuth v0.4 adds a targeted 2-pass affine rectification pass (triggered only when preliminary `ZNCC ≥ 0.55 & grad-NCC ≥ 0.30`), exposing the documented **real cross-paper duplication** between *PLoS ONE* `PMC4896442` Fig. 4c and *Scientific Reports* `PMC4962080` Fig. 11c despite a **`1.47×` non-uniform aspect squash** (`Tier-1 HIGH`, `20 inliers`, `Warped ZNCC = 0.790`) — achieving **10 / 10 (100.0%) real-world retracted recall**!
- **Zero-Dependency Local Drag-and-Drop Web UI (`figsleuth ui` in `webui.py`)**: Built purely on Python's stdlib `ThreadingHTTPServer` (zero FastAPI/Gradio bloat, binds strictly to `127.0.0.1`). Wet-lab PIs, clinicians, and reviewers can drag-and-drop single or multiple PDFs/figures directly in their browser, view the embedded interactive forensic report, and download HTML / CSV / JSON 100% offline.
- **Cross-Figure Spatial Multi-Gene Context Guard + Live Stage-5 VLM Ablation (`context.py`, `pipeline.py`, `vlm_critic.py`)**: Same-paper, unrotated, unflipped, full-frame (`≥82%` overlap) Visium/spatial-transcriptomics multi-gene maps whose captions *both* confirm spatial mapping now cleanly route to **Tier-2 (`spatial_multigene`)** — slashing clean Tier-1 alerts from **`28 → 8` (-98.8% vs Raw CV)** purely offline! Adding live surgical **`--vlm zhipu`** (free BigModel `glm-4v-flash`, now natively supported alongside `gemini`, `openai`, `anthropic`, `ollama`) cuts clean Tier-1 alerts in half again to **`4` (`-99.4%`)** and Tier-1 HIGH to **`1` (`-99.7%`)** across **1,794 clean panels**, at **$0.00 / paper** (`~1.1 VLM calls / paper`, `~$0.0008 / paper` equivalent on paid Flash APIs) with **100% Tier-1 retracted recall preserved**!
- **Original PDF Page SVG Locator, EN/中文 Bilingual UI, Rich Tooltips & Live GitHub Pages Demos (`report.py`, `docs/demo/`)**: Every matched panel maps back to its exact full journal PDF page with deduplicated vector SVG highlights, full-screen click-to-zoom lightbox, `Hide/Show Boxes`, 1-click **`💾 Save Annotated PNG`**, `📋 Copy PDF Path`, a 1-click **EN / 中文 toggle**, collapsible 30-second Quick Guide, and instant plain-language hover tooltips. Try both live CC-BY demos right in your browser: [**Within-Paper (`PMC4019472`)**](https://sunrain51.github.io/FigSleuth/) & [**Cross-Paper (`PMC4896442 × PMC4962080`)**](https://sunrain51.github.io/FigSleuth/crosspaper.html)!
- **PyPI Automated Release Pipeline (`.github/workflows/publish.yml`)**: Ready for OIDC Trusted Publishing (`uv build` verified wheel + sdist).

---

## Quickstart

### 1. Install (Pure CPU, ~2 seconds with `uv`)

```bash
# Zero-clone one-liner (try immediately from GitHub):
uvx --from git+https://github.com/SUNRAIN51/FigSleuth.git figsleuth scan manuscript.pdf -o report.html

# Or install globally as a local CLI tool:
uv tool install git+https://github.com/SUNRAIN51/FigSleuth.git

# Or clone for development / benchmarks:
git clone https://github.com/SUNRAIN51/FigSleuth.git
cd FigSleuth
uv sync
```

*(Once published to PyPI, simply run `uvx figsleuth scan manuscript.pdf` or `uvx figsleuth ui`!)*

### 2. Drag-and-Drop Local Web UI (No CLI Needed!)

```bash
uv run figsleuth ui
# Opens http://127.0.0.1:8785 in your browser — 100% local, zero cloud upload!
```

### 3. CLI Usage

```bash
# Scan a single PDF (100% offline, generates bilingual interactive HTML report with PDF page locator)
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

# Optional: context-aware VLM critic ONLY on flagged candidate triptychs
# Supports: zhipu (free glm-4v-flash), gemini, openai, anthropic, or 100% private local ollama
uv run figsleuth scan manuscript.pdf --vlm zhipu -o report.html
uv run figsleuth scan manuscript.pdf --vlm ollama --vlm-model qwen2.5vl:7b -o report.html
```

### 4. Python API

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

### 5. MCP Server (Antigravity / Claude Code / Cursor)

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

### Layer 2: 20-Paper Real-World CC-BY Evaluation & 5-Stage Ablation (`2,602` Panels)

Reproduce directly on **20 live CC-BY open-access papers** (**10 officially retracted *PLoS ONE* image-duplication papers**, including cross-paper companion *Sci Rep* `PMC4962080` Fig. 11 + **10 clean 2024–2025 *PLoS Biology* microscopy/WB hard-negative papers** containing **1,794 clean panels**):

```bash
uv run python benchmarks/fetch_pmc_benchmark.py --save-html
uv run python benchmarks/run_ablation.py --vlm-provider zhipu --export-assets
```

<p align="center">
  <img src="assets/ablation_real_pmc.png" width="95%" alt="FigSleuth v0.4 5-stage ablation chart across 20 real CC-BY papers showing -99.4% clean alert collapse and 10/10 retracted recall" />
</p>

| Ablation Stage (20 Real CC-BY Papers · 2,602 Panels) | Retracted Recall (Any / Tier-1) | Clean Total Alerts (HIGH) | Clean Tier-1 Alerts (T1-HIGH) | Clean T1 Paper FPR (T1-HIGH) | Live VLM Cost / Paper |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Raw CV Baseline** *(no biomedical filters)* | 10/10 (10/10) | 686 (355) | 352 (137) | 100.0% (90.0%) | $0 (Offline) |
| **2. + Chart & Dual-Polarity Text-Label Guards** | 10/10 (8/10) | 234 (131) | 39 (6) | 70.0% (30.0%) | $0 (Offline) |
| **3. + Multichannel & Zoom-Inset Guards (`v0.2-equiv`)** | 9/10 (7/10) | 116 (67) | 28 (4) | 30.0% (10.0%) | $0 (Offline) |
| **4. `v0.4 Offline` (+WB Dense +Lite-ASIFT +Context +Two-Tier)** | **10/10 = 100%** (8/10 T1) | **116** *(108 T2 · 92 w/ hint)* | **8 *(-98.8%)* (2 *(-99.4%)*)** | **30.0% (10.0%)** | **$0 (100% Offline)** |
| **5. `v0.4 + Live VLM Critic` (`glm-4v-flash`, Tier-1 mode)** | **8/8 T1 = 100%\*** | **4 (1)** | **4 *(-99.4%)* (1 *(-99.7%)*)** | **30.0% (10.0%)** | **$0.00** *(22 calls total · ~$0.0008/paper equiv)* |

*\*Key Verified Takeaways*:
- **100% Real-World Retracted Recall (`10 / 10` in Stage 4)**: Catches all 9 within-paper retracted papers (including `PMC3595257` via keypoint-free `wb_dense_ncc` with `ZNCC = 0.999` & `0.996`) **AND** catches the documented cross-paper reuse in **`PMC4896442` Fig. 4c ↔ *Sci Rep* `PMC4962080` Fig. 11c** (`Tier-1 HIGH`, `20 inliers`, `ZNCC = 0.790`, `1.47×` aspect-stretched!) via 2-pass Lite-ASIFT. (Stage 5 ran with `--tier1-only`, preserving **8/8 = 100%** of all Tier-1 retracted papers with zero false downgrades; the other 2 retracted papers `PMC3585331` & `PMC7870153` are unrotated 1:1 same-figure overlaps cleanly surfaced in Tier-2 with *no benign context hint*.)
- **-98.8% Offline / -99.4% +VLM Alert Collapse Across 1,794 Clean Panels**:
  - **Cross-Figure Spatial Multi-Gene Routing**: `PMC12539703` dropped from **24 → 4** Tier-1 alerts offline (with **28/28** Visium spatial maps cleanly triaged to Tier-2 `spatial_multigene`), and **4 → 2** (HIGH `2 → 1`) with live `glm-4v-flash`!
  - **`PMC10957077`** (52 actin colocalization pairs) stays at **0 Tier-1 alerts**, with **52/52** deterministically hinted in Tier-2.
  - Across all 10 giant *PLoS Biology* clean controls, **92 / 108 (85.2%)** Tier-2 pairs carry deterministic caption/label hints, **7 / 10** papers have **0 Tier-1 alerts**, **9 / 10** have **0 Tier-1 HIGH alerts**, and WB-Dense has **0 false positives across all 1,794 clean panels**.
- **Surgical VLM Cost Economics**: Across all 20 full papers (2,602 panels), Stage 5 invoked the VLM on only **22 flagged Tier-1 pairs total** (`1.1` calls/paper; `36,391` prompt + `1,789` completion tokens measured on retained verdicts) — **$0.00/paper** on free BigModel `glm-4v-flash` (or **~$0.0008/paper** at Gemini 2.5 Flash pricing).
- **Parallel CPU Speedup**: On `PMC12674569` (**313 segmented panels**), multi-threaded execution runs **`2.3×` faster** with **`exact_match = True`**.

<p align="center">
  <img src="assets/crosspaper_pmc4896442_showcase.png" width="95%" alt="Real cross-paper aspect-stretched reuse detected between PLoS ONE PMC4896442 Fig 4c and Scientific Reports PMC4962080 Fig 11c" />
</p>

*Real CC-BY cross-paper detection (`PMC4896442` Fig. 4c ↔ *Sci Rep* `PMC4962080` Fig. 11c, Retraction Notice `PMC10637638`): 2-pass Lite-ASIFT recovers the `1.47×` non-uniform aspect stretch and aligns every gastric gland and submucosal blood vessel pixel-for-pixel (`20 inliers`, `Warped ZNCC = 0.790`, `Tier-1 HIGH`). [**Explore this case interactively →**](https://sunrain51.github.io/FigSleuth/crosspaper.html)*

<details>
<summary>View full 20-paper real-world CC-BY breakdown (10 Retracted PLoS ONE + 10 Clean PLoS Biology)</summary>

| Paper (CC-BY) | Group | Panels (Screened / Charts) | Stage-4 Offline (T1 [T1-H] / T2) | Stage-5 +VLM (T1 [T1-H]) | Method & Top Verified Signal | Context Hints |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `PMC4019472` *(Notice `PMC10990211`)* | Retracted *PLoS ONE* | 76 (46 / 29) | **4 [3] / 0** | **4 [3]** | RootSIFT · Cropped 39% (`ZNCC=0.990`) & Rot 180° (`ZNCC=0.932`) | — |
| `PMC4583418` *(Notice `PMC10863867`)* | Retracted *PLoS ONE* | 90 (40 / 50) | **6 [6] / 0** | **6 [6]** | RootSIFT · T-junction split! Cropped 18% (`in=84, ZNCC=0.995`) | — |
| `PMC4023980` *(Notice `PMC10986959`)* | Retracted *PLoS ONE* | 80 (48 / 31) | **2 [2] / 1** | **2 [2]** | RootSIFT · V-Flipped + Cropped 38% (`in=111, ZNCC=0.884`) | — |
| `PMC3595257` *(Notice `PMC11185450`)* | Retracted *PLoS ONE* | 51 (40 / 11) | **2 [2] / 0** | **2 [2]** | **WB Dense NCC** · Fig 9B H-Flip (`ZNCC=0.999`) & Fig 9A (`0.996`) | — |
| `PMC4896442` × `PMC4962080` *(Notice `PMC10637638`)* | Retracted *(Cross-Paper)* | 44 (44 / 0) | **1 [1] / 0** | **1 [1]** | **Lite-ASIFT** · Fig 4c ↔ *Sci Rep* Fig 11c, `1.47×` stretched (`ZNCC=0.790`) | — |
| `PMC5411067` *(Notice `PMC10631659`)* | Retracted *PLoS ONE* | 64 (36 / 27) | **1 [1] / 0** | **1 [1]** | RootSIFT · Rotated 180° + Cropped 43% (`in=137, ZNCC=0.635`) | — |
| `PMC3585338` *(Notice `PMC10986984`)* | Retracted *PLoS ONE* | 31 (27 / 4) | **1 [1] / 1** | **1 [1]** | RootSIFT · Cropped 17% (`in=65, ZNCC=0.683`) | — |
| `PMC4658131` *(Notice `PMC10662744`)* | Retracted *PLoS ONE* | 156 (101 / 54) | **1 [0] / 0** | **1 [0]** | RootSIFT · Cropped 15% (`in=54, ZNCC=0.835`) | — |
| `PMC7870153` *(Notice `PMC10249793`)* | Retracted *PLoS ONE* | 117 (46 / 69) | **0 [0] / 5** | *(T2)* | RootSIFT · Same-figure Exact/Near-Exact (`in=43, ZNCC=0.742`) | — |
| `PMC3585331` *(Notice `PMC10538698`)* | Retracted *PLoS ONE* | 99 (51 / 48) | **0 [0] / 1** | *(T2)* | RootSIFT · Same-figure Exact/Near-Exact (`in=46, ZNCC=0.451`) | — |
| `PMC11530026` | Clean *PLoS Biol* 2024 | 103 (56 / 47) | **0 [0] / 0** | **0 [0]** | Clean ✅ | — |
| `PMC12416842` | Clean *PLoS Biol* 2025 | 161 (93 / 68) | **0 [0] / 1** | **0 [0]** | 0 Tier-1 ✅ (1 Tier-2 hinted) | `colocalization` |
| `PMC12674569` | Clean *PLoS Biol* 2025 | 313 (158 / 153) | **0 [0] / 5** | **0 [0]** | 0 Tier-1 ✅ (5 Tier-2 same-field) | — |
| `PMC12716710` | Clean *PLoS Biol* 2025 | 213 (125 / 88) | **0 [0] / 3** | **0 [0]** | 0 Tier-1 ✅ (3/3 Tier-2 hinted) | `multichannel` |
| `PMC11602027` | Clean *PLoS Biol* 2024 | 138 (80 / 56) | **0 [0] / 4** | **0 [0]** | 0 Tier-1 ✅ (4/4 Tier-2 hinted) | `colocalization` |
| `PMC11343613` | Clean *PLoS Biol* 2024 | 219 (176 / 42) | **0 [0] / 11** | **0 [0]** | 0 Tier-1 ✅ (4/11 Tier-2 hinted) | `colocalization`, `multichannel` |
| `PMC10957077` | Clean *PLoS Biol* 2024 | 178 (147 / 31) | **0 [0] / 52** | **0 [0]** | 0 Tier-1 ✅ (**52/52** actin colocalization pairs hinted!) | `colocalization`, `timelapse` |
| `PMC11421793` | Clean *PLoS Biol* 2024 | 169 (110 / 58) | 1 [**0**] / 2 | 1 [**0**] | 1 Tier-1 MEDIUM (Cropped 76% overlap) | — |
| `PMC12671742` | Clean *PLoS Biol* 2025 | 162 (117 / 45) | 3 [**0**] / 2 | **1 [0]** | VLM filtered 2/3 BioRender schematic hits! | — |
| `PMC12539703` | Clean *PLoS Biol* 2025 | 138 (107 / 30) | **4 [2] / 28** | **2 [1]** | **28/28** Visium maps auto-routed to Tier-2; VLM halved rest! | `spatial_multigene` (28/28) |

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
