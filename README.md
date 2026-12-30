<div align="center">

# 🔍 FigSleuth

**Local-First, Open-Source Biomedical PDF Figure Duplication & Research Integrity Screener**

*Detect cropped, rotated, mirrored, scaled, and brightness-adjusted panel reuse across manuscripts — 100% offline on CPU, with an interactive Blink Comparator HTML report and optional VLM critic.*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-pytest%20%2B%20ruff-38bdf8.svg)](.github/workflows/ci.yml)
[![MCP Ready](https://img.shields.io/badge/MCP-Stdio%20Server-a855f7.svg)](#mcp-server-antigravity--claude-code--cursor)

**English** | [简体中文](README_zh.md)

<br />

<img src="assets/real_ccby_pmc4019472_showcase.png" width="96%" alt="FigSleuth catching a 180-degree rotated IHC partial overlap in real CC-BY retracted paper PMC4019472" />

*Real-world CC-BY retracted paper (`PMC4019472`, officially retracted in `PMC10990211`): FigSleuth automatically segmented 69 panels, filtered 27 charts, and caught a 180° rotated + 75% cropped IHC overlap (`321` verified geometric inliers, `Warped ZNCC = 0.932`) in **4.4 seconds on CPU**, completely offline.*

</div>

---

## Why FigSleuth?

Commercial image-duplication screeners (e.g., ImageTwin, Proofig) are expensive closed-source cloud SaaS products that require uploading unpublished manuscripts to external servers. Meanwhile, most open-source scripts on GitHub either handle only pre-cropped single images or flood users with false positives from bar charts, printed Western-blot labels (`Tubulin`, `c-Myc`), and legitimate fluorescence channel splits (`GFP` vs `Merged`).

**FigSleuth** bridges this gap for **researchers, PIs, peer reviewers, and AI4Science engineers**:

| Capability | Commercial Cloud SaaS | Naive Hash Scripts | **FigSleuth** |
| :--- | :---: | :---: | :---: |
| **100% Local & Air-Gapped (Zero Cloud Upload)** | ❌ | ✅ | ✅ |
| **End-to-End PDF → Auto Panel Segmentation** | ✅ | ❌ | ✅ |
| **Crop + Arbitrary Rotation + H/V Flip + Gamma Invariant** | ✅ | ❌ | ✅ |
| **Chart / BioRender / White-Text Label FP Suppression** | ✅ | ❌ | ✅ |
| **Legitimate Fluorescence Channel Split/Merge Filter** | ✅ | ❌ | ✅ |
| **Interactive Offline Blink & Opacity Overlay Report** | Proprietary UI | ❌ | ✅ (Single HTML file) |
| **Optional Surgical VLM Critic (`--vlm`) & MCP Server** | ❌ | ❌ | ✅ |
| **Install Footprint (No PyTorch / No GPU Required)** | Cloud | Light | **Pure CPU (`< 120 MB`)** |

---

## Key Features

- **End-to-End PDF & Folder Screening**: Drop a single manuscript (`paper.pdf`), standalone figures, or an entire lab folder (`./lab_papers/`) for **within-paper + cross-paper** panel reuse detection.
- **Biomedical-Aware Anti-False-Positive Guardrails**:
  - Rejects multi-page repeated journal headers/logos automatically (`>= 3` pages).
  - Splits composite multi-panel figures (both white-gutter brightfield/IHC and black-gutter fluorescence montages) and trims outer label bands.
  - Filters bar charts, line graphs, and flat vector illustrations (`modality.py`), masks black-on-white protein text labels (`c-Myc`, `P-Tyr STAT1`, `Tubulin`) before keypoint matching (`features.py`), and suppresses legitimate same-figure fluorescence channel splits (`DAPI` / `GFP` / `Merged`) via warped-ROI RGB channel-drop physics (`matcher.py`).
- **Full 2D Similarity + Reflection Geometric Verification**:
  - CLAHE + RootSIFT (with low-contrast & ORB fallbacks) matched across both normal and horizontally flipped orientations — mathematically covering exact reuse, partial crops, scaling, `90°/180°/270°` & arbitrary rotations, and horizontal/vertical mirroring.
  - Verified with well-conditioned RANSAC affine geometry, spatial spread entropy, warped-ROI **ZNCC**, **Sobel Gradient NCC**, and local **SSIM**.
- **Experimental High-Texture Intra-Panel Copy-Move (`--copy-move`)**: Strictly gated to high-texture biological photography (`bio_photo`) to catch cloned cell patches without false-alarming on smooth Western blot lanes.
- **Single-File Interactive HTML Forensic Report**: Zero external CDN dependencies — email to a co-author or PI and open directly in any browser with **Warped 50/50 Opacity Slider**, **Auto-Blink Comparator**, **Aligned Structural Diff Heatmap**, **Annotated ROI Boxes**, **Inlier Keypoint Lines**, and one-click **JSON / CSV export**.
- **Optional Surgical VLM Critic (`--vlm`)**: Runs *only* on top flagged candidate triptychs using `gemini`, `openai`-compatible (DeepSeek/OpenRouter/vLLM), `anthropic`, or 100% local `ollama` (`qwen2.5vl`).
- **Zero-Dependency MCP Server (`figsleuth mcp`)**: Plugs straight into Antigravity, Claude Code, or Cursor so AI agents can verify paper PDFs locally.

---

## Quickstart

### 1. Install (Pure CPU, ~2 seconds with `uv`)

```bash
git clone https://github.com/sumarilkkxx/FigSleuth.git
cd FigSleuth
uv sync
```

*(Or with pip: `pip install -e .`; add optional httpx for VLM calls with `uv sync --extra vlm`.)*

### 2. Scan a Paper or Lab Folder

```bash
# Scan a single PDF (100% offline, generates interactive HTML report)
uv run figsleuth scan manuscript.pdf -o report.html --json report.json --csv report.csv

# Scan an entire folder for both within-paper and cross-paper panel reuse
uv run figsleuth scan ./lab_manuscripts/ -o lab_audit.html

# Enable experimental high-texture intra-panel copy-move detection
uv run figsleuth scan manuscript.pdf --copy-move -o report.html

# CI / pre-submission gate (exit code 2 if any HIGH severity overlaps exist)
uv run figsleuth scan manuscript.pdf --fail-on-high -o none

# Optional: run surgical VLM critic ONLY on flagged pairs (Gemini / OpenAI / Anthropic / local Ollama)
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

Add FigSleuth as a local stdio MCP server with zero extra dependencies:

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

## Benchmarks & Quantitative Evaluation

FigSleuth ships with a **two-layer reproducible benchmark suite** (no copyrighted PDFs are ever committed to this repository).

### Layer 1: Controlled Perturbation Stress Suite (`benchmarks/run_benchmark.py`)

Evaluated on **22 synthetic multi-panel biomedical PDFs** (10 within-paper controlled attacks + 1 cross-paper rotated-crop reuse + 1 intra-panel copy-move + 10 clean hard-negative controls packed with same-style fluorescence/H&E/Western blots, bar charts, and 3-page repeated journal logos):

<p align="center">
  <img src="assets/benchmark_sensitivity.png" width="95%" alt="FigSleuth controlled perturbation stress benchmark sensitivity chart" />
</p>

| Metric | Measured Result (Pure Offline CPU) |
| :--- | :---: |
| **Precision** | **100.0%** (`12 / 12`) |
| **Recall** | **100.0%** (`12 / 12`) |
| **F1 Score** | **100.0%** |
| **Clean Hard-Negative Paper FPR** | **0.0%** (`0 / 10` PDFs) |
| **Average Runtime** | **443 ms / case** |

<details>
<summary>View per-attack synthetic stress breakdown (12/12 PASS, 10/10 CLEAN)</summary>

| Case | Attack Type | Status | Inliers | Warped ZNCC | Runtime | Detected Transform Label |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `pos_exact_reuse` | Exact copy | PASS | 345 | 1.000 | 486 ms | Exact / Near-Exact Reuse |
| `pos_crop_55pct` | 55% partial crop | PASS | 213 | 0.908 | 523 ms | Scaled 0.73× + Cropped (52% overlap) |
| `pos_rot_90` | 90° CW rotation | PASS | 262 | 0.990 | 462 ms | Rotated 90° |
| `pos_rot_180` | 180° rotation | PASS | 602 | 0.943 | 500 ms | Rotated 180° |
| `pos_rot_270` | 270° CW rotation | PASS | 293 | 0.988 | 456 ms | Rotated 270° |
| `pos_rot_arbitrary_17deg` | 17° arbitrary tilt | PASS | 316 | 0.995 | 497 ms | Rotated -17° + Scaled 0.85× + Cropped |
| `pos_flip_horizontal` | Horizontal mirror | PASS | 300 | 1.000 | 450 ms | Horizontally Flipped |
| `pos_flip_vertical` | Vertical mirror | PASS | 619 | 0.971 | 512 ms | Vertically Flipped |
| `pos_brightness_contrast_gamma` | Gamma 0.72 + exposure | PASS | 228 | 0.986 | 457 ms | Contrast/Gamma Adjusted |
| `pos_scale_075_jpeg_q45` | 0.75× scale + JPEG Q45 | PASS | 281 | 0.979 | 479 ms | Scaled 1.33× |
| `cross_paper_rot90_crop` | Cross-PDF rot90 + crop | PASS | 76 | 0.959 | 338 ms | Rotated 90° + Scaled 0.73× + Cropped |
| `pos_intra_copymove` | Feathered clone patch | PASS | 13 | 0.953 | 136 ms | Intra-Panel Copy-Move |
| `neg_control_01..10` | 10 clean hard-negative PDFs | **CLEAN (10/10)** | 0 | 0.000 | ~444 ms | — |

</details>

<p align="center">
  <img src="assets/forensic_showcase.png" width="90%" alt="Synthetic fluorescence 90-degree rotation showcase" />
</p>

### Layer 2: Real-World CC-BY Open-Access PMC Evaluation (`benchmarks/fetch_pmc_benchmark.py`)

Reproduce directly on live CC-BY open-access PDFs (5 officially retracted *PLoS ONE* papers with published image-overlap retraction notices + 5 clean 2025 *PLoS Biology* microscopy/WB hard-negative papers containing **696 segmented panels**):

```bash
uv run python benchmarks/fetch_pmc_benchmark.py --save-html
```

| Paper (CC-BY) | Group | Panels (Screened / Charts Filtered) | Matches (HIGH / MED) | Top Verified Signal | Runtime |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `PMC4019472` *(Notice `PMC10990211`)* | Retracted *PLoS ONE* | 69 (41 / 27) | **4 (3 H / 1 M)** | Cropped 39% (`in=172, ZNCC=0.990`) & Rot 180° (`in=321, ZNCC=0.932`) | 4.4 s |
| `PMC4023980` *(Notice `PMC10986959`)* | Retracted *PLoS ONE* | 75 (45 / 29) | **2 (2 H / 0 M)** | Scaled/Cropped (`ZNCC=0.990`) & V-Flipped Transwell (`ZNCC=0.870`) | 5.0 s |
| `PMC3595257` *(Notice `PMC11185450`)* | Retracted *PLoS ONE* | 41 (29 / 12) | **3 (2 H / 1 M)** | Exact/Near-Exact (`ZNCC=0.923`) | 4.1 s |
| `PMC3585338` *(Notice `PMC10986984`)* | Retracted *PLoS ONE* | 21 (18 / 3) | **1 (0 H / 1 M)** | Partial Overlap (`in=38, ZNCC=0.503`) | 1.6 s |
| `PMC4583418` *(Notice `PMC10863867`)* | Retracted *PLoS ONE* | 65 (17 / 48) | 0 *(Miss — see Limitations)* | — | 2.2 s |
| `PMC12416842` | Clean *PLoS Biol* 2025 | 104 (48 / 56) | **0 (0 H / 0 M)** | Clean ✅ | 4.2 s |
| `PMC12716710` | Clean *PLoS Biol* 2025 | 118 (48 / 70) | **0 (0 H / 0 M)** | Clean ✅ | 8.6 s |
| `PMC12671742` | Clean *PLoS Biol* 2025 | 111 (74 / 37) | 2 (**0 H** / 2 M) | Illustrated diagram schematic *(VLM filter target)* | 9.1 s |
| `PMC12539703` | Clean *PLoS Biol* 2025 | 81 (55 / 25) | 6 (**0 H** / 6 M) | Same-figure zoom inset + BioRender dish *(VLM filter target)* | 8.2 s |
| `PMC12674569` | Clean *PLoS Biol* 2025 | 282 (146 / 134) | 4 (2 H / 2 M) | Multi-panel complex fluorescence / montage | 10.5 s |

**Real-World Ablation Impact of Biomedical Anti-FP Guardrails** (across the 5 clean *PLoS Biology* 2025 papers, 696 panels):
- Adding **white-background text-keypoint suppression + warped-ROI RGB fluorescence channel-drop filtering + vector illustration filtering** reduced total clean-control alerts from **31 → 12 (-61%)** and **HIGH-severity alerts from 14 → 2 (-86%)** while keeping **4/5** retracted papers detected in pure offline CPU mode!

---

## Honest Limitations & Failure Modes

Transparency matters in scientific software. Known limitations of the pure-offline v0.1 CPU engine:

1. **Tight Borderless Low-Res Montages (e.g., `PMC4583418` Fig. 2B)**: When a composite figure fuses many small low-resolution sub-panels with `<= 1px` seams, pure whitespace projection cannot cleanly split them, reducing recall on tiny sub-region overlaps. *(Planned v0.2 optional ONNX panel detector.)*
2. **Legitimate Same-Figure Zoom Insets & Colored BioRender Cartoons**: Unrotated zoomed-in insets of the same tissue slice (`PMC12539703`) and heavily shaded vector cartoons (`PMC12671742`) share real geometric structure and can still surface as `MEDIUM` alerts in pure-offline mode — using `--vlm` cleanly triages these.
3. **Low-Texture Western Blot Single-Band Splicing**: Smooth grayscale gel bands carry few SIFT keypoints; cross-panel full-blot reuse works well, whereas single-lane copy-move inside one smooth blot remains intentionally gated off in v0.1 to prevent false alarms.
4. **No External 100M-Paper Web Index**: Unlike ImageTwin's proprietary database, FigSleuth screens the local PDF(s) and folders you provide (preserving 100% manuscript privacy).

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full mathematical pipeline specification.

---

## Research Integrity Disclaimer

> **FigSleuth is an automated anomaly-screening aid for human reviewers — NOT an automated arbiter of scientific misconduct.**
> Visual overlaps flagged by FigSleuth can stem from legitimate experimental controls, multi-channel microscopy merges, zoomed-in insets, benign figure-assembly mistakes, or software compression artifacts. Always inspect flagged pairs visually (using the Blink Comparator) and verify raw source data before drawing conclusions.

---

## License

MIT License — see [LICENSE](LICENSE).
