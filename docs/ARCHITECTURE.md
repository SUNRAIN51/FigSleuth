# FigSleuth Architecture & Forensic Methodology

FigSleuth is designed around a single guiding principle: **high-precision, zero-hallucination deterministic verification first, optional VLM review second.**

Unlike cloud-only commercial tools (which require uploading unpublished manuscripts to third-party servers) or naive perceptual-hash scripts (which produce high false-positive rates on bar charts and low-texture Western blots), FigSleuth runs **100% locally on CPU** with transparent mathematical evidence at every stage.

---

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    A[PDF / Image Folder] --> B[ingest.py<br/>Raster XObject Decode<br/>+ Multi-Page Logo Dedup]
    B --> C[segment.py<br/>Recursive Gutter Projection<br/>+ Caption Band Strip]
    C --> D[modality.py<br/>Bio-Photo / Western Blot<br/>vs Chart & Diagram Filter]
    D --> E[features.py<br/>CLAHE + 8-Orient dHash<br/>+ RootSIFT & AKAZE]
    E --> F[matcher.py<br/>Normal & H-Flip Match<br/>+ RANSAC Affine/Similarity<br/>+ Warped ZNCC & Grad-NCC]
    F --> G[Optional vlm_critic.py<br/>Surgical FP Filter on<br/>Top Flagged Triptychs]
    G --> H[report.py & mcp_server.py<br/>Interactive HTML Blink Report<br/>JSON / CSV / MCP Stdio]
```

---

## 2. Anti-False-Positive Safeguards

Biomedical manuscripts are hostile environments for naive duplicate detectors. FigSleuth enforces **6 stacked deterministic guardrails**:

1. **Multi-Page Template & Watermark Rejection (`ingest.py`)**
   - Journal headers, publisher logos, and watermarks repeated across `>= 3` pages (by PDF `xref` or pixel `sha256`) are automatically dropped before panel segmentation.
2. **Polarity-Aware Composite Panel Segmentation (`segment.py`)**
   - Multi-panel figures embedded as a single merged JPEG are recursively split along clean white gutters (light-background figures) or strictly uniform black gutters (fluorescence montages), with outer caption/label band trimming.
   - Single Western blots and dark fluorescence frames are protected from accidental over-splitting by strict variance and gutter-width thresholds.
3. **Chart / Diagram Modality Filtering (`modality.py`)**
   - Bar plots, box plots, Kaplan-Meier survival curves, and schematics share identical axes, tick marks, and fonts across panels.
   - FigSleuth classifies panels using white-canvas ratio, top-3 quantized histogram mass, soft continuous gradient texture, sharp edge ratio, and Hough axis-line density — filtering out `chart_or_diagram` and `low_info` panels by default (`--include-charts` overrides).
4. **Full 2D Similarity + Reflection Coverage ($O(2) \ltimes \mathbb{R}^2$)**
   - CLAHE normalization protects feature extraction against severe brightness, contrast, and gamma edits.
   - RootSIFT (L1-normalized + square-rooted SIFT) is naturally invariant to scale, crop, and arbitrary 2D rotation (`0°`, `90°`, `180°`, `270°`, `17°`, etc.), but **not** reflection.
   - FigSleuth explicitly matches Panel A against both `B` and `horizontal_flip(B)` (which mathematically covers vertical flip as well, since $\text{VFlip} = \text{HFlip} \circ \text{Rot}_{180^\circ}$).
5. **Well-Conditioned Affine Geometry & Spatial Spread (`matcher.py`)**
   - Unconstrained 8-DOF homography frequently hallucinates twisted trapezoids on unrelated biological fields.
   - FigSleuth fits 4-DOF similarity (`estimateAffinePartial2D` + RANSAC) first, falling back to well-conditioned 6-DOF affine (`estimateAffine2D`) only when inliers increase by `>= 25%` while preserving positive determinant, realistic scale (`0.22x–4.5x`), and bounded anisotropy (`<= 1.65`).
   - Spatially deduplicated inliers must cover a non-trivial 2D spread (`area >= 2%` and PCA isotropy `>= 0.012`), rejecting coincidental matches on tiny scale bars or panel letters (`"A"`, `"B"`).
6. **Warped ROI Pixel-Level Verification (`matcher.py`)**
   - Panel B is geometrically warped into Panel A's exact pixel grid.
   - Inside the eroded overlap mask, FigSleuth computes:
     - **Zero-Mean Normalized Cross-Correlation (`ZNCC`)** — mathematically invariant to linear brightness & contrast edits;
     - **Sobel Gradient `Grad-NCC`** — invariant to non-linear gamma shifts and deadly against smooth-gradient false matches;
     - **Local Masked `SSIM`** — structural consistency score.
   - Low-texture `western_blot` pairs face stricter inlier and ZNCC gates to prevent unrelated gel lanes from triggering false alarms.

---

## 3. Experimental Intra-Panel Copy-Move (`--copy-move`)

Intra-panel copy-move detection on low-texture blots is a classic source of false positives in forensic software. FigSleuth therefore gates `--copy-move` strictly to high-texture `bio_photo` panels (`soft_texture_ratio >= 0.14`, `std_gray >= 16.0`), enforces non-collocated self-matching (`displacement >= max(28px, 11% min_dim)`), rejects heavily overlapping periodic textures (`IoU <= 0.55`), and requires strong warped-patch `ZNCC >= 0.68` and `Grad-NCC >= 0.45`.

---

## 4. Optional Surgical VLM Critic (`--vlm`)

Instead of uploading full manuscripts to an LLM, `--vlm` renders a compact 3-panel verification triptych (**Panel A + Green ROI | Panel B + Red ROI | 50/50 Geometrically Aligned Overlay**) **only for flagged candidate pairs** and asks the chosen VLM (`gemini`, `openai`-compatible, `anthropic`, or 100% local `ollama`) for a structured JSON verdict (`likely_reuse` / `likely_false_positive` / `uncertain`). High-confidence false-positive rejections downgrade borderline `MEDIUM` hits to `LOW` while preserving the full audit log.

---

## 5. Interactive Blink Comparator Report (`report.py`)

Human visual verification is the gold standard in research integrity. FigSleuth compiles a single air-gapped HTML file with:
- **Opacity Overlay Slider (0% ↔ 100%)**: Panel B is pre-warped onto Panel A's exact pixel coordinates via the recovered affine transform.
- **Auto-Blink Comparator**: Alternates Panel A and Warped Panel B at 550 ms intervals so duplicated cells, tissue boundaries, or gel artifacts snap into unmistakable alignment.
- **Aligned Structural Difference Map**, **Side-by-Side Annotated ROIs**, **Inlier Keypoint Correspondence Lines**, and one-click **JSON/CSV export**.
