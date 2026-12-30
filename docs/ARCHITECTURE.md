# FigSleuth Architecture & Forensic Methodology (v0.3.0)

FigSleuth is built around a strict guiding principle: **high-precision, deterministic geometric and photometric verification first, scholarly PDF context and Two-Tier triage second, optional surgical VLM review third.**

Unlike cloud-only commercial tools (which require uploading unpublished manuscripts to third-party servers) or naive perceptual-hash scripts (which drown users in false alarms on charts, printed labels, and colocalization panels while missing smooth Western blots), FigSleuth runs **100% locally on multi-core CPU** with transparent mathematical evidence at every stage.

---

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    A[PDF / Image Folder] --> B["ingest.py<br/>Raster XObject Decode<br/>+ Multi-Page Logo Dedup"]
    B --> C["segment.py<br/>Outer-Frame Strip + Adaptive<br/>White/Dark/Gray Gutters + T-Junction"]
    C --> D["modality.py<br/>Bio-Photo / Western Blot<br/>vs Chart & Diagram Filter"]
    D --> E["features.py<br/>CLAHE + Dual-Polarity Text Mask<br/>+ 8-Orient dHash + RootSIFT/AKAZE"]
    E --> F["matcher.py<br/>Normal & H-Flip RANSAC Affine<br/>+ Warped ZNCC / Grad-NCC / SSIM"]
    D --> G["wb_matcher.py<br/>Keypoint-Free Dense WB NCC<br/>(4 Orient x Multi-Scale + Grain Gate)"]
    F --> H["pipeline.py + context.py<br/>Two-Tier Triage (Tier 1 vs Tier 2)<br/>+ PDF Caption & Panel-Label Hints"]
    G --> H
    H --> I["Optional vlm_critic.py<br/>Context-Aware VLM Verdict<br/>(Triptych + Caption + Labels)"]
    I --> J["report.py & mcp_server.py<br/>Offline Blink/Wipe HTML Report<br/>JSON / CSV / MCP Stdio"]
```

---

## 2. Adaptive Composite Panel Segmentation (`segment.py`)

Real-world manuscripts embed multi-panel figures on white brightfield canvases, dark fluorescence backgrounds, uniform gray slides, rectangular outer frames, or borderless abutting T-junction grids:

1. **Outer Rectangular Frame Stripping**: Strips 4-sided thin border frames before inferring background polarity (and recursively on framed sub-figures), plus solid pitch-black side border bars on non-dark figures.
2. **Multi-Polarity & Constant-Color Gutter Detection**: Detects `light`, `dark`, and `uniform_gray` canvases (with strict channel-IQR and uniformity thresholds so noisy Western blot membranes never misclassify), enables white gutters across all polarities (splitting stacked dark fluorescence panels), detects thick black gutters, flat internal gray bars, and 1–3 px crisp dark divider lines verified by bilateral content discontinuity.
3. **Morphological Connected Components & Zero-Gutter T-Junction Fallbacks**: Breaks asymmetric pinwheel/T-junction layouts via connected components, outer-margin occupancy steps, and borderless abutting-seam detection gated strictly to large unsplit composite blocks (`h >= max(520, 5 * min_panel_dim)`, `w >= max(240, 3 * min_panel_dim)`) with dark-field single-micrograph and chunk-collinearity guards so single Western blots and fluorescence micrographs are never over-split.
4. **Nested Box Deduplication**: Eliminates redundant parent/child boxes before modality classification.

---

## 3. Anti-False-Positive Safeguards

Biomedical manuscripts are hostile environments for naive duplicate detectors. FigSleuth v0.3 enforces **7 stacked deterministic guardrails**:

1. **Multi-Page Template & Watermark Rejection (`ingest.py`)**: Journal headers, publisher logos, and watermarks repeated across `>= 3` pages (by PDF `xref` or pixel `sha256`) are dropped before segmentation.
2. **Chart / Diagram & Rotated Axis Text Filtering (`modality.py`)**: Filters `chart_or_diagram` (bar/box plots, Kaplan-Meier curves, rotated bimodal Y-axis text strips, flat vector schematics) and `low_info` panels by default (`--include-charts` overrides).
3. **Dual-Polarity Printed Text-Label Keypoint Masking (`features.py`)**: Suppresses keypoints on both black-on-white labels (`c-Myc`, `Tubulin`, `GAPDH`) and achromatic white-on-black fluorescence overlay text (`Phase`, `Merge`, `IMC6`) before matching, eliminating massive label-driven false positives (`-65.9%` clean-paper alerts with chart filtering).
4. **Same-Figure Fluorescence Channel-Split & Zoom-Inset Guards (`matcher.py`)**: Suppresses legitimate same-figure `DAPI / GFP / RFP / Merged` channel splits (via warped-ROI RGB channel-drop physics) and magnified same-figure zoom-in insets (`scale <= 0.70` or `>= 1.45` with symmetric `overlap_ratio <= 0.72`), both toggleable via CLI flags.
5. **Full 2D Similarity + Reflection Coverage ($O(2) \ltimes \mathbb{R}^2$)**: CLAHE + RootSIFT (with low-contrast and AKAZE fallbacks) matches Panel A against both `B` and `horizontal_flip(B)` (mathematically covering vertical flip via $\text{VFlip} = \text{HFlip} \circ \text{Rot}_{180^\circ}$).
6. **Well-Conditioned Affine Geometry & Spatial Spread (`matcher.py`)**: Fits 4-DOF similarity (`estimateAffinePartial2D` + RANSAC) first, promoting to 6-DOF affine (`estimateAffine2D`) only when inliers grow by `>= 25%` while preserving positive determinant, realistic scale (`0.22x–4.5x`), bounded anisotropy (`<= 1.65`), and non-collinear 2D spread (`area >= 2%`, PCA isotropy `>= 0.012`).
7. **Warped ROI Pixel-Level Verification (`matcher.py`)**: Warps Panel B onto Panel A's exact pixel grid and verifies **Zero-Mean Normalized Cross-Correlation (`ZNCC`)**, **Sobel Gradient `Grad-NCC`**, and local **Masked `SSIM`** inside the eroded overlap mask (with symmetric `overlap_ratio = min(frac_a, frac_b)`).

---

## 4. Keypoint-Free Dense Western Blot Matcher (`wb_matcher.py`)

Smooth, low-texture grayscale Western blot strips often lose almost all SIFT corners once printed text labels are masked. `find_wb_dense_matches()` complements RootSIFT purely on CPU:

- **Horizontal Strip Candidate Gating**: Selects `WESTERN_BLOT` panels or low-saturation wide grayscale strips (`mean_sat < 16`, `aspect >= 2.2`, `near_black_ratio < 0.25`), rejecting square micrographs and single-lane cutouts.
- **Photometric Normalization & Masking**: Trims detached white label margins and box frames, masks printed text and ruling lines, and constructs multi-channel representations (raw intensity, row-mean-detrended residual, high-pass texture, horizontal Sobel $G_x$, gradient magnitude, and fine membrane-grain residual).
- **4-Orientation × Multi-Scale Sliding Correlation**: Searches `0°`, `180°`, horizontal flip, and vertical flip across scales (`0.95 / 1.00 / 1.05` + `±3%` refinement) via OpenCV `cv2.matchTemplate(TM_CCOEFF_NORMED)`.
- **Anti-FP Joint Gating**: Unrelated blots can share a broad horizontal dark band across the middle; FigSleuth therefore requires joint agreement across raw ZNCC, row-detrended ZNCC, high-pass/membrane-grain ZNCC, Sobel gradient ZNCC, horizontal lane profile correlation, non-trivial width overlap (`>= 55%`), and self-calibrating orientation null-margin — achieving **0 false positives across all 1,794 clean control panels** while recovering both Fig. 9A and Fig. 9B duplications in `PMC3595257`.

---

## 5. Scholarly PDF Context Extraction & Two-Tier Forensic Triage (`context.py`, `matcher.py`, `pipeline.py`)

### PDF Caption & Nearby Label Attachment (`context.py`)
- `extract_pdf_page_contexts()` parses PDF pages via PyMuPDF (`page.get_text("blocks")` + merged fine-grained `spans`), extracts `Fig. N` / `Figure N` / `Extended Data Fig.` / `S1 Fig.` captions (including next-page caption wrap-around), and deduplicates repeated multi-page running headers/footers.
- `attach_panel_context()` projects each panel's pixel `bbox_in_image` onto `extracted_image.bbox_on_page` (expanding ~28 pt around each panel while assigning interior labels exclusively to their containing box to prevent cross-gutter bleed).
- `infer_pair_context_hint()` runs deterministic zero-LLM regex/token cues (`colocalization`, `timelapse`, `spatial_multigene`, `multichannel`, `zoom_inset`) with strict safety invariants: benign context hints are **never** attached to cross-figure, cross-paper, rotated, flipped, partial shifted-crop, or WB-dense findings (though `caption_excerpt` and `labels_a`/`labels_b` are still displayed for human review).

### Two-Tier Triage Rules (`classify_alert_tier`)
- **Tier 1 (`tier1_anomaly` — High-Suspicion Anomaly)**:
  - Any keypoint-free WB dense match (`detection_method == "wb_dense_ncc"`), OR
  - Cross-paper or cross-figure match (`panel_a.image_id != panel_b.image_id`), OR
  - Horizontally/vertically flipped or rotated (`|norm_rot| > 5.0°`), OR
  - Partial cropped/shifted overlap (`overlap_ratio < 0.78`), OR
  - Scale outside near-1:1 bounds (`avg_scale < 0.85` or `avg_scale > 1.18`).
- **Tier 2 (`tier2_same_field_review` — Same-Figure Identical Field, Verify Caption)**:
  - Same-figure, unrotated, unflipped, near-1:1 full-frame RootSIFT overlaps (`overlap_ratio >= 0.78` and `0.85 <= avg_scale <= 1.18`).
- `--fail-on-high` triggers exit code `2` strictly when `tier1_high_matches > 0`, preventing legitimate grayscale colocalization controls from breaking pre-submission CI.

---

## 6. Experimental Intra-Panel Copy-Move (`--copy-move`)

Gated strictly to high-texture `bio_photo` panels (`soft_texture_ratio >= 0.14`, `std_gray >= 16.0`), enforcing non-collocated self-matching (`displacement >= max(28px, 11% min_dim)`), rejecting heavily overlapping periodic textures (`IoU <= 0.55`), and requiring strong warped-patch `ZNCC >= 0.68` and `Grad-NCC >= 0.45`.

---

## 7. Optional Context-Aware VLM Critic (`--vlm`)

Instead of uploading full manuscripts to an LLM, `--vlm` renders a compact 3-panel verification triptych (**Panel A + Green ROI | Panel B + Red ROI | 50/50 Geometrically Aligned Overlay**) **only for flagged candidate pairs**, injects the extracted **Figure Caption** and **Nearby Panel Labels**, and requests one of 6 structured JSON verdicts (`likely_unexplained_reuse`, `legitimate_colocalization`, `legitimate_multichannel_or_zoom`, `legitimate_timelapse_or_spatial`, `likely_false_positive`, `uncertain`) from `gemini`, `openai`-compatible, `anthropic`, or 100% local `ollama`. Confident (`>= 0.75`) `legitimate_*` / `likely_false_positive` verdicts downgrade `MEDIUM` hits to `LOW` (and `HIGH` hits to `LOW` **only** when same-figure and unrotated/unflipped).

---

## 8. Interactive Offline HTML Report (`report.py`)

Compiles a single zero-CDN HTML file featuring:
- **Tier-1 vs Tier-2 KPI Grid & One-Click Filter Pills**, plus `RootSIFT Affine` / `WB Dense NCC` method badges, extracted `Panel Labels` chips, deterministic `Context` pills, and collapsible `Figure Caption Excerpt`;
- **Auto-Blink Comparator** (with live Green ↔ Red border flash, HUD badges, and 3 speed presets), **Curtain Split Wipe**, **Opacity Overlay Slider (0% ↔ 100%)**, **Unwarped Panel B Reference**, **Aligned Structural Difference Map**, **Inlier Keypoint Correspondence Lines**, and one-click **JSON / CSV export** (including `alert_tier`, `detection_method`, and `context_hint`).
