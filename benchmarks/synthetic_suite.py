"""Controlled synthetic biomedical PDF generator & stress benchmark suite.

Generates realistic multi-panel biomedical PDFs containing:
- Multi-scale cellular fluorescence & H&E-like microscopy textures
- Multi-lane Western blot strips
- Hard-negative vector-style bar charts & line plots (to test chart-FP suppression)
- Repeated 3-page journal logos (to test template deduplication)

Injects ground-truth manipulations across 10 cross-panel attack classes,
a cross-paper folder reuse scenario, an intra-panel copy-move case, and
clean hard-negative control PDFs to measure exact Precision, Recall, F1, and FPR.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image


def generate_microscopy_panel(
    seed: int,
    h: int = 340,
    w: int = 380,
    style: str = "fluorescence",
) -> np.ndarray:
    """Synthesize a rich, non-repeating biological microscopy panel with realistic multi-scale detail."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if style == "fluorescence":
        # Dark fluorescence background with smooth uneven illumination + multi-channel cells
        base = rng.normal(14.0, 4.0, (h, w, 3)).astype(np.float32)
        bg_grad = 12.0 * np.sin(xx / max(w, 1) * 2.5 + rng.uniform(0, 6)) * np.cos(
            yy / max(h, 1) * 2.2 + rng.uniform(0, 6)
        )
        base += bg_grad[:, :, None]

        # Cytoplasmic green/magenta structures & DAPI blue nuclei (35-65 distinct cells)
        n_cells = int(rng.integers(38, 65))
        for _ in range(n_cells):
            cx = int(rng.integers(14, w - 14))
            cy = int(rng.integers(14, h - 14))
            rx = int(rng.integers(8, 22))
            ry = int(rng.integers(6, 18))
            ang = float(rng.uniform(0, 180))
            # Green / red cytoplasmic halo
            cyto = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(cyto, (cx, cy), (rx, ry), ang, 0, 360, 1.0, -1)
            cyto = cv2.GaussianBlur(cyto, (11, 11), 3.0)
            g_amp = float(rng.uniform(70, 175))
            r_amp = float(rng.uniform(25, 130)) if rng.random() < 0.55 else 15.0
            base[:, :, 1] += cyto * g_amp
            base[:, :, 0] += cyto * r_amp

            # Bright blue nucleus + nucleoli speckles
            nuc = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(
                nuc,
                (cx + int(rng.integers(-3, 4)), cy + int(rng.integers(-3, 4))),
                (max(3, rx // 2), max(3, ry // 2)),
                ang,
                0,
                360,
                1.0,
                -1,
            )
            nuc = cv2.GaussianBlur(nuc, (5, 5), 1.4)
            base[:, :, 2] += nuc * float(rng.uniform(130, 225))
            base[:, :, 1] += nuc * 30.0

        # Fine filamentous cytoskeleton strands
        for _ in range(24):
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p2 = (
                int(np.clip(p1[0] + rng.integers(-65, 65), 0, w - 1)),
                int(np.clip(p1[1] + rng.integers(-65, 65), 0, h - 1)),
            )
            col = (
                float(rng.uniform(40, 160)),
                float(rng.uniform(80, 210)),
                float(rng.uniform(20, 90)),
            )
            cv2.line(base, p1, p2, col, int(rng.integers(1, 3)), lineType=cv2.LINE_AA)

        # Realistic sensor Poisson/Gaussian noise
        base += rng.normal(0.0, 5.5, base.shape).astype(np.float32)
        return np.clip(base, 0, 255).astype(np.uint8)

    # H&E histology tissue stain (pink eosin extracellular matrix + purple hematoxylin nuclei)
    low = rng.normal(0.0, 1.0, (h // 8, w // 8)).astype(np.float32)
    tissue = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    tissue = cv2.GaussianBlur(tissue, (15, 15), 4.0)
    t_norm = (tissue - tissue.min()) / max(float(tissue.max() - tissue.min()), 1e-5)

    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 205.0 + 35.0 * t_norm  # R (pinkish)
    img[:, :, 1] = 155.0 + 50.0 * t_norm  # G
    img[:, :, 2] = 190.0 + 38.0 * t_norm  # B

    # Gland/follicle rings and dense purple nuclei clusters
    for _ in range(int(rng.integers(60, 105))):
        cx = int(rng.integers(8, w - 8))
        cy = int(rng.integers(8, h - 8))
        rx = int(rng.integers(4, 11))
        ry = int(rng.integers(3, 9))
        ang = float(rng.uniform(0, 180))
        col = (
            float(rng.uniform(75, 125)),
            float(rng.uniform(45, 85)),
            float(rng.uniform(115, 175)),
        )
        cv2.ellipse(img, (cx, cy), (rx, ry), ang, 0, 360, col, -1, lineType=cv2.LINE_AA)

    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    img += rng.normal(0.0, 6.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def generate_western_blot_panel(seed: int, h: int = 180, w: int = 380) -> np.ndarray:
    """Synthesize a realistic multi-lane grayscale Western blot strip with membrane grain."""
    rng = np.random.default_rng(seed)
    low = rng.normal(0.0, 1.0, (h // 6, w // 6)).astype(np.float32)
    bg = 212.0 + 18.0 * cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    bg = cv2.GaussianBlur(bg, (11, 11), 3.0)

    n_lanes = int(rng.integers(5, 8))
    lane_xs = np.linspace(38, w - 38, n_lanes)
    band_y = int(rng.integers(h // 3, 2 * h // 3))

    for lx in lane_xs:
        bw = int(rng.integers(14, 24))
        bh = int(rng.integers(7, 14))
        cy = band_y + int(rng.integers(-6, 7))
        cx = int(lx + rng.integers(-4, 5))
        band = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(band, (cx, cy), (bw, bh), float(rng.uniform(-4, 4)), 0, 360, 1.0, -1)
        band = cv2.GaussianBlur(band, (15, 11), 4.0)
        bg -= band * float(rng.uniform(75, 165))

    # Fine blot dust / speckles (distinct per membrane)
    for _ in range(30):
        sx, sy = int(rng.integers(4, w - 4)), int(rng.integers(4, h - 4))
        cv2.circle(bg, (sx, sy), int(rng.integers(1, 3)), float(rng.uniform(110, 180)), -1)

    bg += rng.normal(0.0, 4.5, (h, w)).astype(np.float32)
    gray = np.clip(bg, 0, 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=2)


def generate_bar_chart_panel(seed: int, h: int = 300, w: int = 360) -> np.ndarray:
    """Synthesize a crisp white-background biomedical bar chart (classic hard-negative FP trap)."""
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    # Axes
    x0, y0 = 56, h - 48
    x1, y1 = w - 24, 30
    cv2.line(canvas, (x0, y0), (x1, y0), (20, 20, 20), 2)
    cv2.line(canvas, (x0, y0), (x0, y1), (20, 20, 20), 2)

    # Horizontal gridlines
    for gy in np.linspace(y1 + 15, y0 - 20, 4).astype(int):
        cv2.line(canvas, (x0, gy), (x1, gy), (225, 225, 225), 1)
        cv2.line(canvas, (x0 - 5, gy), (x0, gy), (20, 20, 20), 2)

    colors = [(59, 130, 246), (239, 68, 68), (16, 185, 129), (139, 92, 246)]
    n_bars = 4
    slot_w = (x1 - x0 - 24) // n_bars
    for i in range(n_bars):
        bx0 = x0 + 18 + i * slot_w
        bx1 = bx0 + int(slot_w * 0.58)
        bar_h = int(rng.integers(55, y0 - y1 - 35))
        by = y0 - bar_h
        cv2.rectangle(canvas, (bx0, by), (bx1, y0 - 1), colors[i], -1)
        cv2.rectangle(canvas, (bx0, by), (bx1, y0 - 1), (30, 30, 30), 1)
        # Error bar
        mid = (bx0 + bx1) // 2
        err = int(rng.integers(10, 24))
        cv2.line(canvas, (mid, max(y1 + 5, by - err)), (mid, by + err), (20, 20, 20), 2)
        cv2.line(canvas, (mid - 7, max(y1 + 5, by - err)), (mid + 7, max(y1 + 5, by - err)), (20, 20, 20), 2)

    cv2.putText(canvas, "Relative Expression", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Ctrl   Low   Mid   High", (x0 + 8, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
    return canvas


def compose_figure_grid(
    panels: list[np.ndarray],
    cols: int = 2,
    gutter: int = 18,
    bg_value: int = 255,
) -> np.ndarray:
    """Assemble multiple individual panels into a single composite figure separated by clean gutters."""
    rows = (len(panels) + cols - 1) // cols
    cell_h = max(p.shape[0] for p in panels)
    cell_w = max(p.shape[1] for p in panels)

    total_h = gutter + rows * (cell_h + gutter)
    total_w = gutter + cols * (cell_w + gutter)
    canvas = np.full((total_h, total_w, 3), bg_value, dtype=np.uint8)

    for idx, panel in enumerate(panels):
        r, c = divmod(idx, cols)
        y = gutter + r * (cell_h + gutter)
        x = gutter + c * (cell_w + gutter)
        ph, pw = panel.shape[:2]
        canvas[y : y + ph, x : x + pw] = panel
    return canvas


def apply_attack(panel: np.ndarray, attack: str) -> np.ndarray:
    """Apply a realistic controlled image-reuse manipulation to a source panel."""
    h, w = panel.shape[:2]
    if attack == "exact_reuse":
        return panel.copy()
    if attack == "crop_55pct":
        y0, x0 = int(h * 0.14), int(w * 0.18)
        y1, x1 = min(h, y0 + int(h * 0.72)), min(w, x0 + int(w * 0.74))
        cropped = panel[y0:y1, x0:x1]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    if attack == "rot_90":
        return cv2.rotate(panel, cv2.ROTATE_90_CLOCKWISE)
    if attack == "rot_180":
        return cv2.rotate(panel, cv2.ROTATE_180)
    if attack == "rot_270":
        return cv2.rotate(panel, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if attack == "rot_arbitrary_17deg":
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 17.0, 1.18)
        return cv2.warpAffine(panel, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if attack == "flip_horizontal":
        return cv2.flip(panel, 1)
    if attack == "flip_vertical":
        return cv2.flip(panel, 0)
    if attack == "brightness_contrast_gamma":
        f = panel.astype(np.float32) / 255.0
        f = np.power(np.clip(f, 1e-4, 1.0), 0.72)  # strong gamma brightening
        f = np.clip(f * 1.22 + 0.06, 0.0, 1.0)
        return (f * 255.0).astype(np.uint8)
    if attack == "scale_075_jpeg_q45":
        small = cv2.resize(panel, (int(w * 0.75), int(h * 0.75)), interpolation=cv2.INTER_AREA)
        buf = io.BytesIO()
        Image.fromarray(small).save(buf, format="JPEG", quality=45)
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
    raise ValueError(f"Unknown attack type: {attack}")


def inject_copy_move(panel: np.ndarray) -> np.ndarray:
    """Clone a rich 96x96 cell-cluster patch to a non-overlapping quadrant inside the same panel."""
    out = panel.copy()
    h, w = out.shape[:2]
    ph, pw = 96, 96
    patch = out[28 : 28 + ph, 30 : 30 + pw].copy()
    # Soft feathered paste to mimic realistic Photoshop clone stamp
    mask = np.ones((ph, pw), dtype=np.float32)
    mask = cv2.copyMakeBorder(mask[6:-6, 6:-6], 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0.0)
    mask = cv2.GaussianBlur(mask, (9, 9), 2.5)[:, :, None]
    dy, dx = h - ph - 26, w - pw - 28
    roi = out[dy : dy + ph, dx : dx + pw].astype(np.float32)
    blended = patch.astype(np.float32) * mask + roi * (1.0 - mask)
    out[dy : dy + ph, dx : dx + pw] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def build_synthetic_pdf(
    out_path: Path,
    pages_figures: list[list[np.ndarray]],
    add_repeated_logo: bool = True,
) -> Path:
    """Write a multi-page PDF embedding composite raster figures and optional repeated journal logo."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()

    # Reusable header banner/logo (appears on every page when len >= 3 to test template dedup)
    logo_rgb = np.full((110, 320, 3), 245, dtype=np.uint8)
    cv2.rectangle(logo_rgb, (6, 6), (314, 104), (30, 64, 175), 3)
    cv2.putText(logo_rgb, "JOURNAL OF BIO-TESTS", (22, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 64, 175), 2, cv2.LINE_AA)
    logo_bytes = _rgb_to_png_bytes(logo_rgb)

    for page_idx, figs in enumerate(pages_figures, start=1):
        page = doc.new_page(width=595, height=842)
        if add_repeated_logo:
            page.insert_image(pymupdf.Rect(40, 18, 220, 62), stream=logo_bytes)
        page.insert_text((40, 82), f"Synthetic Biomedical Manuscript - Page {page_idx}", fontsize=11)

        y_cursor = 100.0
        for fig in figs:
            fh, fw = fig.shape[:2]
            draw_w = min(500.0, float(fw))
            draw_h = draw_w * (fh / float(fw))
            if y_cursor + draw_h > 800.0:
                draw_h = max(120.0, 800.0 - y_cursor)
                draw_w = draw_h * (fw / float(fh))
            page.insert_image(
                pymupdf.Rect(45.0, y_cursor, 45.0 + draw_w, y_cursor + draw_h),
                stream=_rgb_to_png_bytes(fig),
            )
            y_cursor += draw_h + 24.0

    doc.save(str(out_path))
    doc.close()
    return out_path


ATTACK_TYPES = [
    "exact_reuse",
    "crop_55pct",
    "rot_90",
    "rot_180",
    "rot_270",
    "rot_arbitrary_17deg",
    "flip_horizontal",
    "flip_vertical",
    "brightness_contrast_gamma",
    "scale_075_jpeg_q45",
]


@dataclass
class SyntheticCase:
    case_id: str
    category: str  # "positive" | "negative" | "cross_paper" | "copy_move"
    attack: str
    paths: list[Path]
    expected_matches: int


def generate_benchmark_suite(out_dir: Path, quick: bool = False) -> list[SyntheticCase]:
    """Generate the full controlled benchmark suite of positive attacks and hard-negative controls."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cases: list[SyntheticCase] = []
    attacks = ATTACK_TYPES[:5] if quick else ATTACK_TYPES
    n_negatives = 3 if quick else 10

    # 1) Within-paper controlled attack cases (one per attack class)
    for idx, attack in enumerate(attacks):
        seed_base = 1000 + idx * 50
        style = "fluorescence" if idx % 2 == 0 else "histology"
        src_panel = generate_microscopy_panel(seed_base + 1, style=style)
        tampered = apply_attack(src_panel, attack)

        fig1 = compose_figure_grid(
            [
                src_panel,
                generate_microscopy_panel(seed_base + 2, style=style),
                generate_western_blot_panel(seed_base + 3),
                generate_bar_chart_panel(seed_base + 4),
            ],
            cols=2,
        )
        fig2 = compose_figure_grid(
            [
                generate_microscopy_panel(seed_base + 5, style=style),
                tampered,
                generate_bar_chart_panel(seed_base + 6),
                generate_western_blot_panel(seed_base + 7),
            ],
            cols=2,
        )
        fig3 = compose_figure_grid(
            [
                generate_microscopy_panel(seed_base + 8, style="histology"),
                generate_microscopy_panel(seed_base + 9, style="fluorescence"),
            ],
            cols=2,
        )
        pdf_path = build_synthetic_pdf(
            out_dir / f"pos_{idx + 1:02d}_{attack}.pdf",
            [[fig1], [fig2], [fig3]],
            add_repeated_logo=True,
        )
        cases.append(
            SyntheticCase(
                case_id=f"pos_{attack}",
                category="positive",
                attack=attack,
                paths=[pdf_path],
                expected_matches=1,
            )
        )

    # 2) Cross-paper folder reuse case (Paper B reuses rotated + cropped panel from Paper A)
    shared = generate_microscopy_panel(5001, style="fluorescence")
    paper_a = build_synthetic_pdf(
        out_dir / "cross_paper_A.pdf",
        [
            [
                compose_figure_grid(
                    [
                        shared,
                        generate_microscopy_panel(5002, style="fluorescence"),
                        generate_bar_chart_panel(5003),
                        generate_western_blot_panel(5004),
                    ],
                    cols=2,
                )
            ]
        ],
        add_repeated_logo=False,
    )
    paper_b = build_synthetic_pdf(
        out_dir / "cross_paper_B.pdf",
        [
            [
                compose_figure_grid(
                    [
                        generate_microscopy_panel(5010, style="fluorescence"),
                        apply_attack(apply_attack(shared, "rot_90"), "crop_55pct"),
                        generate_bar_chart_panel(5011),
                        generate_western_blot_panel(5012),
                    ],
                    cols=2,
                )
            ]
        ],
        add_repeated_logo=False,
    )
    cases.append(
        SyntheticCase(
            case_id="cross_paper_rot90_crop",
            category="cross_paper",
            attack="cross_paper_rot90_crop",
            paths=[paper_a, paper_b],
            expected_matches=1,
        )
    )

    # 3) Experimental intra-panel copy-move case
    cm_base = generate_microscopy_panel(6001, h=380, w=420, style="histology")
    cm_tampered = inject_copy_move(cm_base)
    cm_pdf = build_synthetic_pdf(
        out_dir / "pos_intra_copymove.pdf",
        [[compose_figure_grid([cm_tampered, generate_microscopy_panel(6002, style="histology")], cols=2)]],
        add_repeated_logo=False,
    )
    cases.append(
        SyntheticCase(
            case_id="pos_intra_copymove",
            category="copy_move",
            attack="intra_panel_copymove",
            paths=[cm_pdf],
            expected_matches=1,
        )
    )

    # 4) Clean hard-negative controls (same-style bio panels + similar bar charts + 3-page logo)
    for idx in range(n_negatives):
        sb = 8000 + idx * 40
        p1 = compose_figure_grid(
            [
                generate_microscopy_panel(sb + 1, style="fluorescence"),
                generate_microscopy_panel(sb + 2, style="fluorescence"),
                generate_bar_chart_panel(sb + 3),
                generate_western_blot_panel(sb + 4),
            ],
            cols=2,
        )
        p2 = compose_figure_grid(
            [
                generate_microscopy_panel(sb + 5, style="histology"),
                generate_microscopy_panel(sb + 6, style="histology"),
                generate_bar_chart_panel(sb + 7),
                generate_western_blot_panel(sb + 8),
            ],
            cols=2,
        )
        p3 = compose_figure_grid(
            [
                generate_microscopy_panel(sb + 9, style="fluorescence"),
                generate_western_blot_panel(sb + 10),
            ],
            cols=2,
        )
        neg_pdf = build_synthetic_pdf(
            out_dir / f"neg_{idx + 1:02d}_clean_control.pdf",
            [[p1], [p2], [p3]],
            add_repeated_logo=True,
        )
        cases.append(
            SyntheticCase(
                case_id=f"neg_control_{idx + 1:02d}",
                category="negative",
                attack="clean_hard_negative",
                paths=[neg_pdf],
                expected_matches=0,
            )
        )

    return cases
