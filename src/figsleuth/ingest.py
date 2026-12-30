"""PDF and standalone image ingestion with template/logo deduplication."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

from figsleuth.models import AuditConfig, ExtractedImage

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
MAX_INGEST_SIDE = 2400


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _resize_if_huge(rgb: np.ndarray, max_side: int = MAX_INGEST_SIDE) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return rgb
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _pixmap_to_rgb(doc: pymupdf.Document, xref: int, smask: int = 0) -> np.ndarray | None:
    """Convert a PyMuPDF image XObject (with optional alpha SMask) to uint8 RGB."""
    try:
        base = pymupdf.Pixmap(doc, xref)
        if smask and smask > 0:
            try:
                mask = pymupdf.Pixmap(doc, smask)
                if base.n >= 4 and base.colorspace and base.colorspace.n == 4:
                    base = pymupdf.Pixmap(pymupdf.csRGB, base)
                elif base.n != 3:
                    base = pymupdf.Pixmap(pymupdf.csRGB, base)
                if mask.width == base.width and mask.height == base.height:
                    pix = pymupdf.Pixmap(base, mask)
                else:
                    pix = base
            except Exception:
                pix = base
        else:
            pix = base

        if pix.colorspace is None:
            return None

        # Composite alpha onto pure white background if present
        if pix.alpha:
            if pix.colorspace.n != 3:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 4)
            alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
            rgb = arr[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
            return np.clip(rgb, 0, 255).astype(np.uint8)

        if pix.colorspace.n != 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        return arr[:, :, :3].copy()
    except Exception:
        return None


def _is_valid_image(rgb: np.ndarray, config: AuditConfig) -> bool:
    h, w = rgb.shape[:2]
    if min(h, w) < config.min_image_dim:
        return False
    aspect = max(w / max(h, 1), h / max(w, 1))
    if aspect > config.max_aspect_ratio:
        return False
    # Reject solid blank frames
    if float(np.std(rgb)) < 3.0:
        return False
    return True


def discover_input_files(paths: list[str | Path]) -> list[Path]:
    """Expand files and directories into a sorted list of supported PDF and image files."""
    discovered: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {raw}")
        if p.is_file():
            if p.suffix.lower() == ".pdf" or p.suffix.lower() in IMAGE_EXTENSIONS:
                if p not in seen:
                    discovered.append(p)
                    seen.add(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and (
                    child.suffix.lower() == ".pdf" or child.suffix.lower() in IMAGE_EXTENSIONS
                ):
                    resolved = child.resolve()
                    if resolved not in seen:
                        discovered.append(resolved)
                        seen.add(resolved)
    return discovered


def extract_from_pdf(
    pdf_path: Path,
    config: AuditConfig,
    warnings: list[str] | None = None,
) -> list[ExtractedImage]:
    """Extract candidate raster figures from a PDF while skipping repeated headers/logos."""
    extracted: list[ExtractedImage] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        # First pass: count xref frequency across pages to reject journal headers/watermarks
        xref_page_counts: Counter[int] = Counter()
        page_image_entries: list[tuple[int, list[tuple]]] = []
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            imgs = page.get_images(full=True)
            page_image_entries.append((page_idx + 1, imgs))
            seen_on_page: set[int] = set()
            for item in imgs:
                xref = int(item[0])
                if xref not in seen_on_page:
                    xref_page_counts[xref] += 1
                    seen_on_page.add(xref)

        template_xrefs = {
            xref for xref, cnt in xref_page_counts.items() if cnt >= 3 and len(doc) >= 3
        }
        if template_xrefs and warnings is not None:
            warnings.append(
                f"{pdf_path.name}: skipped {len(template_xrefs)} repeated multi-page template/logo XObject(s)."
            )

        # Second pass: decode unique page-level raster occurrences
        raw_items: list[ExtractedImage] = []
        sha_pages: dict[str, set[int]] = {}
        img_counter = 0

        for page_num, imgs in page_image_entries:
            page = doc[page_num - 1]
            seen_xref_on_page: set[int] = set()
            for item in imgs:
                xref = int(item[0])
                smask = int(item[1])
                if xref in template_xrefs or xref in seen_xref_on_page:
                    continue
                seen_xref_on_page.add(xref)

                rgb = _pixmap_to_rgb(doc, xref, smask)
                if rgb is None or not _is_valid_image(rgb, config):
                    continue

                rgb = _resize_if_huge(rgb)
                sha = _sha256_bytes(rgb.tobytes())
                sha_pages.setdefault(sha, set()).add(page_num)

                bbox_tuple: tuple[float, float, float, float] | None = None
                try:
                    rects = page.get_image_rects(xref)
                    if rects:
                        r = rects[0]
                        bbox_tuple = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
                except Exception:
                    bbox_tuple = None

                img_counter += 1
                image_id = f"{pdf_path.stem}::p{page_num}_img{img_counter}"
                raw_items.append(
                    ExtractedImage(
                        image_id=image_id,
                        source_path=str(pdf_path),
                        source_name=pdf_path.name,
                        page_num=page_num,
                        xref=xref,
                        width=int(rgb.shape[1]),
                        height=int(rgb.shape[0]),
                        sha256=sha,
                        bbox_on_page=bbox_tuple,
                        rgb=rgb,
                    )
                )

        # Filter byte-identical watermarks with different xrefs appearing on >= 3 pages
        repeated_shas = {
            sha for sha, pages in sha_pages.items() if len(pages) >= 3 and len(doc) >= 3
        }
        for item in raw_items:
            if item.sha256 in repeated_shas:
                continue
            extracted.append(item)
    finally:
        doc.close()

    return extracted


def extract_from_image_file(
    img_path: Path,
    config: AuditConfig,
) -> list[ExtractedImage]:
    """Load a standalone raster figure file (PNG/JPG/TIFF/WebP)."""
    with Image.open(img_path) as im:
        im_rgb = im.convert("RGB")
        rgb = np.array(im_rgb, dtype=np.uint8)

    if not _is_valid_image(rgb, config):
        return []

    rgb = _resize_if_huge(rgb)
    sha = _sha256_bytes(rgb.tobytes())
    return [
        ExtractedImage(
            image_id=f"{img_path.stem}::p1_img1",
            source_path=str(img_path),
            source_name=img_path.name,
            page_num=1,
            xref=0,
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            sha256=sha,
            bbox_on_page=None,
            rgb=rgb,
        )
    ]


def ingest_paths(
    paths: list[str | Path],
    config: AuditConfig,
    warnings: list[str] | None = None,
) -> tuple[list[Path], list[ExtractedImage]]:
    """Ingest all PDFs and image files from the provided paths."""
    files = discover_input_files(paths)
    all_images: list[ExtractedImage] = []
    for f in files:
        if f.suffix.lower() == ".pdf":
            all_images.extend(extract_from_pdf(f, config, warnings=warnings))
        else:
            all_images.extend(extract_from_image_file(f, config))
    return files, all_images
