#!/usr/bin/env python3
"""300-DPI super-resolution polisher for CADENCE framework figures (2752 x 1536 px, exact 2x of 1376 x 768):
- 18a: papers/shared_figures/cadence_paper_framework.{png,pdf}
- 18b: assets/cadence_framework.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter
import pikepdf
import pymupdf


REPO = Path(__file__).resolve().parents[1]
BASE_DIR = REPO / "assets" / "base_plates"


def scrub_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open(pdf_path)
    doc.set_metadata({k: "" for k in ("format", "title", "author", "subject", "keywords", "creator", "producer", "creationDate", "modDate", "trapped")})
    doc.del_xml_metadata()
    tmp1 = pdf_path.with_suffix(".tmp1.pdf")
    doc.save(str(tmp1), garbage=4, deflate=True, clean=False)
    doc.close()
    tmp2 = pdf_path.with_suffix(".tmp2.pdf")
    with pikepdf.open(tmp1) as pdf:
        for obj in pdf.objects:
            try:
                if isinstance(obj, pikepdf.Dictionary) and "/PTEX.Fullbanner" in obj:
                    del obj["/PTEX.Fullbanner"]
            except Exception:
                pass
        with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
            meta.clear()
        if "/Metadata" in pdf.Root:
            del pdf.Root["/Metadata"]
        for k in list(pdf.docinfo.keys()):
            del pdf.docinfo[k]
        pdf.save(str(tmp2), deterministic_id=True)
    tmp1.unlink(missing_ok=True)
    tmp2.replace(pdf_path)


def render_plate(src: Path, out_png: Path, out_pdf: Path | None) -> None:
    W, H = 2752, 1536
    dpi = 300.0

    raw_im = Image.open(src).convert("RGB")
    rw, rh = raw_im.size
    arr = np.array(raw_im)
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 249) & ((mx - mn) <= 4)] = 255

    S = min(W / float(rw), H / float(rh))
    sw, sh = int(round(rw * S)), int(round(rh * S))
    up_im = Image.fromarray(arr).resize((sw, sh), Image.Resampling.LANCZOS)
    up_im = up_im.filter(ImageFilter.UnsharpMask(radius=1.05, percent=88, threshold=3))
    up = np.array(up_im, dtype=np.uint8)
    mx_u = up.max(axis=2).astype(np.int32)
    mn_u = up.min(axis=2).astype(np.int32)
    up[(mn_u >= 250) & ((mx_u - mn_u) <= 4)] = 255

    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    dx, dy = (W - sw) // 2, (H - sh) // 2
    canvas[dy : dy + sh, dx : dx + sw] = up

    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_png, format="PNG", optimize=True)

    if out_pdf is not None:
        fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
        ax.set_xlim(0.0, float(W))
        ax.set_ylim(float(H), 0.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.imshow(canvas, extent=(0.0, float(W), float(H), 0.0), interpolation="antialiased")
        fig.savefig(
            out_pdf,
            format="pdf",
            dpi=dpi,
            facecolor="#FFFFFF",
            edgecolor="none",
            metadata={"Creator": None, "Producer": None, "Title": None, "Author": None, "CreationDate": None},
        )
        plt.close(fig)
        scrub_pdf(out_pdf)

    print(f"[SAVED CADENCE] {out_png} ({W}x{H})")


def main() -> int:
    render_plate(
        BASE_DIR / "cadence_18a_base.png",
        REPO / "papers" / "shared_figures" / "cadence_paper_framework.png",
        REPO / "papers" / "shared_figures" / "cadence_paper_framework.pdf",
    )
    render_plate(
        BASE_DIR / "cadence_18b_base.png",
        REPO / "assets" / "cadence_framework.png",
        None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
