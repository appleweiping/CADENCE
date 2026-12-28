#!/usr/bin/env python3
r"""Build publication-ready 300-DPI `assets/cadence_framework.png` (`18b_CADENCE` GitHub README)
from the native AI-generated diagram (`assets/cadence_github_native_image_base.jpg`),
applying only the 2 verified surgical micro-geometry polishes while preserving all clean regions untouched:
1. Stage 4 `Viterbi Takeover Decoder`: trim the protruding 6px top-left stub `(1049..1056, 654..661)`
   above the `Human` bar and add the matching changeover tick mark at `x=1127, y=689..699`
   under the first `Human -> Agent` transition on the `Timeline Localization t` axis.
2. Stage 3 `Within-Actor Scatter Projection`: close the bottom horizontal leg `(840..849, 565)`
   of the right-angle perpendicularity square next to the `P_orth` arrow.
"""

from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


REPO = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO / "assets"
BASE_IMG = ASSETS_DIR / "cadence_github_native_image_base.jpg"
ARTIFACT_SRC = Path(
    r"C:\Users\admin\.gemini\antigravity\brain\e05f6ee8-fddd-49b5-879a-f350b17af9cd\cadence_github_readme_framework_1798443170885.jpg"
)


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if not BASE_IMG.exists() and ARTIFACT_SRC.exists():
        shutil.copy2(ARTIFACT_SRC, BASE_IMG)
    if not BASE_IMG.exists():
        raise FileNotFoundError(f"Missing native base image: {BASE_IMG}")

    raw_im = Image.open(BASE_IMG).convert("RGB")
    arr = np.asarray(raw_im).copy()
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 249) & ((mx - mn) <= 4)] = 255

    # 1a. Trim protruding 6px top-left stub above `[ Human | Agent | Human ]` (`y=662` is top border)
    arr[653:661, 1049:1056] = 255

    canvas = Image.fromarray(arr)

    # 1b. Add matching changeover tick mark at `x=1127, y=689..699` (matching `x=1204, y=689..699`)
    aa = 4
    tx0, ty0, tx1, ty1 = 1123, 687, 1132, 702
    tpw, tph = tx1 - tx0, ty1 - ty0
    t_sub = canvas.crop((tx0, ty0, tx1, ty1)).resize((tpw * aa, tph * aa), Image.Resampling.LANCZOS)
    td = ImageDraw.Draw(t_sub)
    tcx = (1127.3 - tx0) * aa
    td.line([(tcx, (689.0 - ty0) * aa), (tcx, (699.2 - ty0) * aa)], fill=(34, 45, 58), width=int(2.2 * aa))
    canvas.paste(t_sub.resize((tpw, tph), Image.Resampling.LANCZOS), (tx0, ty0))

    # 2. Close bottom horizontal leg of `P_orth` right-angle square `(840..849.2, y=566.2)` in Stage 3
    px0, py0, px1, py1 = 838, 547, 853, 570
    ppw, pph = px1 - px0, py1 - py0
    p_sub = canvas.crop((px0, py0, px1, py1)).resize((ppw * aa, pph * aa), Image.Resampling.LANCZOS)
    pd = ImageDraw.Draw(p_sub)
    pd.line(
        [((840.2 - px0) * aa, (566.2 - py0) * aa), ((849.2 - px0) * aa, (566.2 - py0) * aa)],
        fill=(68, 80, 94),
        width=int(1.6 * aa),
    )
    canvas.paste(p_sub.resize((ppw, pph), Image.Resampling.LANCZOS), (px0, py0))

    # Clean 2x publication upscale (2688 x 1512 @ 300 DPI)
    out_w, out_h = canvas.width * 2, canvas.height * 2
    hi_im = canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)
    hi_im = hi_im.filter(ImageFilter.UnsharpMask(radius=0.9, percent=75, threshold=3))

    hi_arr = np.asarray(hi_im).copy()
    mx = hi_arr.max(axis=2).astype(np.int32)
    mn = hi_arr.min(axis=2).astype(np.int32)
    hi_arr[(mn >= 250) & ((mx - mn) <= 4)] = 255
    final_im = Image.fromarray(hi_arr)

    dpi = 300
    out_png = ASSETS_DIR / "cadence_framework.png"
    final_im.save(out_png, format="PNG", optimize=True, dpi=(dpi, dpi))
    print(f"Saved polished native CADENCE 18b GitHub framework: {out_png} ({final_im.size} @ {dpi} DPI)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
