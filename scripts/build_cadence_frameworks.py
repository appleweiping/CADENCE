#!/usr/bin/env python3
r"""Surgical 300-DPI super-resolution & pure-white VERIAS-style polisher for CADENCE framework figures
(2752 x 1536 px):
- 18a: papers/shared_figures/cadence_paper_framework.{png,pdf}
  (embeds real benchmark web UI screenshots benchmarks/assets/real_task_{flights,shop}.png into
  'Multi-Domain Browser Traces' with crisp overlaid Human & Agent trajectories)
- 18b: assets/cadence_framework.png
  (repairs the 3-sided Bottom Outer Gray Dashed Frame into a complete, uniform 4-sided closed
  phase-locked rounded dashed frame with 'Proposed Framework: ...' cleanly outside & above)
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pikepdf
import pymupdf


REPO = Path(__file__).resolve().parents[1]
BASE_DIR = REPO / "assets" / "base_plates"
BENCH_ASSETS = REPO / "benchmarks" / "assets"

C_INK = "#111827"
C_OUTER_DASH = "#7A828C"
C_TEAL = "#4A7C7E"
C_TERRA = "#C46D58"


def scrub_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open(pdf_path)
    doc.set_metadata(
        {
            k: ""
            for k in (
                "format",
                "title",
                "author",
                "subject",
                "keywords",
                "creator",
                "producer",
                "creationDate",
                "modDate",
                "trapped",
            )
        }
    )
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


def draw_phase_locked_dashed_rbox(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    r_px: float,
    ec: str,
    lw_pt: float,
    target_period_px: float,
    dash_frac: float = 0.58,
    zorder: int = 5,
) -> None:
    top_len = max(0.0, (x1 - r_px) - (x0 + r_px))
    right_len = max(0.0, (y1 - r_px) - (y0 + r_px))
    arc_len = 0.5 * math.pi * r_px
    perim = 2.0 * (top_len + right_len) + 4.0 * arc_len
    segs = [
        ("arc", (x0 + r_px, y0 + r_px), math.pi, 1.5 * math.pi, arc_len),
        ("line", (x0 + r_px, y0), (x1 - r_px, y0), 0.0, top_len),
        ("arc", (x1 - r_px, y0 + r_px), 1.5 * math.pi, 2.0 * math.pi, arc_len),
        ("line", (x1, y0 + r_px), (x1, y1 - r_px), 0.0, right_len),
        ("arc", (x1 - r_px, y1 - r_px), 0.0, 0.5 * math.pi, arc_len),
        ("line", (x1 - r_px, y1), (x0 + r_px, y1), 0.0, top_len),
        ("arc", (x0 + r_px, y1 - r_px), 0.5 * math.pi, math.pi, arc_len),
        ("line", (x0, y1 - r_px), (x0, y0 + r_px), 0.0, right_len),
    ]

    def point_at_s(s_val: float) -> tuple[float, float]:
        s_mod = s_val % perim
        acc = 0.0
        for kind, p_a, p_b, p_c, slen in segs:
            if slen <= 1e-9:
                continue
            if s_mod <= acc + slen + 1e-7:
                t = max(0.0, min(1.0, (s_mod - acc) / slen))
                if kind == "line":
                    return (p_a[0] + t * (p_b[0] - p_a[0]), p_a[1] + t * (p_b[1] - p_a[1]))
                ang = p_b + t * (p_c - p_b)
                return (p_a[0] + r_px * math.cos(ang), p_a[1] + r_px * math.sin(ang))
            acc += slen
        return (x0, y0 + r_px)

    n_dashes = max(8, int(round(perim / target_period_px)))
    period = perim / n_dashes
    dash_len = period * dash_frac
    s_offset = 0.5 * arc_len - 0.5 * dash_len

    for i in range(n_dashes):
        s0 = s_offset + i * period
        s1 = s0 + dash_len
        n_pts = max(6, int(math.ceil(dash_len / 2.0)) + 1)
        pts = [point_at_s(s0 + (s1 - s0) * (k / (n_pts - 1))) for k in range(n_pts)]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=ec,
            linewidth=lw_pt,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )


def build_18a() -> None:
    W, H = 2752, 1536
    dpi = 300.0

    raw_im = Image.open(BASE_DIR / "cadence_18a_base.png").convert("RGB")
    rw, rh = raw_im.size
    arr = np.array(raw_im)
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 242) & ((mx - mn) <= 6)] = 255

    # Clear interior of Top-Left 'Multi-Domain Browser Traces' card (x=42..241, y=102..243, strictly inside solid border x=34..248, y=94..250)
    arr[102:244, 42:241] = 255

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

    def m_pt(xr: float, yr: float) -> tuple[float, float]:
        return (dx + xr * S, dy + yr * S)

    def pt(px: float) -> float:
        return px * 72.0 / dpi

    # Composite real SkyLink Flights & NovaMart Shop benchmark screenshots at full 2752x1536 resolution!
    canvas_im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(canvas_im)

    flights_im = Image.open(BENCH_ASSETS / "real_task_flights.png").convert("RGB").crop((180, 10, 2220, 1360))
    shop_im = Image.open(BENCH_ASSETS / "real_task_shop.png").convert("RGB").crop((160, 10, 2260, 1360))

    def paste_mini_browser(b_im: Image.Image, rx0: float, ry0: float, rx1: float, ry1: float) -> None:
        px0, py0 = int(round(dx + rx0 * S)), int(round(dy + ry0 * S))
        px1, py1 = int(round(dx + rx1 * S)), int(round(dy + ry1 * S))
        hbar = int(round(13 * S))
        dr.rounded_rectangle([px0, py0, px1, py1], radius=int(round(5 * S)), fill=(255, 255, 255), outline=(95, 105, 118), width=3)
        dr.rounded_rectangle([px0 + 2, py0 + 2, px1 - 2, py0 + hbar], radius=int(round(4 * S)), fill=(238, 241, 245))
        dr.rectangle([px0 + 2, py0 + hbar - 4, px1 - 2, py0 + hbar], fill=(238, 241, 245))
        dr.line([(px0 + 1, py0 + hbar), (px1 - 1, py0 + hbar)], fill=(150, 160, 172), width=2)
        for idx_d in range(3):
            cx_d = px0 + int(round((8 + idx_d * 7) * S))
            cy_d = py0 + hbar // 2
            r_d = max(2, int(round(2.0 * S)))
            dr.ellipse([cx_d - r_d, cy_d - r_d, cx_d + r_d, cy_d + r_d], fill=(130, 140, 152))
        vw = max(10, (px1 - 3) - (px0 + 3))
        vh = max(10, (py1 - 3) - (py0 + hbar + 2))
        thumb = b_im.resize((vw, vh), Image.Resampling.LANCZOS)
        canvas_im.paste(thumb, (px0 + 3, py0 + hbar + 2))

    # Window 1: SkyLink Flights (upper-left)
    paste_mini_browser(flights_im, 46.0, 106.0, 160.0, 194.0)
    # Window 2: NovaMart Shop (lower-right, overlapping cleanly)
    paste_mini_browser(shop_im, 114.0, 153.0, 235.0, 240.0)

    canvas = np.asarray(canvas_im)

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(W))
    ax.set_ylim(float(H), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(canvas, extent=(0.0, float(W), float(H), 0.0), interpolation="antialiased", zorder=1)

    # Overlay smooth Human trajectory (sage-teal) & piecewise-dashed Agent trajectory (terracotta) + crisp labels
    t_vals = np.linspace(0.0, 1.0, 60)
    hx = (1 - t_vals) ** 3 * 63.0 + 3 * (1 - t_vals) ** 2 * t_vals * 92.0 + 3 * (1 - t_vals) * t_vals**2 * 112.0 + t_vals**3 * 141.0
    hy = (1 - t_vals) ** 3 * 172.0 + 3 * (1 - t_vals) ** 2 * t_vals * 170.0 + 3 * (1 - t_vals) * t_vals**2 * 140.0 + t_vals**3 * 138.0
    h_pts = [m_pt(float(x), float(y)) for x, y in zip(hx, hy)]
    ax.plot([p[0] for p in h_pts], [p[1] for p in h_pts], color="#FFFFFF", linewidth=pt(7.0), solid_capstyle="round", zorder=6)
    ax.plot([p[0] for p in h_pts], [p[1] for p in h_pts], color=C_TEAL, linewidth=pt(4.2), solid_capstyle="round", zorder=7)
    ax.scatter([h_pts[0][0], h_pts[-1][0]], [h_pts[0][1], h_pts[-1][1]], s=52, color=C_TEAL, edgecolors="#FFFFFF", linewidths=1.2, zorder=8)
    ax.plot([m_pt(144.0, 136.0)[0], m_pt(177.0, 122.0)[0]], [m_pt(144.0, 136.0)[1], m_pt(177.0, 122.0)[1]], color=C_TEAL, linewidth=pt(2.2), zorder=7)
    ax.text(*m_pt(180.0, 120.5), "Human", fontsize=pt(22.0), family="sans-serif", fontweight="bold", color=C_TEAL, ha="left", va="center", zorder=9)

    # Agent piecewise spline + dashed segments
    a_seg1 = [m_pt(65.0, 148.0), m_pt(98.0, 154.0), m_pt(126.0, 186.0), m_pt(147.0, 202.0)]
    ax.plot([p[0] for p in a_seg1], [p[1] for p in a_seg1], color="#FFFFFF", linewidth=pt(6.5), solid_capstyle="round", zorder=6)
    ax.plot([p[0] for p in a_seg1], [p[1] for p in a_seg1], color=C_TERRA, linewidth=pt(3.8), solid_capstyle="round", zorder=7)
    a_seg2 = [m_pt(147.0, 202.0), m_pt(188.0, 193.0), m_pt(218.0, 224.0)]
    ax.plot([p[0] for p in a_seg2], [p[1] for p in a_seg2], color="#FFFFFF", linewidth=pt(6.5), zorder=6)
    ax.plot([p[0] for p in a_seg2], [p[1] for p in a_seg2], color=C_TERRA, linewidth=pt(3.8), linestyle=(0, (3.2, 2.2)), zorder=7)
    ax.scatter([a_seg1[0][0], a_seg1[-1][0]], [a_seg1[0][1], a_seg1[-1][1]], s=52, color=C_TERRA, edgecolors="#FFFFFF", linewidths=1.2, zorder=8)
    ax.add_patch(
        FancyArrowPatch(
            m_pt(207.0, 212.5),
            m_pt(222.0, 228.0),
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=pt(3.2),
            color=C_TERRA,
            zorder=8,
        )
    )
    ax.plot([m_pt(102.0, 223.0)[0], m_pt(141.0, 204.5)[0]], [m_pt(102.0, 223.0)[1], m_pt(141.0, 204.5)[1]], color=C_TERRA, linewidth=pt(2.2), zorder=7)
    ax.text(*m_pt(99.0, 224.0), "Agent", fontsize=pt(22.0), family="sans-serif", fontweight="bold", color=C_TERRA, ha="right", va="center", zorder=9)

    out_png = REPO / "papers" / "shared_figures" / "cadence_paper_framework.png"
    out_pdf = REPO / "papers" / "shared_figures" / "cadence_paper_framework.pdf"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF", edgecolor="none", pil_kwargs={"pnginfo": None})
    buf.seek(0)
    final_im = Image.open(buf).convert("RGB")
    if final_im.size != (W, H):
        final_im = final_im.resize((W, H), Image.Resampling.LANCZOS)
    Image.fromarray(np.asarray(final_im)).save(out_png, format="PNG", optimize=True)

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
    print(f"[SAVED PURE-WHITE CADENCE 18a] {out_png} ({W}x{H})")


def build_18b() -> None:
    W, H = 2752, 1536
    dpi = 300.0

    raw_im = Image.open(BASE_DIR / "cadence_18b_base.png").convert("RGB")
    rw, rh = raw_im.size
    arr = np.array(raw_im)
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 242) & ((mx - mn) <= 6)] = 255

    # Automatically measure exact Stage 1..4 solid border bounds & Top Outer Frame bottom so 4-sided Bottom Outer Frame is 100% exact!
    # Top Outer Frame bottom horizontal dashed line is around y=345..370
    top_dash_rows = np.where((arr[340:375, 100:1200].min(axis=2) < 180).sum(axis=1) > 200)[0]
    top_outer_y1 = int(340 + top_dash_rows.max())

    # Stage 1..4 solid gray boxes top horizontal border is around y=420..445, bottom around y=710..732
    st_top_rows = np.where((arr[415:450, 60:300].min(axis=2) < 180).sum(axis=1) > 150)[0]
    stage_y0 = int(415 + st_top_rows.min())
    st_bot_rows = np.where((arr[705:735, 60:300].min(axis=2) < 180).sum(axis=1) > 150)[0]
    stage_y1 = int(705 + st_bot_rows.max())

    # Stage 1 left solid border (x=25..50) and Stage 4 right solid border (x=1295..1320)
    st_left_cols = np.where((arr[460:680, 25:55].min(axis=2) < 180).sum(axis=0) > 150)[0]
    stage_x0 = int(25 + st_left_cols.min())
    st_right_cols = np.where((arr[460:680, 1290:1320].min(axis=2) < 180).sum(axis=0) > 150)[0]
    stage_x1 = int(1290 + st_right_cols.max())

    # Erase 'Proposed Framework: ...' + incomplete 3-sided Bottom Outer Frame strictly outside Stage 1..4 boxes!
    arr[top_outer_y1 + 2 : stage_y0 - 2, :] = 255
    arr[top_outer_y1 + 2 : rh, 0 : stage_x0 - 2] = 255
    arr[top_outer_y1 + 2 : rh, stage_x1 + 3 : rw] = 255
    arr[stage_y1 + 3 : rh, :] = 255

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

    def m_pt(xr: float, yr: float) -> tuple[float, float]:
        return (dx + xr * S, dy + yr * S)

    def pt(px: float) -> float:
        return px * 72.0 / dpi

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(W))
    ax.set_ylim(float(H), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(canvas, extent=(0.0, float(W), float(H), 0.0), interpolation="antialiased", zorder=1)

    bot_outer_y0 = float(stage_y0 - 14)
    bot_outer_y1 = float(stage_y1 + 14)
    bot_outer_x0 = float(stage_x0 - 16)
    bot_outer_x1 = float(stage_x1 + 16)
    title_y = 0.5 * (float(top_outer_y1) + bot_outer_y0)

    ax.text(
        *m_pt(672.0, title_y),
        "Proposed Framework: CADENCE Behavioral Audit & Co-Exec Suite",
        fontsize=pt(33.5),
        family="sans-serif",
        fontweight="bold",
        color=C_INK,
        ha="center",
        va="center",
        zorder=9,
    )
    draw_phase_locked_dashed_rbox(
        ax,
        *m_pt(bot_outer_x0, bot_outer_y0),
        *m_pt(bot_outer_x1, bot_outer_y1),
        r_px=14.0 * S,
        ec=C_OUTER_DASH,
        lw_pt=pt(3.3),
        target_period_px=24.0,
        dash_frac=0.58,
        zorder=5,
    )

    out_png = REPO / "assets" / "cadence_framework.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF", edgecolor="none", pil_kwargs={"pnginfo": None})
    buf.seek(0)
    final_im = Image.open(buf).convert("RGB")
    if final_im.size != (W, H):
        final_im = final_im.resize((W, H), Image.Resampling.LANCZOS)
    Image.fromarray(np.asarray(final_im)).save(out_png, format="PNG", optimize=True)
    plt.close(fig)
    print(
        f"[SAVED PURE-WHITE CADENCE 18b] {out_png} ({W}x{H}) "
        f"(top_outer_y1={top_outer_y1}, stage=({stage_x0},{stage_y0})..({stage_x1},{stage_y1}))"
    )


def main() -> int:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    build_18a()
    build_18b()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
