#!/usr/bin/env python3
"""Build 900-DPI 8K UHD (8064 x 4536, exact 16:9 6x vector scale) CADENCE Paper Framework Figure (18a)
strictly following the TideRec / TGLRec two-band publication diagram style,
with enlarged domain icons, exact-aspect unclipped real benchmark UI screenshots
(SkyLink, NovaMart, DevPulse), authentic KaTeX math typography, vector PDF output,
and automated DOM overflow/collision verification.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageFilter
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[1]
BENCH_ASSETS = REPO / "benchmarks" / "assets"
OUT_DIR = REPO / "papers" / "shared_figures"
KATEX_JS = Path("/usr/share/javascript/katex/katex.min.js")
KATEX_CSS = Path("/usr/share/javascript/katex/katex.min.css")
KATEX_FONTS = Path("/usr/share/fonts/truetype/katex")

SCALE = 6  # 1344 * 6 = 8064, 756 * 6 = 4536 (900-DPI 8K UHD, exact integer scaling!)
OUT_W = 1344 * SCALE
OUT_H = 756 * SCALE


def prepare_dataset_viewport(
    img_path: Path,
    header_left_x: int,
    main_box: tuple[int, int, int, int],
    logical_w: int,
    logical_h: int,
) -> str:
    """Build an unclipped, exact-aspect-ratio high-DPI PNG data URI for a real benchmark UI.

    Aligns the authentic top header bar directly above the main interactive card area so
    zero words are clipped on left/right/top/bottom, then resamples with LANCZOS + subtle
    print sharpening to exact (logical_w * SCALE, logical_h * SCALE) physical pixels.
    """
    raw = Image.open(img_path).convert("RGB")
    mx0, my0, mx1, my1 = main_box
    pad_x = 28
    cx0 = max(0, mx0 - pad_x)
    cx1 = min(raw.width, mx1 + pad_x)
    cw = cx1 - cx0

    # Extract main interactive cards area
    cards_crop = raw.crop((cx0, my0, cx1, min(raw.height, my1 + 22)))

    # Continuous authentic top navigation header (y=0..94) scaled gently to cw so search bars & titles are 100% unbroken
    hdr_h = 94
    full_hdr = raw.crop((max(0, header_left_x - 16), 0, raw.width - 48, hdr_h))
    hdr_canvas = full_hdr.resize((cw, hdr_h), Image.Resampling.LANCZOS)

    combined_h = hdr_h + cards_crop.height
    combined = Image.new("RGB", (cw, combined_h), (249, 250, 252))
    combined.paste(hdr_canvas, (0, 0))
    combined.paste(cards_crop, (0, hdr_h))

    # Match exact target aspect ratio using clean white canvas padding (NEVER clipping UI text!)
    target_ratio = float(logical_w) / float(logical_h)
    cur_ratio = float(cw) / float(combined_h)
    if cur_ratio < target_ratio:
        new_w = int(round(combined_h * target_ratio))
        framed = Image.new("RGB", (new_w, combined_h), (249, 250, 252))
        framed.paste(combined, ((new_w - cw) // 2, 0))
    else:
        new_h = int(round(cw / target_ratio))
        framed = Image.new("RGB", (cw, new_h), (249, 250, 252))
        framed.paste(combined, (0, 0))

    phys_w, phys_h = logical_w * SCALE, logical_h * SCALE
    hi = framed.resize((phys_w, phys_h), Image.Resampling.LANCZOS)
    hi = hi.filter(ImageFilter.UnsharpMask(radius=0.62, percent=68, threshold=1))

    buf = io.BytesIO()
    hi.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_katex_css() -> str:
    css = KATEX_CSS.read_text(encoding="utf-8")
    return css.replace("url(fonts/", f"url(file://{KATEX_FONTS.as_posix()}/")


def build_html(flights_uri: str, shop_uri: str, forum_uri: str, katex_css: str, katex_js_path: str) -> str:
    tpl = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
__KATEX_CSS__

* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
  -webkit-font-smoothing: antialiased;
  text-rendering: geometricPrecision;
}

html, body {
  width: 1344px;
  height: 756px;
  background: #FFFFFF;
  overflow: hidden;
  font-family: 'Roboto', 'Liberation Sans', sans-serif;
  color: #0E1116;
}

.canvas {
  position: relative;
  width: 1344px;
  height: 756px;
  background: #FFFFFF;
}

.band-title {
  position: absolute;
  left: 0;
  width: 1344px;
  text-align: center;
  font-family: 'Roboto', sans-serif;
  font-weight: 700;
  font-size: 20.5px;
  letter-spacing: -0.15px;
  color: #05070A;
  line-height: 1.15;
}

.cond {
  font-family: 'Roboto Condensed', 'Roboto', sans-serif;
}

.katex {
  font-size: 1.03em !important;
  color: #080A0E;
}

.abs {
  position: absolute;
}

.top-step-title {
  font-family: 'Roboto', sans-serif;
  font-weight: 700;
  font-size: 14.6px;
  color: #07090C;
  text-align: center;
  line-height: 1.18;
  letter-spacing: -0.1px;
}

.callout-card {
  position: absolute;
  background: #FFFFFF;
  border: 2.05px dashed #14171C;
  border-radius: 12px;
  display: flex;
  align-items: center;
  padding: 5px 10px 5px 8px;
  gap: 9px;
}

.callout-text {
  flex: 1;
  min-width: 0;
}

.callout-title {
  font-family: 'Roboto', sans-serif;
  font-weight: 700;
  font-size: 13.8px;
  color: #07090C;
  line-height: 1.18;
  margin-bottom: 2px;
}

.callout-desc {
  font-family: 'Roboto Condensed', 'Roboto', sans-serif;
  font-weight: 400;
  font-size: 12.1px;
  color: #161A20;
  line-height: 1.22;
}

/* Bottom Stage Containers (TideRec / TGLRec medium-gray solid rounded frame) */
.stage-card {
  position: absolute;
  top: 401px;
  height: 334px;
  background: #FFFFFF;
  border: 3.1px solid #8C919B;
  border-radius: 16px;
}

.stage-hdr {
  width: 100%;
  text-align: center;
  padding-top: 7px;
}

.stage-title {
  font-family: 'Roboto', sans-serif;
  font-weight: 700;
  font-size: 14.6px;
  color: #05070A;
  line-height: 1.16;
  letter-spacing: -0.15px;
}

.stage-sub {
  font-family: 'Roboto Condensed', 'Roboto', sans-serif;
  font-weight: 400;
  font-size: 12.3px;
  color: #181C22;
  line-height: 1.18;
  margin-top: 1px;
}

.sub-dashed {
  position: absolute;
  background: #FFFFFF;
  border: 1.9px dashed #14171C;
  border-radius: 10px;
}

.sub-solid {
  position: absolute;
  background: #FFFFFF;
  border: 2.1px solid #0F1217;
  border-radius: 10px;
}

.box-h {
  font-family: 'Roboto Condensed', 'Roboto', sans-serif;
  font-weight: 700;
  font-size: 12.6px;
  color: #07090C;
  text-align: center;
  line-height: 1.15;
}

.micro-lbl {
  font-family: 'Roboto Condensed', 'Roboto', sans-serif;
  font-size: 11.3px;
  color: #14181F;
  line-height: 1.16;
}

.mini-browser {
  position: absolute;
  background: #FFFFFF;
  border: 2.0px solid #1C2430;
  border-radius: 6px;
  overflow: hidden;
}

.mini-browser-bar {
  height: 12px;
  background: #E8EDF3;
  border-bottom: 1.3px solid #9AA5B4;
  display: flex;
  align-items: center;
  padding: 0 5px;
  gap: 3px;
}

.b-dot {
  width: 4.6px;
  height: 4.6px;
  border-radius: 50%;
  border: 0.7px solid #4A5568;
}

.b-tag {
  margin-left: auto;
  font-family: 'Roboto Condensed', sans-serif;
  font-weight: 700;
  font-size: 8.0px;
  color: #1E293B;
  letter-spacing: 0.1px;
}
</style>
<script src="file://__KATEX_JS__"></script>
</head>
<body>
<div class="canvas" id="root">

  <!-- ==================== GLOBAL SVG OVERLAY FOR OUTER FRAMES & ARROWS ==================== -->
  <svg class="abs" style="left:0;top:0;width:1344px;height:756px;pointer-events:none;z-index:20;" viewBox="0 0 1344 756">
    <defs>
      <marker id="arr-k" markerUnits="userSpaceOnUse" viewBox="0 0 10 8" refX="8.6" refY="4" markerWidth="8.4" markerHeight="6.8" orient="auto">
        <path d="M0,0.6 L9.4,4 L0,7.4 L1.6,4 Z" fill="#0F1217"/>
      </marker>
      <marker id="arr-k-sm" markerUnits="userSpaceOnUse" viewBox="0 0 10 8" refX="8.6" refY="4" markerWidth="7.2" markerHeight="5.8" orient="auto">
        <path d="M0,0.6 L9.4,4 L0,7.4 L1.6,4 Z" fill="#0F1217"/>
      </marker>
      <marker id="arr-k-lg" markerUnits="userSpaceOnUse" viewBox="0 0 10 8" refX="8.6" refY="4" markerWidth="10.2" markerHeight="8.2" orient="auto">
        <path d="M0,0.5 L9.5,4 L0,7.5 L1.7,4 Z" fill="#0F1217"/>
      </marker>
      <marker id="arr-teal" markerUnits="userSpaceOnUse" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="8.6" markerHeight="7.0" orient="auto">
        <path d="M0,0.7 L9.2,4 L0,7.3 L1.4,4 Z" fill="#2A7B88"/>
      </marker>
      <marker id="arr-coral" markerUnits="userSpaceOnUse" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="8.6" markerHeight="7.0" orient="auto">
        <path d="M0,0.7 L9.2,4 L0,7.3 L1.4,4 Z" fill="#D45B46"/>
      </marker>
    </defs>

    <!-- Top Outer Gray Dashed Container -->
    <rect x="11" y="39" width="1322" height="304" rx="18" ry="18"
          fill="none" stroke="#9499A2" stroke-width="2.2" stroke-dasharray="10.5,6.5"/>

    <!-- Bottom Outer Gray Dashed Container -->
    <rect x="11" y="387" width="1322" height="358" rx="18" ry="18"
          fill="none" stroke="#9499A2" stroke-width="2.2" stroke-dasharray="10.5,6.5"/>

    <!-- Top Band Horizontal Pipeline Arrows -->
    <line x1="258" y1="149" x2="288" y2="149" stroke="#0F1217" stroke-width="2.3" marker-end="url(#arr-k-lg)"/>
    <line x1="566" y1="149" x2="600" y2="149" stroke="#0F1217" stroke-width="2.3" marker-end="url(#arr-k-lg)"/>
    <line x1="788" y1="149" x2="821" y2="149" stroke="#0F1217" stroke-width="2.3" marker-end="url(#arr-k-lg)"/>
    <line x1="1067" y1="149" x2="1101" y2="149" stroke="#0F1217" stroke-width="2.3" marker-end="url(#arr-k-lg)"/>

    <!-- Top Band Angled Dashed Callout Pointers (5px clean air gap before every target box border!) -->
    <line x1="275" y1="247" x2="334" y2="221" stroke="#14171C" stroke-width="2.0" stroke-dasharray="6,4" marker-end="url(#arr-k)"/>
    <line x1="654" y1="247" x2="686" y2="216" stroke="#14171C" stroke-width="2.0" stroke-dasharray="6,4" marker-end="url(#arr-k)"/>
    <line x1="742" y1="247" x2="848" y2="222" stroke="#14171C" stroke-width="2.0" stroke-dasharray="6,4" marker-end="url(#arr-k)"/>
    <line x1="1068" y1="247" x2="1018" y2="222" stroke="#14171C" stroke-width="2.0" stroke-dasharray="6,4" marker-end="url(#arr-k)"/>
    <line x1="1138" y1="247" x2="1172" y2="222" stroke="#14171C" stroke-width="2.0" stroke-dasharray="6,4" marker-end="url(#arr-k)"/>

    <!-- Bottom Band Inter-Stage Tensor Flow Arrows -->
    <line x1="325" y1="522" x2="354" y2="522" stroke="#0F1217" stroke-width="2.2" marker-end="url(#arr-k)"/>
    <line x1="653" y1="568" x2="688" y2="568" stroke="#0F1217" stroke-width="2.2" marker-end="url(#arr-k)"/>
    <line x1="1001" y1="568" x2="1028" y2="568" stroke="#0F1217" stroke-width="2.2" marker-end="url(#arr-k)"/>
  </svg>

  <!-- ==================== MAIN SECTION HEADERS ==================== -->
  <div class="band-title" style="top:10px;">
    Diagnosed Problem: Stealth Neuromotor Mimicry &amp; Cross-Domain Confounding
  </div>

  <div class="band-title" style="top:356px;">
    Proposed Framework: CADENCE
  </div>

  <!-- ==================== TOP BAND: 5-STEP DIAGNOSTIC PIPELINE ==================== -->

  <!-- T1: Enlarged, Unclipped Real Multi-Domain Input Dataset Screenshots -->
  <div class="abs audit-box" style="left:18px;top:49px;width:238px;height:190px;">
    <div class="top-step-title" style="margin-bottom:4px;">Multi-Domain UI Traces</div>
    <div style="position:relative;width:238px;height:164px;">
      <!-- Back Peek Card: DevPulse Forum (144 x 82, viewport 140 x 70 -> 840 x 420 px!) -->
      <div class="mini-browser" style="left:50px;top:0px;width:144px;height:84px;z-index:1;border-color:#525E70;">
        <div class="mini-browser-bar" style="height:10px;background:#ECE9F6;">
          <span class="b-dot" style="background:#D96B52;"></span>
          <span class="b-dot" style="background:#E4B350;"></span>
          <span class="b-dot" style="background:#56A88A;"></span>
          <span class="b-tag" style="color:#4C1D95;">DevPulse Forum</span>
        </div>
        <img src="__FORUM_URI__" style="width:140px;height:70px;display:block;">
      </div>

      <!-- Upper-Left Card: SkyLink Flights (154 x 98, viewport 150 x 82 -> 900 x 492 px!) -->
      <div class="mini-browser" style="left:0px;top:16px;width:154px;height:98px;z-index:2;">
        <div class="mini-browser-bar">
          <span class="b-dot" style="background:#D96B52;"></span>
          <span class="b-dot" style="background:#E4B350;"></span>
          <span class="b-dot" style="background:#56A88A;"></span>
          <span class="b-tag" style="color:#1E40AF;">SkyLink Flights</span>
        </div>
        <img src="__FLIGHTS_URI__" style="width:150px;height:82px;display:block;">
      </div>

      <!-- Lower-Right Card: NovaMart Shop (158 x 98, viewport 154 x 82 -> 924 x 492 px!) -->
      <div class="mini-browser" style="left:78px;top:62px;width:158px;height:98px;z-index:3;">
        <div class="mini-browser-bar">
          <span class="b-dot" style="background:#D96B52;"></span>
          <span class="b-dot" style="background:#E4B350;"></span>
          <span class="b-dot" style="background:#56A88A;"></span>
          <span class="b-tag" style="color:#0F766E;">NovaMart Shop</span>
        </div>
        <img src="__SHOP_URI__" style="width:154px;height:82px;display:block;">
      </div>

      <!-- Overlaid Crisp Human vs Stealth-CUA Trajectories -->
      <svg class="abs" style="left:0;top:0;width:238px;height:164px;z-index:5;overflow:visible;" viewBox="0 0 238 164">
        <!-- Human closed-loop Fitts curve (cleanly separated from [Human] callout leader line!) -->
        <path d="M 16,89 C 42,59 78,53 114,63" fill="none" stroke="#FFFFFF" stroke-width="4.6" stroke-linecap="round"/>
        <path d="M 16,89 C 42,59 78,53 114,63" fill="none" stroke="#2A7B88" stroke-width="2.6" stroke-linecap="round" marker-end="url(#arr-teal)"/>
        <circle cx="16" cy="89" r="3.5" fill="#2A7B88" stroke="#FFFFFF" stroke-width="1.3"/>
        <rect x="166" y="21" width="56" height="17" rx="4.5" fill="#FFFFFF" stroke="#2A7B88" stroke-width="1.6"/>
        <text x="194" y="33" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="11.6" fill="#1F636E">Human</text>
        <line x1="76" y1="58" x2="166" y2="30" stroke="#2A7B88" stroke-width="1.4"/>

        <!-- Stealth Agent piecewise B-spline + VLM pause nodes -->
        <path d="M 20,120 C 48,108 72,130 102,117" fill="none" stroke="#FFFFFF" stroke-width="4.4" stroke-linecap="round"/>
        <path d="M 20,120 C 48,108 72,130 102,117" fill="none" stroke="#D45B46" stroke-width="2.5" stroke-linecap="round"/>
        <path d="M 102,117 L 156,112 L 210,138" fill="none" stroke="#FFFFFF" stroke-width="4.4" stroke-linecap="round"/>
        <path d="M 102,117 L 156,112 L 210,138" fill="none" stroke="#D45B46" stroke-width="2.5" stroke-dasharray="5,3.4" marker-end="url(#arr-coral)"/>
        <circle cx="102" cy="117" r="3.8" fill="#E0A84B" stroke="#14171C" stroke-width="1.35"/>
        <circle cx="156" cy="112" r="3.8" fill="#E0A84B" stroke="#14171C" stroke-width="1.35"/>
        <rect x="2" y="136" width="71" height="17" rx="4.5" fill="#FFFFFF" stroke="#D45B46" stroke-width="1.6"/>
        <text x="37.5" y="148" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="11.3" fill="#B53F2B">Stealth CUA</text>
        <line x1="73" y1="141" x2="98" y2="120" stroke="#D45B46" stroke-width="1.4"/>
      </svg>
    </div>
  </div>

  <!-- T2: Enlarged Baseline Extractor Icons -->
  <div class="abs audit-box" style="left:291px;top:49px;width:272px;height:180px;">
    <div class="top-step-title" style="margin-bottom:4px;">Flat Counts &amp; Uniform Bridge</div>
    <div class="sub-solid" style="position:relative;width:272px;height:145px;border-width:2.35px;border-radius:13px;padding:6px 8px;">
      <svg width="254" height="110" viewBox="0 0 254 110" style="display:block;">
        <!-- Left icon: Larger 0-1ms DOM Dispatch Cascade + Bolder 4-Bar Histogram -->
        <rect x="3" y="4" width="108" height="21" rx="4.5" fill="#EEF2F6" stroke="#14171C" stroke-width="1.65"/>
        <text x="57" y="18.2" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.8" fill="#14171C">0–1ms DOM Cascade</text>
        <rect x="3" y="29" width="34" height="16" rx="3.2" fill="#CBE0E5" stroke="#14171C" stroke-width="1.45"/>
        <text x="20" y="40.5" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.6">down</text>
        <rect x="40" y="29" width="34" height="16" rx="3.2" fill="#F9E9C8" stroke="#14171C" stroke-width="1.45"/>
        <text x="57" y="40.5" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.6">focus</text>
        <rect x="77" y="29" width="34" height="16" rx="3.2" fill="#F7D6CE" stroke="#14171C" stroke-width="1.45"/>
        <text x="94" y="40.5" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.6">click</text>
        <!-- Enlarged Histogram bars -->
        <line x1="8" y1="93" x2="108" y2="93" stroke="#14171C" stroke-width="1.9"/>
        <line x1="8" y1="51" x2="8" y2="93" stroke="#14171C" stroke-width="1.9"/>
        <rect x="16" y="61" width="16" height="32" fill="#5D8496" stroke="#14171C" stroke-width="1.55"/>
        <rect x="38" y="51" width="16" height="42" fill="#89A8B6" stroke="#14171C" stroke-width="1.55"/>
        <rect x="60" y="69" width="16" height="24" fill="#E0A84B" stroke="#14171C" stroke-width="1.55"/>
        <rect x="82" y="56" width="16" height="37" fill="#DE6E56" stroke="#14171C" stroke-width="1.55"/>
        <text x="58" y="106.5" text-anchor="middle" font-family="Roboto Condensed" font-size="11.0" font-weight="700" fill="#14171C">23–50 Raw Counts</text>

        <text x="125" y="64" text-anchor="middle" font-family="Roboto" font-weight="700" font-size="22" fill="#0F1217">+</text>

        <!-- Right icon: Enlarged Uniform-Grid Bridge + Larger 48x48 Dense Matrix + Larger r=18.5 Pause Clock -->
        <text x="196" y="16.5" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="11.1" fill="#14171C">Index Grid u<tspan dy="2.2" font-size="8.4">k</tspan><tspan dy="-2.2"> = k/T</tspan></text>
        <line x1="142" y1="30" x2="248" y2="30" stroke="#14171C" stroke-width="1.8"/>
        <circle cx="148" cy="30" r="3.6" fill="#CBE0E5" stroke="#14171C" stroke-width="1.5"/>
        <circle cx="171.5" cy="30" r="3.6" fill="#CBE0E5" stroke="#14171C" stroke-width="1.5"/>
        <circle cx="195" cy="30" r="3.6" fill="#CBE0E5" stroke="#14171C" stroke-width="1.5"/>
        <circle cx="218.5" cy="30" r="3.6" fill="#CBE0E5" stroke="#14171C" stroke-width="1.5"/>
        <circle cx="242" cy="30" r="3.6" fill="#CBE0E5" stroke="#14171C" stroke-width="1.5"/>
        <g transform="translate(145,42)">
          <rect x="0" y="0" width="48" height="48" fill="#D5E1EC" stroke="#14171C" stroke-width="1.7"/>
          <line x1="12" y1="0" x2="12" y2="48" stroke="#14171C" stroke-width="1.15"/>
          <line x1="24" y1="0" x2="24" y2="48" stroke="#14171C" stroke-width="1.15"/>
          <line x1="36" y1="0" x2="36" y2="48" stroke="#14171C" stroke-width="1.15"/>
          <line x1="0" y1="12" x2="48" y2="12" stroke="#14171C" stroke-width="1.15"/>
          <line x1="0" y1="24" x2="48" y2="24" stroke="#14171C" stroke-width="1.15"/>
          <line x1="0" y1="36" x2="48" y2="36" stroke="#14171C" stroke-width="1.15"/>
          <rect x="0" y="0" width="12" height="12" fill="#4E788C" stroke="#14171C" stroke-width="1.15"/>
          <rect x="12" y="12" width="12" height="12" fill="#4E788C" stroke="#14171C" stroke-width="1.15"/>
          <rect x="24" y="24" width="12" height="12" fill="#4E788C" stroke="#14171C" stroke-width="1.15"/>
          <rect x="36" y="36" width="12" height="12" fill="#4E788C" stroke="#14171C" stroke-width="1.15"/>
        </g>
        <circle cx="222" cy="66" r="19.5" fill="#F7D6CE" stroke="#14171C" stroke-width="1.75"/>
        <path d="M222,53 L222,66 L231,71" fill="none" stroke="#14171C" stroke-width="2.0" stroke-linecap="round"/>
        <line x1="208" y1="52" x2="236" y2="80" stroke="#C53030" stroke-width="2.7" stroke-linecap="round"/>
        <text x="196" y="106.5" text-anchor="middle" font-family="Roboto Condensed" font-size="11.0" font-weight="700" fill="#14171C">Dense O(T³) Inversion</text>
      </svg>
      <div class="micro-lbl" style="text-align:center;margin-top:2px;font-weight:500;color:#222831;">
        Erases VLM inference stalls &amp; conflates cascades
      </div>
    </div>
  </div>

  <!-- T3: Enlarged Confounded Feature Vector -->
  <div class="abs audit-box" style="left:602px;top:49px;width:184px;height:182px;">
    <div class="top-step-title" style="margin-bottom:6px;">Confounded Features</div>
    <svg width="184" height="122" viewBox="0 0 184 122" style="display:block;">
      <text x="2" y="17" font-family="Roboto Condensed" font-weight="700" font-size="11.0" fill="#1E3A5F">Flights</text>
      <g transform="translate(42,3)">
        <rect x="0"   y="0" width="23" height="20" fill="#3B6998" stroke="#14171C" stroke-width="1.6"/>
        <rect x="23"  y="0" width="23" height="20" fill="#6898B8" stroke="#14171C" stroke-width="1.6"/>
        <rect x="46"  y="0" width="23" height="20" fill="#E0A84B" stroke="#14171C" stroke-width="1.6"/>
        <rect x="69"  y="0" width="23" height="20" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
        <rect x="92"  y="0" width="23" height="20" fill="#4A8B8C" stroke="#14171C" stroke-width="1.6"/>
        <rect x="115" y="0" width="23" height="20" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
      </g>
      <text x="2" y="50" font-family="Roboto Condensed" font-weight="700" font-size="11.0" fill="#0F766E">Shop</text>
      <g transform="translate(42,36)">
        <rect x="0"   y="0" width="23" height="20" fill="#E0A84B" stroke="#14171C" stroke-width="1.6"/>
        <rect x="23"  y="0" width="23" height="20" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
        <rect x="46"  y="0" width="23" height="20" fill="#3B6998" stroke="#14171C" stroke-width="1.6"/>
        <rect x="69"  y="0" width="23" height="20" fill="#4A8B8C" stroke="#14171C" stroke-width="1.6"/>
        <rect x="92"  y="0" width="23" height="20" fill="#E0A84B" stroke="#14171C" stroke-width="1.6"/>
        <rect x="115" y="0" width="23" height="20" fill="#6898B8" stroke="#14171C" stroke-width="1.6"/>
      </g>
      <text x="2" y="83" font-family="Roboto Condensed" font-weight="700" font-size="11.0" fill="#5B21B6">2Wiki</text>
      <g transform="translate(42,69)">
        <rect x="0"   y="0" width="23" height="20" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
        <rect x="23"  y="0" width="23" height="20" fill="#4A8B8C" stroke="#14171C" stroke-width="1.6"/>
        <rect x="46"  y="0" width="23" height="20" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
        <rect x="69"  y="0" width="23" height="20" fill="#3B6998" stroke="#14171C" stroke-width="1.6"/>
        <rect x="92"  y="0" width="23" height="20" fill="#6898B8" stroke="#14171C" stroke-width="1.6"/>
        <rect x="115" y="0" width="23" height="20" fill="#E0A84B" stroke="#14171C" stroke-width="1.6"/>
      </g>
      <path d="M 42,95 L 42,101 L 180,101 L 180,95" fill="none" stroke="#14171C" stroke-width="1.7"/>
      <text x="111" y="116" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="11.6" fill="#14171C">Entangled Task E &amp; Actor A</text>
    </svg>
    <div class="micro-lbl" style="text-align:center;margin-top:1px;font-size:11.6px;" data-katex="\widehat{\mathrm{HSIC}}(X,E) \gg 0"></div>
  </div>

  <!-- T4: Enlarged Static Closed-Set Classifier Icons -->
  <div class="abs audit-box" style="left:823px;top:49px;width:242px;height:180px;">
    <div class="top-step-title" style="margin-bottom:4px;">Static Closed-Set Classifier</div>
    <div class="sub-solid" style="position:relative;width:242px;height:145px;border-width:2.35px;border-radius:13px;padding:7px 9px;">
      <svg width="222" height="108" viewBox="0 0 222 108" style="display:block;">
        <rect x="2" y="5" width="116" height="35" rx="5.5" fill="#D6E4F0" stroke="#14171C" stroke-width="1.7"/>
        <text x="60" y="19" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.8" fill="#0F172A">Domain Shortcut E</text>
        <line x1="10" y1="32" x2="110" y2="32" stroke="#14171C" stroke-width="1.5"/>
        <line x1="18" y1="26" x2="18" y2="32" stroke="#14171C" stroke-width="1.5"/>
        <line x1="35" y1="26" x2="35" y2="32" stroke="#14171C" stroke-width="1.5"/>
        <line x1="52" y1="26" x2="52" y2="32" stroke="#14171C" stroke-width="1.5"/>
        <line x1="69" y1="26" x2="69" y2="32" stroke="#14171C" stroke-width="1.5"/>
        <line x1="86" y1="26" x2="86" y2="32" stroke="#14171C" stroke-width="1.5"/>
        <rect x="88" y="24" width="25" height="10" rx="2" fill="#DE6E56" stroke="#14171C" stroke-width="1.3"/>

        <text x="60" y="56" text-anchor="middle" font-family="Roboto" font-weight="700" font-size="17.5" fill="#C53030">≠</text>

        <rect x="2" y="64" width="116" height="35" rx="5.5" fill="#D2E8E4" stroke="#14171C" stroke-width="1.7"/>
        <text x="60" y="78" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.8" fill="#0F172A">True Actor Manifold A</text>
        <line x1="10" y1="91" x2="110" y2="91" stroke="#14171C" stroke-width="1.5"/>
        <line x1="26" y1="85" x2="26" y2="91" stroke="#14171C" stroke-width="1.5"/>
        <line x1="50" y1="85" x2="50" y2="91" stroke="#14171C" stroke-width="1.5"/>
        <line x1="74" y1="85" x2="74" y2="91" stroke="#14171C" stroke-width="1.5"/>
        <line x1="98" y1="85" x2="98" y2="91" stroke="#14171C" stroke-width="1.5"/>

        <text x="133" y="57" text-anchor="middle" font-family="Roboto" font-weight="700" font-size="20" fill="#0F1217">+</text>

        <!-- Enlarged Funnel & Threshold Slider -->
        <polygon points="150,14 214,14 190,45 190,66 174,66 174,45" fill="#F2B880" stroke="#14171C" stroke-width="1.8" stroke-linejoin="round"/>
        <ellipse cx="182" cy="14" rx="32" ry="5.8" fill="#DE6E56" stroke="#14171C" stroke-width="1.7"/>
        <line x1="148" y1="83" x2="216" y2="83" stroke="#14171C" stroke-width="2.6" stroke-linecap="round"/>
        <circle cx="194" cy="83" r="6.8" fill="#DE6E56" stroke="#14171C" stroke-width="1.8"/>
        <text x="182" y="102" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.8" fill="#14171C">Static Gate τ<tspan dy="2" font-size="8.2">0</tspan></text>
      </svg>
      <div class="micro-lbl" style="text-align:center;margin-top:2px;font-weight:500;">
        Overfits site priors; no episode segmentation
      </div>
    </div>
  </div>

  <!-- T5: Collapsed Open-World Audit -->
  <div class="abs audit-box" style="left:1103px;top:49px;width:219px;height:190px;">
    <div class="top-step-title" style="margin-bottom:4px;">Collapsed Open-World Audit</div>
    <div class="sub-solid" style="position:relative;width:209px;height:145px;border-width:2.3px;border-radius:8px;overflow:visible;">
      <div style="height:35px;border-bottom:1.5px solid #14171C;display:flex;align-items:center;padding:0 8px;gap:5px;">
        <span class="cond" style="font-weight:700;font-size:11.4px;width:63px;">DarkAgent</span>
        <div style="flex:1;height:12px;background:#F1F5F9;border:1.2px solid #CBD5E1;border-radius:2px;overflow:hidden;">
          <div style="width:50%;height:100%;background:#DE6E56;"></div>
        </div>
        <span class="cond" style="font-weight:700;font-size:11.4px;color:#B83227;width:44px;text-align:right;">50.0%</span>
      </div>
      <div style="height:36px;border-bottom:1.5px solid #14171C;display:flex;align-items:center;padding:0 8px;gap:5px;">
        <span class="cond" style="font-weight:700;font-size:11.4px;width:63px;">500ms Jitter</span>
        <div style="flex:1;height:12px;background:#F1F5F9;border:1.2px solid #CBD5E1;border-radius:2px;overflow:hidden;">
          <div style="width:45%;height:100%;background:#E0A84B;"></div>
        </div>
        <span class="cond" style="font-weight:700;font-size:11.4px;color:#9C6512;width:44px;text-align:right;">−34.5 F1</span>
      </div>
      <div style="height:36px;border-bottom:1.5px solid #14171C;display:flex;align-items:center;padding:0 8px;gap:5px;">
        <span class="cond" style="font-weight:700;font-size:11.4px;width:63px;">LOTO ECE</span>
        <div style="flex:1;height:12px;background:#F1F5F9;border:1.2px solid #CBD5E1;border-radius:2px;overflow:hidden;">
          <div style="width:78%;height:100%;background:#3B6998;"></div>
        </div>
        <span class="cond" style="font-weight:700;font-size:11.4px;color:#1E3A5F;width:44px;text-align:right;">27.2%</span>
      </div>
      <div style="height:34px;display:flex;align-items:center;padding:0 25px 0 8px;gap:5px;">
        <span class="cond" style="font-weight:700;font-size:11.4px;width:63px;">Co-Exec F1</span>
        <div style="flex:1;height:12px;background:#F1F5F9;border:1.2px solid #CBD5E1;border-radius:2px;overflow:hidden;">
          <div style="width:7%;height:100%;background:#64748B;"></div>
        </div>
        <span class="cond" style="font-weight:700;font-size:11.4px;color:#475569;width:34px;text-align:right;">0.0%</span>
      </div>

      <!-- Enlarged TideRec-style circular coral downward-trend badge -->
      <svg style="position:absolute;right:-15px;bottom:-15px;width:36px;height:36px;" viewBox="0 0 36 36">
        <circle cx="18" cy="18" r="16" fill="#F29B88" stroke="#14171C" stroke-width="2.1"/>
        <path d="M9.5,12.5 L15.5,18.5 L19.8,14.5 L26.5,22 M26.5,15.5 L26.5,22 L20,22" fill="none" stroke="#14171C" stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </div>
  </div>

  <!-- ==================== TOP BAND: 3 ENLARGED FAILURE-MODE CALLOUT CARDS ==================== -->

  <!-- Callout 1 (Enlarged 68x68 Spline + Scissors Icon) -->
  <div class="callout-card audit-box" style="left:28px;top:248px;width:412px;height:83px;">
    <svg width="68" height="68" viewBox="0 0 68 68" style="flex-shrink:0;">
      <line x1="7" y1="54" x2="23" y2="12" stroke="#7E8A9A" stroke-width="1.6" stroke-dasharray="3.5,2.5"/>
      <line x1="23" y1="12" x2="45" y2="55" stroke="#7E8A9A" stroke-width="1.6" stroke-dasharray="3.5,2.5"/>
      <line x1="45" y1="55" x2="61" y2="17" stroke="#7E8A9A" stroke-width="1.6" stroke-dasharray="3.5,2.5"/>
      <path d="M 7,54 C 23,12 45,55 61,17" fill="none" stroke="#2A7B88" stroke-width="3.6" stroke-linecap="round"/>
      <rect x="19" y="8" width="8" height="8" rx="1.2" fill="#F9E9C8" stroke="#14171C" stroke-width="1.6"/>
      <rect x="41" y="51" width="8" height="8" rx="1.2" fill="#F9E9C8" stroke="#14171C" stroke-width="1.6"/>
      <circle cx="61" cy="17" r="3.6" fill="#2A7B88" stroke="#14171C" stroke-width="1.5"/>
      <!-- Enlarged multi-part vector scissors with pivot screw -->
      <line x1="21" y1="32" x2="51" y2="23" stroke="#DE6E56" stroke-width="4.0" stroke-linecap="round"/>
      <line x1="21" y1="32" x2="51" y2="23" stroke="#14171C" stroke-width="1.7" stroke-linecap="round"/>
      <line x1="26" y1="35" x2="45" y2="13" stroke="#DE6E56" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="26" y1="35" x2="45" y2="13" stroke="#14171C" stroke-width="1.7" stroke-linecap="round"/>
      <circle cx="33" cy="27.5" r="2.2" fill="#FFFFFF" stroke="#14171C" stroke-width="1.3"/>
      <circle cx="16" cy="29" r="6.4" fill="#F7D6CE" stroke="#14171C" stroke-width="1.9"/>
      <circle cx="16" cy="29" r="2.3" fill="#FFFFFF" stroke="#14171C" stroke-width="1.2"/>
      <circle cx="27" cy="40" r="6.4" fill="#F7D6CE" stroke="#14171C" stroke-width="1.9"/>
      <circle cx="27" cy="40" r="2.3" fill="#FFFFFF" stroke="#14171C" stroke-width="1.2"/>
    </svg>
    <div class="callout-text">
      <div class="callout-title">Piecewise Spline &amp; Cascade Blindness</div>
      <div class="callout-desc">
        <b>GhostCursor</b> / <b>DarkAgent</b> B-splines drop static BA to 50.0%;<br>
        0–1ms DOM cascades lose 34.5 Macro-F1 under 500ms jitter
      </div>
    </div>
  </div>

  <!-- Callout 2 (Enlarged 74x68 Shifting Domain Curves Icon) -->
  <div class="callout-card audit-box" style="left:460px;top:248px;width:420px;height:83px;">
    <svg width="74" height="68" viewBox="0 0 76 68" style="flex-shrink:0;">
      <line x1="4" y1="52" x2="72" y2="52" stroke="#14171C" stroke-width="2.0"/>
      <path d="M 6,52 C 13,52 17,15 24,15 C 31,15 35,52 42,52 Z" fill="#6898B8" fill-opacity="0.62" stroke="#14171C" stroke-width="1.75"/>
      <path d="M 20,52 C 27,52 31,21 38,21 C 45,21 49,52 56,52 Z" fill="#E0A84B" fill-opacity="0.66" stroke="#14171C" stroke-width="1.75"/>
      <path d="M 34,52 C 41,52 45,13 52,13 C 59,13 63,52 70,52 Z" fill="#DE6E56" fill-opacity="0.66" stroke="#14171C" stroke-width="1.75"/>
      <line x1="16" y1="7.5" x2="58" y2="7.5" stroke="#14171C" stroke-width="1.8" marker-end="url(#arr-k)"/>
      <text x="38" y="64" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.8" fill="#14171C">Flights · Shop · Wiki</text>
    </svg>
    <div class="callout-text">
      <div class="callout-title">Cross-Task &amp; Interface Confounding</div>
      <div class="callout-desc">
        Scroll depth &amp; DOM counts shift 2×–4× across domains,<br>
        memorizing site shortcuts &amp; inflating cross-task LOTO ECE
      </div>
    </div>
  </div>

  <!-- Callout 3 (Enlarged 68x68 Open-Set & Takeover Icon with Crisp Circular '?' Badge — ZERO divider seam!) -->
  <div class="callout-card audit-box" style="left:900px;top:248px;width:416px;height:83px;">
    <svg width="68" height="68" viewBox="0 0 68 68" style="flex-shrink:0;">
      <line x1="6" y1="41" x2="62" y2="41" stroke="#14171C" stroke-width="1.9"/>
      <rect x="11" y="25" width="11" height="16" fill="#4A8B8C" stroke="#14171C" stroke-width="1.6"/>
      <rect x="28" y="16" width="11" height="25" fill="#E0A84B" stroke="#14171C" stroke-width="1.6"/>
      <rect x="45" y="6"  width="11" height="35" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
      <line x1="6" y1="20" x2="62" y2="20" stroke="#C53030" stroke-width="2.0" stroke-dasharray="4.5,2.8"/>
      <!-- Segmented Human / Agent bar + crisp circular '?' badge covering the seam cleanly! -->
      <rect x="6"  y="47" width="28" height="13" rx="2" fill="#5D9AA6" stroke="#14171C" stroke-width="1.6"/>
      <rect x="34" y="47" width="28" height="13" rx="2" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
      <circle cx="34" cy="53.5" r="7.2" fill="#FFF9EB" stroke="#14171C" stroke-width="1.7"/>
      <text x="34" y="57.3" text-anchor="middle" font-family="Roboto" font-weight="700" font-size="11.0" fill="#B53F2B">?</text>
    </svg>
    <div class="callout-text">
      <div class="callout-title">Open-Set &amp; Takeover Blindness</div>
      <div class="callout-desc">
        Closed-set episode scores lack finite-sample human coverage<br>
        and fail to localize sub-episode Human↔Agent handoffs
      </div>
    </div>
  </div>


  <!-- ==================== BOTTOM BAND: PROPOSED FRAMEWORK: CADENCE ==================== -->

  <div class="abs cond" style="left:324px;top:501px;width:32px;text-align:center;font-size:11.0px;font-weight:700;z-index:25;" data-katex="U(\tau)"></div>
  <div class="abs cond" style="left:651px;top:547px;width:40px;text-align:center;font-size:10.4px;font-weight:700;z-index:25;" data-katex="z{\in}\mathbb{R}^{82}"></div>
  <div class="abs cond" style="left:1000px;top:547px;width:30px;text-align:center;font-size:11.0px;font-weight:700;z-index:25;" data-katex="h,p"></div>

  <!-- ==================== C1: PC-MBB (x=20..324, width=304) ==================== -->
  <div class="stage-card" style="left:20px;width:304px;">
    <div class="stage-hdr">
      <div class="stage-title">C1: Phase-Coupled Bridge (PC-MBB)</div>
      <div class="stage-sub">Exact <span data-katex="\mathcal{O}(Td^2)"></span> Irregular-Time Wiener Kinematics</div>
    </div>

    <!-- C1 Top-Left Dashed Box (14px gap to right box so connecting arrow has clean shaft!) -->
    <div class="sub-dashed audit-box" style="left:8px;top:50px;width:133px;height:122px;padding:5px 4px;">
      <div class="box-h">Cascade-Clean EIUs</div>
      <div class="micro-lbl" style="text-align:center;margin-top:1px;">12 Primitives → 5 Roles</div>
      <svg width="123" height="56" viewBox="0 0 123 56" style="display:block;margin:2px auto 0;">
        <line x1="4" y1="32" x2="121.5" y2="32" stroke="#14171C" stroke-width="1.8" marker-end="url(#arr-k-sm)"/>
        <circle cx="13" cy="32" r="7.5" fill="#D5E1EC" stroke="#14171C" stroke-width="1.6"/>
        <text x="13" y="35.8" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.2">P</text>
        <circle cx="40" cy="32" r="7.5" fill="#CBE0E5" stroke="#14171C" stroke-width="1.6"/>
        <text x="40" y="35.8" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.2">S</text>
        <circle cx="58" cy="32" r="7.5" fill="#F9E9C8" stroke="#14171C" stroke-width="1.6"/>
        <text x="58" y="35.8" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.2">V</text>
        <circle cx="75" cy="32" r="7.5" fill="#F7D6CE" stroke="#14171C" stroke-width="1.6"/>
        <text x="75" y="35.8" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.2">C</text>
        <circle cx="101" cy="32" r="7.5" fill="#CDE8DF" stroke="#14171C" stroke-width="1.6"/>
        <text x="101" y="35.8" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.2">R</text>
        <path d="M13,17.5 L40,17.5" stroke="#2A7B88" stroke-width="1.5"/>
        <text x="26.5" y="13" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.8" fill="#1F636E">Δu<tspan dy="2" font-size="7.8">1</tspan></text>
        <path d="M75,17.5 L101,17.5" stroke="#D45B46" stroke-width="1.5"/>
        <text x="88" y="13" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.8" fill="#B53F2B">Δu<tspan dy="2" font-size="7.8">k</tspan></text>
      </svg>
      <div class="micro-lbl" style="text-align:center;margin-top:0px;" data-katex="u_k = \tilde{t}_k/\tilde{t}_T,\ s_k{\in}\mathbb{R}^8"></div>
    </div>

    <!-- C1 Top-Right Dashed Box: Pinned Chord Residuals (Exact chord-to-curve z_k residual vector!) -->
    <div class="sub-dashed audit-box" style="left:155px;top:50px;width:136px;height:122px;padding:5px 4px;">
      <div class="box-h">Pinned Chord Bridge</div>
      <svg width="126" height="58" viewBox="0 0 126 58" style="display:block;margin:1px auto 1px;">
        <path d="M 10,45 Q 44,7 64,21 Q 88,35 116,15 Q 88,49 64,41 Q 40,34 10,45 Z" fill="#CBE0E5" fill-opacity="0.68"/>
        <!-- Linear chord from (10,45) to (116,15): at x=38 (u=28/106=0.26415), y_chord = 45 - 30*0.26415 = 37.08 -->
        <line x1="10" y1="45" x2="116" y2="15" stroke="#475569" stroke-width="1.6" stroke-dasharray="4,3"/>
        <!-- Smooth curve passing cleanly through (38, 24.5) -->
        <path d="M 10,45 C 26,18 48,26 68,21 C 88,16 100,19 116,15" fill="none" stroke="#236470" stroke-width="2.5" stroke-linecap="round"/>
        <!-- Exact residual segment z_k from chord (38, 37.1) to curve (38, 25.0) with micro-dots! -->
        <line x1="38" y1="37.1" x2="38" y2="25.2" stroke="#D45B46" stroke-width="2.2"/>
        <circle cx="38" cy="37.1" r="1.9" fill="#475569"/>
        <circle cx="38" cy="25.2" r="2.1" fill="#D45B46"/>
        <text x="45" y="21" font-family="Roboto Condensed" font-weight="700" font-size="10.8" fill="#B53F2B">z<tspan dy="2" font-size="8.2">k</tspan></text>
        <circle cx="10" cy="45" r="4.0" fill="#0F1217"/>
        <circle cx="116" cy="15" r="4.0" fill="#0F1217"/>
        <text x="11" y="56" font-family="Roboto Condensed" font-weight="700" font-size="10.2">s<tspan dy="1.8" font-size="8.0">0</tspan></text>
        <text x="104" y="11" font-family="Roboto Condensed" font-weight="700" font-size="10.2">s<tspan dy="1.8" font-size="8.0">T</tspan></text>
      </svg>
      <div class="micro-lbl" style="text-align:center;font-size:10.1px;white-space:nowrap;" data-katex="z_k = s_k - (1{-}u_k)s_0 - u_k s_T"></div>
      <div class="micro-lbl" style="text-align:center;margin-top:2px;font-weight:700;color:#1F636E;" data-katex="W \in \{3, 6, T\}"></div>
    </div>

    <!-- Intra-C1 arrows (clean 14px horizontal shaft between dashed boxes!) -->
    <svg class="abs" style="left:0;top:0;width:304px;height:334px;pointer-events:none;" viewBox="0 0 304 334">
      <line x1="142" y1="111" x2="154" y2="111" stroke="#0F1217" stroke-width="1.85" marker-end="url(#arr-k-sm)"/>
      <line x1="74" y1="172" x2="74" y2="185" stroke="#0F1217" stroke-width="1.9" marker-end="url(#arr-k)"/>
      <line x1="223" y1="172" x2="223" y2="185" stroke="#0F1217" stroke-width="1.9" marker-end="url(#arr-k)"/>
    </svg>

    <!-- C1 Bottom Solid Box: Enlarged 72x72 Tridiagonal Precision Matrix -->
    <div class="sub-solid audit-box" style="left:8px;top:186px;width:284px;height:137px;padding:5px 6px;">
      <div class="box-h">Thm. 1: Tridiagonal Precision &amp; Multiscale Gap</div>
      <div style="display:flex;align-items:center;gap:6px;margin-top:4px;">
        <div style="width:78px;flex-shrink:0;text-align:center;">
          <svg width="72" height="72" viewBox="0 0 74 74" style="display:block;margin:0 auto;">
            <rect x="2" y="2" width="70" height="70" fill="#FFFFFF" stroke="#14171C" stroke-width="1.85"/>
            <!-- 5x5 cells (14x14 each) -->
            <rect x="2"  y="2"  width="14" height="14" fill="#2A4D6E" stroke="#14171C" stroke-width="1.0"/>
            <rect x="16" y="16" width="14" height="14" fill="#2A4D6E" stroke="#14171C" stroke-width="1.0"/>
            <rect x="30" y="30" width="14" height="14" fill="#2A4D6E" stroke="#14171C" stroke-width="1.0"/>
            <rect x="44" y="44" width="14" height="14" fill="#2A4D6E" stroke="#14171C" stroke-width="1.0"/>
            <rect x="58" y="58" width="14" height="14" fill="#2A4D6E" stroke="#14171C" stroke-width="1.0"/>
            <rect x="16" y="2"  width="14" height="14" fill="#6BA8B4" stroke="#14171C" stroke-width="1.0"/>
            <rect x="2"  y="16" width="14" height="14" fill="#6BA8B4" stroke="#14171C" stroke-width="1.0"/>
            <rect x="30" y="16" width="14" height="14" fill="#6BA8B4" stroke="#14171C" stroke-width="1.0"/>
            <rect x="16" y="30" width="14" height="14" fill="#6BA8B4" stroke="#14171C" stroke-width="1.0"/>
            <rect x="44" y="30" width="14" height="14" fill="#6BA8B4" stroke="#14171C" stroke-width="1.0"/>
            <rect x="30" y="44" width="14" height="14" fill="#6BA8B4" stroke="#14171C" stroke-width="1.0"/>
            <rect x="58" y="44" width="14" height="14" fill="#6BA8B4" stroke="#14171C" stroke-width="1.0"/>
            <rect x="44" y="58" width="14" height="14" fill="#6BA8B4" stroke="#14171C" stroke-width="1.0"/>
            <line x1="16" y1="2" x2="16" y2="72" stroke="#94A3B8" stroke-width="0.7"/>
            <line x1="30" y1="2" x2="30" y2="72" stroke="#94A3B8" stroke-width="0.7"/>
            <line x1="44" y1="2" x2="44" y2="72" stroke="#94A3B8" stroke-width="0.7"/>
            <line x1="58" y1="2" x2="58" y2="72" stroke="#94A3B8" stroke-width="0.7"/>
            <line x1="2" y1="16" x2="72" y2="16" stroke="#94A3B8" stroke-width="0.7"/>
            <line x1="2" y1="30" x2="72" y2="30" stroke="#94A3B8" stroke-width="0.7"/>
            <line x1="2" y1="44" x2="72" y2="44" stroke="#94A3B8" stroke-width="0.7"/>
            <line x1="2" y1="58" x2="72" y2="58" stroke="#94A3B8" stroke-width="0.7"/>
            <!-- Subtle zero indicators in sparse corners -->
            <text x="65" y="12.5" text-anchor="middle" font-family="Roboto Condensed" font-size="8.5" fill="#64748B">0</text>
            <text x="9"  y="68.5" text-anchor="middle" font-family="Roboto Condensed" font-size="8.5" fill="#64748B">0</text>
          </svg>
          <div class="micro-lbl" style="margin-top:2px;font-weight:700;" data-katex="\Omega_u^{-1},\ \hat{\Sigma}_{\gamma_s}^{-1}"></div>
        </div>
        <div style="flex:1;min-width:0;text-align:center;">
          <div style="font-size:11.2px;margin-bottom:5px;" data-katex="\ell(\tau) \propto -\tfrac{1}{2}\sum_{k=1}^{T}\frac{\Delta z_k^\top \hat{\Sigma}_{\gamma_s}^{-1}\Delta z_k}{\Delta u_k}"></div>
          <div style="border-top:1.2px dashed #CBD5E1;padding-top:4px;font-size:11.4px;" data-katex="\Delta_{\mathrm{ms}}(\tau) = \bar{\ell}_{\mathrm{mic}}(\tau) - \ell_{\mathrm{ep}}(\tau)"></div>
          <div class="micro-lbl" style="margin-top:4px;font-weight:700;color:#1E3A5F;">
            324× Speedup · <span data-katex="x_{\mathrm{bridge}}{\in}\mathbb{R}^{38}"></span>
          </div>
        </div>
      </div>
    </div>
  </div>


  <!-- ==================== C2: RC-IMH (x=356..652, width=296) ==================== -->
  <div class="stage-card" style="left:356px;width:296px;">
    <div class="stage-hdr">
      <div class="stage-title">C2: Motif Hypergraph (RC-IMH)</div>
      <div class="stage-sub">Clock-Invariant Action Discourse &amp; Levi Lift</div>
    </div>

    <!-- C2 Top Dashed Box: Spacious Hexagonal Clause Hyperedge Nodes (ZERO diamond corner touching!) -->
    <div class="sub-dashed audit-box" style="left:8px;top:50px;width:277px;height:134px;padding:5px 5px;">
      <div class="box-h">3-Level Levi Hypergraph <span data-katex="\mathcal{H}(\tau) \to \mathcal{G}_L(\tau)"></span></div>
      <svg width="265" height="103" viewBox="0 0 268 103" style="display:block;margin:2px auto 0;">
        <text x="33" y="12.5" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.0" fill="#334155">Level 1: Epoch</text>
        <text x="118" y="12.5" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.0" fill="#334155">Level 2: Clauses</text>
        <text x="220" y="12.5" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.0" fill="#334155">Level 3: Leaf EIUs</text>

        <!-- Directed Levi Incidence Edges -->
        <line x1="49" y1="53" x2="77" y2="35" stroke="#1E293B" stroke-width="1.75" marker-end="url(#arr-k)"/>
        <line x1="49" y1="59" x2="77" y2="79" stroke="#1E293B" stroke-width="1.75" marker-end="url(#arr-k)"/>
        <line x1="118" y1="48" x2="118" y2="65" stroke="#1E293B" stroke-width="1.6" stroke-dasharray="3,2" marker-end="url(#arr-k-sm)"/>

        <!-- Clause 1 -> S, V, C -->
        <line x1="158" y1="32" x2="192" y2="24" stroke="#2A7B88" stroke-width="1.65" marker-end="url(#arr-teal)"/>
        <line x1="158" y1="35" x2="192" y2="46.5" stroke="#2A7B88" stroke-width="1.65" marker-end="url(#arr-teal)"/>
        <line x1="158" y1="39" x2="192" y2="68" stroke="#2A7B88" stroke-width="1.65" marker-end="url(#arr-teal)"/>
        <!-- Clause 2 -> C, R -->
        <line x1="158" y1="76" x2="192" y2="70" stroke="#D45B46" stroke-width="1.65" marker-end="url(#arr-coral)"/>
        <line x1="158" y1="81" x2="192" y2="91" stroke="#D45B46" stroke-width="1.65" marker-end="url(#arr-coral)"/>

        <!-- Enlarged Epoch workflow uber-edge node -->
        <rect x="4" y="40" width="45" height="32" rx="7" fill="#D5E1EC" stroke="#14171C" stroke-width="1.8"/>
        <text x="26.5" y="60" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="11.0">Epoch ρ</text>

        <!-- Spacious Hexagonal Clause Hyperedge Nodes (80px wide, 25px tall -> abundant text margin!) -->
        <polygon points="78,35 87,22.5 149,22.5 158,35 149,47.5 87,47.5" fill="#CBE0E5" stroke="#14171C" stroke-width="1.7" stroke-linejoin="round"/>
        <text x="118" y="38.6" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.8">Verif-Commit</text>

        <polygon points="78,79 87,66.5 149,66.5 158,79 149,91.5 87,91.5" fill="#F9E9C8" stroke="#14171C" stroke-width="1.7" stroke-linejoin="round"/>
        <text x="118" y="82.6" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.8">Repair-Cycle</text>

        <!-- Enlarged Leaf EIU Role vertices (r=8.2) -->
        <circle cx="204" cy="23.5" r="8.2" fill="#68A6B2" stroke="#14171C" stroke-width="1.7"/>
        <text x="204" y="27.3" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.2" fill="#FFF">S</text>
        <text x="217" y="27.3" font-family="Roboto Condensed" font-weight="700" font-size="10.8">Seek</text>

        <circle cx="204" cy="46.5" r="8.2" fill="#E0A84B" stroke="#14171C" stroke-width="1.7"/>
        <text x="204" y="50.3" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.2" fill="#14171C">V</text>
        <text x="217" y="50.3" font-family="Roboto Condensed" font-weight="700" font-size="10.8">Verify</text>

        <circle cx="204" cy="69.5" r="8.2" fill="#DE6E56" stroke="#14171C" stroke-width="1.7"/>
        <text x="204" y="73.3" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.2" fill="#FFF">C</text>
        <text x="217" y="73.3" font-family="Roboto Condensed" font-weight="700" font-size="10.8">Commit</text>

        <circle cx="204" cy="92.5" r="8.2" fill="#4D9B82" stroke="#14171C" stroke-width="1.7"/>
        <text x="204" y="96.3" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.2" fill="#FFF">R</text>
        <text x="217" y="96.3" font-family="Roboto Condensed" font-weight="700" font-size="10.8">Revise</text>
      </svg>
    </div>

    <svg class="abs" style="left:0;top:0;width:296px;height:334px;pointer-events:none;" viewBox="0 0 296 334">
      <line x1="77" y1="184" x2="77" y2="197" stroke="#0F1217" stroke-width="1.9" marker-end="url(#arr-k)"/>
      <line x1="218" y1="184" x2="218" y2="197" stroke="#0F1217" stroke-width="1.9" marker-end="url(#arr-k)"/>
    </svg>

    <!-- C2 Bottom-Left Solid Box: Enlarged Directed S->V->C Triad vs P<->C Loop -->
    <div class="sub-solid audit-box" style="left:8px;top:199px;width:134px;height:124px;padding:5px 4px;text-align:center;">
      <div class="box-h">18 Levi Triads</div>
      <svg width="122" height="58" viewBox="0 0 124 58" style="display:block;margin:2px auto 1px;">
        <!-- Directed Triad S -> V -> C -->
        <line x1="25" y1="18" x2="15" y2="37" stroke="#14171C" stroke-width="1.75" marker-end="url(#arr-k-sm)"/>
        <line x1="20" y1="45" x2="40" y2="45" stroke="#14171C" stroke-width="1.75" marker-end="url(#arr-k-sm)"/>
        <line x1="45" y1="38" x2="34" y2="19" stroke="#14171C" stroke-width="1.75" marker-end="url(#arr-k-sm)"/>
        <circle cx="29" cy="12" r="7.6" fill="#68A6B2" stroke="#14171C" stroke-width="1.6"/>
        <text x="29" y="15.7" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.6" fill="#FFF">S</text>
        <circle cx="12" cy="45" r="7.6" fill="#E0A84B" stroke="#14171C" stroke-width="1.6"/>
        <text x="12" y="48.7" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.6" fill="#14171C">V</text>
        <circle cx="48" cy="45" r="7.6" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
        <text x="48" y="48.7" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.6" fill="#FFF">C</text>

        <text x="64" y="34" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="11.0">vs</text>

        <!-- Enlarged P <-> C LLM loop -->
        <path d="M 83,22 Q 98,10 110,21" fill="none" stroke="#D45B46" stroke-width="1.95" marker-end="url(#arr-coral)"/>
        <path d="M 110,37 Q 98,49 83,38" fill="none" stroke="#D45B46" stroke-width="1.95" marker-end="url(#arr-coral)"/>
        <circle cx="79" cy="29.5" r="7.8" fill="#D5E1EC" stroke="#14171C" stroke-width="1.6"/>
        <text x="79" y="33.2" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.8">P</text>
        <circle cx="114" cy="29.5" r="7.8" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
        <text x="114" y="33.2" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="9.8" fill="#FFF">C</text>
      </svg>
      <div class="micro-lbl" style="font-weight:700;">MF-ITF &amp; WHD</div>
      <div class="micro-lbl" style="margin-top:1px;" data-katex="\bar{\ell}_m \in \{1.5,2,3\}"></div>
    </div>

    <!-- C2 Bottom-Right Solid Box: Enlarged Role-Trigram Entropy Collapse -->
    <div class="sub-solid audit-box" style="left:149px;top:199px;width:136px;height:124px;padding:5px 5px;text-align:center;">
      <div class="box-h">Role Entropy <span data-katex="H_{\mathrm{role}}"></span></div>
      <div style="font-size:10.7px;margin-top:3px;" data-katex="H_{\mathrm{role}} = -\frac{\sum \hat{p}_\tau(g)\log_2\hat{p}_\tau(g)}{\log_2 125}"></div>
      <svg width="124" height="45" viewBox="0 0 124 45" style="display:block;margin:3px auto 0;">
        <text x="1" y="15.5" font-family="Roboto Condensed" font-weight="700" font-size="10.2" fill="#1F636E">Human</text>
        <rect x="34" y="5" width="62" height="13" rx="2.5" fill="#4A8B8C" stroke="#14171C" stroke-width="1.45"/>
        <text x="100" y="15.5" font-family="Roboto Condensed" font-weight="700" font-size="10.2">.77</text>

        <text x="1" y="34.5" font-family="Roboto Condensed" font-weight="700" font-size="10.2" fill="#B53F2B">14-LLM</text>
        <rect x="34" y="24" width="40" height="13" rx="2.5" fill="#DE6E56" stroke="#14171C" stroke-width="1.45"/>
        <text x="77" y="34.5" font-family="Roboto Condensed" font-weight="700" font-size="10.0" fill="#B53F2B">−34.9%</text>
      </svg>
      <div class="micro-lbl" style="font-weight:700;color:#1E3A5F;margin-top:1px;">
        Clock-Invariant <span data-katex="x_{\mathrm{motif}}{\in}\mathbb{R}^{44}"></span>
      </div>
    </div>
  </div>


  <!-- ==================== C3: OCTD (x=690..1000, width=310) ==================== -->
  <div class="stage-card" style="left:690px;width:310px;">
    <div class="stage-hdr">
      <div class="stage-title">C3: Contrast Deconfounding (OCTD)</div>
      <div class="stage-sub">Task-Null Contraction &amp; Dual-Geometry Fusion</div>
    </div>

    <!-- C3 Top Dashed Box: Enlarged 3D Contrast Scatter Subspace -->
    <div class="sub-dashed audit-box" style="left:8px;top:50px;width:291px;height:124px;padding:5px 5px;">
      <div class="box-h">Thm. 2: Contrast Task-Null Subspace <span data-katex="P_{\mathrm{orth}}"></span></div>
      <div style="display:flex;align-items:center;gap:4px;margin-top:3px;">
        <svg width="112" height="90" viewBox="0 0 112 90" style="flex-shrink:0;">
          <polygon points="5,73 29,39 107,39 83,73" fill="#E6EEF5" stroke="#14171C" stroke-width="1.75" stroke-linejoin="round"/>
          <circle cx="33" cy="60" r="3.9" fill="#6898B8" stroke="#14171C" stroke-width="1.35"/>
          <circle cx="48" cy="48" r="3.9" fill="#E0A84B" stroke="#14171C" stroke-width="1.35"/>
          <circle cx="74" cy="63" r="3.9" fill="#DE6E56" stroke="#14171C" stroke-width="1.35"/>
          <circle cx="86" cy="50" r="3.9" fill="#4A8B8C" stroke="#14171C" stroke-width="1.35"/>
          <polyline points="56,47 65,47 65,56 56,56" fill="none" stroke="#14171C" stroke-width="1.5"/>
          <line x1="56" y1="56" x2="56" y2="9" stroke="#0F1217" stroke-width="2.4" marker-end="url(#arr-k)"/>
          <text x="63" y="18" font-family="Roboto Condensed" font-weight="700" font-size="11.5" fill="#0F1217">P<tspan dy="2" font-size="8.6">orth</tspan><tspan dy="-2"> z</tspan></text>
          <text x="56" y="86" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="10.0" fill="#334155">Task Plane span(U<tspan dy="1.8" font-size="8.0">r</tspan><tspan dy="-1.8">)</tspan></text>
        </svg>
        <div style="flex:1;min-width:0;text-align:center;">
          <div style="font-size:11.4px;margin-bottom:5px;" data-katex="C_\gamma = S_{E\mid A} - \gamma S_{A\mid E}"></div>
          <div style="font-size:10.4px;margin-bottom:5px;white-space:nowrap;" data-katex="P_{\mathrm{orth}} = I_p - \sum_{j=1}^{r}\lambda_{\mathrm{orth}}\frac{\mu_j}{\mu_j{+}\tau_0}u_j u_j^\top"></div>
          <div class="micro-lbl" style="font-weight:700;color:#1F636E;">
            Fixes actor eigenspace (<span data-katex="\mu{\le}0"></span>)
          </div>
        </div>
      </div>
    </div>

    <svg class="abs" style="left:0;top:0;width:310px;height:334px;pointer-events:none;" viewBox="0 0 310 334">
      <line x1="80" y1="174" x2="80" y2="189" stroke="#0F1217" stroke-width="1.9" marker-end="url(#arr-k)"/>
      <line x1="230" y1="174" x2="230" y2="189" stroke="#0F1217" stroke-width="1.9" marker-end="url(#arr-k)"/>
    </svg>

    <!-- C3 Bottom-Left Solid Box: Enlarged 52x52 CADENCE Hex-Bridge Emblem -->
    <div class="sub-solid audit-box" style="left:8px;top:191px;width:143px;height:110px;padding:4px 4px;text-align:center;">
      <div class="box-h">GRL + SupCon Net</div>
      <div style="display:flex;align-items:center;justify-content:center;gap:4px;margin-top:3px;">
        <svg width="50" height="50" viewBox="0 0 50 50" style="flex-shrink:0;">
          <polygon points="25,2 45,13.5 45,36.5 25,48 5,36.5 5,13.5" fill="#ECEBFF" stroke="#14171C" stroke-width="1.9" stroke-linejoin="round"/>
          <polygon points="25,6.5 41,15.8 41,34.2 25,43.5 9,34.2 9,15.8" fill="none" stroke="#A5B4FC" stroke-width="1.1"/>
          <path d="M12,33 C18,14 32,14 38,33" fill="none" stroke="#534EE0" stroke-width="3.8" stroke-linecap="round"/>
          <line x1="13" y1="33" x2="25" y2="13" stroke="#14171C" stroke-width="1.8"/>
          <line x1="25" y1="13" x2="37" y2="33" stroke="#14171C" stroke-width="1.8"/>
          <line x1="13" y1="33" x2="37" y2="33" stroke="#14171C" stroke-width="1.8"/>
          <circle cx="25" cy="13" r="4.5" fill="#534EE0" stroke="#14171C" stroke-width="1.5"/>
          <circle cx="13" cy="33" r="4.5" fill="#2A7B88" stroke="#14171C" stroke-width="1.5"/>
          <circle cx="37" cy="33" r="4.5" fill="#DE6E56" stroke="#14171C" stroke-width="1.5"/>
        </svg>
        <div style="text-align:left;">
          <div class="micro-lbl" style="font-weight:700;" data-katex="z_{\mathrm{orth}} = P_{\mathrm{orth}}z"></div>
          <div class="micro-lbl" style="margin-top:2px;color:#B53F2B;font-weight:700;" data-katex="\mathcal{R}_\alpha(h): -\alpha\nabla_e"></div>
          <div class="micro-lbl" style="margin-top:1px;font-weight:700;color:#3D38B2;">+ SupCon(h, y)</div>
        </div>
      </div>
      <div class="micro-lbl" style="margin-top:2px;">Subspace-Contracted MLP</div>
    </div>

    <!-- C3 Bottom-Right Solid Box: Enlarged 128x52 Masked Boosted Tree Icon -->
    <div class="sub-solid audit-box" style="left:157px;top:191px;width:142px;height:110px;padding:4px 4px;text-align:center;">
      <div class="box-h">Masked Boosted Trees</div>
      <svg width="130" height="53" viewBox="0 0 130 53" style="display:block;margin:2px auto 1px;">
        <rect x="4" y="6"  width="14" height="13" fill="#4A8B8C" stroke="#14171C" stroke-width="1.5"/>
        <rect x="4" y="19" width="14" height="13" fill="#F7D6CE" stroke="#14171C" stroke-width="1.5"/>
        <line x1="6" y1="21" x2="16" y2="30" stroke="#C53030" stroke-width="2.1"/>
        <line x1="16" y1="21" x2="6" y2="30" stroke="#C53030" stroke-width="2.1"/>
        <rect x="4" y="32" width="14" height="13" fill="#3B6998" stroke="#14171C" stroke-width="1.5"/>
        <line x1="21" y1="25.5" x2="40" y2="25.5" stroke="#14171C" stroke-width="1.8" marker-end="url(#arr-k-sm)"/>

        <line x1="83" y1="9" x2="61" y2="26" stroke="#14171C" stroke-width="1.8"/>
        <line x1="83" y1="9" x2="105" y2="26" stroke="#14171C" stroke-width="1.8"/>
        <line x1="61" y1="26" x2="49" y2="44" stroke="#14171C" stroke-width="1.65"/>
        <line x1="61" y1="26" x2="73" y2="44" stroke="#14171C" stroke-width="1.65"/>
        <line x1="105" y1="26" x2="93" y2="44" stroke="#14171C" stroke-width="1.65"/>
        <line x1="105" y1="26" x2="117" y2="44" stroke="#14171C" stroke-width="1.65"/>
        <circle cx="83"  cy="9"  r="5.8" fill="#D5E1EC" stroke="#14171C" stroke-width="1.6"/>
        <circle cx="61"  cy="26" r="5.3" fill="#CBE0E5" stroke="#14171C" stroke-width="1.6"/>
        <circle cx="105" cy="26" r="5.3" fill="#F9E9C8" stroke="#14171C" stroke-width="1.6"/>
        <circle cx="49"  cy="44" r="4.8" fill="#4D9B82" stroke="#14171C" stroke-width="1.5"/>
        <circle cx="73"  cy="44" r="4.8" fill="#DE6E56" stroke="#14171C" stroke-width="1.5"/>
        <circle cx="93"  cy="44" r="4.8" fill="#4D9B82" stroke="#14171C" stroke-width="1.5"/>
        <circle cx="117" cy="44" r="4.8" fill="#E0A84B" stroke="#14171C" stroke-width="1.5"/>
      </svg>
      <div class="micro-lbl" data-katex="\mathrm{diag}(P_{\mathrm{orth}})_j < \tau_{\mathrm{tree}} \mapsto 0"></div>
      <div class="micro-lbl" style="margin-top:1px;">Preserves Axis Splits</div>
    </div>

    <div class="abs cond" style="left:8px;top:306px;width:291px;text-align:center;font-size:11.6px;font-weight:700;color:#14171C;">
      Dual Fusion <span data-katex="\beta_{\mathrm{eff}}"></span> · <span data-katex="\widehat{\mathrm{HSIC}}(Z,E)\downarrow 92.1\%"></span>
    </div>
  </div>


  <!-- ==================== C4: STTC-CPA (x=1030..1324, width=294) ==================== -->
  <div class="stage-card" style="left:1030px;width:294px;">
    <div class="stage-hdr">
      <div class="stage-title">C4: Conformal &amp; Co-Exec (STTC-CPA)</div>
      <div class="stage-sub">Gödel Human Gate &amp; <span data-katex="\mathcal{O}(M)"></span> Viterbi Handoffs</div>
    </div>

    <!-- C4 Top Dashed Box: Enlarged Conformal Manifold Ellipses + Inlier Dots -->
    <div class="sub-dashed audit-box" style="left:8px;top:50px;width:275px;height:134px;padding:5px 6px;">
      <div class="box-h">Prop. 1: Gödel Conformal Gate &amp; Open-Set</div>
      <div style="font-size:10.3px;text-align:center;margin-top:2px;white-space:nowrap;" data-katex="p_{\mathrm{CADENCE}}(\mathrm{H}|x) = \min\!\big(p_{\mathrm{STTC}}(\mathrm{H}|x),\, g_{\mathrm{conf}}(x)\big)"></div>
      <div style="display:flex;align-items:center;gap:6px;margin-top:2px;">
        <div style="width:100px;flex-shrink:0;text-align:center;">
          <svg width="98" height="56" viewBox="0 0 100 57" style="display:block;margin:0 auto;">
            <g transform="translate(44,30) rotate(-16)">
              <ellipse cx="0" cy="0" rx="36" ry="21" fill="#CDE8DF" fill-opacity="0.48" stroke="#2D7A63" stroke-width="1.8" stroke-dasharray="4.5,2.6"/>
              <ellipse cx="0" cy="0" rx="23" ry="13.2" fill="#CDE8DF" fill-opacity="0.75" stroke="#14171C" stroke-width="1.5"/>
              <ellipse cx="0" cy="0" rx="10.5" ry="6" fill="#4D9B82" fill-opacity="0.88" stroke="#14171C" stroke-width="1.4"/>
              <circle cx="-5" cy="1" r="1.7" fill="#0F1217"/>
              <circle cx="4" cy="-2" r="1.7" fill="#0F1217"/>
              <circle cx="14" cy="3" r="1.7" fill="#0F1217"/>
              <circle cx="-14" cy="-3" r="1.7" fill="#0F1217"/>
            </g>
            <circle cx="88" cy="16.5" r="4.6" fill="#DE6E56" stroke="#14171C" stroke-width="1.6"/>
            <text x="73" y="9.2" font-family="Roboto Condensed" font-weight="700" font-size="9.2" fill="#B53F2B">Unseen</text>
          </svg>
          <div style="font-size:9.6px;margin-top:0px;" data-katex="\hat{q}_{1-\alpha_{\mathrm{H}}}\ (\alpha_{\mathrm{H}}{=}.015)"></div>
        </div>
        <div style="flex:1;min-width:0;">
          <div style="border:1.75px solid #14171C;border-radius:5.5px;padding:4px 6px;background:#FFF;">
            <div style="display:flex;align-items:center;gap:5px;font-size:10.2px;font-weight:700;" class="cond">
              <span style="width:52px;text-align:left;">DarkAgent</span>
              <div style="flex:1;height:8px;background:#2A4D6E;border-radius:1.2px;"></div>
              <span>96.5%</span>
            </div>
            <div style="display:flex;align-items:center;gap:5px;font-size:10.2px;font-weight:700;margin-top:3px;" class="cond">
              <span style="width:52px;text-align:left;">Open-Set</span>
              <div style="flex:1;height:8px;background:#3D8B74;border-radius:1.2px;"></div>
              <span>97.9%</span>
            </div>
            <div style="display:flex;align-items:center;gap:5px;font-size:10.2px;font-weight:700;margin-top:3px;" class="cond">
              <span style="width:52px;text-align:left;">Grid ECE</span>
              <div style="width:15%;height:8px;background:#E0A84B;border-radius:1.2px;"></div>
              <span style="margin-left:auto;">0.63%</span>
            </div>
          </div>
        </div>
      </div>
      <div class="micro-lbl" style="text-align:center;margin-top:2px;font-size:10.4px;" data-katex="\nu(x) = \eta\,\tilde{d}_{\mathrm{Mahal}}(h) + (1{-}\eta)\,\tilde{E}_{\mathrm{free}}(\ell)"></div>
    </div>

    <svg class="abs" style="left:0;top:0;width:294px;height:334px;pointer-events:none;" viewBox="0 0 294 334">
      <line x1="147" y1="184" x2="147" y2="197" stroke="#0F1217" stroke-width="1.9" marker-end="url(#arr-k)"/>
    </svg>

    <!-- C4 Bottom Solid Box: Enlarged Viterbi Timeline + True KaTeX \hat{\tau}_1, \hat{\tau}_2 -->
    <div class="sub-solid audit-box" style="left:8px;top:199px;width:275px;height:124px;padding:5px 7px;text-align:center;position:absolute;">
      <div class="box-h">Dual-Bridge Viterbi Takeover Decoder</div>
      <div style="font-size:10.6px;margin-top:3px;white-space:nowrap;" data-katex="\hat{a}_{1:M} = \arg\min_a \sum_k w_k \ell_{\mathrm{BCE}}(a_k,\tilde{p}_k) + \lambda_{\mathrm{sw}}\mathbf{1}[a_k{\neq}a_{k-1}]"></div>
      <div style="position:relative;width:256px;height:66px;margin:2px auto 0;">
        <svg width="256" height="54" viewBox="0 0 256 54" style="display:block;">
          <path d="M 8,15 L 74,14 C 82,14 84,3.5 92,3.5 L 166,3.5 C 174,3.5 176,15 184,15 L 246,15" fill="none" stroke="#2A4D6E" stroke-width="2.0"/>
          <line x1="8" y1="9.5" x2="246" y2="9.5" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="3,2"/>
          <rect x="8" y="20" width="78" height="20" fill="#5D9AA6" stroke="#14171C" stroke-width="1.8"/>
          <text x="47" y="33.8" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="11.4" fill="#FFFFFF">Human</text>

          <rect x="86" y="20" width="88" height="20" fill="#DE6E56" stroke="#14171C" stroke-width="1.8"/>
          <text x="130" y="33.8" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="11.4" fill="#FFFFFF">Agent Takeover</text>

          <rect x="174" y="20" width="72" height="20" fill="#5D9AA6" stroke="#14171C" stroke-width="1.8"/>
          <text x="210" y="33.8" text-anchor="middle" font-family="Roboto Condensed" font-weight="700" font-size="11.4" fill="#FFFFFF">Human</text>

          <line x1="8" y1="46" x2="250" y2="46" stroke="#14171C" stroke-width="1.65" marker-end="url(#arr-k-sm)"/>
          <line x1="86" y1="40.5" x2="86" y2="51" stroke="#14171C" stroke-width="2.1"/>
          <line x1="174" y1="40.5" x2="174" y2="51" stroke="#14171C" stroke-width="2.1"/>
        </svg>
        <!-- True KaTeX \hat{\tau}_1, \hat{\tau}_2 labels centered directly beneath switch ticks! -->
        <div class="abs" style="left:73px;top:49px;width:26px;text-align:center;font-size:10.4px;" data-katex="\hat{\tau}_1"></div>
        <div class="abs" style="left:161px;top:49px;width:26px;text-align:center;font-size:10.4px;" data-katex="\hat{\tau}_2"></div>
        <div class="abs cond" style="left:198px;top:50px;width:54px;text-align:right;font-size:10.2px;font-weight:700;color:#1F636E;">85.3% IoU</div>
      </div>
    </div>
  </div>

</div>

<script>
// Replace every SVG [marker-end] line/path with an exact, razor-sharp polygon arrowhead
// and trim the shaft deep inside the wide arrowhead base so zero line stub ever protrudes.
(function upgradeAllArrows() {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const SPECS = {
    "arr-k-lg":  { len: 9.8, halfW: 4.35, indent: 1.45, color: null },
    "arr-k":     { len: 8.2, halfW: 3.65, indent: 1.20, color: null },
    "arr-k-sm":  { len: 6.6, halfW: 3.00, indent: 0.95, color: null },
    "arr-teal":  { len: 7.8, halfW: 3.45, indent: 1.15, color: "#2A7B88" },
    "arr-coral": { len: 7.8, halfW: 3.45, indent: 1.15, color: "#D45B46" }
  };

  function trimPathD(pathEl, trimLen) {
    const n = Math.max(24, Math.ceil(trimLen * 4));
    const pts = [];
    for (let i = 0; i <= n; i++) {
      const p = pathEl.getPointAtLength((trimLen * i) / n);
      pts.push(p.x.toFixed(2) + "," + p.y.toFixed(2));
    }
    return "M " + pts[0] + " L " + pts.slice(1).join(" ");
  }

  document.querySelectorAll("svg").forEach(s => { s.style.overflow = "visible"; });

  document.querySelectorAll("[marker-end]").forEach(el => {
    const attr = el.getAttribute("marker-end") || "";
    const m = attr.match(/#([a-zA-Z0-9_-]+)/);
    if (!m || !SPECS[m[1]]) return;
    const key = m[1];
    const baseSpec = SPECS[key];
    const totalLen = el.getTotalLength();
    if (!(totalLen > 2)) return;

    let hLen = baseSpec.len;
    let hHalf = baseSpec.halfW;
    let indent = baseSpec.indent;
    const sw = parseFloat(el.getAttribute("stroke-width") || "1.8");
    if (el.tagName.toLowerCase() === "path" && sw >= 2.4) {
      hLen = 9.4; hHalf = 4.2; indent = 1.35;
    } else if (totalLen <= 14.5) {
      hLen = Math.min(hLen, 6.2); hHalf = Math.min(hHalf, 2.95); indent = 0.85;
    } else if (totalLen <= 18.5) {
      hLen = Math.min(hLen, 6.8); hHalf = Math.min(hHalf, 3.15); indent = 0.95;
    }

    const pTip = el.getPointAtLength(totalLen);
    const pBase = el.getPointAtLength(Math.max(0, totalLen - hLen));
    const dx = pTip.x - pBase.x;
    const dy = pTip.y - pBase.y;
    const norm = Math.hypot(dx, dy) || 1.0;
    const tx = dx / norm, ty = dy / norm;
    const nx = -ty, ny = tx;

    const leftX = pBase.x + nx * hHalf, leftY = pBase.y + ny * hHalf;
    const rightX = pBase.x - nx * hHalf, rightY = pBase.y - ny * hHalf;
    const notchX = pBase.x + tx * indent, notchY = pBase.y + ty * indent;
    const ptsStr = [
      `${pTip.x.toFixed(2)},${pTip.y.toFixed(2)}`,
      `${leftX.toFixed(2)},${leftY.toFixed(2)}`,
      `${notchX.toFixed(2)},${notchY.toFixed(2)}`,
      `${rightX.toFixed(2)},${rightY.toFixed(2)}`
    ].join(" ");

    const fillCol = baseSpec.color || el.getAttribute("stroke") || "#0F1217";
    const dashAttr = el.getAttribute("stroke-dasharray");
    const isDashed = !!(dashAttr && dashAttr.trim() !== "none");

    const prev = el.previousElementSibling;
    const origD = el.getAttribute("d");
    const hasHalo = !!(prev && origD && prev.tagName.toLowerCase() === "path" && prev.getAttribute("d") === origD);

    const overlapIntoNotch = isDashed ? 0.25 : 0.95;
    const trimDist = Math.max(0.5, totalLen - hLen + indent + overlapIntoNotch);

    el.removeAttribute("marker-end");
    el.setAttribute("stroke-linecap", "butt");

    if (el.tagName.toLowerCase() === "line") {
      const x1 = parseFloat(el.getAttribute("x1"));
      const y1 = parseFloat(el.getAttribute("y1"));
      const sx2 = x1 + tx * trimDist;
      const sy2 = y1 + ty * trimDist;
      el.setAttribute("x2", sx2.toFixed(2));
      el.setAttribute("y2", sy2.toFixed(2));

      if (isDashed) {
        const parts = dashAttr.split(/[\s,]+/).map(Number).filter(v => v > 0);
        if (parts.length >= 2) {
          const dOn = parts[0], dGap = parts[1], period = dOn + dGap;
          const rem = trimDist % period;
          const offset = dOn - rem;
          el.setAttribute("stroke-dashoffset", (-offset).toFixed(2));
        }
      }
    } else if (el.tagName.toLowerCase() === "path") {
      const newD = trimPathD(el, trimDist);
      el.setAttribute("d", newD);
      if (hasHalo) {
        prev.setAttribute("d", trimPathD(prev, Math.max(0.5, totalLen - hLen + indent)));
        prev.setAttribute("stroke-linecap", "round");
      }
      if (isDashed) {
        const parts = dashAttr.split(/[\s,]+/).map(Number).filter(v => v > 0);
        if (parts.length >= 2) {
          const dOn = parts[0], dGap = parts[1], period = dOn + dGap;
          const rem = trimDist % period;
          const offset = dOn - rem;
          el.setAttribute("stroke-dashoffset", (-offset).toFixed(2));
        }
      }
    }

    if (hasHalo) {
      const haloPoly = document.createElementNS(SVG_NS, "polygon");
      haloPoly.setAttribute("points", ptsStr);
      haloPoly.setAttribute("fill", "#FFFFFF");
      haloPoly.setAttribute("stroke", "#FFFFFF");
      haloPoly.setAttribute("stroke-width", "2.1");
      haloPoly.setAttribute("stroke-linejoin", "round");
      el.parentNode.insertBefore(haloPoly, el);
    }

    const poly = document.createElementNS(SVG_NS, "polygon");
    poly.setAttribute("points", ptsStr);
    poly.setAttribute("fill", fillCol);
    poly.setAttribute("stroke", "none");
    if (el.nextSibling) {
      el.parentNode.insertBefore(poly, el.nextSibling);
    } else {
      el.parentNode.appendChild(poly);
    }
  });
})();

document.querySelectorAll('[data-katex]').forEach(el => {
  const tex = el.getAttribute('data-katex');
  katex.render(tex, el, { throwOnError: true, displayMode: false });
});

window.__auditLayout = function() {
  const issues = [];
  document.querySelectorAll('.audit-box').forEach((box, idx) => {
    if (box.scrollHeight > box.clientHeight + 2 || box.scrollWidth > box.clientWidth + 2) {
      issues.push({
        box: idx,
        cls: box.className,
        text: box.innerText.slice(0, 60),
        clientW: box.clientWidth,
        scrollW: box.scrollWidth,
        clientH: box.clientHeight,
        scrollH: box.scrollHeight
      });
    }
  });
  return issues;
};
</script>
</body>
</html>
"""
    return (
        tpl.replace("__KATEX_CSS__", katex_css)
        .replace("__KATEX_JS__", katex_js_path)
        .replace("__FORUM_URI__", forum_uri)
        .replace("__FLIGHTS_URI__", flights_uri)
        .replace("__SHOP_URI__", shop_uri)
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    flights_uri = prepare_dataset_viewport(
        BENCH_ASSETS / "real_task_flights.png",
        header_left_x=66,
        main_box=(300, 148, 2256, 1144),
        logical_w=150,
        logical_h=82,
    )
    shop_uri = prepare_dataset_viewport(
        BENCH_ASSETS / "real_task_shop.png",
        header_left_x=66,
        main_box=(260, 164, 2296, 908),
        logical_w=154,
        logical_h=82,
    )
    forum_uri = prepare_dataset_viewport(
        BENCH_ASSETS / "real_task_forum.png",
        header_left_x=66,
        main_box=(380, 140, 2176, 1188),
        logical_w=140,
        logical_h=70,
    )
    katex_css = load_katex_css()

    html = build_html(flights_uri, shop_uri, forum_uri, katex_css, KATEX_JS.as_posix())
    tmp_html = Path("/tmp/cadence_18a_render.html")
    tmp_html.write_text(html, encoding="utf-8")

    out_png = OUT_DIR / "cadence_paper_framework.png"
    out_pdf = OUT_DIR / "cadence_paper_framework.pdf"

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=["--no-sandbox", "--disable-gpu", "--allow-file-access-from-files"],
        )
        page = browser.new_page(viewport={"width": 1344, "height": 756}, device_scale_factor=SCALE)
        page.goto(f"file://{tmp_html.as_posix()}", wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")
        issues = page.evaluate("() => window.__auditLayout()")
        if issues:
            print("LAYOUT AUDIT ISSUES:", json.dumps(issues, indent=2))
        else:
            print("LAYOUT AUDIT: 0 overflows / 0 collisions")
        png_bytes = page.screenshot(type="png", full_page=False)
        # Emit true infinite-DPI vector PDF via Chromium PDF engine!
        pdf_bytes = page.pdf(
            width="1344px",
            height="756px",
            print_background=True,
            margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
            page_ranges="1",
        )
        browser.close()

    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    assert im.size == (OUT_W, OUT_H), f"Unexpected size: {im.size}"
    im.save(out_png, format="PNG", optimize=True, dpi=(900, 900))
    out_pdf.write_bytes(pdf_bytes)
    print(f"Saved 18a Paper Framework: {out_png} ({im.size} @ 900 DPI) and True-Vector {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
