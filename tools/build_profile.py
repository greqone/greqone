"""Generates all self-contained animated SVG assets for the greqone GitHub profile.

Usage:
    python tools/build_profile.py --brand-dir <path-to-public-magicboar-brand-assets>

All outputs are pure self-contained SVGs (embedded WOFF2 fonts + alpha-matted rasters + SMIL
animations, zero JavaScript, zero external URLs) compatible with GitHub's camo <img> proxy.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
TILES = ASSETS / "tiles"
SMALL = TILES / "small"
TAGS = ASSETS / "tags"

# Spec-compliant SVG 1.1 SMIL cubic-bezier splines (all coordinates strictly in [0, 1])
E_SNAP = "0.12 0.92 0.20 1"      # Explosive MAPPA launch, dramatic hang
E_OUT = "0.16 0.84 0.30 1"       # Crisp cinematic deceleration
E_SMOOTH = "0.42 0 0.58 1"       # Organic Ghibli ebb and flow
E_IN = "0.55 0.05 0.85 0.25"     # Anticipatory acceleration
E_LIN = "0 0 1 1"                # Hold / constant velocity


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _fmt_t(t: float) -> str:
    if abs(t) < 1e-6:
        return "0"
    if abs(t - 1.0) < 1e-6:
        return "1"
    return f"{t:.4f}".rstrip("0").rstrip(".")


def anim_spline(
    attr: str,
    kf: list[tuple[float, str, str | None]],
    dur: float,
    begin: float = 0.0,
    repeat: str = "indefinite",
    fill: str | None = None,
) -> str:
    """Builds a mathematically verified SMIL <animate calcMode="spline"> tag from (t, val, spline_to_next) keyframes."""
    assert len(kf) >= 2 and abs(kf[0][0]) < 1e-6 and abs(kf[-1][0] - 1.0) < 1e-6
    vals = ";".join(v for _, v, _ in kf)
    kts = ";".join(_fmt_t(t) for t, _, _ in kf)
    splines = ";".join(s or E_SMOOTH for _, _, s in kf[:-1])
    b_attr = f' begin="{begin:.2f}s"' if begin else ""
    r_attr = f' repeatCount="{repeat}"' if repeat else ""
    f_attr = f' fill="{fill}"' if fill else ""
    return (
        f'<animate attributeName="{attr}" values="{vals}" keyTimes="{kts}" '
        f'calcMode="spline" keySplines="{splines}" dur="{dur:.2f}s"{b_attr}{r_attr}{f_attr}/>'
    )


def anim_transform_spline(
    ttype: str,
    kf: list[tuple[float, str, str | None]],
    dur: float,
    begin: float = 0.0,
    repeat: str = "indefinite",
    additive: str | None = None,
    fill: str | None = None,
) -> str:
    """Builds a verified SMIL <animateTransform calcMode="spline"> tag."""
    assert len(kf) >= 2 and abs(kf[0][0]) < 1e-6 and abs(kf[-1][0] - 1.0) < 1e-6
    vals = ";".join(v for _, v, _ in kf)
    kts = ";".join(_fmt_t(t) for t, _, _ in kf)
    splines = ";".join(s or E_SMOOTH for _, _, s in kf[:-1])
    b_attr = f' begin="{begin:.2f}s"' if begin else ""
    r_attr = f' repeatCount="{repeat}"' if repeat else ""
    a_attr = f' additive="{additive}"' if additive else ""
    f_attr = f' fill="{fill}"' if fill else ""
    return (
        f'<animateTransform attributeName="transform" type="{ttype}" values="{vals}" keyTimes="{kts}" '
        f'calcMode="spline" keySplines="{splines}" dur="{dur:.2f}s"{b_attr}{r_attr}{a_attr}{f_attr}/>'
    )


def validate_smil_tree(root: ET.Element, label: str) -> None:
    """Audits every SMIL animation node so malformed keyTimes/keySplines can never silently freeze."""
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in ("animate", "animateTransform", "animateMotion"):
            continue
        kt_raw = el.attrib.get("keyTimes")
        ks_raw = el.attrib.get("keySplines")
        val_raw = el.attrib.get("values")
        kp_raw = el.attrib.get("keyPoints")
        calc = el.attrib.get("calcMode", "linear")
        if kt_raw:
            kts = [float(x.strip()) for x in kt_raw.split(";")]
            if abs(kts[0]) > 1e-5 or abs(kts[-1] - 1.0) > 1e-5:
                raise ValueError(f"{label}: keyTimes must start at 0 and end at 1: {kt_raw}")
            if any(kts[i] >= kts[i + 1] for i in range(len(kts) - 1)):
                raise ValueError(f"{label}: keyTimes must be strictly increasing: {kt_raw}")
            if val_raw and len(val_raw.split(";")) != len(kts):
                raise ValueError(f"{label}: values/keyTimes length mismatch: {val_raw} vs {kt_raw}")
            if kp_raw and len(kp_raw.split(";")) != len(kts):
                raise ValueError(f"{label}: keyPoints/keyTimes length mismatch: {kp_raw} vs {kt_raw}")
            if calc == "spline":
                if not ks_raw:
                    raise ValueError(f"{label}: spline missing keySplines")
                ks_parts = [s.strip() for s in ks_raw.split(";")]
                if len(ks_parts) != len(kts) - 1:
                    raise ValueError(f"{label}: keySplines count {len(ks_parts)} != {len(kts) - 1}")
                for part in ks_parts:
                    nums = [float(n) for n in part.replace(",", " ").split()]
                    if len(nums) != 4 or any(n < 0.0 or n > 1.0 for n in nums):
                        raise ValueError(f"{label}: out-of-spec keySpline tuple '{part}'")


def perimeter_comet(w: int, h: int, rx: float, color: str, dur: float = 8.0, dash_len: int = 125, opacity: float = 0.70) -> str:
    """Luxury razor-thin specular energy comet racing continuously around a card's rounded border."""
    x0, y0 = 1.0, 1.0
    x1, y1 = w - 1.0, h - 1.0
    r = max(2.0, rx - 1.0)
    d = (
        f"M{x0 + r:.1f},{y0:.1f} H{x1 - r:.1f} "
        f"A{r:.1f},{r:.1f} 0 0 1 {x1:.1f},{y0 + r:.1f} V{y1 - r:.1f} "
        f"A{r:.1f},{r:.1f} 0 0 1 {x1 - r:.1f},{y1:.1f} H{x0 + r:.1f} "
        f"A{r:.1f},{r:.1f} 0 0 1 {x0:.1f},{y1 - r:.1f} V{y0 + r:.1f} "
        f"A{r:.1f},{r:.1f} 0 0 1 {x0 + r:.1f},{y0:.1f} Z"
    )
    return (
        f'<path d="{d}" pathLength="1000" fill="none" stroke="{color}" stroke-width="2.0" '
        f'stroke-linecap="round" stroke-opacity="{opacity:.2f}" stroke-dasharray="{dash_len} {1000 - dash_len}">'
        f'<animate attributeName="stroke-dashoffset" values="1000;0" dur="{dur:.2f}s" repeatCount="indefinite"/>'
        f"</path>"
    )


def ghibli_embers(
    coords: list[tuple[float, float, float, float, str, float, float]],
    glow_filter: str = "softGlow",
) -> str:
    """Depth-layered Studio Ghibli rising ember motes drifting on curved organic S-wave paths."""
    els = []
    for x, y_start, rise, sway, col, rad, dur in coords:
        y_mid = y_start - rise * 0.5
        y_end = y_start - rise
        d = (
            f"M{x:.1f},{y_start:.1f} "
            f"C{x + sway:.1f},{y_start - rise * 0.30:.1f} "
            f"{x - sway:.1f},{y_mid - rise * 0.18:.1f} "
            f"{x + sway * 0.45:.1f},{y_end:.1f}"
        )
        beg = (x * 0.037 + y_start * 0.019) % dur
        op_anim = anim_spline(
            "opacity",
            [(0.0, "0", E_OUT), (0.18, "0.92", E_SMOOTH), (0.65, "0.74", E_SMOOTH), (0.88, "0.24", E_IN), (1.0, "0", None)],
            dur=dur,
            begin=-beg,
        )
        r_anim = anim_spline(
            "r",
            [(0.0, f"{rad*0.5:.1f}", E_OUT), (0.35, f"{rad*1.2:.1f}", E_SMOOTH), (0.75, f"{rad*0.85:.1f}", E_SMOOTH), (1.0, f"{rad*0.35:.1f}", None)],
            dur=dur,
            begin=-beg,
        )
        els.append(
            f'<g opacity="0">'
            f'<animateMotion path="{d}" dur="{dur:.2f}s" begin="{-beg:.2f}s" repeatCount="indefinite"/>'
            f"{op_anim}"
            f'<circle r="{rad*2.1:.1f}" fill="{col}" opacity="0.38" filter="url(#{glow_filter})"/>'
            f'<circle r="{rad:.1f}" fill="#fff8e6">{r_anim}</circle>'
            f"</g>"
        )
    return "".join(els)


def star4_points(cx: float, cy: float, r_long: float, r_short: float) -> str:
    """Razor-crisp 4-point optical star glint."""
    pts = [
        (cx, cy - r_long),
        (cx + r_short, cy - r_short),
        (cx + r_long, cy),
        (cx + r_short, cy + r_short),
        (cx, cy + r_long),
        (cx - r_short, cy + r_short),
        (cx - r_long, cy),
        (cx - r_short, cy - r_short),
    ]
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def comet_on_path(path_d: str, color: str, loop: float, t_start: float, t_end: float, width: float = 3.2, dash: int = 24) -> str:
    """Glowing comet streak + crisp white hot leading spark traveling smoothly along any SVG path."""
    t_fade = min(0.99, t_end + 0.03)
    t_in = min(t_end - 0.015, t_start + 0.025)
    return (
        f'<path d="{path_d}" pathLength="100" fill="none" stroke="{color}" stroke-width="{width:.1f}" stroke-linecap="round" '
        f'stroke-dasharray="{dash} 100" opacity="0" filter="url(#pGlow)">'
        f'{anim_spline("stroke-dashoffset", [(0.0, "100", E_LIN), (t_start, "100", E_SNAP), (t_end, f"{-dash}", E_LIN), (1.0, f"{-dash}", None)], dur=loop)}'
        f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t_start, "0", E_OUT), (t_in, "0.95", E_SMOOTH), (t_end, "0.85", E_OUT), (t_fade, "0", E_LIN), (1.0, "0", None)], dur=loop)}'
        f"</path>"
        f'<path d="{path_d}" pathLength="100" fill="none" stroke="#ffffff" stroke-width="{max(1.6, width * 0.52):.1f}" stroke-linecap="round" '
        f'stroke-dasharray="{max(8, dash // 2)} 100" opacity="0">'
        f'{anim_spline("stroke-dashoffset", [(0.0, "100", E_LIN), (t_start, "100", E_SNAP), (t_end, f"{-dash}", E_LIN), (1.0, f"{-dash}", None)], dur=loop)}'
        f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t_start, "0", E_OUT), (t_in, "1", E_SMOOTH), (t_end, "0.9", E_OUT), (t_fade, "0", E_LIN), (1.0, "0", None)], dur=loop)}'
        f"</path>"
        f'<circle r="4.2" fill="#ffffff" opacity="0">'
        f'<animateMotion path="{path_d}" dur="{loop:.2f}s" keyPoints="0;0;1;1" keyTimes="0;{_fmt_t(t_start)};{_fmt_t(t_end)};1" '
        f'calcMode="spline" keySplines="{E_LIN};{E_SNAP};{E_LIN}" repeatCount="indefinite"/>'
        f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t_start, "0", E_OUT), (t_in, "1", E_SMOOTH), (t_end - 0.01, "1", E_OUT), (t_fade, "0", E_LIN), (1.0, "0", None)], dur=loop)}'
        f"</circle>"
    )


def img_to_jpeg_b64(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True, progressive=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def split_rgb_and_alpha_jpegs(
    rgba: Image.Image,
    rgb_quality: int = 88,
    mask_quality: int = 84,
) -> tuple[str, str]:
    """Splits an RGBA image into compact RGB + grayscale luminance-mask JPEGs for SVG <mask>."""
    arr = np.asarray(rgba.convert("RGBA"), dtype=np.float32)
    alpha = arr[..., 3] / 255.0
    bg = np.array([8.0, 8.0, 10.0], dtype=np.float32)
    rgb_clean = np.clip(arr[..., :3] * alpha[..., None] + bg * (1.0 - alpha[..., None]), 0.0, 255.0)
    rgb_img = Image.fromarray(np.round(rgb_clean).astype(np.uint8), mode="RGB")
    mask_img = Image.fromarray(np.round(arr[..., 3]).astype(np.uint8), mode="L")
    return img_to_jpeg_b64(rgb_img, rgb_quality), img_to_jpeg_b64(mask_img, mask_quality)


def masked_raster_defs_and_use(
    mask_id: str,
    rgba: Image.Image,
    x: float,
    y: float,
    w: float,
    h: float,
    rgb_quality: int = 88,
    mask_quality: int = 84,
) -> tuple[str, str]:
    """Returns (mask_def_svg, image_tag_svg) using universal JPEG + SVG luminance <mask>."""
    rgb_b64, mask_b64 = split_rgb_and_alpha_jpegs(rgba, rgb_quality=rgb_quality, mask_quality=mask_quality)
    mask_def = (
        f'<mask id="{mask_id}" maskUnits="userSpaceOnUse" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}">'
        f'<image xlink:href="data:image/jpeg;base64,{mask_b64}" href="data:image/jpeg;base64,{mask_b64}" '
        f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none"/>'
        f"</mask>"
    )
    img_tag = (
        f'<image xlink:href="data:image/jpeg;base64,{rgb_b64}" href="data:image/jpeg;base64,{rgb_b64}" '
        f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none" mask="url(#{mask_id})"/>'
    )
    return mask_def, img_tag


def write_validated_svg(path: Path, svg: str) -> None:
    """Validates well-formed XML + strict SMIL 1.1 invariants before writing."""
    root = ET.fromstring(svg)
    validate_smil_tree(root, path.name)
    path.write_text(svg, encoding="utf-8", newline="\n")


def alpha_extract_glow(
    img: Image.Image,
    floor: float = 14.0,
    gamma: float = 0.78,
    boost: float = 1.15,
    edge_fade: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Image.Image:
    """Converts a luminous-on-black raster into an RGBA PNG with silky transparent background."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    c = np.clip(arr - floor, 0.0, 255.0)
    peak = c.max(axis=-1) / 255.0
    alpha = np.clip((peak ** gamma) * boost, 0.0, 1.0)
    # Soft un-premultiply so glowing gold/teal lines retain full saturation over obsidian
    denom = np.maximum(alpha[..., None] ** 0.72, 0.16)
    rgb = np.clip(c / denom, 0.0, 255.0)

    # Optional smooth edge feathering (left, top, right, bottom in px)
    h, w = alpha.shape
    fl, ft, fr, fb = edge_fade
    if fl > 0:
        ramp = np.linspace(0.0, 1.0, min(fl, w), dtype=np.float32)
        alpha[:, : len(ramp)] *= ramp[None, :]
    if fr > 0:
        ramp = np.linspace(1.0, 0.0, min(fr, w), dtype=np.float32)
        alpha[:, w - len(ramp) :] *= ramp[None, :]
    if ft > 0:
        ramp = np.linspace(0.0, 1.0, min(ft, h), dtype=np.float32)
        alpha[: len(ramp), :] *= ramp[:, None]
    if fb > 0:
        ramp = np.linspace(1.0, 0.0, min(fb, h), dtype=np.float32)
        alpha[h - len(ramp) :, :] *= ramp[:, None]

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.round(rgb).astype(np.uint8)
    out[..., 3] = np.round(alpha * 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def tint_cyber_emblem(
    emblem_rgb: Image.Image,
    accent_hex: str,
    secondary_hex: str | None = None,
    keep_original: bool = False,
) -> Image.Image:
    """Extracts alpha from the cyber-boar emblem and optionally remaps its metallic tone."""
    rgba = alpha_extract_glow(emblem_rgb, floor=16.0, gamma=0.80, boost=1.20)
    if keep_original:
        return rgba

    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]

    # Detect original teal circuit dots (high G+B relative to R) vs gold wireframe
    teal_mask = np.clip(((g + b) * 0.5 - r) * 3.2, 0.0, 1.0)
    lum = np.clip(0.32 * r + 0.56 * g + 0.12 * b, 0.0, 1.0)

    ac = np.array(hex_to_rgb(accent_hex), dtype=np.float32)
    sec = np.array(hex_to_rgb(secondary_hex or "#e9f7ff"), dtype=np.float32)
    hi = np.clip(ac * 1.35 + 0.22, 0.0, 1.0)

    # Metallic ramp: deep accent -> bright accent -> crisp highlight
    t1 = np.clip(lum * 1.4, 0.0, 1.0)[..., None]
    t2 = np.clip((lum - 0.58) / 0.42, 0.0, 1.0)[..., None]
    wire_col = ac[None, None, :] * (0.28 + 0.72 * t1) * (1.0 - 0.55 * t2) + hi[None, None, :] * (0.55 * t2)

    # Glowing cyber dots get secondary electric tint with hot core
    dot_col = sec[None, None, :] * (0.65 + 0.35 * t1) + np.array([1.0, 1.0, 1.0], dtype=np.float32) * (0.38 * t2)

    m = teal_mask[..., None]
    final_rgb = np.clip(wire_col * (1.0 - m) + dot_col * m, 0.0, 1.0)

    out = np.zeros_like(arr)
    out[..., :3] = final_rgb
    out[..., 3] = a
    return Image.fromarray(np.round(out * 255.0).astype(np.uint8), mode="RGBA")


def load_fonts(brand_dir: Path) -> dict[str, str]:
    fonts_dir = brand_dir / "assets" / "fonts"
    return {
        "sora": b64_file(fonts_dir / "sora-var.woff2"),
        "inter": b64_file(fonts_dir / "inter-var.woff2"),
        "mono": b64_file(fonts_dir / "jetbrains-mono-var.woff2"),
    }


def font_css(fonts: dict[str, str], include: Iterable[str] = ("sora", "inter", "mono")) -> str:
    rules = []
    if "sora" in include:
        rules.append(
            f"@font-face{{font-family:'Sora';font-style:normal;font-weight:100 900;"
            f"src:url(data:font/woff2;base64,{fonts['sora']}) format('woff2');}}"
        )
    if "inter" in include:
        rules.append(
            f"@font-face{{font-family:'Inter';font-style:normal;font-weight:100 900;"
            f"src:url(data:font/woff2;base64,{fonts['inter']}) format('woff2');}}"
        )
    if "mono" in include:
        rules.append(
            f"@font-face{{font-family:'JetBrains Mono';font-style:normal;font-weight:100 900;"
            f"src:url(data:font/woff2;base64,{fonts['mono']}) format('woff2');}}"
        )
    return "".join(rules)


def corner_brackets(w: int, h: int, color: str, pad: int = 16, arm: int = 12, opacity: float = 0.45) -> str:
    x0, y0, x1, y1 = pad, pad, w - pad, h - pad
    d = (
        f"M{x0},{y0 + arm} V{y0} H{x0 + arm} "
        f"M{x1 - arm},{y0} H{x1} V{y0 + arm} "
        f"M{x0},{y1 - arm} V{y1} H{x0 + arm} "
        f"M{x1 - arm},{y1} H{x1} V{y1 - arm}"
    )
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.5" stroke-opacity="{opacity:.2f}"/>'


def right_dot_matrix(
    w: int,
    h: int,
    accent: str,
    x_start: int,
    step: int = 18,
    seed: int = 1,
    max_opacity: float = 0.34,
) -> str:
    """Precision dot/circuit matrix fading smoothly across the right portion of a card."""
    rng = np.random.default_rng(seed)
    els = ['<g shape-rendering="crispEdges">']
    for x in range(x_start, w - 12, step):
        # Smooth ease-in from x_start to right edge
        t = (x - x_start) / max(1, (w - x_start))
        col_prob = 0.14 + 0.86 * (t ** 1.35)
        for y in range(18, h - 14, step):
            if rng.random() > col_prob:
                continue
            r_val = rng.random()
            op = max_opacity * (0.20 + 0.80 * (t ** 1.25)) * (0.45 + 0.55 * r_val)
            size = 2.6 if r_val > 0.72 else 1.8
            if r_val > 0.965 and t > 0.35:
                dur = 2.4 + rng.random() * 2.8
                begin = rng.random() * 2.5
                els.append(
                    f'<rect x="{x}" y="{y}" width="3.5" height="3.5" fill="{accent}" opacity="{op:.2f}">'
                    f'<animate attributeName="opacity" values="{op*0.3:.2f};{min(0.95, op*2.6):.2f};{op*0.3:.2f}" '
                    f'dur="{dur:.2f}s" begin="{begin:.2f}s" repeatCount="indefinite"/></rect>'
                )
            else:
                els.append(f'<rect x="{x}" y="{y}" width="{size:.1f}" height="{size:.1f}" fill="{accent}" opacity="{op:.2f}"/>')
    els.append("</g>")
    return "".join(els)


def build_hero(brand_dir: Path, fonts: dict[str, str]) -> None:
    """1200x420 cinematic MagicBoar Hero Banner with Ghibli embers, organic breath, and MAPPA synaptic eye ignition."""
    W, H = 1200, 420
    gold = "#da9b2f"
    gold_hi = "#f5ca6b"
    teal = "#3fb5a5"
    teal_hi = "#9ff7eb"
    ivory = "#f0ede6"
    LOOP = 6.0

    raw = Image.open(brand_dir / "assets" / "brand-boar-hero.jpg").convert("RGB")
    crop_box = (420, 92, 2360, 1468)
    cropped = raw.crop(crop_box).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    target_h = 390
    target_w = round(cropped.width * (target_h / cropped.height))
    boar_resized = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
    boar_rgba = alpha_extract_glow(boar_resized, floor=14.0, gamma=0.76, boost=1.22, edge_fade=(24, 10, 14, 14))

    bx = W - target_w - 8
    by = (H - target_h) // 2 + 4
    boar_mask_def, boar_img_tag = masked_raster_defs_and_use(
        "heroBoarMask", boar_rgba, bx, by, target_w, target_h, rgb_quality=90, mask_quality=86
    )

    # Exact measured teal eye peak coordinates on the flipped cropped hero boar
    eye_x, eye_y = 824.0, 188.0

    rng = np.random.default_rng(42)
    horizon = ['<g shape-rendering="crispEdges">']
    for y in range(258, H - 8, 14):
        vt = (y - 258) / (H - 258)
        for x in range(18, W - 12, 16):
            op = (0.03 + 0.25 * (vt ** 1.8)) * (0.55 + 0.45 * rng.random())
            col = teal if (x > 640 and rng.random() > 0.78) else gold
            horizon.append(f'<rect x="{x}" y="{y}" width="2" height="2" fill="{col}" opacity="{op:.2f}"/>')
    horizon.append("</g>")

    # 4 real neural pathways traced directly across measured bright wireframe vertices, all converging on the eye
    synapses = [
        ("M977,45 Q948,114 893,108 T824,188", gold_hi, 0.00),
        ("M1075,75 Q1024,208 915,151 T824,188", teal_hi, 0.03),
        ("M690,240 Q766,298 796,240 T824,188", teal_hi, 0.05),
        ("M959,393 Q963,333 866,227 T824,188", gold_hi, 0.02),
    ]
    synapse_svg = []
    for path_d, col, phase in synapses:
        t0 = 0.02 + phase
        t1 = 0.29
        t2 = 0.34
        synapse_svg.append(
            f'<path d="{path_d}" pathLength="100" fill="none" stroke="{col}" stroke-width="3.6" stroke-linecap="round" stroke-dasharray="32 100" opacity="0" filter="url(#softGlow)">'
            f'{anim_spline("stroke-dashoffset", [(0.0, "100", E_LIN), (t0, "100", E_SNAP), (t1, "-32", E_LIN), (1.0, "-32", None)], dur=LOOP)}'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t0, "0", E_OUT), (t0 + 0.04, "1.0", E_SMOOTH), (t1, "0.95", E_OUT), (t2, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</path>"
            f'<path d="{path_d}" pathLength="100" fill="none" stroke="#ffffff" stroke-width="1.8" stroke-linecap="round" stroke-dasharray="18 100" opacity="0">'
            f'{anim_spline("stroke-dashoffset", [(0.0, "100", E_LIN), (t0, "100", E_SNAP), (t1, "-32", E_LIN), (1.0, "-32", None)], dur=LOOP)}'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t0, "0", E_OUT), (t0 + 0.04, "1", E_SMOOTH), (t1, "0.95", E_OUT), (t2, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</path>"
            f'<circle r="4.2" fill="#ffffff" opacity="0">'
            f'<animateMotion path="{path_d}" dur="{LOOP:.2f}s" keyPoints="0;0;1;1" keyTimes="0;{_fmt_t(t0)};{_fmt_t(t1)};1" calcMode="spline" keySplines="{E_LIN};{E_SNAP};{E_LIN}" repeatCount="indefinite"/>'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t0, "0", E_OUT), (t0 + 0.03, "1", E_SMOOTH), (t1 - 0.02, "1", E_OUT), (t1 + 0.02, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</circle>"
        )

    constellation_pts = [
        (1024, 208, teal_hi, 5.5, 3.2, 0.4),
        (766, 298, teal_hi, 5.0, 2.9, 1.1),
        (893, 108, teal_hi, 5.2, 3.4, 0.8),
        (690, 240, gold_hi, 4.8, 3.1, 1.6),
        (1009, 301, gold_hi, 5.2, 3.6, 0.2),
        (948, 114, gold_hi, 4.8, 2.8, 1.9),
        (961, 232, gold_hi, 5.0, 3.3, 0.6),
        (856, 329, gold_hi, 4.6, 3.5, 1.3),
    ]
    sparks = []
    for sx, sy, col, rad, dur, beg in constellation_pts:
        sparks.append(
            f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{rad:.1f}" fill="{col}" filter="url(#softGlow)">'
            f'{anim_spline("opacity", [(0.0, "0.14", E_SMOOTH), (0.5, "0.94", E_SMOOTH), (1.0, "0.14", None)], dur=dur, begin=beg)}'
            f'{anim_spline("r", [(0.0, f"{rad*0.65:.1f}", E_SMOOTH), (0.5, f"{rad*1.40:.1f}", E_SMOOTH), (1.0, f"{rad*0.65:.1f}", None)], dur=dur, begin=beg)}'
            f"</circle>"
        )

    eye_ignition = f"""
    <circle cx="{eye_x:.1f}" cy="{eye_y:.1f}" r="11" fill="{teal_hi}" filter="url(#softGlow)">
      {anim_spline("opacity", [(0.0, "0.35", E_SMOOTH), (0.27, "0.42", E_SNAP), (0.31, "1.0", E_OUT), (0.54, "0.45", E_SMOOTH), (1.0, "0.35", None)], dur=LOOP)}
      {anim_spline("r", [(0.0, "9", E_SMOOTH), (0.27, "10", E_SNAP), (0.31, "26", E_OUT), (0.56, "11", E_SMOOTH), (1.0, "9", None)], dur=LOOP)}
    </circle>
    <ellipse cx="{eye_x:.1f}" cy="{eye_y:.1f}" rx="2" ry="2.4" fill="url(#eyeFlareGrad)" opacity="0">
      {anim_spline("rx", [(0.0, "2", E_LIN), (0.28, "4", E_SNAP), (0.32, "134", E_OUT), (0.48, "28", E_SMOOTH), (0.60, "2", E_LIN), (1.0, "2", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.28, "0", E_SNAP), (0.31, "1.0", E_OUT), (0.48, "0.32", E_SMOOTH), (0.60, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </ellipse>
    <g transform="translate({eye_x:.1f} {eye_y:.1f})">
      <g opacity="0">
        {anim_spline("opacity", [(0.0, "0", E_LIN), (0.28, "0", E_SNAP), (0.31, "1", E_OUT), (0.52, "0.20", E_SMOOTH), (0.64, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
        {anim_transform_spline("scale", [(0.0, "0.2", E_LIN), (0.28, "0.2", E_SNAP), (0.32, "1.32", E_OUT), (0.40, "0.92", E_SMOOTH), (0.58, "0.35", E_SMOOTH), (1.0, "0.2", None)], dur=LOOP)}
        <polygon points="{star4_points(0, 0, 24, 3.2)}" fill="#ffffff">
          {anim_transform_spline("rotate", [(0.0, "0", E_LIN), (0.28, "0", E_OUT), (0.64, "45", E_LIN), (1.0, "45", None)], dur=LOOP)}
        </polygon>
      </g>
    </g>
    <circle cx="{eye_x:.1f}" cy="{eye_y:.1f}" r="8" fill="none" stroke="{teal_hi}" stroke-width="2.1" opacity="0">
      {anim_spline("r", [(0.0, "8", E_LIN), (0.29, "8", E_OUT), (0.62, "78", E_LIN), (1.0, "78", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.29, "0.95", E_OUT), (0.62, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </circle>
    <circle cx="{eye_x:.1f}" cy="{eye_y:.1f}" r="8" fill="none" stroke="{teal}" stroke-width="1.5" opacity="0">
      {anim_spline("r", [(0.0, "8", E_LIN), (0.33, "8", E_OUT), (0.70, "98", E_LIN), (1.0, "98", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.33, "0.74", E_OUT), (0.70, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </circle>
    <circle cx="{eye_x:.1f}" cy="{eye_y:.1f}" r="8" fill="none" stroke="{gold_hi}" stroke-width="1.1" opacity="0">
      {anim_spline("r", [(0.0, "8", E_LIN), (0.37, "8", E_OUT), (0.76, "118", E_LIN), (1.0, "118", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.37, "0.52", E_OUT), (0.76, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </circle>
    """

    embers = ghibli_embers([
        (668, 398, 225, 26, gold_hi, 2.2, 7.6),
        (734, 412, 265, -32, teal_hi, 2.5, 6.8),
        (792, 404, 245, 22, gold, 1.9, 8.4),
        (858, 416, 295, -28, gold_hi, 2.8, 6.2),
        (916, 396, 255, 34, teal, 2.1, 7.2),
        (974, 412, 315, -24, gold_hi, 3.0, 5.8),
        (1038, 406, 270, 28, gold, 2.2, 7.9),
        (1098, 414, 290, -30, teal_hi, 2.5, 6.4),
        (1148, 394, 235, 18, gold_hi, 2.0, 8.1),
        (612, 408, 200, -20, gold, 1.8, 9.0),
        (886, 290, 195, 24, gold_hi, 2.4, 6.6),
        (1062, 260, 190, -22, teal_hi, 2.1, 7.4),
    ])

    label = esc("Grzegorz Nowosielski (@greqone) — MagicBoar. Automating the people who automate the tests.")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{label}">
<title>{label}</title>
<defs>
  <style>
    {font_css(fonts, ("sora", "inter", "mono"))}
    .hero-kicker {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 15.5px; letter-spacing: 3.4px; fill: {gold_hi}; }}
    .hero-title {{ font-family: 'Sora', system-ui, sans-serif; font-weight: 700; font-size: 64px; letter-spacing: -2.0px; fill: {ivory}; }}
    .hero-sub {{ font-family: 'Inter', system-ui, sans-serif; font-weight: 400; font-size: 22.5px; fill: #e3e0d8; fill-opacity: 0.94; }}
    .hero-sub2 {{ font-family: 'Inter', system-ui, sans-serif; font-weight: 400; font-size: 19px; fill: #a4a29c; fill-opacity: 0.96; }}
  </style>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0%" stop-color="#070709"/>
    <stop offset="55%" stop-color="#0b0c11"/>
    <stop offset="100%" stop-color="#121017"/>
  </linearGradient>
  <radialGradient id="goldAura" cx="920" cy="215" r="410" gradientUnits="userSpaceOnUse">
    <stop offset="0%" stop-color="{gold}" stop-opacity="0.28"/>
    <stop offset="52%" stop-color="{gold}" stop-opacity="0.07"/>
    <stop offset="100%" stop-color="{gold}" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="tealAura" cx="{eye_x:.1f}" cy="{eye_y:.1f}" r="185" gradientUnits="userSpaceOnUse">
    <stop offset="0%" stop-color="{teal}" stop-opacity="0.34"/>
    <stop offset="100%" stop-color="{teal}" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="eyeFlareGrad" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="{teal}" stop-opacity="0"/>
    <stop offset="32%" stop-color="{teal_hi}" stop-opacity="0.72"/>
    <stop offset="50%" stop-color="#ffffff" stop-opacity="1"/>
    <stop offset="68%" stop-color="{teal_hi}" stop-opacity="0.72"/>
    <stop offset="100%" stop-color="{teal}" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="topRule" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="{gold}" stop-opacity="0"/>
    <stop offset="25%" stop-color="{gold}" stop-opacity="0.75"/>
    <stop offset="65%" stop-color="{teal}" stop-opacity="0.55"/>
    <stop offset="100%" stop-color="{gold}" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="scanBeam" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="{gold_hi}" stop-opacity="0"/>
    <stop offset="50%" stop-color="{gold_hi}" stop-opacity="0.075"/>
    <stop offset="100%" stop-color="{gold_hi}" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="tealBeam" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="{teal}" stop-opacity="0"/>
    <stop offset="50%" stop-color="{teal_hi}" stop-opacity="0.045"/>
    <stop offset="100%" stop-color="{teal}" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="leftScrim" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="#08080a" stop-opacity="0.82"/>
    <stop offset="56%" stop-color="#08080a" stop-opacity="0.34"/>
    <stop offset="100%" stop-color="#08080a" stop-opacity="0"/>
  </linearGradient>
  <filter id="softGlow" x="-80%" y="-80%" width="260%" height="260%">
    <feGaussianBlur stdDeviation="4.5"/>
  </filter>
  {boar_mask_def}
  <clipPath id="cardClip"><rect x="0" y="0" width="{W}" height="{H}" rx="12"/></clipPath>
  <clipPath id="subClip">
    <rect x="60" y="256" width="0" height="104">
      <animate attributeName="width" values="0;570" dur="0.85s" begin="0.28s" calcMode="spline" keySplines="{E_OUT}" fill="freeze"/>
    </rect>
  </clipPath>
</defs>

<g clip-path="url(#cardClip)">
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#goldAura)">
    {anim_spline("opacity", [(0.0, "0.75", E_SMOOTH), (0.5, "1.0", E_SMOOTH), (1.0, "0.75", None)], dur=LOOP)}
  </rect>
  <rect width="{W}" height="{H}" fill="url(#tealAura)">
    {anim_spline("opacity", [(0.0, "0.55", E_SMOOTH), (0.28, "0.60", E_SNAP), (0.33, "1.0", E_OUT), (0.65, "0.55", E_SMOOTH), (1.0, "0.55", None)], dur=LOOP)}
  </rect>
  {''.join(horizon)}

  <line x1="0" y1="54" x2="{W}" y2="54" stroke="#ffffff" stroke-opacity="0.038" stroke-width="1"/>
  <line x1="0" y1="376" x2="{W}" y2="376" stroke="#ffffff" stroke-opacity="0.048" stroke-width="1"/>
  <rect y="53" width="96" height="2" rx="1" fill="{teal_hi}" opacity="0.72">
    {anim_spline("x", [(0.0, "-120", E_SMOOTH), (1.0, "1320", None)], dur=4.5)}
  </rect>
  <rect y="375" width="124" height="2" rx="1" fill="{gold_hi}" opacity="0.62">
    {anim_spline("x", [(0.0, "1320", E_SMOOTH), (1.0, "-150", None)], dur=6.0)}
  </rect>

  <g opacity="0">
    <animate attributeName="opacity" values="0;1" dur="0.75s" begin="0.04s" fill="freeze"/>
    <animateTransform attributeName="transform" type="translate" values="34 0;0 0" dur="0.85s" begin="0.04s" calcMode="spline" keySplines="{E_OUT}" fill="freeze"/>
    <g>
      {anim_transform_spline("translate", [(0.0, "0 0", E_SMOOTH), (0.5, "0 -3.4", E_SMOOTH), (1.0, "0 0", None)], dur=LOOP)}
      {boar_img_tag}
      {''.join(synapse_svg)}
      {''.join(sparks)}
      {eye_ignition}
    </g>
  </g>

  {embers}

  <g transform="skewX(-18)">
    <rect x="-260" y="0" width="110" height="{H}" fill="url(#scanBeam)">
      {anim_spline("x", [(0.0, "-260", E_SMOOTH), (1.0, "1520", None)], dur=6.0)}
    </rect>
    <rect x="-320" y="0" width="160" height="{H}" fill="url(#tealBeam)">
      {anim_spline("x", [(0.0, "1540", E_SMOOTH), (1.0, "-320", None)], dur=9.0)}
    </rect>
  </g>

  <rect width="650" height="{H}" fill="url(#leftScrim)"/>
  <rect x="0" y="0" width="{W}" height="2" fill="url(#topRule)"/>

  <g>
    <circle cx="72" cy="90" r="4.5" fill="{teal_hi}">
      {anim_spline("opacity", [(0.0, "0.4", E_SMOOTH), (0.5, "1", E_SMOOTH), (1.0, "0.4", None)], dur=2.0)}
    </circle>
    <circle cx="72" cy="90" r="5" fill="none" stroke="{teal}" stroke-width="1.4">
      {anim_spline("r", [(0.0, "5", E_OUT), (1.0, "16", None)], dur=2.0)}
      {anim_spline("opacity", [(0.0, "0.8", E_OUT), (1.0, "0", None)], dur=2.0)}
    </circle>
    <text class="hero-kicker" x="90" y="95">@GREQONE  ·  MAGICBOAR.DEV</text>

    <g opacity="0">
      <animate attributeName="opacity" values="0;1" dur="0.55s" begin="0.06s" fill="freeze"/>
      <animateTransform attributeName="transform" type="translate" values="0 12;0 0" dur="0.60s" begin="0.06s" calcMode="spline" keySplines="{E_OUT}" fill="freeze"/>
      <text class="hero-title" x="66" y="166">Grzegorz</text>
      <text class="hero-title" x="66" y="230">Nowosielski</text>
    </g>

    <rect x="68" y="250" width="64" height="3" rx="1.5" fill="{gold}">
      <animate attributeName="width" values="0;74;64" keyTimes="0;0.72;1" calcMode="spline" keySplines="{E_SNAP};{E_SMOOTH}" dur="0.72s" begin="0.16s" fill="freeze"/>
    </rect>
    <rect x="138" y="250" width="16" height="3" rx="1.5" fill="{teal_hi}">
      {anim_spline("opacity", [(0.0, "0.55", E_SMOOTH), (0.31, "1", E_OUT), (0.65, "0.55", E_SMOOTH), (1.0, "0.55", None)], dur=LOOP)}
    </rect>

    <g clip-path="url(#subClip)">
      <text class="hero-sub" x="68" y="298">Automating the people who automate the tests.</text>
      <text class="hero-sub2" x="68" y="332">AI-native QA, agent tooling &amp; local-first systems.</text>
    </g>
  </g>

  {corner_brackets(W, H, gold, pad=14, arm=12, opacity=0.42)}
  <rect x="0.75" y="0.75" width="{W - 1.5}" height="{H - 1.5}" rx="11.25" fill="none" stroke="{gold}" stroke-opacity="0.32" stroke-width="1.5"/>
  {perimeter_comet(W, H, 12.0, gold_hi, dur=9.0, dash_len=110, opacity=0.68)}
</g>
</svg>"""
    write_validated_svg(ASSETS / "hero.svg", svg)


def load_emblem_cropped(brand_dir: Path) -> Image.Image:
    raw = Image.open(brand_dir / "assets" / "brand-boar-emblem.jpg").convert("RGB")
    return raw.crop((390, 275, 1658, 1770))


def build_flagship_magicboar(brand_dir: Path, fonts: dict[str, str], emblem_crop: Image.Image) -> None:
    """1200x500 flagship tile with 3-tier celestial astrolabe, causal holographic scan -> twin-eye anamorphic flare, and energy conduit into TRL 5 badge."""
    W, H = 1200, 500
    gold = "#da9b2f"
    gold_hi = "#f5ca6b"
    teal = "#3fb5a5"
    teal_hi = "#9ff7eb"
    ivory = "#f0ede6"
    LOOP = 6.0

    div_raw = Image.open(brand_dir / "assets" / "brand-boar-divider.jpg").convert("RGB")
    div_resized = div_raw.resize((900, 375), Image.Resampling.LANCZOS)
    div_rgba = alpha_extract_glow(div_resized, floor=20.0, gamma=0.92, boost=0.36, edge_fade=(380, 30, 12, 30))
    div_mask_def, div_img_tag = masked_raster_defs_and_use(
        "mbWaveMask", div_rgba, 0, 0, W, H, rgb_quality=82, mask_quality=78
    )

    eh = 340
    ew = round(emblem_crop.width * (eh / emblem_crop.height))
    emb = tint_cyber_emblem(emblem_crop.resize((ew, eh), Image.Resampling.LANCZOS), gold, teal, keep_original=True)
    ex, ey = 842, 114
    emb_mask_def, emb_img_tag = masked_raster_defs_and_use(
        "mbEmbMask", emb, ex, ey, ew, eh, rgb_quality=90, mask_quality=86
    )

    lx = ex + ((839.1 - 390) / (1658 - 390)) * ew
    rx_eye = ex + ((1208.0 - 390) / (1658 - 390)) * ew
    eye_y = ey + ((930.2 - 275) / (1770 - 275)) * eh
    cx, cy = ex + ew / 2.0, ey + eh / 2.0

    ticks = []
    for k in range(36):
        ang = math.radians(k * 10)
        is_major = (k % 3 == 0)
        r0 = 181.0 if is_major else 185.0
        r1 = 191.0
        x0, y0 = cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)
        x1, y1 = cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)
        col = gold_hi if is_major else gold
        sw = 1.8 if is_major else 1.0
        op = 0.72 if is_major else 0.34
        ticks.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="{sw}" stroke-opacity="{op}"/>')

    conduit_d = f"M{cx:.1f},{cy - 178:.1f} L{cx:.1f},76"
    eye_hit = 0.26

    embers = ghibli_embers([
        (770, 476, 260, 22, gold_hi, 2.3, 6.4),
        (838, 488, 310, -26, teal_hi, 2.4, 5.8),
        (924, 482, 290, 28, gold_hi, 2.6, 6.2),
        (1018, 490, 320, -24, gold, 2.1, 7.0),
        (1098, 478, 270, 20, teal_hi, 2.3, 6.6),
        (1152, 466, 230, -18, gold_hi, 1.9, 7.4),
    ], glow_filter="glow")

    label = esc("MagicBoar: the infrastructure layer for autonomous software quality. TRL 5 lab prototype.")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{label}">
<title>{label}</title>
<defs>
  <style>
    {font_css(fonts, ("sora", "inter", "mono"))}
    .k {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 18px; letter-spacing: 4px; fill: {gold_hi}; }}
    .t {{ font-family: 'Sora', system-ui, sans-serif; font-weight: 700; font-size: 94px; letter-spacing: -2.5px; fill: {ivory}; }}
    .s {{ font-family: 'Inter', system-ui, sans-serif; font-weight: 400; font-size: 27px; fill: #d9d6ce; fill-opacity: 0.92; }}
    .s2 {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 16.5px; letter-spacing: 0.6px; fill: #b0ada5; }}
    .m {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 19px; fill: {teal_hi}; fill-opacity: 0.95; }}
    .badge {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 14px; letter-spacing: 2.5px; fill: {gold_hi}; }}
  </style>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0%" stop-color="#09090c"/>
    <stop offset="60%" stop-color="#0e0e13"/>
    <stop offset="100%" stop-color="#15110a"/>
  </linearGradient>
  <radialGradient id="aura" cx="{cx:.1f}" cy="{cy:.1f}" r="380" gradientUnits="userSpaceOnUse">
    <stop offset="0%" stop-color="{gold}" stop-opacity="0.28"/>
    <stop offset="55%" stop-color="{teal}" stop-opacity="0.08"/>
    <stop offset="100%" stop-color="{gold}" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="halo" cx="{cx:.1f}" cy="{cy:.1f}" r="200" gradientUnits="userSpaceOnUse">
    <stop offset="0%" stop-color="#08080b" stop-opacity="0.90"/>
    <stop offset="65%" stop-color="#08080b" stop-opacity="0.58"/>
    <stop offset="100%" stop-color="#08080b" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="volScan" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="{teal}" stop-opacity="0"/>
    <stop offset="72%" stop-color="{teal}" stop-opacity="0.28"/>
    <stop offset="94%" stop-color="{teal_hi}" stop-opacity="0.72"/>
    <stop offset="100%" stop-color="#ffffff" stop-opacity="0.95"/>
  </linearGradient>
  <linearGradient id="twinFlare" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="{teal}" stop-opacity="0"/>
    <stop offset="28%" stop-color="{teal_hi}" stop-opacity="0.78"/>
    <stop offset="50%" stop-color="#ffffff" stop-opacity="1"/>
    <stop offset="72%" stop-color="{teal_hi}" stop-opacity="0.78"/>
    <stop offset="100%" stop-color="{teal}" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="pillSheen" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="#ffffff" stop-opacity="0"/>
    <stop offset="50%" stop-color="#fff4d4" stop-opacity="0.34"/>
    <stop offset="100%" stop-color="#ffffff" stop-opacity="0"/>
  </linearGradient>
  <filter id="glow" x="-80%" y="-80%" width="260%" height="260%">
    <feGaussianBlur stdDeviation="4.5"/>
  </filter>
  {div_mask_def}
  {emb_mask_def}
  <clipPath id="c"><rect width="{W}" height="{H}" rx="12"/></clipPath>
  <clipPath id="embClip"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="168"/></clipPath>
  <clipPath id="pillClip"><rect x="808" y="34" width="344" height="42" rx="8"/></clipPath>
</defs>

<g clip-path="url(#c)">
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  {div_img_tag}
  <rect width="{W}" height="{H}" fill="url(#aura)">
    {anim_spline("opacity", [(0.0, "0.78", E_SMOOTH), (0.28, "1.0", E_OUT), (0.7, "0.78", E_SMOOTH), (1.0, "0.78", None)], dur=LOOP)}
  </rect>
  {right_dot_matrix(W, H, gold, x_start=560, step=20, seed=101, max_opacity=0.25)}
  {embers}

  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="192" fill="url(#halo)"/>
  <g>
    <animateTransform attributeName="transform" type="rotate" from="0 {cx:.1f} {cy:.1f}" to="360 {cx:.1f} {cy:.1f}" dur="30s" repeatCount="indefinite"/>
    {''.join(ticks)}
  </g>
  <g>
    <animateTransform attributeName="transform" type="rotate" from="360 {cx:.1f} {cy:.1f}" to="0 {cx:.1f} {cy:.1f}" dur="12s" repeatCount="indefinite"/>
    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="172" fill="none" stroke="{gold}" stroke-opacity="0.46" stroke-width="1.4" stroke-dasharray="110 70 40 70"/>
    <circle cx="{cx + 172:.1f}" cy="{cy:.1f}" r="6.5" fill="{gold_hi}" filter="url(#glow)" opacity="0.85"/>
    <circle cx="{cx + 172:.1f}" cy="{cy:.1f}" r="3.6" fill="#ffffff"/>
    <circle cx="{cx - 172:.1f}" cy="{cy:.1f}" r="5" fill="{teal_hi}" filter="url(#glow)" opacity="0.75"/>
    <circle cx="{cx - 172:.1f}" cy="{cy:.1f}" r="2.8" fill="#ffffff"/>
  </g>
  <g>
    <animateTransform attributeName="transform" type="rotate" from="0 {cx:.1f} {cy:.1f}" to="360 {cx:.1f} {cy:.1f}" dur="18s" repeatCount="indefinite"/>
    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="154" fill="none" stroke="{teal}" stroke-opacity="0.58" stroke-width="1.5" stroke-dasharray="36 28 10 28"/>
    <circle cx="{cx:.1f}" cy="{cy - 154:.1f}" r="4.2" fill="{teal_hi}"/>
  </g>

  <g>
    {anim_transform_spline("translate", [(0.0, "0 0", E_SMOOTH), (0.5, "0 -2.8", E_SMOOTH), (1.0, "0 0", None)], dur=LOOP)}
    {emb_img_tag}
    <g clip-path="url(#embClip)">
      <rect x="{cx - 172:.1f}" y="{cy - 230:.1f}" width="344" height="54" fill="url(#volScan)" opacity="0">
        {anim_spline("y", [(0.0, f"{cy - 230:.1f}", E_LIN), (0.04, f"{cy - 230:.1f}", E_SMOOTH), (0.54, f"{cy + 184:.1f}", E_LIN), (1.0, f"{cy + 184:.1f}", None)], dur=LOOP)}
        {anim_spline("opacity", [(0.0, "0", E_LIN), (0.05, "0.92", E_SMOOTH), (0.48, "0.92", E_OUT), (0.56, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
      </rect>
    </g>

    <circle cx="{lx:.1f}" cy="{eye_y:.1f}" r="9" fill="{teal_hi}" filter="url(#glow)">
      {anim_spline("opacity", [(0.0, "0.28", E_SMOOTH), (eye_hit - 0.02, "0.35", E_SNAP), (eye_hit + 0.02, "1.0", E_OUT), (0.60, "0.35", E_SMOOTH), (1.0, "0.28", None)], dur=LOOP)}
      {anim_spline("r", [(0.0, "7", E_SMOOTH), (eye_hit - 0.02, "8", E_SNAP), (eye_hit + 0.02, "18", E_OUT), (0.60, "8", E_SMOOTH), (1.0, "7", None)], dur=LOOP)}
    </circle>
    <circle cx="{rx_eye:.1f}" cy="{eye_y:.1f}" r="9" fill="{teal_hi}" filter="url(#glow)">
      {anim_spline("opacity", [(0.0, "0.28", E_SMOOTH), (eye_hit - 0.02, "0.35", E_SNAP), (eye_hit + 0.02, "1.0", E_OUT), (0.60, "0.35", E_SMOOTH), (1.0, "0.28", None)], dur=LOOP)}
      {anim_spline("r", [(0.0, "7", E_SMOOTH), (eye_hit - 0.02, "8", E_SNAP), (eye_hit + 0.02, "18", E_OUT), (0.60, "8", E_SMOOTH), (1.0, "7", None)], dur=LOOP)}
    </circle>
    <ellipse cx="{cx:.1f}" cy="{eye_y:.1f}" rx="4" ry="2.2" fill="url(#twinFlare)" opacity="0">
      {anim_spline("rx", [(0.0, "4", E_LIN), (eye_hit - 0.01, "6", E_SNAP), (eye_hit + 0.03, "138", E_OUT), (0.50, "24", E_SMOOTH), (0.60, "4", E_LIN), (1.0, "4", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (eye_hit - 0.01, "0", E_SNAP), (eye_hit + 0.02, "0.96", E_OUT), (0.50, "0.22", E_SMOOTH), (0.60, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </ellipse>
    <circle cx="{lx:.1f}" cy="{eye_y:.1f}" r="5" fill="none" stroke="{teal_hi}" stroke-width="1.5" opacity="0">
      {anim_spline("r", [(0.0, "5", E_LIN), (eye_hit, "5", E_OUT), (0.56, "44", E_LIN), (1.0, "44", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (eye_hit, "0.88", E_OUT), (0.56, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </circle>
    <circle cx="{rx_eye:.1f}" cy="{eye_y:.1f}" r="5" fill="none" stroke="{teal_hi}" stroke-width="1.5" opacity="0">
      {anim_spline("r", [(0.0, "5", E_LIN), (eye_hit, "5", E_OUT), (0.56, "44", E_LIN), (1.0, "44", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (eye_hit, "0.88", E_OUT), (0.56, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </circle>
  </g>

  <path d="{conduit_d}" fill="none" stroke="{gold}" stroke-opacity="0.28" stroke-width="1.6" stroke-dasharray="3 4"/>
  <path d="{conduit_d}" fill="none" stroke="{gold_hi}" stroke-width="3.2" filter="url(#glow)" opacity="0">
    {anim_spline("opacity", [(0.0, "0", E_LIN), (0.31, "0", E_SNAP), (0.36, "0.95", E_OUT), (0.48, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
  </path>
  <polygon points="{cx:.1f},71 {cx + 5:.1f},76 {cx:.1f},81 {cx - 5:.1f},76" fill="{gold_hi}" opacity="0.55">
    {anim_spline("opacity", [(0.0, "0.45", E_LIN), (0.38, "0.45", E_SNAP), (0.42, "1.0", E_OUT), (0.62, "0.45", E_LIN), (1.0, "0.45", None)], dur=LOOP)}
  </polygon>
  <circle cx="{cx:.1f}" cy="{cy - 178:.1f}" r="4.0" fill="#ffffff" opacity="0">
    {anim_spline("cy", [(0.0, f"{cy - 178:.1f}", E_LIN), (0.31, f"{cy - 178:.1f}", E_SNAP), (0.40, "76", E_LIN), (1.0, "76", None)], dur=LOOP)}
    {anim_spline("opacity", [(0.0, "0", E_LIN), (0.31, "0", E_OUT), (0.33, "1", E_SMOOTH), (0.40, "0.95", E_OUT), (0.44, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
  </circle>

  <g>
    <rect x="808" y="34" width="344" height="42" rx="8" fill="#09090d" fill-opacity="0.94" stroke="{gold}" stroke-width="1.4">
      {anim_spline("stroke-opacity", [(0.0, "0.42", E_LIN), (0.39, "0.42", E_SNAP), (0.44, "1.0", E_OUT), (0.68, "0.42", E_LIN), (1.0, "0.42", None)], dur=LOOP)}
    </rect>
    <g clip-path="url(#pillClip)">
      <g transform="skewX(-20)">
        <rect x="760" y="34" width="66" height="42" fill="url(#pillSheen)" opacity="0">
          {anim_spline("x", [(0.0, "760", E_LIN), (0.40, "760", E_OUT), (0.64, "1240", E_LIN), (1.0, "1240", None)], dur=LOOP)}
          {anim_spline("opacity", [(0.0, "0", E_LIN), (0.40, "1", E_SMOOTH), (0.62, "1", E_OUT), (0.66, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
        </rect>
      </g>
    </g>
    <circle cx="832" cy="55" r="4.5" fill="{teal_hi}">
      {anim_spline("opacity", [(0.0, "0.4", E_SMOOTH), (0.5, "1", E_SMOOTH), (1.0, "0.4", None)], dur=2.0)}
    </circle>
    <circle cx="832" cy="55" r="5" fill="none" stroke="{teal}" stroke-width="1.4">
      {anim_spline("r", [(0.0, "5", E_OUT), (1.0, "14", None)], dur=2.0)}
      {anim_spline("opacity", [(0.0, "0.75", E_OUT), (1.0, "0", None)], dur=2.0)}
    </circle>
    <text class="badge" x="850" y="60">TRL 5  ·  LAB PROTOTYPE</text>
  </g>

  <text class="k" x="68" y="114">AUTONOMOUS QA INFRASTRUCTURE</text>
  <text class="t" x="64" y="218">MagicBoar</text>
  <text class="s" x="68" y="294">The infrastructure layer for</text>
  <text class="s" x="68" y="334">autonomous software quality.</text>
  <text class="s2" x="68" y="384">Prototype validated in lab environment.</text>
  <text class="m" x="68" y="446">magicboar.dev  ↗</text>

  {corner_brackets(W, H, gold, pad=14, arm=12, opacity=0.45)}
  <rect x="0.75" y="0.75" width="{W - 1.5}" height="{H - 1.5}" rx="11.25" fill="none" stroke="{gold}" stroke-opacity="0.38" stroke-width="1.5"/>
  {perimeter_comet(W, H, 12.0, gold_hi, dur=8.0, dash_len=120, opacity=0.72)}
</g>
</svg>"""
    write_validated_svg(TILES / "magicboar.svg", svg)


def build_half_tile(
    filename: str,
    fonts: dict[str, str],
    *,
    kicker: str,
    title_lines: list[str],
    sub_lines: list[str],
    footer: str,
    accent: str,
    seed: int,
    stage_svg: str,
    aria_label: str,
) -> None:
    """1200x600 half-width pure-vector bento card with bespoke full-stage kinetic artwork."""
    W, H = 1200, 600
    ivory = "#f0ede6"

    title_size = 84 if len(title_lines) == 2 else 100
    if len(title_lines) == 2:
        t_ys = [244, 330]
        sub_y0 = 404
    else:
        t_ys = [292]
        sub_y0 = 382

    titles = "".join(
        f'<text class="t" x="64" y="{y}" font-size="{title_size}">{esc(line)}</text>'
        for y, line in zip(t_ys, title_lines)
    )
    subs = "".join(
        f'<text class="s" x="64" y="{sub_y0 + i * 42}">{esc(line)}</text>'
        for i, line in enumerate(sub_lines)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(aria_label)}">
<title>{esc(aria_label)}</title>
<defs>
  <style>
    {font_css(fonts, ("sora", "inter", "mono"))}
    .k {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 22px; letter-spacing: 4px; fill: {accent}; }}
    .t {{ font-family: 'Sora', system-ui, sans-serif; font-weight: 700; letter-spacing: -2.2px; fill: {ivory}; }}
    .s {{ font-family: 'Inter', system-ui, sans-serif; font-weight: 400; font-size: 29px; fill: #dcd9d1; fill-opacity: 0.88; }}
    .m {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 21px; fill: #a6b4ca; fill-opacity: 0.90; }}
    .wk {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 14.5px; letter-spacing: 1.7px; fill: {accent}; }}
    .wn {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 600; font-size: 18px; fill: {ivory}; }}
    .ws {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 14px; letter-spacing: 1.5px; fill: #a6b4ca; }}
  </style>
  <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#0b0c12"/>
    <stop offset="100%" stop-color="#07080b"/>
  </linearGradient>
  <radialGradient id="aura" cx="880" cy="285" r="440" gradientUnits="userSpaceOnUse">
    <stop offset="0%" stop-color="{accent}" stop-opacity="0.22"/>
    <stop offset="58%" stop-color="{accent}" stop-opacity="0.06"/>
    <stop offset="100%" stop-color="{accent}" stop-opacity="0"/>
  </radialGradient>
  <filter id="pGlow" x="-80%" y="-80%" width="260%" height="260%">
    <feGaussianBlur stdDeviation="4"/>
  </filter>
  <clipPath id="c"><rect width="{W}" height="{H}" rx="14"/></clipPath>
</defs>

<g clip-path="url(#c)">
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#aura)"/>
  {right_dot_matrix(W, H, accent, x_start=560, step=22, seed=seed, max_opacity=0.22)}

  <!-- Right bespoke animated architecture centerpiece -->
  {stage_svg}

  <!-- Left typography -->
  <text class="k" x="64" y="136">{esc(kicker)}</text>
  {titles}
  {subs}
  <text class="m" x="64" y="544">{esc(footer)}</text>

  {corner_brackets(W, H, accent, pad=16, arm=13, opacity=0.44)}
  <rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="13" fill="none" stroke="{accent}" stroke-opacity="0.38" stroke-width="2"/>
  {perimeter_comet(W, H, 14.0, accent, dur=7.5, dash_len=115, opacity=0.62)}
</g>
</svg>"""
    write_validated_svg(TILES / filename, svg)


def hex_points(cx: float, cy: float, r: float) -> str:
    pts = []
    for k in range(6):
        ang = math.radians(60 * k - 30)
        pts.append(f"{cx + r * math.cos(ang):.1f},{cy + r * math.sin(ang):.1f}")
    return " ".join(pts)


def stage_intercom(accent: str, hi: str) -> str:
    """6.0s causal choreographed distributed routing film: S-01 -> HUB shockwave & 60° snap -> 3-way multicast -> peer ACKs -> S-04 reverse wave."""
    cx, cy = 875.0, 272.0
    LOOP = 6.0

    link_specs = [
        ("M704,138 Q788,162 875,272", 0.04, 0.21, 0.73, 0.90),
        ("M1046,138 Q962,162 875,272", 0.23, 0.40, 0.75, 0.92),
        ("M704,406 Q788,382 875,272", 0.25, 0.42, 0.77, 0.94),
        ("M1046,406 Q962,382 875,272", 0.27, 0.44, 0.54, 0.71),
    ]
    links = [
        '<path d="M704,138 Q875,74 1046,138" fill="none" stroke="#3fb5a5" stroke-opacity="0.20" stroke-width="1.5"/>',
        '<path d="M704,406 Q875,470 1046,406" fill="none" stroke="#3fb5a5" stroke-opacity="0.20" stroke-width="1.5"/>',
    ]
    for path_d, a0, a1, b0, b1 in link_specs:
        links.append(
            f'<path d="{path_d}" fill="none" stroke="#3fb5a5" stroke-opacity="0.32" stroke-width="2" stroke-dasharray="6 6"/>'
            f'<path d="{path_d}" fill="none" stroke="{hi}" stroke-width="2.6" opacity="0" filter="url(#pGlow)">'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (a0, "0", E_SNAP), (a0 + 0.04, "0.78", E_OUT), (a1 + 0.04, "0", E_LIN), (b0, "0", E_SNAP), (b0 + 0.04, "0.78", E_OUT), (min(0.992, b1 + 0.04), "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</path>"
        )

    comets = [
        comet_on_path("M704,138 Q788,162 875,272", hi, LOOP, 0.04, 0.20, width=3.6, dash=26),
        comet_on_path("M875,272 Q962,162 1046,138", hi, LOOP, 0.23, 0.39, width=3.2, dash=24),
        comet_on_path("M875,272 Q788,382 704,406", accent, LOOP, 0.25, 0.41, width=3.2, dash=24),
        comet_on_path("M875,272 Q962,382 1046,406", hi, LOOP, 0.27, 0.43, width=3.2, dash=24),
        comet_on_path("M704,138 Q875,74 1046,138", accent, LOOP, 0.14, 0.35, width=2.4, dash=20),
        comet_on_path("M1046,406 Q962,382 875,272", hi, LOOP, 0.54, 0.70, width=3.6, dash=26),
        comet_on_path("M875,272 Q788,162 704,138", hi, LOOP, 0.73, 0.89, width=3.2, dash=24),
        comet_on_path("M875,272 Q962,162 1046,138", accent, LOOP, 0.75, 0.91, width=3.2, dash=24),
        comet_on_path("M875,272 Q788,382 704,406", hi, LOOP, 0.77, 0.93, width=3.2, dash=24),
        comet_on_path("M1046,406 Q875,470 704,406", accent, LOOP, 0.64, 0.85, width=2.4, dash=20),
    ]

    peers = [
        (704, 138, "S-01", 0.03, 0.88),
        (1046, 138, "S-02", 0.39, 0.90),
        (704, 406, "S-03", 0.41, 0.92),
        (1046, 406, "S-04", 0.43, 0.54),
    ]
    peer_nodes = []
    for px, py, name, ta, tb in peers:
        t_mid = min(tb - 0.025, ta + 0.11)
        kf_stroke = [
            (0.0, "0.42", E_LIN),
            (ta - 0.01, "0.42", E_SNAP),
            (ta + 0.02, "1.0", E_OUT),
            (t_mid, "0.42", E_LIN),
            (tb - 0.01, "0.42", E_SNAP),
            (tb + 0.02, "1.0", E_OUT),
            (min(0.99, tb + 0.07), "0.42", E_LIN),
            (1.0, "0.42", None),
        ]
        ripples = []
        for rt in (ta, tb):
            r_end = min(0.992, rt + 0.12)
            ripples.append(
                f'<rect x="{px - 52}" y="{py - 28}" width="104" height="56" rx="11" fill="none" stroke="{hi}" stroke-width="2" opacity="0">'
                f'{anim_spline("opacity", [(0.0, "0", E_LIN), (rt, "0.88", E_OUT), (r_end, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
                f'{anim_spline("stroke-width", [(0.0, "2", E_LIN), (rt, "3.4", E_OUT), (r_end, "0.5", E_LIN), (1.0, "2", None)], dur=LOOP)}'
                f"</rect>"
                f'<circle cx="{px - 34}" cy="{py}" r="4.5" fill="none" stroke="{hi}" stroke-width="1.6" opacity="0">'
                f'{anim_spline("r", [(0.0, "4.5", E_LIN), (rt, "4.5", E_OUT), (r_end, "22", E_LIN), (1.0, "22", None)], dur=LOOP)}'
                f'{anim_spline("opacity", [(0.0, "0", E_LIN), (rt, "0.95", E_OUT), (r_end, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
                f"</circle>"
            )
        peer_nodes.append(
            f"{''.join(ripples)}"
            f'<rect x="{px - 52}" y="{py - 28}" width="104" height="56" rx="11" fill="#091518" stroke="{accent}" stroke-width="2.2">'
            f'{anim_spline("stroke-opacity", kf_stroke, dur=LOOP)}'
            f"</rect>"
            f'<circle cx="{px - 34}" cy="{py}" r="4.5" fill="{hi}">'
            f'{anim_spline("opacity", kf_stroke, dur=LOOP)}'
            f"</circle>"
            f'<text class="wn" x="{px + 8}" y="{py + 6}" text-anchor="middle">{name}</text>'
        )

    eq_bars = []
    for idx in range(7):
        bx = 1046 + idx * 9
        dur = 1.2 + (idx % 3) * 0.3
        beg = idx * 0.14
        eq_bars.append(
            f'<rect x="{bx}" y="504" width="5" height="14" rx="2" fill="{hi}" opacity="0.82">'
            f'{anim_spline("height", [(0.0, "6", E_SNAP), (0.35, "18", E_OUT), (0.7, "8", E_SMOOTH), (1.0, "6", None)], dur=dur, begin=beg)}'
            f'{anim_spline("y", [(0.0, "514", E_SNAP), (0.35, "502", E_OUT), (0.7, "512", E_SMOOTH), (1.0, "514", None)], dur=dur, begin=beg)}'
            f"</rect>"
        )

    return f"""<g>
    <defs>
      <clipPath id="icBay"><rect x="596" y="46" width="558" height="432" rx="14"/></clipPath>
      <linearGradient id="radarCone" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="{hi}" stop-opacity="0.22"/>
        <stop offset="100%" stop-color="{accent}" stop-opacity="0"/>
      </linearGradient>
    </defs>
    <rect x="594" y="44" width="562" height="512" rx="16" fill="#080a0f" fill-opacity="0.95" stroke="{accent}" stroke-opacity="0.44" stroke-width="1.8"/>

    <g clip-path="url(#icBay)">
      <g>
        <animateTransform attributeName="transform" type="rotate" from="0 {cx:.1f} {cy:.1f}" to="360 {cx:.1f} {cy:.1f}" dur="6.0s" repeatCount="indefinite"/>
        <path d="M{cx:.1f},{cy:.1f} L{cx:.1f},{cy - 230:.1f} A230,230 0 0 1 {cx + 155:.1f},{cy - 170:.1f} Z" fill="url(#radarCone)"/>
      </g>
    </g>

    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="50" fill="none" stroke="{hi}" stroke-width="2.4" opacity="0">
      {anim_spline("r", [(0.0, "50", E_LIN), (0.20, "50", E_OUT), (0.48, "194", E_LIN), (0.70, "50", E_OUT), (0.98, "194", E_LIN), (1.0, "194", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.20, "0.92", E_OUT), (0.48, "0", E_LIN), (0.70, "0.92", E_OUT), (0.98, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </circle>
    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="50" fill="none" stroke="{accent}" stroke-width="1.6" opacity="0">
      {anim_spline("r", [(0.0, "50", E_LIN), (0.24, "50", E_OUT), (0.54, "210", E_LIN), (0.74, "50", E_OUT), (0.99, "210", E_LIN), (1.0, "210", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.24, "0.62", E_OUT), (0.54, "0", E_LIN), (0.74, "0.62", E_OUT), (0.99, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </circle>

    {''.join(links)}
    {''.join(comets)}
    {''.join(peer_nodes)}

    <g>
      <polygon points="{hex_points(cx, cy, 58)}" fill="{accent}" opacity="0" filter="url(#pGlow)">
        {anim_spline("opacity", [(0.0, "0.12", E_LIN), (0.19, "0.12", E_SNAP), (0.22, "0.88", E_OUT), (0.36, "0.12", E_LIN), (0.69, "0.12", E_SNAP), (0.72, "0.88", E_OUT), (0.86, "0.12", E_LIN), (1.0, "0.12", None)], dur=LOOP)}
      </polygon>
      <polygon points="{hex_points(cx, cy, 56)}" fill="#0b1f23" stroke="{accent}" stroke-width="2.6">
        {anim_spline("stroke-opacity", [(0.0, "0.65", E_LIN), (0.19, "0.65", E_SNAP), (0.22, "1.0", E_OUT), (0.36, "0.65", E_LIN), (0.69, "0.65", E_SNAP), (0.72, "1.0", E_OUT), (0.86, "0.65", E_LIN), (1.0, "0.65", None)], dur=LOOP)}
      </polygon>
      <polygon points="{hex_points(cx, cy, 43)}" fill="none" stroke="{hi}" stroke-opacity="0.65" stroke-width="1.5" stroke-dasharray="10 6">
        {anim_transform_spline("rotate", [(0.0, f"0 {cx:.1f} {cy:.1f}", E_LIN), (0.20, f"0 {cx:.1f} {cy:.1f}", E_SNAP), (0.32, f"60 {cx:.1f} {cy:.1f}", E_LIN), (0.70, f"60 {cx:.1f} {cy:.1f}", E_SNAP), (0.82, f"120 {cx:.1f} {cy:.1f}", E_LIN), (1.0, f"120 {cx:.1f} {cy:.1f}", None)], dur=LOOP)}
      </polygon>
      <text class="wn" x="{cx:.1f}" y="{cy + 6:.1f}" text-anchor="middle" font-size="20">HUB</text>
    </g>

    <rect x="626" y="490" width="498" height="42" rx="9" fill="#0a0e14" stroke="{accent}" stroke-opacity="0.30" stroke-width="1.3"/>
    <circle cx="652" cy="511" r="4.5" fill="{hi}">
      {anim_spline("opacity", [(0.0, "0.35", E_SMOOTH), (0.5, "1", E_SMOOTH), (1.0, "0.35", None)], dur=1.5)}
    </circle>
    <text class="wk" x="670" y="517">FAIL-CLOSED SESSION BUS  ·  4 PEERS</text>
    {''.join(eq_bars)}
  </g>"""


def stage_decider(accent: str) -> str:
    """6.0s Pixar/MAPPA System-1 prism physics: REQ ingress -> 60° prism refraction shockwave -> curved waveguide comet -> spring-overshoot confidence bar."""
    cx, cy = 758.0, 272.0
    LOOP = 6.0

    lanes = [
        (272, "SPECIALIST", accent, "#ffe4a3", 0.000, "M812,272 C858,272 866,272 918,272"),
        (134, "DEFAULT", "#94a5be", "#dbe6f7", 0.333, "M812,272 C858,272 866,134 918,134"),
        (410, "FALLBACK", "#5cc8ff", "#d4f3ff", 0.667, "M812,272 C858,272 866,410 918,410"),
    ]
    lane_els = []
    for ly, name, col, hi, base_t, curve in lanes:
        t_shoot = base_t + 0.075
        t_hit = base_t + 0.165
        t_peak = base_t + 0.215
        t_under = base_t + 0.245
        t_settle = base_t + 0.270
        t_end = min(0.985, base_t + 0.320)

        wave_comet = comet_on_path(curve, col, LOOP, t_shoot, t_hit, width=3.8, dash=28)

        bar_kf = [
            (0.0, "36", E_LIN),
            (t_hit - 0.01, "36", E_SNAP),
            (t_peak, "168", E_OUT),
            (t_under, "148", E_SMOOTH),
            (t_settle, "158", E_LIN),
            (t_end, "36", E_LIN),
            (1.0, "36", None),
        ]
        card_kf = [
            (0.0, "0.32", E_LIN),
            (t_hit - 0.01, "0.32", E_SNAP),
            (t_hit + 0.02, "1.0", E_OUT),
            (t_settle, "0.92", E_SMOOTH),
            (t_end, "0.32", E_LIN),
            (1.0, "0.32", None),
        ]
        glow_kf = [
            (0.0, "0", E_LIN),
            (t_hit - 0.01, "0", E_SNAP),
            (t_hit + 0.02, "0.24", E_OUT),
            (t_settle, "0.14", E_SMOOTH),
            (t_end, "0", E_LIN),
            (1.0, "0", None),
        ]
        rip_end = min(0.992, t_hit + 0.11)

        lane_els.append(
            f'<path d="{curve}" fill="none" stroke="{col}" stroke-opacity="0.30" stroke-width="2.2"/>'
            f'<path d="{curve}" fill="none" stroke="{col}" stroke-width="4.0" opacity="0" filter="url(#pGlow)">'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t_shoot, "0", E_SNAP), (t_shoot + 0.03, "0.92", E_OUT), (t_settle, "0.52", E_SMOOTH), (t_end, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</path>"
            f'<path d="{curve}" fill="none" stroke="{hi}" stroke-width="1.6" opacity="0">'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t_shoot, "0", E_SNAP), (t_shoot + 0.03, "0.95", E_OUT), (t_settle, "0.35", E_SMOOTH), (t_end, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</path>"
            f"{wave_comet}"
            f'<rect x="918" y="{ly - 46}" width="212" height="92" rx="12" fill="{col}" opacity="0">'
            f'{anim_spline("opacity", glow_kf, dur=LOOP)}'
            f"</rect>"
            f'<rect x="918" y="{ly - 46}" width="212" height="92" rx="12" fill="#0b0e14" fill-opacity="0.88" stroke="{col}" stroke-width="2.2">'
            f'{anim_spline("stroke-opacity", card_kf, dur=LOOP)}'
            f"</rect>"
            f'<circle cx="942" cy="{ly - 14}" r="5" fill="none" stroke="{hi}" stroke-width="1.6" opacity="0">'
            f'{anim_spline("r", [(0.0, "5", E_LIN), (t_hit, "5", E_OUT), (rip_end, "22", E_LIN), (1.0, "22", None)], dur=LOOP)}'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t_hit, "0.95", E_OUT), (rip_end, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</circle>"
            f'<circle cx="942" cy="{ly - 14}" r="5" fill="{col}">'
            f'{anim_spline("opacity", card_kf, dur=LOOP)}'
            f"</circle>"
            f'<text class="wn" x="958" y="{ly - 8}" font-size="17.5">{name}</text>'
            f'<rect x="938" y="{ly + 14}" width="172" height="10" rx="5" fill="#171b24"/>'
            f'<rect x="938" y="{ly + 14}" width="36" height="10" rx="5" fill="{col}">'
            f'{anim_spline("width", bar_kf, dur=LOOP)}'
            f"</rect>"
            f'<rect x="938" y="{ly + 14}" width="18" height="10" rx="5" fill="{hi}" opacity="0">'
            f'{anim_spline("x", [(0.0, "938", E_LIN), (t_hit, "946", E_SNAP), (t_peak, "1088", E_OUT), (t_settle, "1076", E_LIN), (1.0, "938", None)], dur=LOOP)}'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t_hit, "0.95", E_OUT), (t_settle, "0.22", E_OUT), (t_end, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</rect>"
        )

    ingress_comets = "".join(
        comet_on_path("M608,272 L704,272", accent, LOOP, b, b + 0.068, width=3.8, dash=32)
        for b in (0.005, 0.338, 0.672)
    )

    return f"""<g>
    <rect x="594" y="44" width="562" height="512" rx="16" fill="#080a0f" fill-opacity="0.95" stroke="{accent}" stroke-opacity="0.44" stroke-width="1.8"/>
    <line x1="608" y1="272" x2="704" y2="272" stroke="{accent}" stroke-opacity="0.42" stroke-width="2.4"/>
    {ingress_comets}
    <text class="ws" x="650" y="250" text-anchor="middle" fill="{accent}">REQ</text>

    {''.join(lane_els)}

    <g>
      <circle cx="{cx:.1f}" cy="{cy:.1f}" r="50" fill="none" stroke="#ffe4a3" stroke-width="2.2" opacity="0">
        {anim_spline("r", [(0.0, "50", E_LIN), (0.07, "50", E_OUT), (0.24, "114", E_LIN), (0.40, "50", E_OUT), (0.57, "114", E_LIN), (0.74, "50", E_OUT), (0.91, "114", E_LIN), (1.0, "114", None)], dur=LOOP)}
        {anim_spline("opacity", [(0.0, "0", E_LIN), (0.07, "0.9", E_OUT), (0.24, "0", E_LIN), (0.40, "0.9", E_OUT), (0.57, "0", E_LIN), (0.74, "0.9", E_OUT), (0.91, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
      </circle>
      <circle cx="{cx:.1f}" cy="{cy:.1f}" r="69" fill="none" stroke="{accent}" stroke-opacity="0.46" stroke-width="1.6" stroke-dasharray="10 8">
        <animateTransform attributeName="transform" type="rotate" from="0 {cx:.1f} {cy:.1f}" to="360 {cx:.1f} {cy:.1f}" dur="18s" repeatCount="indefinite"/>
      </circle>
      <polygon points="{hex_points(cx, cy, 58)}" fill="#ffe4a3" opacity="0" filter="url(#pGlow)">
        {anim_spline("opacity", [(0.0, "0.08", E_LIN), (0.06, "0.08", E_SNAP), (0.09, "0.9", E_OUT), (0.20, "0.08", E_LIN), (0.39, "0.08", E_SNAP), (0.42, "0.9", E_OUT), (0.53, "0.08", E_LIN), (0.73, "0.08", E_SNAP), (0.76, "0.9", E_OUT), (0.87, "0.08", E_LIN), (1.0, "0.08", None)], dur=LOOP)}
      </polygon>
      <polygon points="{hex_points(cx, cy, 54)}" fill="#181209" stroke="{accent}" stroke-width="2.6"/>
      <polygon points="{hex_points(cx, cy, 42)}" fill="none" stroke="#ffe4a3" stroke-opacity="0.58" stroke-width="1.4" stroke-dasharray="12 8">
        {anim_transform_spline("rotate", [(0.0, f"0 {cx:.1f} {cy:.1f}", E_LIN), (0.07, f"0 {cx:.1f} {cy:.1f}", E_SNAP), (0.16, f"60 {cx:.1f} {cy:.1f}", E_LIN), (0.40, f"60 {cx:.1f} {cy:.1f}", E_SNAP), (0.49, f"120 {cx:.1f} {cy:.1f}", E_LIN), (0.74, f"120 {cx:.1f} {cy:.1f}", E_SNAP), (0.83, f"180 {cx:.1f} {cy:.1f}", E_LIN), (1.0, f"180 {cx:.1f} {cy:.1f}", None)], dur=LOOP)}
      </polygon>
      <text class="wn" x="{cx:.1f}" y="{cy - 2:.1f}" text-anchor="middle" font-size="19">SYS-1</text>
      <text class="ws" x="{cx:.1f}" y="{cy + 20:.1f}" text-anchor="middle" fill="{accent}">GATE</text>
    </g>

    <rect x="626" y="490" width="498" height="42" rx="9" fill="#0a0e14" stroke="{accent}" stroke-opacity="0.30" stroke-width="1.3"/>
    <circle cx="652" cy="511" r="4.5" fill="{accent}">
      {anim_spline("opacity", [(0.0, "0.35", E_SMOOTH), (0.5, "1", E_SMOOTH), (1.0, "0.35", None)], dur=2.0)}
    </circle>
    <text class="wk" x="670" y="517">ONE /v1/systemone PASS  ·  LOCAL FIRST</text>
  </g>"""


def build_small_tile(
    filename: str,
    fonts: dict[str, str],
    *,
    kicker: str,
    title_lines: list[str],
    subtitle: str,
    accent: str,
    seed: int,
    stage_svg: str,
    aria_label: str,
) -> None:
    """800x800 3-up pure-vector square bento card with bespoke animated centerpiece."""
    S = 800
    ivory = "#f0ede6"

    max_chars = max(len(l) for l in title_lines)
    if max_chars >= 11:
        t_size = 78
    elif len(title_lines) == 2:
        t_size = 90
    else:
        t_size = 102

    ys = [586, 684] if len(title_lines) == 2 else [668]
    kicker_y = 496
    titles = "".join(
        f'<text class="t" x="50" y="{y}" font-size="{t_size}">{esc(line)}</text>'
        for y, line in zip(ys, title_lines)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{S}" height="{S}" viewBox="0 0 {S} {S}" role="img" aria-label="{esc(aria_label)}">
<title>{esc(aria_label)}</title>
<defs>
  <style>
    {font_css(fonts, ("sora", "inter", "mono"))}
    .k {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 25px; letter-spacing: 4px; fill: {accent}; }}
    .t {{ font-family: 'Sora', system-ui, sans-serif; font-weight: 700; letter-spacing: -2.2px; fill: {ivory}; }}
    .s {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 25px; fill: #c9c6be; fill-opacity: 0.94; }}
    .mn {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 600; font-size: 20px; fill: {ivory}; }}
    .hd {{ font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 500; font-size: 17px; letter-spacing: 2.2px; fill: {accent}; }}
  </style>
  <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#0b0c12"/>
    <stop offset="100%" stop-color="#07080b"/>
  </linearGradient>
  <radialGradient id="aura" cx="400" cy="240" r="400" gradientUnits="userSpaceOnUse">
    <stop offset="0%" stop-color="{accent}" stop-opacity="0.24"/>
    <stop offset="65%" stop-color="{accent}" stop-opacity="0.06"/>
    <stop offset="100%" stop-color="{accent}" stop-opacity="0"/>
  </radialGradient>
  <filter id="sGlow" x="-80%" y="-80%" width="260%" height="260%">
    <feGaussianBlur stdDeviation="4.0"/>
  </filter>
  <clipPath id="c"><rect width="{S}" height="{S}" rx="16"/></clipPath>
</defs>

<g clip-path="url(#c)">
  <rect width="{S}" height="{S}" fill="url(#bg)"/>
  <rect width="{S}" height="{S}" fill="url(#aura)"/>
  {right_dot_matrix(S, S, accent, x_start=120, step=26, seed=seed, max_opacity=0.20)}

  {stage_svg}

  <text class="k" x="50" y="{kicker_y}">{esc(kicker)}</text>
  {titles}
  <text class="s" x="50" y="746">{esc(subtitle)}</text>

  {corner_brackets(S, S, accent, pad=18, arm=14, opacity=0.44)}
  <rect x="1.25" y="1.25" width="{S - 2.5}" height="{S - 2.5}" rx="14.75" fill="none" stroke="{accent}" stroke-opacity="0.38" stroke-width="2.5"/>
  {perimeter_comet(S, S, 16.0, accent, dur=7.2, dash_len=110, opacity=0.58)}
</g>
</svg>"""
    write_validated_svg(SMALL / filename, svg)


def stage_webmcp(accent: str) -> str:
    """5.6s causal 'Inspect -> Prove -> Calligraphy Checkmarks -> Human Seal Bloom' short film."""
    LOOP = 5.6
    mint = "#4fd1a5"
    hi = "#d6f4ff"

    xml_bars = [
        (86, 146, 168, 0.08),
        (118, 188, 226, 0.14),
        (118, 230, 268, 0.21),
        (150, 272, 198, 0.27),
        (118, 314, 240, 0.34),
        (86, 356, 152, 0.40),
    ]
    bars_svg = []
    for bx, by, bw, t_hit in xml_bars:
        bars_svg.append(
            f'<rect x="{bx}" y="{by}" width="16" height="18" rx="4" fill="{hi}" opacity="0.55"/>'
            f'<rect x="{bx + 24}" y="{by}" width="{bw - 24}" height="18" rx="5" fill="{accent}" fill-opacity="0.16">'
            f'{anim_spline("fill-opacity", [(0.0, "0.14", E_LIN), (t_hit - 0.01, "0.14", E_SNAP), (t_hit + 0.03, "0.90", E_OUT), (0.82, "0.55", E_SMOOTH), (0.94, "0.14", E_LIN), (1.0, "0.14", None)], dur=LOOP)}'
            f"</rect>"
        )

    checks = [
        (140, "SYNTAX", 0.09, accent),
        (204, "XSD 1.1", 0.18, accent),
        (268, "POLICY", 0.27, accent),
        (332, "APPROVE", 0.36, mint),
    ]
    checks_svg = []
    for cy, label, t_hit, col in checks:
        t_draw_end = t_hit + 0.06
        checks_svg.append(
            f'<rect x="472" y="{cy}" width="242" height="46" rx="9" fill="{col}" opacity="0">'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t_hit, "0", E_SNAP), (t_hit + 0.03, "0.20", E_OUT), (0.82, "0.10", E_SMOOTH), (0.94, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</rect>"
            f'<rect x="472" y="{cy}" width="242" height="46" rx="9" fill="#0b131b" fill-opacity="0.82" stroke="{col}" stroke-width="2">'
            f'{anim_spline("stroke-opacity", [(0.0, "0.26", E_LIN), (t_hit - 0.01, "0.26", E_SNAP), (t_hit + 0.03, "1.0", E_OUT), (0.82, "0.85", E_SMOOTH), (0.94, "0.26", E_LIN), (1.0, "0.26", None)], dur=LOOP)}'
            f"</rect>"
            f'<circle cx="498" cy="{cy + 23}" r="6" fill="none" stroke="{col}" stroke-width="1.6" opacity="0">'
            f'{anim_spline("r", [(0.0, "6", E_LIN), (t_hit, "6", E_OUT), (t_hit + 0.12, "20", E_LIN), (1.0, "20", None)], dur=LOOP)}'
            f'{anim_spline("opacity", [(0.0, "0", E_LIN), (t_hit, "0.95", E_OUT), (t_hit + 0.12, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
            f"</circle>"
            f'<circle cx="498" cy="{cy + 23}" r="6.5" fill="{col}">'
            f'{anim_spline("opacity", [(0.0, "0.22", E_LIN), (t_hit, "0.22", E_SNAP), (t_hit + 0.03, "1.0", E_OUT), (0.82, "0.92", E_SMOOTH), (0.94, "0.22", E_LIN), (1.0, "0.22", None)], dur=LOOP)}'
            f"</circle>"
            f'<text class="mn" x="520" y="{cy + 30}" font-size="19">{label}</text>'
            f'<path d="M676,{cy + 23} L685,{cy + 32} L701,{cy + 14}" pathLength="100" fill="none" stroke="{col}" '
            f'stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="100" stroke-dashoffset="100">'
            f'{anim_spline("stroke-dashoffset", [(0.0, "100", E_LIN), (t_hit, "100", E_SNAP), (t_draw_end, "0", E_LIN), (0.84, "0", E_SMOOTH), (0.95, "100", E_LIN), (1.0, "100", None)], dur=LOOP)}'
            f"</path>"
        )

    return f"""<g>
    <defs>
      <linearGradient id="scanCurtain" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="{accent}" stop-opacity="0"/>
        <stop offset="72%" stop-color="{accent}" stop-opacity="0.32"/>
        <stop offset="94%" stop-color="{hi}" stop-opacity="0.80"/>
        <stop offset="100%" stop-color="#ffffff" stop-opacity="1"/>
      </linearGradient>
      <linearGradient id="winSheen" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#ffffff" stop-opacity="0"/>
        <stop offset="50%" stop-color="{hi}" stop-opacity="0.22"/>
        <stop offset="100%" stop-color="#ffffff" stop-opacity="0"/>
      </linearGradient>
      <clipPath id="xsdBody"><rect x="52" y="114" width="696" height="312" rx="10"/></clipPath>
      <clipPath id="winClip"><rect x="50" y="50" width="700" height="378" rx="16"/></clipPath>
    </defs>
    <rect x="50" y="50" width="700" height="378" rx="16" fill="#080a0f" fill-opacity="0.95" stroke="{accent}" stroke-opacity="0.45" stroke-width="2"/>
    <line x1="50" y1="112" x2="750" y2="112" stroke="{accent}" stroke-opacity="0.25" stroke-width="1.5"/>
    <circle cx="82" cy="81" r="6" fill="#d16363" fill-opacity="0.8"/>
    <circle cx="104" cy="81" r="6" fill="#f0b23a" fill-opacity="0.8"/>
    <circle cx="126" cy="81" r="6" fill="#4fd1a5" fill-opacity="0.8"/>
    <text class="hd" x="154" y="87">schema.xsd  //  LOCAL</text>

    <rect x="568" y="63" width="156" height="36" rx="8" fill="{mint}" opacity="0" filter="url(#sGlow)">
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.41, "0", E_SNAP), (0.45, "0.65", E_OUT), (0.80, "0.28", E_SMOOTH), (0.93, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </rect>
    <rect x="568" y="63" width="156" height="36" rx="8" fill="#0b171b" stroke="{accent}" stroke-width="1.8">
      {anim_spline("stroke", [(0.0, accent, E_LIN), (0.41, accent, E_SNAP), (0.44, mint, E_LIN), (0.86, mint, E_SMOOTH), (0.95, accent, E_LIN), (1.0, accent, None)], dur=LOOP)}
    </rect>
    <text class="mn" x="646" y="88" text-anchor="middle" font-size="18">REV 1  ✓</text>

    <line x1="444" y1="132" x2="444" y2="404" stroke="{accent}" stroke-opacity="0.20" stroke-width="1.5"/>
    {''.join(bars_svg)}
    {''.join(checks_svg)}

    <g clip-path="url(#xsdBody)">
      <rect x="52" y="60" width="696" height="54" fill="url(#scanCurtain)" opacity="0">
        {anim_spline("y", [(0.0, "60", E_LIN), (0.04, "60", E_SMOOTH), (0.44, "370", E_LIN), (1.0, "370", None)], dur=LOOP)}
        {anim_spline("opacity", [(0.0, "0", E_LIN), (0.05, "0.95", E_SMOOTH), (0.41, "0.95", E_OUT), (0.47, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
      </rect>
    </g>

    <g clip-path="url(#winClip)">
      <g transform="skewX(-20)">
        <rect x="-120" y="50" width="130" height="378" fill="url(#winSheen)" opacity="0">
          {anim_spline("x", [(0.0, "-120", E_LIN), (0.44, "-120", E_OUT), (0.72, "960", E_LIN), (1.0, "960", None)], dur=LOOP)}
          {anim_spline("opacity", [(0.0, "0", E_LIN), (0.45, "1", E_SMOOTH), (0.70, "1", E_OUT), (0.74, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
        </rect>
      </g>
    </g>
  </g>"""


def stage_kafka(accent: str, hi: str) -> str:
    """4.8s seamless high-throughput mechanical Kafka streaming engine with nozzle ignition, multi-part data envelopes, conveyor tracks, and consumer absorption."""
    lanes = [
        (178, "P0", 2.4, [(0.00, 92, accent, hi), (0.80, 68, hi, "#ffffff"), (1.60, 82, accent, hi)]),
        (264, "P1", 1.6, [(0.15, 102, accent, hi), (0.95, 72, hi, "#ffffff")]),
        (350, "P2", 2.4, [(0.35, 76, hi, "#ffffff"), (1.15, 98, accent, hi), (1.95, 68, accent, hi)]),
    ]

    track_bg = []
    frames_svg = []
    nozzle_flashes = []
    catch_flashes = []

    for idx, (y, pname, dur, blocks) in enumerate(lanes):
        track_bg.append(
            f'<rect x="166" y="{y - 26}" width="472" height="52" rx="10" fill="#100c0a" stroke="{accent}" stroke-opacity="0.30" stroke-width="1.5"/>'
            f'<line x1="226" y1="{y}" x2="628" y2="{y}" stroke="{accent}" stroke-opacity="0.30" stroke-width="2" stroke-dasharray="10 10">'
            f'<animate attributeName="stroke-dashoffset" values="20;0" dur="0.48s" repeatCount="indefinite"/>'
            f"</line>"
            f'<rect x="174" y="{y - 17}" width="46" height="34" rx="6" fill="#1e130c" stroke="{accent}" stroke-width="1.6"/>'
            f'<text class="mn" x="197" y="{y + 7}" text-anchor="middle" font-size="18" fill="{hi}">{pname}</text>'
        )
        nozzle_flashes.append(
            f'<circle cx="152" cy="{y}" r="8" fill="{hi}" filter="url(#sGlow)">'
            f'{anim_spline("opacity", [(0.0, "0.95", E_OUT), (0.28, "0.18", E_SMOOTH), (0.50, "0.95", E_OUT), (0.82, "0.18", E_SMOOTH), (1.0, "0.95", None)], dur=dur, begin=idx * 0.2)}'
            f"</circle>"
            f'<circle cx="152" cy="{y}" r="4" fill="#ffffff"/>'
        )
        catch_flashes.append(
            f'<circle cx="648" cy="{y}" r="9" fill="{hi}" filter="url(#sGlow)">'
            f'{anim_spline("opacity", [(0.0, "0.18", E_SMOOTH), (0.35, "0.98", E_OUT), (0.65, "0.18", E_SMOOTH), (0.88, "0.92", E_OUT), (1.0, "0.18", None)], dur=dur, begin=idx * 0.25)}'
            f"</circle>"
            f'<circle cx="648" cy="{y}" r="3.8" fill="#ffffff"/>'
        )

        for beg, bw, col, cap in blocks:
            frames_svg.append(
                f'<g>'
                f'<animateTransform attributeName="transform" type="translate" values="160 0;648 0" dur="{dur:.2f}s" begin="{-beg:.2f}s" repeatCount="indefinite"/>'
                f'<rect x="-26" y="{y - 11}" width="28" height="22" rx="4" fill="url(#wakeGrad)"/>'
                f'<rect x="0" y="{y - 15}" width="{bw}" height="30" rx="6" fill="#21140c" stroke="{col}" stroke-width="1.8"/>'
                f'<rect x="{bw - 15}" y="{y - 14}" width="14" height="28" rx="4" fill="{cap}"/>'
                f'<rect x="8" y="{y - 6}" width="{max(16, bw - 32)}" height="4" rx="2" fill="{col}" fill-opacity="0.85"/>'
                f'<rect x="8" y="{y + 2}" width="{max(10, bw - 44)}" height="4" rx="2" fill="{hi}" fill-opacity="0.55"/>'
                f"</g>"
            )

    pub_bars = "".join(
        f'<rect x="{88 + k * 14}" y="318" width="8" height="36" rx="3" fill="{accent}" opacity="0.72">'
        f'{anim_spline("height", [(0.0, "14", E_SNAP), (0.4, "42", E_OUT), (0.8, "18", E_SMOOTH), (1.0, "14", None)], dur=1.2, begin=k * 0.22)}'
        f'{anim_spline("y", [(0.0, "346", E_SNAP), (0.4, "318", E_OUT), (0.8, "342", E_SMOOTH), (1.0, "346", None)], dur=1.2, begin=k * 0.22)}'
        f"</rect>"
        for k in range(4)
    )
    sub_bars = "".join(
        f'<rect x="{664 + k * 14}" y="318" width="8" height="36" rx="3" fill="{hi}" opacity="0.82">'
        f'{anim_spline("height", [(0.0, "18", E_OUT), (0.35, "46", E_SNAP), (0.72, "16", E_SMOOTH), (1.0, "18", None)], dur=1.2, begin=0.3 + k * 0.19)}'
        f'{anim_spline("y", [(0.0, "342", E_OUT), (0.35, "314", E_SNAP), (0.72, "344", E_SMOOTH), (1.0, "342", None)], dur=1.2, begin=0.3 + k * 0.19)}'
        f"</rect>"
        for k in range(4)
    )

    return f"""<g>
    <defs>
      <linearGradient id="wakeGrad" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="{accent}" stop-opacity="0"/>
        <stop offset="100%" stop-color="{accent}" stop-opacity="0.48"/>
      </linearGradient>
      <clipPath id="kafkaClip"><rect x="226" y="132" width="408" height="264" rx="8"/></clipPath>
    </defs>
    <rect x="50" y="50" width="700" height="378" rx="16" fill="#080a0f" fill-opacity="0.95" stroke="{accent}" stroke-opacity="0.45" stroke-width="2"/>
    <line x1="50" y1="112" x2="750" y2="112" stroke="{accent}" stroke-opacity="0.25" stroke-width="1.5"/>
    <circle cx="84" cy="81" r="6.5" fill="{accent}">
      {anim_spline("opacity", [(0.0, "0.35", E_SMOOTH), (0.5, "1", E_SMOOTH), (1.0, "0.35", None)], dur=1.6)}
    </circle>
    <text class="hd" x="106" y="87">BROKER STREAM  //  3 PARTITIONS</text>

    {''.join(track_bg)}
    <g clip-path="url(#kafkaClip)">{''.join(frames_svg)}</g>

    <rect x="76" y="150" width="74" height="228" rx="12" fill="#18100a" stroke="{accent}" stroke-width="2.2"/>
    <text class="mn" x="113" y="210" text-anchor="middle" fill="{hi}">PUB</text>
    {pub_bars}
    {''.join(nozzle_flashes)}

    <rect x="650" y="150" width="74" height="228" rx="12" fill="#18100a" stroke="{accent}" stroke-width="2.2">
      {anim_spline("stroke-opacity", [(0.0, "0.52", E_SMOOTH), (0.5, "1.0", E_SMOOTH), (1.0, "0.52", None)], dur=1.2)}
    </rect>
    <text class="mn" x="687" y="210" text-anchor="middle" fill="{hi}">SUB</text>
    {sub_bars}
    {''.join(catch_flashes)}
  </g>"""


def stage_qa(accent: str, hi: str) -> str:
    """6.0s Pixar/MAPPA QA short film: Cascade execution -> Bug Caught (crimson alert!) -> Reticle Lock & Laser Heal -> 100% Green Shield Victory Bloom."""
    LOOP = 6.0
    red = "#ff5a6e"
    amber = "#f5be4f"

    cx, cy = 584.0, 222.0
    bug_col, bug_row = 3, 1
    bug_cx, bug_cy = 277.0, 196.0

    cells = []
    for row in range(4):
        for col in range(6):
            x = 80 + col * 58
            y = 136 + row * 44
            t_on = 0.03 + (col + row) * 0.022
            if (col, row) == (bug_col, bug_row):
                cells.append(
                    f'<rect x="{x}" y="{y}" width="46" height="32" rx="6" fill="{accent}" stroke="{accent}" stroke-width="1.6">'
                    f'{anim_spline("fill", [(0.0, accent, E_LIN), (0.24, accent, E_SNAP), (0.26, red, E_LIN), (0.48, red, E_SNAP), (0.50, amber, E_LIN), (0.56, amber, E_SNAP), (0.58, hi, E_OUT), (0.68, accent, E_LIN), (1.0, accent, None)], dur=LOOP)}'
                    f'{anim_spline("stroke", [(0.0, accent, E_LIN), (0.24, accent, E_SNAP), (0.26, red, E_LIN), (0.48, red, E_SNAP), (0.50, amber, E_LIN), (0.56, amber, E_SNAP), (0.58, hi, E_OUT), (0.68, accent, E_LIN), (1.0, accent, None)], dur=LOOP)}'
                    f'{anim_spline("fill-opacity", [(0.0, "0.14", E_LIN), (t_on, "0.14", E_SNAP), (t_on + 0.03, "0.70", E_LIN), (0.25, "0.95", E_SMOOTH), (0.58, "1.0", E_OUT), (0.86, "0.85", E_SMOOTH), (0.96, "0.14", E_LIN), (1.0, "0.14", None)], dur=LOOP)}'
                    f"</rect>"
                    f'<circle cx="{bug_cx:.1f}" cy="{bug_cy:.1f}" r="10" fill="none" stroke="{red}" stroke-width="2.4" opacity="0">'
                    f'{anim_spline("r", [(0.0, "10", E_LIN), (0.26, "10", E_OUT), (0.42, "52", E_LIN), (1.0, "52", None)], dur=LOOP)}'
                    f'{anim_spline("opacity", [(0.0, "0", E_LIN), (0.26, "0.95", E_OUT), (0.42, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
                    f"</circle>"
                    f'<circle cx="{bug_cx:.1f}" cy="{bug_cy:.1f}" r="10" fill="none" stroke="{hi}" stroke-width="2.6" opacity="0">'
                    f'{anim_spline("r", [(0.0, "10", E_LIN), (0.58, "10", E_OUT), (0.74, "56", E_LIN), (1.0, "56", None)], dur=LOOP)}'
                    f'{anim_spline("opacity", [(0.0, "0", E_LIN), (0.58, "1.0", E_OUT), (0.74, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}'
                    f"</circle>"
                )
            else:
                cells.append(
                    f'<rect x="{x}" y="{y}" width="46" height="32" rx="6" fill="{accent}" stroke="{accent}" stroke-width="1.2" stroke-opacity="0.55">'
                    f'{anim_spline("fill-opacity", [(0.0, "0.12", E_LIN), (t_on, "0.12", E_SNAP), (t_on + 0.04, "0.68", E_LIN), (0.57, "0.62", E_SNAP), (0.62, "0.94", E_OUT), (0.86, "0.78", E_SMOOTH), (0.96, "0.12", E_LIN), (1.0, "0.12", None)], dur=LOOP)}'
                    f"</rect>"
                )

    heal_beam = f"M{cx:.1f},{cy:.1f} Q436,154 {bug_cx:.1f},{bug_cy:.1f}"
    wave = "M76,374 L176,374 L208,340 L236,398 L266,334 L296,386 L324,374 L470,374 L502,342 L530,398 L560,334 L590,384 L618,374 L724,374"

    return f"""<g>
    <rect x="50" y="50" width="700" height="378" rx="16" fill="#080a0f" fill-opacity="0.95" stroke="{accent}" stroke-opacity="0.45" stroke-width="2"/>
    <line x1="50" y1="112" x2="750" y2="112" stroke="{accent}" stroke-opacity="0.25" stroke-width="1.5"/>
    <circle cx="84" cy="81" r="6.5" fill="{accent}">
      {anim_spline("fill", [(0.0, accent, E_LIN), (0.25, accent, E_SNAP), (0.27, red, E_LIN), (0.56, red, E_SNAP), (0.58, hi, E_OUT), (1.0, accent, None)], dur=LOOP)}
    </circle>
    <text class="hd" x="106" y="87">TEST SUITE  //  VERIFICATION</text>

    <rect x="598" y="63" width="126" height="36" rx="8" fill="{accent}" opacity="0" filter="url(#sGlow)">
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.58, "0", E_SNAP), (0.63, "0.75", E_OUT), (0.88, "0.25", E_SMOOTH), (0.96, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </rect>
    <rect x="598" y="63" width="126" height="36" rx="8" fill="#0a1914" stroke="{accent}" stroke-width="1.8">
      {anim_spline("stroke", [(0.0, accent, E_LIN), (0.25, accent, E_SNAP), (0.27, red, E_LIN), (0.44, red, E_SNAP), (0.46, amber, E_LIN), (0.57, amber, E_SNAP), (0.59, hi, E_OUT), (0.88, accent, E_LIN), (1.0, accent, None)], dur=LOOP)}
    </rect>
    <text class="mn" x="661" y="88" text-anchor="middle" fill="{accent}" opacity="0.82">SCAN
      {anim_spline("opacity", [(0.0, "0.85", E_LIN), (0.24, "0.85", E_SNAP), (0.26, "0", E_LIN), (0.95, "0", E_SNAP), (0.97, "0.85", E_LIN), (1.0, "0.85", None)], dur=LOOP)}
    </text>
    <text class="mn" x="661" y="88" text-anchor="middle" fill="#ff7b8b" opacity="0">1 ERR
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.25, "0", E_SNAP), (0.27, "1", E_LIN), (0.43, "1", E_SNAP), (0.45, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </text>
    <text class="mn" x="661" y="88" text-anchor="middle" fill="#ffd166" opacity="0">HEAL
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.44, "0", E_SNAP), (0.46, "1", E_LIN), (0.56, "1", E_SNAP), (0.58, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </text>
    <text class="mn" x="661" y="88" text-anchor="middle" fill="{hi}" opacity="0">PASS ✓
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.57, "0", E_SNAP), (0.59, "1", E_LIN), (0.94, "1", E_SNAP), (0.96, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </text>

    {''.join(cells)}

    <g opacity="0">
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.28, "0", E_SNAP), (0.32, "0.95", E_LIN), (0.56, "0.95", E_OUT), (0.60, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
      <g>
        {anim_transform_spline("rotate", [(0.0, f"45 {bug_cx:.1f} {bug_cy:.1f}", E_LIN), (0.29, f"45 {bug_cx:.1f} {bug_cy:.1f}", E_SNAP), (0.37, f"0 {bug_cx:.1f} {bug_cy:.1f}", E_LIN), (1.0, f"0 {bug_cx:.1f} {bug_cy:.1f}", None)], dur=LOOP)}
        <path d="M{bug_cx - 31:.1f},{bug_cy - 15:.1f} V{bug_cy - 23:.1f} H{bug_cx - 21:.1f} M{bug_cx + 21:.1f},{bug_cy - 23:.1f} H{bug_cx + 31:.1f} V{bug_cy - 15:.1f} M{bug_cx - 31:.1f},{bug_cy + 15:.1f} V{bug_cy + 23:.1f} H{bug_cx - 21:.1f} M{bug_cx + 21:.1f},{bug_cy + 23:.1f} H{bug_cx + 31:.1f} V{bug_cy + 15:.1f}" fill="none" stroke="{amber}" stroke-width="2.2" stroke-linecap="round"/>
      </g>
    </g>

    <path d="{heal_beam}" pathLength="100" fill="none" stroke="{amber}" stroke-width="5.2" stroke-linecap="round" stroke-dasharray="36 100" opacity="0" filter="url(#sGlow)">
      {anim_spline("stroke-dashoffset", [(0.0, "100", E_LIN), (0.43, "100", E_SNAP), (0.57, "-36", E_LIN), (1.0, "-36", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.43, "0", E_OUT), (0.45, "1.0", E_SMOOTH), (0.56, "0.95", E_OUT), (0.59, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </path>
    <path d="{heal_beam}" pathLength="100" fill="none" stroke="#ffffff" stroke-width="2.4" stroke-linecap="round" stroke-dasharray="20 100" opacity="0">
      {anim_spline("stroke-dashoffset", [(0.0, "100", E_LIN), (0.43, "100", E_SNAP), (0.57, "-36", E_LIN), (1.0, "-36", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.43, "0", E_OUT), (0.45, "1", E_SMOOTH), (0.56, "0.95", E_OUT), (0.59, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </path>
    <circle r="5.5" fill="#ffffff" opacity="0">
      <animateMotion path="{heal_beam}" dur="{LOOP:.2f}s" keyPoints="0;0;1;1" keyTimes="0;0.43;0.57;1" calcMode="spline" keySplines="{E_LIN};{E_SNAP};{E_LIN}" repeatCount="indefinite"/>
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.43, "0", E_OUT), (0.45, "1", E_SMOOTH), (0.56, "1", E_OUT), (0.58, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </circle>

    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="66" fill="none" stroke="{hi}" stroke-width="2.6" opacity="0">
      {anim_spline("r", [(0.0, "66", E_LIN), (0.59, "66", E_OUT), (0.82, "114", E_LIN), (1.0, "114", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (0.59, "0.95", E_OUT), (0.82, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </circle>
    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="82" fill="none" stroke="{accent}" stroke-opacity="0.52" stroke-width="2" stroke-dasharray="14 10">
      {anim_transform_spline("rotate", [(0.0, f"0 {cx:.1f} {cy:.1f}", E_SMOOTH), (0.28, f"45 {cx:.1f} {cy:.1f}", E_SNAP), (0.46, f"225 {cx:.1f} {cy:.1f}", E_OUT), (1.0, f"360 {cx:.1f} {cy:.1f}", None)], dur=LOOP)}
    </circle>
    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="66" fill="#0a1914" stroke="{accent}" stroke-opacity="0.38" stroke-width="1.5"/>
    <path d="M584,174 L624,190 V222 C624,250 606,270 584,278 C562,270 544,250 544,222 V190 Z" fill="{accent}" stroke="{accent}" stroke-width="2.6">
      {anim_spline("fill-opacity", [(0.0, "0.14", E_LIN), (0.58, "0.14", E_SNAP), (0.63, "0.42", E_OUT), (0.88, "0.24", E_SMOOTH), (0.96, "0.14", E_LIN), (1.0, "0.14", None)], dur=LOOP)}
    </path>
    <path d="M565,226 L579,240 L607,209" pathLength="100" fill="none" stroke="{hi}" stroke-width="4.8" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="100">
      {anim_spline("stroke-dashoffset", [(0.0, "100", E_LIN), (0.58, "100", E_SNAP), (0.66, "0", E_LIN), (0.90, "0", E_SMOOTH), (0.97, "100", E_LIN), (1.0, "100", None)], dur=LOOP)}
    </path>

    <path d="{wave}" fill="none" stroke="{accent}" stroke-opacity="0.22" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="{wave}" fill="none" stroke="{hi}" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="145 615">
      <animate attributeName="stroke-dashoffset" values="760;0" dur="2.0s" repeatCount="indefinite"/>
      {anim_spline("stroke", [(0.0, hi, E_LIN), (0.25, hi, E_SNAP), (0.28, red, E_LIN), (0.56, red, E_SNAP), (0.59, hi, E_OUT), (1.0, hi, None)], dur=LOOP)}
    </path>
  </g>"""


def build_tag(slug: str, label: str, accent: str, fonts: dict[str, str], idx: int) -> None:
    """Height=40 luxury obsidian pill badge with synchronized left-to-right wave bloom, rotating diamond gem, and angled glass glint."""
    text_w = round(len(label) * 9.5)
    W = max(100, 46 + text_w)
    H = 40
    LOOP = 4.8
    t0 = 0.04 + idx * 0.10
    t_mid = t0 + 0.14
    t_end = t0 + 0.30

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">
<title>{esc(label)}</title>
<defs>
  <style>
    {font_css(fonts, ("sora",))}
    .l {{ font-family: 'Sora', system-ui, sans-serif; font-weight: 600; font-size: 15px; letter-spacing: 0.1px; fill: #f0ede6; }}
  </style>
  <clipPath id="pill"><rect x="2" y="3" width="{W - 4}" height="34" rx="17"/></clipPath>
  <linearGradient id="shine" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="#ffffff" stop-opacity="0"/>
    <stop offset="50%" stop-color="#ffffff" stop-opacity="0.34"/>
    <stop offset="100%" stop-color="#ffffff" stop-opacity="0"/>
  </linearGradient>
</defs>
<rect x="2" y="3" width="{W - 4}" height="34" rx="17" fill="#0d0e13"/>
<g clip-path="url(#pill)">
  <g transform="skewX(-20)">
    <rect x="-44" y="3" width="32" height="34" fill="url(#shine)" opacity="0">
      {anim_spline("x", [(0.0, "-44", E_LIN), (t0, "-44", E_OUT), (t_end, f"{W + 26}", E_LIN), (1.0, f"{W + 26}", None)], dur=LOOP)}
      {anim_spline("opacity", [(0.0, "0", E_LIN), (t0, "0.95", E_SMOOTH), (t_end - 0.02, "0.95", E_OUT), (t_end, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
    </rect>
  </g>
</g>
<rect x="2.75" y="3.75" width="{W - 5.5}" height="32.5" rx="16.25" fill="none" stroke="{accent}" stroke-width="1.6">
  {anim_spline("stroke-opacity", [(0.0, "0.52", E_LIN), (t0, "0.52", E_SNAP), (t_mid, "1.0", E_OUT), (t_end, "0.52", E_LIN), (1.0, "0.52", None)], dur=LOOP)}
</rect>
<circle cx="19" cy="20" r="3" fill="none" stroke="{accent}" stroke-width="1.2" opacity="0">
  {anim_spline("r", [(0.0, "3", E_LIN), (t0, "3", E_OUT), (t_end, "11", E_LIN), (1.0, "11", None)], dur=LOOP)}
  {anim_spline("opacity", [(0.0, "0", E_LIN), (t0, "0.9", E_OUT), (t_end, "0", E_LIN), (1.0, "0", None)], dur=LOOP)}
</circle>
<rect x="16" y="17" width="6" height="6" rx="1.4" fill="{accent}">
  {anim_transform_spline("rotate", [(0.0, "45 19 20", E_LIN), (t0, "45 19 20", E_SNAP), (t_mid, "135 19 20", E_LIN), (1.0, "135 19 20", None)], dur=LOOP)}
  {anim_spline("opacity", [(0.0, "0.55", E_LIN), (t0, "0.55", E_SNAP), (t_mid, "1.0", E_OUT), (t_end, "0.55", E_LIN), (1.0, "0.55", None)], dur=LOOP)}
</rect>
<text class="l" x="31" y="25.5">{esc(label)}</text>
</svg>"""
    write_validated_svg(TAGS / f"{slug}.svg", svg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build self-contained MagicBoar GitHub profile SVGs.")
    parser.add_argument(
        "--brand-dir",
        type=Path,
        default=Path(os.environ.get("MAGICBOAR_BRAND_DIR", "")),
        help="Path to public MagicBoar brand assets directory (contains assets/fonts and assets/brand-boar-*.jpg).",
    )
    args = parser.parse_args()
    brand_dir: Path = args.brand_dir
    if not brand_dir or not (brand_dir / "assets" / "brand-boar-hero.jpg").exists():
        raise SystemExit(
            "Pass --brand-dir <path> (or set MAGICBOAR_BRAND_DIR) pointing to the directory containing assets/brand-boar-hero.jpg."
        )

    for d in (ASSETS, TILES, SMALL, TAGS):
        d.mkdir(parents=True, exist_ok=True)

    fonts = load_fonts(brand_dir)
    emblem_crop = load_emblem_cropped(brand_dir)

    build_hero(brand_dir, fonts)
    build_flagship_magicboar(brand_dir, fonts, emblem_crop)

    build_half_tile(
        "hermes-intercom.svg",
        fonts,
        kicker="HERMES AGENT PLUGIN",
        title_lines=["Hermes", "Intercom"],
        sub_lines=["Cross-session discovery and", "inter-agent messaging for Hermes."],
        footer="github.com/greqone/hermes-intercom",
        accent="#3fb5a5",
        seed=201,
        stage_svg=stage_intercom("#3fb5a5", "#9bf5e8"),
        aria_label="Hermes Intercom: cross-session discovery and inter-agent messaging plugin for Hermes Agent.",
    )

    build_half_tile(
        "hermes-decider.svg",
        fonts,
        kicker="SYSTEM-1 AUTO-ROUTER",
        title_lines=["Hermes", "Decider"],
        sub_lines=["Local-first subagent routing", "in one /v1/systemone pass."],
        footer="github.com/greqone/hermes-decider",
        accent="#f0b23a",
        seed=202,
        stage_svg=stage_decider("#f0b23a"),
        aria_label="Hermes Decider: local-first System-1 auto-router for Hermes Agent subagent delegation.",
    )

    build_small_tile(
        "przedwysylka-webmcp.svg",
        fonts,
        kicker="WEBMCP LAB",
        title_lines=["PrzedWysylka", "WebMCP"],
        subtitle="Schema proves. Human approves.",
        accent="#5cc8ff",
        seed=301,
        stage_svg=stage_webmcp("#5cc8ff"),
        aria_label="PrzedWysylka WebMCP Lab: browser-local XML/XSD validation workbench.",
    )

    build_small_tile(
        "kafka-connector.svg",
        fonts,
        kicker="PYQT DESKTOP GUI",
        title_lines=["Kafka", "Connector"],
        subtitle="Topics, producers & attitude.",
        accent="#e5884a",
        seed=302,
        stage_svg=stage_kafka("#e5884a", "#ffd8b4"),
        aria_label="MagicBoar Kafka Connector: PyQt desktop GUI for managing Kafka topics, producers and consumers.",
    )

    build_small_tile(
        "greqone-test.svg",
        fonts,
        kicker="QA ENGINEERING",
        title_lines=["GreQonE", "TEST"],
        subtitle="15+ yrs quality & test systems.",
        accent="#4fd1a5",
        seed=303,
        stage_svg=stage_qa("#4fd1a5", "#c7ffea"),
        aria_label="GreQonE TEST: quality engineering and test automation practice.",
    )

    stack = [
        ("python", "Python", "#da9b2f"),
        ("typescript", "TypeScript", "#5cc8ff"),
        ("playwright", "Playwright", "#4fd1a5"),
        ("fastapi", "FastAPI", "#3fb5a5"),
        ("hermes-agent", "Hermes Agent", "#f0b23a"),
        ("local-ai", "Local AI", "#e5884a"),
    ]
    for i, (slug, label, col) in enumerate(stack):
        build_tag(slug, label, col, fonts, idx=i)

    total = 0
    for p in sorted(ASSETS.rglob("*.svg")):
        sz = p.stat().st_size
        total += sz
        print(f"wrote {p.relative_to(ROOT)} ({sz / 1024:.1f} KiB) [XML+SMIL OK]")
    print(f"TOTAL: {total / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
