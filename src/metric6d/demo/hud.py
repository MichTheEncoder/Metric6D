"""Crisp TrueType HUD overlays, glassmorphism captions, PiP CAD cards, and title slates."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=32)
def _load_font(size: int, style: str = "sans_bold") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Resolve clean sans/mono/CJK TrueType fonts without hardcoded personal paths."""
    home_fonts = Path.home() / ".local" / "share" / "fonts"
    candidates = {
        "sans_bold": [
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ],
        "sans": [
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ],
        "mono": [
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
        ],
        "cjk": [
            home_fonts / "NotoSansSC-Regular.ttf",
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ],
    }
    for path in candidates.get(style, candidates["sans_bold"]):
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _pick_font(text: str, size: int, style: str = "sans_bold"):
    if any(ord(ch) > 127 and not (0x00B0 <= ord(ch) <= 0x00FF or 0x2010 <= ord(ch) <= 0x21FF) for ch in text):
        return _load_font(size, "cjk")
    return _load_font(size, style)


def _rounded_panel(
    canvas: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    fill_rgb: tuple[int, int, int] = (10, 15, 25),
    alpha: float = 0.76,
    border_rgb: tuple[int, int, int] = (65, 92, 128),
    border_alpha: float = 0.65,
    radius: int = 12,
    blur_bg: bool = True,
) -> np.ndarray:
    """Alpha-blend a frosted dark-glass rounded rectangle onto an RGB uint8 canvas."""
    h, w = canvas.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return canvas

    pw, ph = x2 - x1, y2 - y1
    roi = canvas[y1:y2, x1:x2]
    if blur_bg and min(pw, ph) >= 12:
        bg_roi = cv2.GaussianBlur(roi, (0, 0), sigmaX=6.0)
    else:
        bg_roi = roi

    mask_im = Image.new("L", (pw, ph), 0)
    draw = ImageDraw.Draw(mask_im)
    r = min(radius, pw // 2, ph // 2)
    draw.rounded_rectangle((0, 0, pw - 1, ph - 1), radius=r, fill=255)
    mask = (np.asarray(mask_im, dtype=np.float32) / 255.0)[..., None]

    fill = np.asarray(fill_rgb, dtype=np.float32)
    blended = bg_roi.astype(np.float32) * (1.0 - alpha) + fill * alpha
    out_roi = roi.astype(np.float32) * (1.0 - mask) + blended * mask

    border_im = Image.new("L", (pw, ph), 0)
    bdraw = ImageDraw.Draw(border_im)
    bdraw.rounded_rectangle((0, 0, pw - 1, ph - 1), radius=r, outline=255, width=1)
    bmask = (np.asarray(border_im, dtype=np.float32) / 255.0)[..., None] * border_alpha
    bcol = np.asarray(border_rgb, dtype=np.float32)
    out_roi = out_roi * (1.0 - bmask) + bcol * bmask

    canvas[y1:y2, x1:x2] = np.clip(np.rint(out_roi), 0, 255).astype(np.uint8)
    return canvas


def draw_glass_pill(
    canvas: np.ndarray,
    text: str,
    xy: tuple[int, int],
    *,
    font_size: int = 22,
    text_color: tuple[int, int, int] = (238, 246, 255),
    dot_color: tuple[int, int, int] | None = (0, 229, 255),
    border_color: tuple[int, int, int] = (58, 92, 128),
    pad_x: int = 18,
    pad_y: int = 10,
    align: str = "left",
) -> tuple[int, int, int, int]:
    """Draw a sleek frosted pill badge and return its bounding box."""
    font = _pick_font(text, font_size, "sans_bold")
    probe = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    tb = probe.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    dot_w = 22 if dot_color is not None else 0
    pw = tw + dot_w + 2 * pad_x
    ph = th + 2 * pad_y

    x, y = xy
    if align == "center":
        x = int(round(x - 0.5 * pw))
    elif align == "right":
        x = int(round(x - pw))

    _rounded_panel(canvas, (x, y, x + pw, y + ph), border_rgb=border_color, radius=ph // 2)
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    tx = x + pad_x
    if dot_color is not None:
        cy = y + ph // 2
        r = max(4, font_size // 4)
        draw.ellipse((tx, cy - r, tx + 2 * r, cy + r), fill=dot_color)
        tx += dot_w
    ty = y + (ph - th) // 2 - tb[1]
    draw.text((tx, ty), text, font=font, fill=text_color)
    canvas[:] = np.asarray(pil)
    return (x, y, x + pw, y + ph)


def draw_stage_caption(
    canvas: np.ndarray,
    title: str,
    subtitle: str | None = None,
    *,
    accent: tuple[int, int, int] = (0, 229, 255),
    bottom_margin: int = 36,
    opacity: float = 1.0,
) -> np.ndarray:
    """Draw a clean bottom-center cinema caption pill."""
    if opacity <= 0.02:
        return canvas
    base = canvas.copy() if opacity < 0.99 else canvas
    h, w = base.shape[:2]
    f_title = _pick_font(title, 30, "sans_bold")
    f_sub = _pick_font(subtitle, 19, "sans") if subtitle else None

    probe = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    tb1 = probe.textbbox((0, 0), title, font=f_title)
    tw1, th1 = tb1[2] - tb1[0], tb1[3] - tb1[1]
    tw2, th2 = 0, 0
    if subtitle and f_sub is not None:
        tb2 = probe.textbbox((0, 0), subtitle, font=f_sub)
        tw2, th2 = tb2[2] - tb2[0], tb2[3] - tb2[1]

    pad_x, pad_y = 34, 15
    gap = 7 if subtitle else 0
    pw = max(tw1, tw2) + 2 * pad_x
    ph = th1 + th2 + gap + 2 * pad_y
    x1 = (w - pw) // 2
    y2 = h - bottom_margin
    y1 = y2 - ph

    _rounded_panel(base, (x1, y1, x1 + pw, y2), alpha=0.80, border_rgb=accent, border_alpha=0.55, radius=16)

    pil = Image.fromarray(base)
    draw = ImageDraw.Draw(pil)
    # Thin glowing accent bar along top-center of pill
    bar_w = min(96, pw // 3)
    draw.rounded_rectangle(
        (w // 2 - bar_w // 2, y1 + 1, w // 2 + bar_w // 2, y1 + 4),
        radius=2,
        fill=accent,
    )
    ty1 = y1 + pad_y - tb1[1]
    draw.text(((w - tw1) // 2 - tb1[0], ty1), title, font=f_title, fill=(244, 248, 255))
    if subtitle and f_sub is not None:
        ty2 = y1 + pad_y + th1 + gap - tb2[1]
        draw.text(((w - tw2) // 2 - tb2[0], ty2), subtitle, font=f_sub, fill=(168, 192, 222))
    rendered = np.asarray(pil)

    if opacity < 0.99:
        cv2.addWeighted(rendered, float(opacity), canvas, 1.0 - float(opacity), 0.0, dst=canvas)
    else:
        canvas[:] = rendered
    return canvas


def draw_telemetry_hud(
    canvas: np.ndarray,
    *,
    scene_tag: str,
    mode_tag: str,
    accent: tuple[int, int, int] = (0, 229, 255),
    metrics: list[tuple[str, str]] | None = None,
    progress: float | None = None,
) -> np.ndarray:
    """Draw minimal top-left scene badge, top-right telemetry metrics, and slim progress bar."""
    h, w = canvas.shape[:2]
    # Top-left scene & mode pill
    draw_glass_pill(
        canvas,
        f"{scene_tag}  |  {mode_tag}",
        (32, 26),
        font_size=21,
        dot_color=accent,
        border_color=accent,
    )

    # Top-right compact metric strip
    if metrics:
        f_k = _load_font(15, "mono")
        f_v = _load_font(21, "mono")
        probe = ImageDraw.Draw(Image.new("RGB", (4, 4)))
        col_widths = []
        for k, v in metrics:
            wk = probe.textbbox((0, 0), k, font=f_k)[2]
            wv = probe.textbbox((0, 0), v, font=f_v)[2]
            col_widths.append(max(wk, wv) + 28)
        pw = sum(col_widths) + 20
        ph = 58
        x2 = w - 32
        x1 = x2 - pw
        y1 = 24
        _rounded_panel(canvas, (x1, y1, x2, y1 + ph), alpha=0.76, border_rgb=(64, 92, 128), radius=12)
        pil = Image.fromarray(canvas)
        draw = ImageDraw.Draw(pil)
        cx = x1 + 18
        for idx, ((k, v), cw) in enumerate(zip(metrics, col_widths)):
            if idx > 0:
                draw.line((cx - 10, y1 + 12, cx - 10, y1 + ph - 12), fill=(48, 66, 94), width=1)
            draw.text((cx, y1 + 8), k, font=f_k, fill=(142, 168, 200))
            draw.text((cx, y1 + 27), v, font=f_v, fill=(240, 248, 255))
            cx += cw
        canvas[:] = np.asarray(pil)

    if progress is not None:
        p = float(np.clip(progress, 0.0, 1.0))
        bar_y = h - 4
        canvas[bar_y:, :] = (16, 22, 34)
        fill_w = int(round(p * w))
        if fill_w > 0:
            canvas[bar_y:, :fill_w] = accent
    return canvas


def draw_cad_pip_card(
    canvas: np.ndarray,
    pip_rgb: np.ndarray,
    *,
    title: str = "3D CAD PROMPT",
    corner: str = "bottom_right",
    accent: tuple[int, int, int] = (0, 229, 255),
    margin: int = 32,
) -> np.ndarray:
    """Place a sleek framed 3D CAD Picture-in-Picture card in a corner."""
    h, w = canvas.shape[:2]
    ph, pw = pip_rgb.shape[:2]
    header_h = 30
    pad = 8
    box_w = pw + 2 * pad
    box_h = ph + header_h + 2 * pad

    if corner == "bottom_right":
        x1, y1 = w - margin - box_w, h - margin - box_h - 8
    elif corner == "bottom_left":
        x1, y1 = margin, h - margin - box_h - 8
    elif corner == "top_right":
        x1, y1 = w - margin - box_w, margin + 74
    else:
        x1, y1 = margin, margin + 74

    _rounded_panel(canvas, (x1, y1, x1 + box_w, y1 + box_h), alpha=0.84, border_rgb=accent, border_alpha=0.6, radius=14)
    canvas[y1 + header_h + pad : y1 + header_h + pad + ph, x1 + pad : x1 + pad + pw] = pip_rgb

    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    font = _load_font(15, "mono")
    draw.text((x1 + pad + 4, y1 + 9), title, font=font, fill=accent)
    canvas[:] = np.asarray(pil)
    return canvas


def render_title_card(
    canvas_hw: tuple[int, int],
    title: str,
    subtitle: str,
    tags: list[str],
    *,
    progress: float = 0.5,
    accent: tuple[int, int, int] = (0, 229, 255),
    kicker: str = "METRIC6D  ·  ZERO-SHOT RGB 6DoF",
) -> np.ndarray:
    """Render a minimalist cinema dark title or closing card with subtle fade-in/out."""
    h, w = canvas_hw
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - 0.5 * w) / (0.65 * w)
    ny = (yy - 0.45 * h) / (0.65 * h)
    r2 = np.clip(nx * nx + ny * ny, 0.0, 1.5)
    bg = np.array([18.0, 26.0, 46.0]) * (1.0 - r2[..., None] / 1.5) + np.array([5.0, 7.0, 12.0]) * (r2[..., None] / 1.5)

    # Subtle architectural dot grid
    canvas = np.clip(np.rint(bg), 0, 255).astype(np.uint8)
    canvas[24::48, 24::48] = np.clip(canvas[24::48, 24::48].astype(np.int32) + 18, 0, 255).astype(np.uint8)

    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)

    f_kicker = _load_font(22, "mono")
    f_title = _pick_font(title, 66, "sans_bold")
    f_sub = _pick_font(subtitle, 28, "sans")
    f_tag = _load_font(20, "mono")

    kw = draw.textbbox((0, 0), kicker, font=f_kicker)[2]
    draw.text(((w - kw) // 2, int(h * 0.31)), kicker, font=f_kicker, fill=accent)

    tb = draw.textbbox((0, 0), title, font=f_title)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    draw.text(((w - tw) // 2 - tb[0], int(h * 0.39) - tb[1]), title, font=f_title, fill=(246, 250, 255))

    # Animated glowing horizontal divider
    line_half = int(260 * min(1.0, progress * 3.0))
    ly = int(h * 0.51)
    draw.rectangle((w // 2 - line_half, ly, w // 2 + line_half, ly + 3), fill=accent)

    sb = draw.textbbox((0, 0), subtitle, font=f_sub)
    sw = sb[2] - sb[0]
    draw.text(((w - sw) // 2 - sb[0], int(h * 0.55) - sb[1]), subtitle, font=f_sub, fill=(182, 204, 232))

    # Metric / capability tags row
    if tags:
        tag_gap = 20
        widths = [draw.textbbox((0, 0), t, font=f_tag)[2] + 34 for t in tags]
        total_w = sum(widths) + tag_gap * (len(tags) - 1)
        cx = (w - total_w) // 2
        ty = int(h * 0.65)
        for tag, tw_i in zip(tags, widths):
            draw.rounded_rectangle((cx, ty, cx + tw_i, ty + 42), radius=21, fill=(18, 28, 46), outline=(56, 94, 134), width=1)
            tb_i = draw.textbbox((0, 0), tag, font=f_tag)
            draw.text((cx + 17 - tb_i[0], ty + 11 - tb_i[1]), tag, font=f_tag, fill=(218, 234, 252))
            cx += tw_i + tag_gap

    out = np.asarray(pil)
    # Smooth fade-in at start and fade-out at end
    fade = 1.0
    if progress < 0.18:
        fade = progress / 0.18
    elif progress > 0.82:
        fade = (1.0 - progress) / 0.18
    if fade < 0.999:
        out = np.clip(np.rint(out.astype(np.float32) * max(0.0, fade)), 0, 255).astype(np.uint8)
    return out

