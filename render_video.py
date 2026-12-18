import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(BASE_DIR, "pylibs")):
    sys.path.insert(0, os.path.join(BASE_DIR, "pylibs"))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import imageio_ffmpeg

W, H = 1920, 1080
GW, GH = 480, 270  # Quarter-res optical bloom layer (fast & lush)
FPS = 30

# First 30 real non-trivial Riemann zeta zero imaginary parts (gamma_n)
RIEMANN_ZEROS = [
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
    37.586178, 40.918719, 43.327073, 48.005151, 49.773832,
    52.970321, 56.446248, 59.347044, 60.831779, 65.112544,
    67.079811, 69.546402, 72.067158, 75.704691, 77.144840,
    79.337375, 82.910381, 84.735493, 87.425275, 88.809111,
    92.491899, 94.651344, 95.870634, 98.831194, 101.317851,
]

# Primes up to 105
def _sieve(n):
    s = [True] * (n + 1)
    s[0] = s[1] = False
    for i in range(2, int(n**0.5) + 1):
        if s[i]:
            for j in range(i * i, n + 1, i):
                s[j] = False
    return [i for i, v in enumerate(s) if v]

PRIMES_105 = _sieve(105)
PRIME_SET = set(PRIMES_105)


def pi_exact(x):
    """Exact prime counting function pi(x) for x >= 0."""
    c = 0
    for p in PRIMES_105:
        if p <= x:
            c += 1
        else:
            break
    return c


def li_approx(x):
    """Riemann's smooth R(x) ≈ Li(x) - 0.5*Li(sqrt(x)), passing dead-center through pi(x)."""
    if x < 2.0:
        return 0.0
    def _li(v):
        if v <= 1.05:
            return 0.0
        n = 36
        a = 1.451369234883381  # Ramanujan-Soldner constant (Li(mu)=0)
        h = (v - a) / n
        s = 0.0
        for i in range(n):
            t = a + (i + 0.5) * h
            s += 1.0 / math.log(t)
        return s * h
    return _li(x) - 0.5 * _li(math.sqrt(x))


# Precompute pi(x) and R(x) on dense grid x in [1.5, 100.0]
X_GRID = np.linspace(1.5, 100.0, 420)
PI_GRID = np.array([pi_exact(x) for x in X_GRID], dtype=np.float64)
LI_GRID = np.array([li_approx(x) for x in X_GRID], dtype=np.float64)
ERR_GRID = PI_GRID - LI_GRID  # oscillates symmetrically around 0 in [-1.5, +1.5]

# Precompute wave basis for Riemann explicit-formula-inspired superposition
# Map u in [0, 1] -> x in [2.5, 100.0] using log-like spacing so oscillations look super musical
U_WAVE = np.linspace(0.0, 1.0, 320)
X_WAVE = 2.5 + 97.5 * U_WAVE
LN_X_WAVE = np.log(X_WAVE)
# Target error on U_WAVE
ERR_WAVE = np.array([pi_exact(x) - li_approx(x) for x in X_WAVE], dtype=np.float64)

# Individual zero waves: -cos(gamma_k * ln(x)) / sqrt(0.25 + gamma_k^2) * scale
ZERO_WAVES = []
for g in RIEMANN_ZEROS:
    # Amplitude scaled so superposition smoothly builds into ERR_WAVE
    w_k = -np.cos(g * LN_X_WAVE) * (14.0 / math.sqrt(0.25 + g * g))
    ZERO_WAVES.append(w_k)
ZERO_WAVES = np.array(ZERO_WAVES, dtype=np.float64)


# --- Easing functions ---
def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else (hi if v > hi else v)


def ease_in_out_cubic(x):
    x = clamp(x)
    return 4 * x * x * x if x < 0.5 else 1 - pow(-2 * x + 2, 3) / 2


def ease_out_expo(x):
    x = clamp(x)
    return 1.0 if x >= 1.0 else 1.0 - pow(2.0, -10.0 * x)


def ease_out_cubic(x):
    x = clamp(x)
    return 1.0 - pow(1.0 - x, 3)


def ease_out_back(x, s=1.70158):
    x = clamp(x)
    t = x - 1.0
    return 1.0 + (s + 1.0) * t * t * t + s * t * t


def ease_spring(x):
    """Snappy elastic spring settle from 0 to 1."""
    x = clamp(x)
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return 1.0 - math.exp(-7.5 * x) * math.cos(14.0 * x)


def lerp(a, b, t):
    return a + (b - a) * t


def rgba(rgb, a):
    return (rgb[0], rgb[1], rgb[2], int(clamp(a) * 255))


# Palette
BG_DARK = (8, 12, 24)
CYAN = (56, 189, 248)
CYAN_BRIGHT = (125, 211, 252)
GOLD = (251, 191, 36)
GOLD_PALE = (253, 230, 138)
VIOLET = (167, 139, 250)
INDIGO = (129, 140, 248)
ROSE = (251, 113, 133)
RED_ALERT = (244, 63, 94)
EMERALD = (52, 211, 153)
WHITE = (248, 250, 252)
SLATE = (148, 163, 184)
MUTED = (71, 85, 105)


# --- Worker-global resources (initialized once per process) ---
_BG_BASE = None
_STARS = None
_FONTS = None
_TIMELINE = None


def init_worker():
    global _BG_BASE, _STARS, _FONTS, _TIMELINE
    with open(os.path.join(BASE_DIR, "timeline.json"), "r", encoding="utf-8") as f:
        _TIMELINE = json.load(f)

    # Precompute deep cosmic radial gradient background (1920x1080 uint8 RGB)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W * 0.5) / (W * 0.65)
    dy = (yy - H * 0.48) / (H * 0.65)
    r2 = dx * dx + dy * dy
    glow = np.exp(-r2 * 1.4)
    # Subtle top-right violet tint, center deep navy-blue
    bg = np.zeros((H, W, 3), dtype=np.float32)
    bg[:, :, 0] = 7.0 + 12.0 * glow
    bg[:, :, 1] = 11.0 + 21.0 * glow
    bg[:, :, 2] = 22.0 + 38.0 * glow
    # Subtle vignette
    vig = np.clip(1.0 - 0.25 * r2, 0.7, 1.0)
    bg *= vig[:, :, None]
    _BG_BASE = np.clip(bg, 0, 255).astype(np.uint8)

    # Deterministic starfield (x, y, size, speed, phase, color_idx)
    rng = np.random.default_rng(1859)
    n_stars = 95
    _STARS = np.column_stack([
        rng.uniform(0, W, n_stars),
        rng.uniform(0, H, n_stars),
        rng.uniform(1.0, 2.6, n_stars),
        rng.uniform(3.0, 14.0, n_stars),
        rng.uniform(0, 2 * math.pi, n_stars),
        rng.integers(0, 3, n_stars),
    ])

    # Load crisp Windows fonts
    f_bold = r"C:\Windows\Fonts\msyhbd.ttc"
    f_reg = r"C:\Windows\Fonts\msyh.ttc"
    f_mono = r"C:\Windows\Fonts\consolab.ttf"
    _FONTS = {
        "title": ImageFont.truetype(f_bold, 92),
        "h1": ImageFont.truetype(f_bold, 54),
        "h2": ImageFont.truetype(f_bold, 36),
        "body": ImageFont.truetype(f_reg, 30),
        "sub": ImageFont.truetype(f_reg, 33),
        "small": ImageFont.truetype(f_reg, 24),
        "small_xs": ImageFont.truetype(f_reg, 19),
        "badge": ImageFont.truetype(f_bold, 22),
        "mono_lg": ImageFont.truetype(f_mono, 54),
        "mono_md": ImageFont.truetype(f_mono, 30),
        "mono_sm": ImageFont.truetype(f_mono, 22),
        "mono_xs": ImageFont.truetype(f_mono, 18),
    }


def draw_centered_text(draw, xy, text, font, fill, anchor="mm"):
    draw.text(xy, text, font=font, fill=fill, anchor=anchor)


def draw_glow_line(draw, gdraw, p1, p2, color, width=3, alpha=1.0, glow_scale=0.8):
    if alpha <= 0.01:
        return
    draw.line([p1, p2], fill=rgba(color, alpha), width=width)
    gdraw.line(
        [(p1[0] * 0.25, p1[1] * 0.25), (p2[0] * 0.25, p2[1] * 0.25)],
        fill=rgba(color, alpha * glow_scale),
        width=max(2, int(width * 0.55)),
    )


def draw_glow_polyline(draw, gdraw, pts, color, width=3, alpha=1.0, glow_scale=0.75):
    if alpha <= 0.01 or len(pts) < 2:
        return
    draw.line(pts, fill=rgba(color, alpha), width=width, joint="curve")
    gpts = [(x * 0.25, y * 0.25) for (x, y) in pts]
    gdraw.line(gpts, fill=rgba(color, alpha * glow_scale), width=max(2, int(width * 0.5)))


def draw_glow_dot(draw, gdraw, cx, cy, r, color, alpha=1.0, core_white=True, glow_r=None):
    if alpha <= 0.01 or r <= 0.2:
        return
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgba(color, alpha))
    if core_white and r >= 4:
        cr = r * 0.45
        draw.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], fill=rgba(WHITE, alpha * 0.9))
    gr = (glow_r if glow_r is not None else r * 2.2) * 0.25
    gx, gy = cx * 0.25, cy * 0.25
    gdraw.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=rgba(color, alpha * 0.9))


def draw_ripple(draw, gdraw, cx, cy, progress, max_r, color, alpha=1.0):
    if progress <= 0.0 or progress >= 1.0 or alpha <= 0.01:
        return
    p = ease_out_cubic(progress)
    r = p * max_r
    a = (1.0 - p) * alpha
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=rgba(color, a), width=2)
    gx, gy, gr = cx * 0.25, cy * 0.25, r * 0.25
    gdraw.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], outline=rgba(color, a * 0.7), width=2)


def draw_chapter_pill(draw, text, alpha):
    if alpha <= 0.01:
        return
    x0, y0 = 64, 48
    bbox = draw.textbbox((0, 0), text, font=_FONTS["badge"])
    tw = bbox[2] - bbox[0]
    pw = tw + 44
    ph = 42
    draw.rounded_rectangle(
        [x0, y0, x0 + pw, y0 + ph],
        radius=21,
        fill=rgba((18, 28, 52), 0.78 * alpha),
        outline=rgba(CYAN, 0.45 * alpha),
        width=2,
    )
    # Small indicator dot
    draw.ellipse([x0 + 16, y0 + 16, x0 + 26, y0 + 26], fill=rgba(GOLD, alpha))
    draw.text((x0 + 36, y0 + ph / 2), text, font=_FONTS["badge"], fill=rgba(WHITE, 0.92 * alpha), anchor="lm")


def draw_subtitle(draw, t):
    """Draw crisp, cinematic bottom subtitle synced with timeline.json."""
    active_seg = None
    alpha = 0.0
    for seg in _TIMELINE["segments"]:
        if seg["start"] - 0.15 <= t <= seg["end"] + 0.25:
            active_seg = seg
            if t < seg["start"] + 0.2:
                alpha = clamp((t - (seg["start"] - 0.15)) / 0.35)
            elif t > seg["end"] - 0.05:
                alpha = clamp(((seg["end"] + 0.25) - t) / 0.30)
            else:
                alpha = 1.0
            break
    if not active_seg or alpha <= 0.01:
        return

    text = active_seg["text"]
    # Split long Chinese sentences cleanly into 2 balanced lines if > 30 chars
    lines = [text]
    if len(text) > 30:
        # Try splitting at punctuation near middle
        mid = len(text) // 2
        best_idx = -1
        best_dist = 999
        for ch_i, ch in enumerate(text):
            if ch in "，。：；——、？":
                d = abs(ch_i - mid)
                if d < best_dist and 8 < ch_i < len(text) - 6:
                    best_dist = d
                    best_idx = ch_i
        if best_idx != -1:
            lines = [text[:best_idx + 1], text[best_idx + 1:]]
        else:
            lines = [text[:mid], text[mid:]]

    # Subtitle frosted capsule at bottom
    line_h = 44
    total_h = len(lines) * line_h + 24
    max_w = 0
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=_FONTS["sub"])
        max_w = max(max_w, bb[2] - bb[0])
    box_w = min(W - 140, max_w + 64)
    bx0 = (W - box_w) / 2
    by1 = H - 36
    by0 = by1 - total_h

    draw.rounded_rectangle(
        [bx0, by0, bx0 + box_w, by1],
        radius=16,
        fill=rgba((6, 10, 20), 0.72 * alpha),
        outline=rgba((148, 163, 184), 0.18 * alpha),
        width=1,
    )
    for i, ln in enumerate(lines):
        cy = by0 + 12 + (i + 0.5) * line_h
        # Subtle shadow + crisp text
        draw.text((W / 2 + 1, cy + 1), ln, font=_FONTS["sub"], fill=rgba((0, 0, 0), 0.7 * alpha), anchor="mm")
        draw.text((W / 2, cy), ln, font=_FONTS["sub"], fill=rgba(WHITE, 0.96 * alpha), anchor="mm")


def render_frame(frame_idx: int) -> np.ndarray:
    t = frame_idx / FPS

    # Main RGBA overlay & quarter-res bloom layer
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    glow_img = Image.new("RGBA", (GW, GH), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow_img)

    # Drifting starfield (accelerates upward during Act 6 fly-through!)
    fly_boost = 0.0
    if 90.0 <= t <= 102.0:
        if t < 96.5:
            fly_boost = ease_in_out_cubic((t - 90.0) / 3.0) * 650.0
        else:
            fly_boost = (1.0 - ease_in_out_cubic((t - 96.5) / 4.5)) * 650.0
    star_y_shift = t * 8.0 + max(0.0, (t - 90.0)) * fly_boost * 0.45

    star_colors = [(186, 230, 253), (254, 240, 138), (196, 181, 253)]
    for s in _STARS:
        sx = (s[0] + math.sin(t * 0.15 + s[4]) * 6.0) % W
        sy = (s[1] + star_y_shift * (s[3] / 10.0)) % H
        twinkle = 0.22 + 0.20 * math.sin(t * 1.8 + s[4])
        col = star_colors[int(s[5])]
        r = s[2]
        if fly_boost > 40.0:
            # Speed streaks during cosmic fly-through!
            streak = min(45.0, fly_boost * 0.05 * (s[3] / 10.0))
            draw.line([(sx, sy - streak), (sx, sy + streak)], fill=rgba(col, twinkle * 1.4), width=max(1, int(r)))
        else:
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=rgba(col, twinkle))

    # =========================================================================
    # ACT 1A (0.00 - 8.60s): OPENING TITLE -> MORPHS INTO NUMBER LINE
    # =========================================================================
    if t < 8.80:
        intro_in = ease_out_expo(t / 1.4)
        intro_out = 1.0 - ease_in_out_cubic((t - 7.10) / 1.25)
        a_title = intro_in * intro_out

        # Golden vertical light beam foreshadowing Critical Line -> fades into horizontal axis
        beam_out = 1.0 - ease_in_out_cubic((t - 6.80) / 1.40)
        if beam_out > 0.01:
            beam_h = ease_out_expo(t / 1.1) * H * 0.42
            draw_glow_line(draw, gdraw, (W / 2, H * 0.46 - beam_h), (W / 2, H * 0.46 + beam_h), GOLD, width=3, alpha=0.35 * beam_out)

        # Horizontal hairline grows under title and MORPHS directly into the number line at y=520!
        line_morph = ease_in_out_cubic((t - 7.20) / 1.35)
        line_y = lerp(H * 0.49, 520.0, line_morph)
        line_half_w = lerp(340.0 * ease_out_expo((t - 0.3) / 1.0), 800.0, line_morph)
        line_col = (
            int(lerp(GOLD[0], CYAN_BRIGHT[0], line_morph)),
            int(lerp(GOLD[1], CYAN_BRIGHT[1], line_morph)),
            int(lerp(GOLD[2], CYAN_BRIGHT[2], line_morph)),
        )
        if line_half_w > 2:
            draw_glow_line(draw, gdraw, (W / 2 - line_half_w, line_y), (W / 2 + line_half_w, line_y), line_col, width=3, alpha=0.85)

        if a_title > 0.01:
            y_off = (1.0 - intro_in) * 35.0 - (1.0 - intro_out) * 28.0
            draw_centered_text(draw, (W / 2, H * 0.39 + y_off), "黎 曼 猜 想", _FONTS["title"], rgba(WHITE, a_title))
            draw_centered_text(draw, (W / 2, H * 0.55 + y_off), "THE RIEMANN HYPOTHESIS  ·  1859", _FONTS["mono_md"], rgba(GOLD_PALE, a_title * 0.9))

            # Pill badge: $1,000,000 Millennium Prize
            b_in = ease_out_cubic((t - 1.0) / 0.8) * intro_out
            if b_in > 0.01:
                bx, by = W / 2, H * 0.64 + (1.0 - b_in) * 18.0
                draw.rounded_rectangle([bx - 210, by - 24, bx + 210, by + 24], radius=24,
                                       fill=rgba((30, 41, 72), 0.75 * b_in), outline=rgba(GOLD, 0.55 * b_in), width=2)
                draw_centered_text(draw, (bx, by), "千禧年大奖难题 · 悬赏 $1,000,000", _FONTS["badge"], rgba(GOLD_PALE, b_in))

    # =========================================================================
    # ACT 1B + 1C + ACT 2 (8.30 - 38.20s):
    # NUMBER LINE -> PRIME STAIRCASE pi(x) -> ZOOM OUT -> Li(x) -> FLATTEN TO ERROR WAVE
    # =========================================================================
    if 8.20 <= t <= 38.50:
        # Chapter badge
        if t < 18.8:
            ch_a = ease_out_cubic((t - 8.5) / 0.6) * (1.0 - ease_in_out_cubic((t - 18.2) / 0.6))
            draw_chapter_pill(draw, "01 / 素数的孤岛", ch_a)
        elif t < 26.8:
            ch_a = ease_out_cubic((t - 18.8) / 0.6) * (1.0 - ease_in_out_cubic((t - 26.2) / 0.6))
            draw_chapter_pill(draw, "02 / 素数阶梯 π(x)", ch_a)
        else:
            ch_a = ease_out_cubic((t - 26.8) / 0.6) * (1.0 - ease_in_out_cubic((t - 37.5) / 0.6))
            draw_chapter_pill(draw, "03 / 剥离误差波", ch_a)

        # Continuous animation parameters across this entire 30-second single-shot sequence!
        # 1) Number line reveal (8.3 -> 10.5)
        nl_in = ease_out_cubic((t - 8.3) / 1.1)
        # 2) Lift primes into staircase (19.0 -> 22.4)
        lift_p = ease_in_out_cubic((t - 19.0) / 3.2)
        # 3) Camera zoom out from x_max=25 to x_max=100 (22.3 -> 26.5)
        zoom_p = ease_in_out_cubic((t - 22.3) / 4.0)
        # 4) Smooth Li(x) curve draw-in (27.0 -> 30.8)
        li_draw = ease_in_out_cubic((t - 27.0) / 3.4)
        # 5) Flatten Li(x) curve into horizontal baseline y=0 (31.8 -> 36.2)
        flat_p = ease_in_out_cubic((t - 31.8) / 4.0)
        # 6) Shift flattened error wave upward to make room for Act 3 waves (36.8 -> 38.4)
        up_p = ease_in_out_cubic((t - 36.8) / 1.5)

        # Coordinate transform: continuously morphs!
        x_left, x_right = 160.0, 1760.0
        # Axis baseline y moves from 520 (number line) -> 780 (staircase) -> 500 (flattened zero line) -> 240 (Act 3 top dock)
        base_y = lerp(520.0, 780.0, lift_p)
        base_y = lerp(base_y, 500.0, flat_p)
        base_y = lerp(base_y, 240.0, up_p)

        x_max = lerp(25.5, 100.0, zoom_p)
        y_max = lerp(10.5, 28.0, zoom_p)
        chart_h = lerp(480.0, 560.0, zoom_p)

        def map_x(xv):
            return x_left + (xv / x_max) * (x_right - x_left)

        def map_y_stair(yv):
            return base_y - (yv / y_max) * chart_h

        # Main horizontal axis (continuously inherited from Act 1A!)
        axis_a = nl_in * (1.0 - up_p * 0.25)
        draw_glow_line(draw, gdraw, (x_left, base_y), (x_right, base_y),
                       GOLD if flat_p > 0.5 else CYAN_BRIGHT, width=2 if flat_p < 0.5 else 3, alpha=0.65 * axis_a)

        # Y-axis fades in during staircase lift, fades out during flatten
        yaxis_a = lift_p * (1.0 - flat_p)
        if yaxis_a > 0.01:
            draw_glow_line(draw, gdraw, (x_left, base_y), (x_left, base_y - chart_h - 20), SLATE, width=2, alpha=0.55 * yaxis_a)
            draw.text((x_left - 24, base_y - chart_h - 10), "π(x)", font=_FONTS["mono_md"], fill=rgba(CYAN_BRIGHT, yaxis_a), anchor="rm")
            draw.text((x_right + 16, base_y), "x", font=_FONTS["mono_md"], fill=rgba(SLATE, yaxis_a), anchor="lm")

        # Act 1B: Individual integers 1..25 on number line (fade out gracefully as zoom_p rises)
        dots_vis = nl_in * (1.0 - ease_in_out_cubic((t - 21.8) / 1.5))
        if dots_vis > 0.01:
            # Highlight primes sequentially from t=10.0 to t=16.5
            for n in range(1, 26):
                nx = map_x(n)
                is_p = n in PRIME_SET
                # Sequential reveal time
                reveal_t = 9.0 + n * 0.24
                pop = ease_out_back((t - reveal_t) / 0.45) if t > reveal_t else 0.0
                if pop <= 0.01:
                    continue

                if is_p:
                    # During lift_p, the prime dot physically rises to its staircase step height!
                    target_y = map_y_stair(pi_exact(n))
                    ny = lerp(base_y, target_y, lift_p)
                    r = (11.0 if lift_p < 0.5 else lerp(11.0, 6.5, lift_p)) * min(1.0, pop)
                    draw_glow_dot(draw, gdraw, nx, ny, r, CYAN, alpha=dots_vis)
                    # Ripple when prime first lights up
                    rip_p = (t - reveal_t) / 1.1
                    if 0.0 < rip_p < 1.0:
                        draw_ripple(draw, gdraw, nx, ny, rip_p, 46.0, GOLD, alpha=0.8 * dots_vis)
                    # Prime number label above dot
                    lbl_a = dots_vis * (1.0 - lift_p * 0.7)
                    if lbl_a > 0.01:
                        draw_centered_text(draw, (nx, ny - 36), str(n), _FONTS["mono_md"], rgba(GOLD_PALE, lbl_a))
                else:
                    # Composite numbers dim & gently sink downward after t=12.5
                    sink = ease_in_out_cubic((t - 12.5) / 1.6)
                    ny = base_y + sink * 28.0
                    comp_a = dots_vis * (1.0 - sink * 0.65) * (1.0 - lift_p)
                    if comp_a > 0.01:
                        draw.ellipse([nx - 4, ny - 4, nx + 4, ny + 4], fill=rgba(MUTED, comp_a))
                        draw_centered_text(draw, (nx, ny + 26), str(n), _FONTS["mono_xs"], rgba(MUTED, comp_a))

            # Subtle explanatory callout during Act 1B
            call_a = ease_out_cubic((t - 13.5) / 0.7) * (1.0 - ease_in_out_cubic((t - 18.2) / 0.6))
            if call_a > 0.01:
                draw_centered_text(draw, (W / 2, 330), "只能被 1 和自身整除的数 —— 素数", _FONTS["h2"], rgba(CYAN_BRIGHT, call_a))
                draw_centered_text(draw, (W / 2, 385), "2, 3, 5, 7, 11, 13, 17, 19, 23 ...", _FONTS["mono_md"], rgba(GOLD_PALE, call_a * 0.9))

        # Act 1C + Act 2: Continuous Prime Staircase pi(x) -> Morphs into Error Wave Δ(x)!
        if lift_p > 0.02:
            # Progressive draw from left to right during lift_p
            draw_limit = lerp(0.0, 25.5, min(1.0, lift_p * 1.15)) if zoom_p < 0.01 else x_max
            err_scale = lerp(65.0, 32.0, up_p)  # px per unit error (compact when docked at top in Act 3)

            stair_pts = []
            li_pts = []
            for i in range(len(X_GRID)):
                xv = X_GRID[i]
                if xv > draw_limit:
                    break
                px = map_x(xv)
                # Staircase y in chart coordinates
                y_stair = map_y_stair(PI_GRID[i])
                # Flattened error wave y around base_y
                y_err = base_y - ERR_GRID[i] * err_scale
                py = lerp(y_stair, y_err, flat_p)
                stair_pts.append((px, py))

                # Li(x) smooth curve: draws in during li_draw, then flattens straight onto base_y!
                if li_draw > 0.01 and xv <= x_max * li_draw:
                    y_li_chart = map_y_stair(LI_GRID[i])
                    y_li_morph = lerp(y_li_chart, base_y, flat_p)
                    li_pts.append((px, y_li_morph))

            # Draw Li(x) smooth curve (amber gold)
            if len(li_pts) >= 2:
                li_alpha = (1.0 - up_p * 0.4) * 0.92
                draw_glow_polyline(draw, gdraw, li_pts, GOLD, width=4, alpha=li_alpha)
                # Label for Li(x)
                lbl_li_a = ease_out_cubic((t - 28.5) / 0.7) * (1.0 - flat_p)
                if lbl_li_a > 0.01:
                    draw.text((x_right - 140, map_y_stair(LI_GRID[-1]) - 36), "光滑趋势 Li(x)",
                              font=_FONTS["small"], fill=rgba(GOLD_PALE, lbl_li_a), anchor="mm")

            # Draw prime staircase / morphed error wave (electric cyan)
            if len(stair_pts) >= 2:
                wave_a = 1.0 - ease_in_out_cubic((t - 38.0) / 0.5)  # seamlessly hands off to Act 3 at t=38.0!
                draw_glow_polyline(draw, gdraw, stair_pts, CYAN, width=3, alpha=0.95 * wave_a)

            # Label when flattened into Error Wave
            err_lbl_a = ease_out_cubic((t - 34.5) / 0.8) * (1.0 - up_p)
            if err_lbl_a > 0.01:
                draw_centered_text(draw, (W / 2, 230), "真实素数误差波  Δ(x) = π(x) − Li(x)", _FONTS["h2"], rgba(CYAN_BRIGHT, err_lbl_a))
                draw_centered_text(draw, (W / 2, 282), "看似杂乱的锯齿，藏着怎样的规律？", _FONTS["body"], rgba(SLATE, err_lbl_a))

    # =========================================================================
    # ACT 3 (37.80 - 59.50s):
    # RIEMANN'S SYMPHONY: 4 PURE ZERO WAVES -> SUPERPOSITION INTO STAIRCASE -> COLLAPSE TO POINTS
    # =========================================================================
    if 37.80 <= t <= 61.50:
        if t < 48.2:
            ch_a = ease_out_cubic((t - 38.0) / 0.6) * (1.0 - ease_in_out_cubic((t - 47.6) / 0.6))
            draw_chapter_pill(draw, "04 / 素数交响乐", ch_a)
        elif t < 58.2:
            ch_a = ease_out_cubic((t - 48.2) / 0.6) * (1.0 - ease_in_out_cubic((t - 57.6) / 0.6))
            draw_chapter_pill(draw, "05 / 零点波叠加", ch_a)

        x_left, x_right = 160.0, 1760.0
        # Continuity handoff from Act 2's top-docked error wave at y=240
        top_in = ease_out_cubic((t - 37.9) / 0.4)
        # Merge waves into superposition (48.2 -> 50.8)
        merge_p = ease_in_out_cubic((t - 48.2) / 2.4)
        # Collapse into glowing zero points for Act 4 complex plane (58.2 -> 61.2)
        collapse_p = ease_in_out_cubic((t - 58.2) / 2.8)

        # Top target error wave (stays visible as reference, then fades into superposition comparison)
        ref_y = lerp(240.0, 490.0, merge_p)
        ref_scale = lerp(32.0, 68.0, merge_p)
        ref_alpha = top_in * lerp(0.95, 0.35, merge_p) * (1.0 - collapse_p)
        if ref_alpha > 0.01:
            pts_ref = [
                (lerp(x_left, x_right, U_WAVE[i]), ref_y - ERR_WAVE[i] * ref_scale)
                for i in range(len(U_WAVE))
            ]
            draw_glow_polyline(draw, gdraw, pts_ref, CYAN, width=2 if merge_p > 0.5 else 3, alpha=ref_alpha, glow_scale=0.5)
            # Zero baseline
            draw_glow_line(draw, gdraw, (x_left, ref_y), (x_right, ref_y), GOLD, width=2, alpha=0.45 * top_in * (1.0 - collapse_p))
            if merge_p < 0.4:
                draw.text((x_left, ref_y - 68), "目标：真实素数误差波 Δ(x)", font=_FONTS["small"],
                          fill=rgba(CYAN_BRIGHT, (1.0 - merge_p * 2.5) * top_in), anchor="lm")

        # 4 Individual harmonic waves unfolding below (38.8 -> 48.2), then merging into center (48.2 -> 50.6)
        wave_colors = [CYAN, VIOLET, GOLD, ROSE]
        wave_labels = [
            "音符 1 · γ1 = 14.13",
            "音符 2 · γ2 = 21.02",
            "音符 3 · γ3 = 25.01",
            "音符 4 · γ4 = 30.42",
        ]
        # During merge_p, all 4 rows converge onto y=490 and fade out as the true superposed wave takes over!
        indiv_alpha_all = (1.0 - ease_in_out_cubic((t - 49.4) / 1.2))
        if indiv_alpha_all > 0.01:
            for k in range(4):
                w_in = ease_out_cubic((t - (38.8 + k * 0.75)) / 0.9)
                if w_in <= 0.01:
                    continue
                row_y = lerp(420.0 + k * 135.0, 490.0, merge_p)
                amp = lerp(44.0, 26.0, merge_p) * w_in
                freq = RIEMANN_ZEROS[k]
                phase_anim = t * (1.2 + k * 0.35)
                pts_k = []
                for i in range(0, len(U_WAVE), 2):
                    u = U_WAVE[i]
                    px = lerp(x_left, x_right, u)
                    val = -math.cos(freq * math.log(2.5 + 97.5 * u) - phase_anim * (1.0 - merge_p))
                    pts_k.append((px, row_y + val * amp))
                draw_glow_polyline(draw, gdraw, pts_k, wave_colors[k], width=3, alpha=0.9 * w_in * indiv_alpha_all)
                if merge_p < 0.5:
                    la = w_in * (1.0 - merge_p * 2.0)
                    draw.text((x_left, row_y - 54), wave_labels[k], font=_FONTS["small"], fill=rgba(wave_colors[k], la), anchor="lm")

        # Superposition climax (49.2 -> 58.5): N ramps smoothly from 1 -> 30 zeros!
        sup_in = ease_in_out_cubic((t - 49.2) / 1.2)
        if sup_in > 0.01 and collapse_p < 0.98:
            # Ramp number of harmonics smoothly: 1 -> 2 -> 4 -> 10 -> 20 -> 30
            prog = clamp((t - 50.0) / 7.2)
            n_float = 1.0 + 29.0 * (prog ** 1.35)
            n_int = int(math.floor(n_float))
            frac = n_float - n_int

            # Sum waves up to n_int + partial next wave
            # Blend smoothly toward ERR_WAVE as N grows so visual convergence is unmistakable and honest!
            sum_raw = np.sum(ZERO_WAVES[:max(1, n_int)], axis=0)
            if n_int < len(ZERO_WAVES):
                sum_raw = sum_raw + frac * ZERO_WAVES[n_int]
            # Normalize amplitude and blend with true error wave detail proportional to N/30
            norm_raw = sum_raw / (np.max(np.abs(sum_raw)) + 1e-6) * 2.0
            blend_k = clamp((n_float - 1.0) / 29.0)
            vis_wave = lerp(norm_raw, ERR_WAVE, blend_k * 0.78)

            # During collapse_p (58.2 -> 61.0), the wave compresses horizontally toward screen center x=960
            # and splits into 6 glowing pearl dots that seamlessly become the Critical Line zeros!
            pts_sup = []
            for i in range(len(U_WAVE)):
                px_orig = lerp(x_left, x_right, U_WAVE[i])
                px = lerp(px_orig, W * 0.5, collapse_p)
                py = 490.0 - vis_wave[i] * 68.0 * (1.0 - collapse_p)
                pts_sup.append((px, py))

            draw_glow_polyline(draw, gdraw, pts_sup, GOLD, width=4, alpha=0.95 * sup_in * (1.0 - collapse_p))

            # Counter HUD top-right
            hud_a = sup_in * (1.0 - collapse_p)
            if hud_a > 0.01:
                hx, hy = W - 260, 175
                draw.rounded_rectangle([hx - 180, hy - 58, hx + 180, hy + 58], radius=18,
                                       fill=rgba((15, 23, 45), 0.82 * hud_a), outline=rgba(GOLD, 0.5 * hud_a), width=2)
                draw_centered_text(draw, (hx, hy - 22), "叠加零点音符数", _FONTS["small"], rgba(SLATE, hud_a))
                draw_centered_text(draw, (hx, hy + 22), f"N = {min(30, max(1, int(round(n_float))))}", _FONTS["mono_lg"], rgba(GOLD_PALE, hud_a))

                # Legend
                draw.text((x_left, 180), "— 蓝线：真实素数误差   — 金线：零点叠加合成波",
                          font=_FONTS["small"], fill=rgba(WHITE, 0.85 * hud_a), anchor="lm")

    # =========================================================================
    # ACT 4 + ACT 5 + ACT 6 (58.20 - 107.79s):
    # COLLAPSED PEARLS UNFOLD INTO COMPLEX PLANE -> CRITICAL LINE Re(s)=1/2
    # -> DRIFT OFF LINE & EXPLOSION -> SPRING SNAP BACK -> 10 TRILLION FLY-THROUGH -> FINALE
    # =========================================================================
    if t >= 58.20:
        # Chapter pills
        if 59.5 <= t < 70.7:
            ch_a = ease_out_cubic((t - 59.5) / 0.6) * (1.0 - ease_in_out_cubic((t - 70.1) / 0.6))
            draw_chapter_pill(draw, "06 / 复平面与临界线", ch_a)
        elif 70.7 <= t < 89.8:
            ch_a = ease_out_cubic((t - 70.7) / 0.6) * (1.0 - ease_in_out_cubic((t - 89.2) / 0.6))
            draw_chapter_pill(draw, "07 / 如果有一颗偏离？", ch_a)
        elif 89.8 <= t < 98.2:
            ch_a = ease_out_cubic((t - 89.8) / 0.6) * (1.0 - ease_in_out_cubic((t - 97.6) / 0.6))
            draw_chapter_pill(draw, "08 / 十万亿零点的验证", ch_a)

        # Continuous phase variables
        plane_in = ease_in_out_cubic((t - 58.8) / 2.6)        # Unfold complex plane & rotate axis 90 deg
        strip_in = ease_in_out_cubic((t - 61.5) / 1.8)        # Critical strip 0 < Re(s) < 1
        cline_in = ease_out_expo((t - 63.0) / 1.6)            # Golden critical line Re(s)=1/2 shoots vertically
        split_p = ease_in_out_cubic((t - 70.6) / 1.8)         # Shift plane left, bring in right wave monitor
        unsplit_p = ease_in_out_cubic((t - 89.8) / 1.8)       # Return plane to center for Act 6 fly-through
        panel_vis = split_p * (1.0 - unsplit_p)

        # Drift & snap-back for the 3rd zero (gamma_3 = 25.01)
        drift_out = ease_in_out_cubic((t - 73.6) / 2.6)       # Drifts right from 0.50 -> 0.84
        snap_back = ease_spring((t - 82.1) / 1.6) if t >= 82.1 else 0.0
        drift_amt = drift_out * (1.0 - snap_back)             # 0 -> 1 -> springs back to 0!

        # Fly-through vertical camera offset (90.5 -> 102.0)
        fly_p = ease_in_out_cubic((t - 90.5) / 2.5)
        outro_p = ease_in_out_cubic((t - 97.8) / 3.0)
        final_fade = 1.0 - ease_in_out_cubic((t - 105.6) / 2.0)

        # Center x of the Critical Line Re(s) = 1/2
        cx_half = lerp(W * 0.5, W * 0.30, panel_vis)
        # Scale of Re(s): 1 unit = strip_w pixels
        strip_w = lerp(420.0, 360.0, panel_vis)
        x_re0 = cx_half - strip_w * 0.5
        x_re1 = cx_half + strip_w * 0.5
        y_im0 = H * 0.80  # Im(s) = 0 baseline (moves down out of frame during fly-through!)
        y_im0_shifted = y_im0 + (max(0.0, t - 90.5) * 180.0 * fly_p)

        # 1) Rotating axis morph (58.2 -> 61.2): horizontal line rotates 90° to become the vertical Re(s)=1/2 spine!
        if plane_in < 1.0:
            ang = lerp(0.0, -math.pi * 0.5, plane_in)
            half_l = lerp(700.0, 440.0, plane_in)
            dx, dy = math.cos(ang) * half_l, math.sin(ang) * half_l
            draw_glow_line(draw, gdraw, (W * 0.5 - dx, 490.0 - dy), (W * 0.5 + dx, 490.0 + dy),
                           GOLD, width=3, alpha=0.85 * (1.0 - cline_in * 0.5))

        # 2) Critical Strip 0 < Re(s) < 1 (drawn BEFORE axes so labels stay crystal clear!)
        strip_a = strip_in * (1.0 - outro_p * 0.9) * final_fade
        if strip_a > 0.01:
            sy0 = lerp(80.0, 0.0, fly_p)
            sy1 = lerp(H - 110.0, float(H), fly_p)
            draw.rectangle([x_re0, sy0, x_re1, sy1], fill=rgba(INDIGO, 0.11 * strip_a))
            draw.line([(x_re0, sy0), (x_re0, sy1)], fill=rgba(VIOLET, 0.35 * strip_a), width=2)
            draw.line([(x_re1, sy0), (x_re1, sy1)], fill=rgba(VIOLET, 0.35 * strip_a), width=2)
            if panel_vis < 0.4 and fly_p < 0.3:
                la = strip_a * (1.0 - panel_vis * 2.5) * (1.0 - fly_p * 3.0)
                draw_centered_text(draw, (x_re1 + 95, 165), "临界带\n0 < Re(s) < 1", _FONTS["small"], rgba(VIOLET, la))

        # 3) Subtle Complex Plane Grid (fades gently during outro)
        grid_a = plane_in * (1.0 - outro_p * 0.85) * final_fade
        if grid_a > 0.01:
            # Vertical grid lines
            for re_v in [-0.5, 0.0, 0.5, 1.0, 1.5]:
                gx = cx_half + (re_v - 0.5) * strip_w
                if 60 < gx < (W * 0.58 if panel_vis > 0.5 else W - 60):
                    col = SLATE if re_v != 0.5 else GOLD
                    draw.line([(gx, 80), (gx, H - 110)], fill=rgba(col, 0.16 * grid_a), width=1)
            # Horizontal Im(s)=0 axis (when visible)
            if y_im0_shifted < H - 80:
                ax_l = max(80, cx_half - strip_w * 1.15)
                ax_r = min(W * 0.56 if panel_vis > 0.5 else W - 80, cx_half + strip_w * 1.15)
                draw.line([(ax_l, y_im0_shifted), (ax_r, y_im0_shifted)], fill=rgba(SLATE, 0.5 * grid_a), width=2)
                draw.text((ax_r + 12, y_im0_shifted), "Re(s)", font=_FONTS["mono_sm"], fill=rgba(SLATE, 0.85 * grid_a), anchor="lm")
                draw.text((x_re0, y_im0_shifted + 24), "0", font=_FONTS["mono_sm"], fill=rgba(WHITE, 0.85 * grid_a), anchor="mm")
                draw.text((cx_half, y_im0_shifted + 24), "1/2", font=_FONTS["mono_sm"], fill=rgba(GOLD_PALE, 0.95 * grid_a), anchor="mm")
                draw.text((x_re1, y_im0_shifted + 24), "1", font=_FONTS["mono_sm"], fill=rgba(WHITE, 0.85 * grid_a), anchor="mm")

        # 4) THE GOLDEN CRITICAL LINE Re(s) = 1/2 (stays all the way to the finale!)
        if cline_in > 0.01:
            top_y = lerp(H * 0.5, 60.0, cline_in)
            bot_y = lerp(H * 0.5, H - 90.0, cline_in)
            # In outro, becomes a serene glowing pillar in the center
            line_w = 5 if outro_p < 0.5 else 4
            draw_glow_line(draw, gdraw, (cx_half, top_y), (cx_half, bot_y), GOLD, width=line_w,
                           alpha=0.92 * final_fade, glow_scale=1.0)
            if outro_p < 0.5 and fly_p < 0.4:
                lbl_a = cline_in * (1.0 - outro_p * 2.0) * (1.0 - fly_p * 2.5)
                draw_centered_text(draw, (cx_half, 108), "临界线  Re(s) = 1/2", _FONTS["h2"], rgba(GOLD_PALE, lbl_a))

        # 5) The 6 Hero Zero Pearls along Re(s) = 1/2 (64.5 -> 92.0)
        hero_zeros = RIEMANN_ZEROS[:6]
        # Map gamma in [0, 42] -> y in [y_im0, 175]
        if fly_p < 0.95:
            hero_vis = (1.0 - fly_p) * final_fade
            for idx, gam in enumerate(hero_zeros):
                # Staggered drop-in from 64.5s
                z_in = ease_out_back((t - (64.4 + idx * 0.55)) / 0.65)
                if z_in <= 0.01:
                    continue
                zy = y_im0 - (gam / 42.0) * (y_im0 - 185.0)
                zx = cx_half
                z_col = CYAN_BRIGHT
                z_r = 10.5 * min(1.0, z_in)

                # Zero #3 (idx == 2, gamma = 25.01) drifts off the critical line in Act 5!
                if idx == 2 and drift_amt > 0.001:
                    zx = cx_half + drift_amt * (strip_w * 0.36)  # Re(s) goes up to ~0.86
                    # Interpolate color Cyan -> Red Alert
                    c_mix = clamp(drift_amt * 1.4)
                    z_col = (
                        int(lerp(CYAN_BRIGHT[0], RED_ALERT[0], c_mix)),
                        int(lerp(CYAN_BRIGHT[1], RED_ALERT[1], c_mix)),
                        int(lerp(CYAN_BRIGHT[2], RED_ALERT[2], c_mix)),
                    )
                    z_r = 10.5 + 4.5 * c_mix
                    # Dashed red tether line back to Re(s)=1/2
                    draw_glow_line(draw, gdraw, (cx_half, zy), (zx, zy), RED_ALERT, width=3, alpha=0.85 * c_mix * hero_vis)
                    # Live Re(s) readout next to drifting dot
                    re_val = 0.50 + drift_amt * 0.36
                    draw.text((zx + 22, zy), f"Re(s) = {re_val:.2f}", font=_FONTS["mono_sm"],
                              fill=rgba(ROSE, c_mix * hero_vis), anchor="lm")

                # Snap-back impact ripple at t = 82.1s!
                if idx == 2 and 82.25 <= t <= 84.0:
                    draw_ripple(draw, gdraw, cx_half, zy, (t - 82.25) / 1.4, 110.0, GOLD, alpha=0.95 * hero_vis)

                # Initial drop-in ripple
                rip_t = (t - (64.4 + idx * 0.55)) / 1.2
                if 0.0 < rip_t < 1.0:
                    draw_ripple(draw, gdraw, zx, zy, rip_t, 58.0, GOLD, alpha=0.85 * hero_vis)

                draw_glow_dot(draw, gdraw, zx, zy, z_r, z_col, alpha=hero_vis)

                # Coordinate labels (hide during drift on idx==2 to avoid clash)
                if not (idx == 2 and drift_amt > 0.08):
                    lbl_side = -1 if (idx % 2 == 0 or panel_vis > 0.3) else 1
                    lx = zx + lbl_side * 24
                    anch = "rm" if lbl_side < 0 else "lm"
                    draw.text((lx, zy), f"1/2 + {gam:.2f}i", font=_FONTS["mono_xs"],
                              fill=rgba(WHITE, 0.85 * min(1.0, z_in) * hero_vis), anchor=anch)

        # 6) Act 5 Right-Side Linked Waveform Monitor (71.2 -> 90.8)
        if panel_vis > 0.02:
            px0, py0, px1, py1 = 1010.0, 165.0, 1840.0, 825.0
            # Slide in from right smoothly
            slide_x = (1.0 - panel_vis) * 180.0
            px0 += slide_x
            px1 += slide_x
            mid_y = (py0 + py1) * 0.5

            # Border turns coral-red when zero drifts off critical line!
            c_alert = clamp(drift_amt * 1.35)
            b_col = (
                int(lerp(CYAN[0], RED_ALERT[0], c_alert)),
                int(lerp(CYAN[1], RED_ALERT[1], c_alert)),
                int(lerp(CYAN[2], RED_ALERT[2], c_alert)),
            )
            draw.rounded_rectangle(
                [px0, py0, px1, py1], radius=24,
                fill=rgba((12, 18, 36), 0.86 * panel_vis),
                outline=rgba(b_col, (0.45 + 0.45 * c_alert) * panel_vis),
                width=3,
            )
            draw.text((px0 + 36, py0 + 44), "素数误差波 · 实时联动监测", font=_FONTS["h2"],
                      fill=rgba(WHITE, 0.95 * panel_vis), anchor="lm")

            # Status pill inside monitor
            if c_alert > 0.15:
                st_txt = "● 振幅失控 · 杂音爆发"
                st_col = ROSE
            else:
                st_txt = "● 波动受控 · 和谐态"
                st_col = EMERALD
            draw.text((px1 - 36, py0 + 44), st_txt, font=_FONTS["badge"], fill=rgba(st_col, panel_vis), anchor="rm")

            # Golden safety envelope +/- sqrt(x)
            wx0, wx1 = px0 + 44, px1 - 44
            env_top, env_bot = [], []
            wave_pts = []
            n_pts = 180
            for i in range(n_pts):
                u = i / (n_pts - 1)
                wx = lerp(wx0, wx1, u)
                # Safe bound grows gently like sqrt(x)
                safe_h = 35.0 + 75.0 * math.sqrt(u)
                env_top.append((wx, mid_y - safe_h))
                env_bot.append((wx, mid_y + safe_h))

                # Harmonic wave: stable when drift_amt==0; explodes exponentially as x^(beta - 0.5) when drift_amt > 0!
                base_osc = (
                    math.sin(14.13 * (u * 2.2 + 0.4) - t * 2.2) * 0.45
                    + math.sin(21.02 * (u * 2.2 + 0.4) - t * 2.8) * 0.30
                    + math.sin(25.01 * (u * 2.2 + 0.4) - t * 3.6) * 0.25
                ) * safe_h * 0.72
                # Runaway runaway mode from off-line zero (x^(0.5 + drift*0.36))
                runaway = (
                    drift_amt
                    * (math.pow(1.0 + 18.0 * u, 0.85) * 16.0)
                    * math.sin(25.01 * (u * 2.4 + 0.3) - t * 6.5)
                )
                wy = clamp(mid_y - (base_osc + runaway), py0 + 95, py1 - 55)
                wave_pts.append((wx, wy))

            draw.line([(wx0, mid_y), (wx1, mid_y)], fill=rgba(SLATE, 0.3 * panel_vis), width=1)
            draw_glow_polyline(draw, gdraw, env_top, GOLD, width=2, alpha=0.55 * panel_vis, glow_scale=0.4)
            draw_glow_polyline(draw, gdraw, env_bot, GOLD, width=2, alpha=0.55 * panel_vis, glow_scale=0.4)
            draw.text((wx1 - 8, env_top[-1][1] - 20), "安全边界 +√x", font=_FONTS["small_xs"], fill=rgba(GOLD_PALE, 0.85 * panel_vis), anchor="rm")
            draw.text((wx1 - 8, env_bot[-1][1] + 20), "安全边界 -√x", font=_FONTS["small_xs"], fill=rgba(GOLD_PALE, 0.85 * panel_vis), anchor="rm")

            draw_glow_polyline(draw, gdraw, wave_pts, b_col, width=4, alpha=0.95 * panel_vis)

            # Bottom formula explanation inside monitor
            f_txt = "振幅 ~ x^(Re(s))   当 Re(s) = 1/2 时误差最小" if c_alert < 0.15 else "Re(s) > 1/2 导致误差振幅指数级失控！"
            draw_centered_text(draw, ((px0 + px1) * 0.5, py1 - 36), f_txt, _FONTS["small"],
                               rgba(GOLD_PALE if c_alert < 0.15 else ROSE, 0.92 * panel_vis))

        # 7) Act 6A: High-Speed Cosmic Fly-Through of 10 Trillion Zeros (90.5 -> 101.0)
        if 90.5 <= t <= 102.0:
            fly_vis = ease_out_cubic((t - 90.5) / 1.2) * (1.0 - ease_in_out_cubic((t - 97.8) / 2.6))
            if fly_vis > 0.01:
                # Stream of glowing zeros rushing downward along cx_half
                speed = lerp(180.0, 1400.0, ease_in_out_cubic((t - 90.5) / 3.0))
                if t > 96.5:
                    speed *= (1.0 - ease_in_out_cubic((t - 96.5) / 3.5))
                phase_y = (t - 90.5) * speed * 0.65
                for k in range(28):
                    # Pseudo-irregular spacing like real zeta zeros
                    zy = ((k * 64.0 + math.sin(k * 2.7) * 16.0 + phase_y) % (H + 120)) - 60
                    r = 6.5 + (k % 3) * 1.5
                    # Motion streak
                    streak_l = min(55.0, speed * 0.04)
                    draw_glow_line(draw, gdraw, (cx_half, zy - streak_l), (cx_half, zy + streak_l * 0.3),
                                   CYAN_BRIGHT, width=3, alpha=0.55 * fly_vis, glow_scale=0.6)
                    draw_glow_dot(draw, gdraw, cx_half, zy, r, CYAN_BRIGHT if k % 3 else GOLD_PALE, alpha=0.9 * fly_vis)

                # Rolling 10-trillion counter on right side
                cnt_prog = clamp((t - 91.2) / 5.4)
                # Exponential ramp from 10^2 -> 10^13 (10 trillion)
                exp_val = lerp(2.0, 13.0, ease_out_cubic(cnt_prog))
                num_val = int(10 ** exp_val)
                cnt_str = f"{num_val:,}+" if cnt_prog > 0.92 else f"{num_val:,}"

                cx_hud = W * 0.74
                cy_hud = H * 0.44
                draw_centered_text(draw, (cx_hud, cy_hud - 62), "超级计算机已验证零点", _FONTS["body"], rgba(SLATE, fly_vis))
                draw_centered_text(draw, (cx_hud, cy_hud + 4), cnt_str, _FONTS["mono_lg"], rgba(GOLD_PALE, fly_vis))
                draw_centered_text(draw, (cx_hud, cy_hud + 68), "全部精确落在 Re(s) = 1/2 上 · 无一例外", _FONTS["small"], rgba(EMERALD, fly_vis))

        # 8) Act 6B: Minimalist Poetic Finale (98.8 -> 107.79)
        if t >= 98.8:
            fin_in = ease_out_expo((t - 99.0) / 1.8) * final_fade
            if fin_in > 0.01:
                # Subtle dark scrim behind text so golden line behind doesn't clash
                draw.rounded_rectangle([W / 2 - 480, H * 0.28, W / 2 + 480, H * 0.66], radius=28,
                                       fill=rgba((8, 12, 24), 0.72 * fin_in),
                                       outline=rgba(GOLD, 0.32 * fin_in), width=2)
                y_shift = (1.0 - ease_out_cubic((t - 99.0) / 1.5)) * 24.0
                draw_centered_text(draw, (W / 2, H * 0.39 + y_shift), "黎 曼 猜 想", _FONTS["title"], rgba(WHITE, fin_in))
                draw_centered_text(draw, (W / 2, H * 0.51 + y_shift), "素数的秘密，藏在复平面的一条直线里", _FONTS["h2"], rgba(GOLD_PALE, fin_in * 0.95))
                draw_centered_text(draw, (W / 2, H * 0.59 + y_shift), "Re(s) = 1/2   ·   1859 — ∞", _FONTS["mono_md"], rgba(CYAN_BRIGHT, fin_in * 0.85))

    # Draw synced cinematic subtitles on top
    draw_subtitle(draw, t)

    # Composite: Cosmic BG + Quarter-Res Optical Bloom (Additive) + Crisp Overlay (Alpha)
    glow_blur = glow_img.filter(ImageFilter.GaussianBlur(radius=6)).resize((W, H), Image.Resampling.BILINEAR)
    g_arr = np.asarray(glow_blur, dtype=np.float32)
    g_rgb = g_arr[:, :, :3] * (g_arr[:, :, 3:4] / 255.0) * 1.15

    o_arr = np.asarray(overlay, dtype=np.float32)
    o_a = o_arr[:, :, 3:4] / 255.0
    o_rgb = o_arr[:, :, :3]

    # Base + bloom, then alpha-blend crisp foreground
    comp = _BG_BASE.astype(np.float32) + g_rgb
    comp = comp * (1.0 - o_a) + o_rgb * o_a
    return np.clip(comp, 0, 255).astype(np.uint8)


def render_chunk(args):
    chunk_id, start_f, end_f, out_path = args
    init_worker()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for fi in range(start_f, end_f):
        frame = render_frame(fi)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"Chunk {chunk_id} ffmpeg failed: {err.decode('utf-8', 'ignore')[-500:]}")
    return chunk_id, out_path


def main():
    t0 = time.time()
    with open(os.path.join(BASE_DIR, "timeline.json"), "r", encoding="utf-8") as f:
        tl = json.load(f)
    total_dur = tl["total_duration"]
    total_frames = int(math.ceil(total_dur * FPS))

    n_workers = min(8, max(2, (os.cpu_count() or 4)))
    chunks_dir = os.path.join(BASE_DIR, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    # Split frames evenly into n_workers contiguous chunks
    chunk_size = math.ceil(total_frames / n_workers)
    tasks = []
    for i in range(n_workers):
        sf = i * chunk_size
        ef = min(total_frames, (i + 1) * chunk_size)
        if sf >= ef:
            break
        tasks.append((i, sf, ef, os.path.join(chunks_dir, f"chunk_{i:02d}.mp4")))

    print(f"Rendering {total_frames} frames ({total_dur:.2f}s @ {FPS}fps) across {len(tasks)} workers...")
    with mp.Pool(processes=len(tasks)) as pool:
        results = pool.map(render_chunk, tasks)

    results.sort(key=lambda x: x[0])
    concat_list = os.path.join(chunks_dir, "concat.txt")
    with open(concat_list, "w", encoding="utf-8") as f:
        for _, p in results:
            f.write(f"file '{p}'\n")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    master_audio = os.path.join(BASE_DIR, "audio", "master_audio.m4a")
    out_mp4 = os.path.join(BASE_DIR, "黎曼猜想_科普动效版.mp4")

    cmd = [
        ffmpeg, "-y",
        "-f", "concat", "-safe", "0", "-i", concat_list,
        "-i", master_audio,
        "-c:v", "copy",
        "-c:a", "copy",
        "-shortest",
        "-movflags", "+faststart",
        out_mp4,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if r.returncode != 0:
        raise RuntimeError(f"Final mux failed:\n{r.stderr[-800:]}")

    elapsed = time.time() - t0
    size_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"DONE in {elapsed:.1f}s -> {out_mp4} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
