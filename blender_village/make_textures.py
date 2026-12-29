#!/usr/bin/env python3
"""Generate procedural PBR-style textures for the village scene (Pillow + numpy).
All textures are tileable (FFT-based fractal noise is periodic). Outputs:
  assets/textures/<name>.png       base colour (sRGB)
  assets/textures/<name>_bump.png  bump map (linear, 50% grey base)
Run with the project venv:  ../.venv/bin/python make_textures.py
"""
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SEED = 1729
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "textures")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)


def fbm_tiled(size, octaves=6, beta=2.0):
    """Tileable fractal noise via FFT filtering of periodic white noise."""
    white = rng.standard_normal((size, size))
    F = np.fft.rfft2(white)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None, :]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    amp = 1.0 / (f ** (beta / 2.0))
    amp[0, 0] = 0.0
    out = np.fft.irfft2(F * amp, s=(size, size))
    out = (out - out.min()) / (np.ptp(out) + 1e-9)
    return out.astype(np.float32)


def to_img(arr):
    return Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8))


def img255(arr):
    """Float array already in 0..255 range -> PIL image."""
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def save(name, color_arr, bump_arr=None, color_img=None):
    if color_img is None:
        color_img = to_img(color_arr)
    color_img.save(os.path.join(OUT, name + ".png"))
    if bump_arr is not None:
        to_img(0.5 + (bump_arr - bump_arr.mean()) * 0.9).save(
            os.path.join(OUT, name + "_bump.png"))
    print("wrote", name, color_img.size)


def speckle(img, count, colors, rmin=1, rmax=3, alpha=120):
    """Random dots/stains overlay (works in RGBA)."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    w, h = img.size
    for _ in range(count):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(rmin, rmax)
        c = colors[rng.integers(len(colors))]
        d.ellipse([x - r, y - r, x + r, y + r], fill=c + (int(rng.uniform(40, alpha)),))
    base = img.convert("RGBA")
    base.alpha_composite(ov)
    return base.convert("RGB")


# ---------------------------------------------------------------- plaster
def plaster():
    s = 1024
    n1 = fbm_tiled(s, beta=2.2)
    n2 = fbm_tiled(s, beta=3.0)
    base = np.array([196, 172, 138], dtype=np.float32)  # warm mud-plaster
    tint = np.array([172, 140, 100], dtype=np.float32)
    m = (n1[..., None] * 0.65 + n2[..., None] * 0.35)
    arr = base[None, None, :] * (0.90 + 0.20 * m[..., 0:1]) + tint[None, None, :] * (m[..., 0:1] * 0.12)
    # rain streaks falling down from top edge (v = 0 top)
    streak = np.zeros((s, s), np.float32)
    for _ in range(16):
        x = int(rng.uniform(0, s)); ln = int(rng.uniform(s * 0.1, s * 0.55)); wd = int(rng.uniform(2, 8))
        streak[:ln, x:x + wd] += rng.uniform(0.02, 0.07)
    arr *= (1 - streak[..., None])
    # (no damp band: it repeats visibly at every texture tile)
    img = speckle(img255(arr), 9000, [(120, 95, 60), (230, 215, 180), (90, 70, 45)], 1, 2)
    save("plaster", None, n2, img)


# ---------------------------------------------------------------- terracotta roof tiles
def terracotta():
    """Mangalore-style interlocking tiles: channels run down-slope (texture Y),
    curved profile across each tile (texture X), overlapping courses."""
    s = 1024
    cols, rows = 12, 6                      # tile channels across, courses down-slope
    tw, th = s / cols, s / rows
    xs = (np.arange(s) % tw) / tw           # 0..1 across one tile
    ys = (np.arange(s) % th) / th           # 0..1 down one course
    profile = 0.45 + 0.62 * np.sin(np.pi * xs) ** 0.85          # curved channel shading
    lip = np.ones(s, np.float32)
    lip = np.where(ys > 0.90, 0.55 + 0.45 * (1 - ys) / 0.10 * 0.4, lip)  # shadow under overlap
    lip = np.where((ys > 0.82) & (ys <= 0.90), 1.12, lip)               # highlight above lip
    # per-tile tone jitter (nearest block upscale)
    jitter = rng.uniform(0.80, 1.18, (rows, cols)).astype(np.float32)
    ridx = np.minimum((np.arange(s) / th).astype(int), rows - 1)
    cidx = np.minimum((np.arange(s) / tw).astype(int), cols - 1)
    tone = jitter[ridx[:, None], cidx[None, :]]
    base = np.array([152, 74, 45], dtype=np.float32)
    shade = (profile[None, :] * lip[:, None] * tone)
    arr = base[None, None, :] * shade[..., None]
    n = fbm_tiled(s, beta=2.6)
    arr *= (0.86 + 0.28 * n[..., None])
    # dark groove lines between channels
    groove = ((np.arange(s) % tw) < 3).astype(np.float32)
    arr *= (1 - 0.45 * groove[None, :, None] * np.ones((1, 1, 3), np.float32))
    img = speckle(img255(arr), 6000, [(92, 50, 34), (196, 116, 82), (64, 40, 30)], 1, 3)
    bump = (np.sin(np.pi * xs) ** 0.9)[None, :] * (0.75 + 0.25 * lip[:, None]) + 0.12 * n
    save("terracotta", None, bump, img)


# ---------------------------------------------------------------- wood planks
def wood():
    s = 1024
    planks = 6
    ph = s / planks
    n = fbm_tiled(s, beta=1.6)
    img = Image.new("RGB", (s, s), (110, 76, 46))
    d = ImageDraw.Draw(img)
    fleck = np.zeros((s, s), np.float32)
    for p in range(planks):
        tone = rng.uniform(0.82, 1.12)
        y0 = p * ph
        for i in range(140):  # grain streaks along x
            yy = y0 + rng.uniform(2, ph - 2)
            shade = rng.uniform(0.55, 1.35) * tone
            ln = rng.uniform(s * 0.3, s)
            x0 = rng.uniform(0, s * 0.4)
            col = (int(122 * shade), int(84 * shade), int(50 * shade))
            d.line([x0, yy, x0 + ln, yy + rng.uniform(-2, 2)], fill=col, width=max(1, int(rng.uniform(1, 3))))
        # plank gap + nail heads
        d.rectangle([0, y0, s, y0 + 3], fill=(52, 34, 20))
        for nx in (s * 0.06, s * 0.5, s * 0.94):
            d.ellipse([nx - 4, y0 + ph / 2 - 4, nx + 4, y0 + ph / 2 + 4], fill=(40, 36, 34))
            d.ellipse([nx - 2, y0 + ph / 2 - 2, nx + 2, y0 + ph / 2 + 2], fill=(110, 105, 100))
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.88 + 0.24 * n[..., None])
    img = to_img(arr).filter(ImageFilter.GaussianBlur(0.6))
    save("wood", None, n, img)


# ---------------------------------------------------------------- exposed brick
def brick():
    s = 1024
    bw, bh, mortar = 128, 42, 8  # square-metre coverage: 8 bricks/row, ~20 courses/tile
    img = Image.new("RGB", (s, s), (168, 152, 132))  # mortar
    d = ImageDraw.Draw(img)
    n = fbm_tiled(s, beta=2.4)
    rows = s // (bh + mortar)
    for r in range(rows):
        off = (bw // 2) if r % 2 else 0
        y0 = r * (bh + mortar)
        for c in range(-1, s // bw + 2):
            x0 = c * bw + off
            jitter = rng.uniform(-22, 22)
            rgb = (int(148 + jitter), int(74 + jitter * 0.5), int(52 + jitter * 0.35))
            d.rectangle([x0 + mortar // 2, y0 + mortar // 2, x0 + bw - mortar // 2, y0 + bh - mortar // 2], fill=rgb)
            for _ in range(7):  # kiln marks / chips
                x, y = rng.uniform(x0, x0 + bw), rng.uniform(y0, y0 + bh)
                rr = rng.uniform(2, 7)
                d.ellipse([x - rr, y - rr * 0.6, x + rr, y + rr * 0.6],
                          fill=(int(120 + jitter), int(58 + jitter * 0.4), int(42)))
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.84 + 0.32 * n[..., None])
    img = speckle(to_img(arr), 6000, [(80, 60, 45), (200, 170, 140)], 1, 3)
    save("brick", None, n, img)


# ---------------------------------------------------------------- dirt / grass ground
def ground():
    s = 2048
    n1 = fbm_tiled(s, beta=2.0)
    n2 = fbm_tiled(s, beta=3.2)   # grass patches where high
    dry = np.array([158, 128, 92], dtype=np.float32)
    grass = np.array([96, 118, 58], dtype=np.float32)
    m = np.clip((n2 - 0.42) * 3.2, 0, 1)[..., None]
    arr = dry[None, None, :] * (1 - m) + grass[None, None, :] * m
    arr *= (0.8 + 0.4 * n1[..., None])
    img = img255(arr)
    img = speckle(img, 14000, [(70, 90, 40), (180, 150, 105), (110, 95, 65), (60, 48, 32)], 1, 4)
    img = speckle(img, 9000, [(140, 130, 90), (85, 70, 45)], 1, 2, alpha=200)
    save("ground", None, n1, img)


# ---------------------------------------------------------------- thatch
def thatch():
    s = 1024
    img = Image.new("RGB", (s, s), (150, 124, 78))
    d = ImageDraw.Draw(img)
    for _ in range(7000):
        x = rng.uniform(0, s)
        y = rng.uniform(-40, s - 120)
        ln = rng.uniform(60, 160)
        tone = rng.uniform(0.55, 1.5)
        col = (int(158 * tone), int(130 * tone), int(80 * tone))
        d.line([x, y, x + rng.uniform(-6, 6), y + ln], fill=col, width=2)
    for r in range(6):  # binding rows
        y = r * s / 6
        d.rectangle([0, y, s, y + 5], fill=(134, 112, 68))
    img = img.filter(ImageFilter.GaussianBlur(1.4))
    n = fbm_tiled(s, beta=2.8)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.85 + 0.3 * n[..., None])
    save("thatch", None, n, to_img(arr))


# ---------------------------------------------------------------- grey concrete
def concrete():
    s = 1024
    n1 = fbm_tiled(s, beta=2.2)
    n2 = fbm_tiled(s, beta=3.4)
    base = np.array([168, 164, 156], dtype=np.float32)
    arr = base[None, None, :] * (0.82 + 0.36 * n1[..., None]) * (0.92 + 0.16 * n2[..., None])
    img = speckle(img255(arr), 8000, [(120, 116, 108), (200, 196, 186)], 1, 3)
    save("concrete", None, n2, img)


# ---------------------------------------------------------------- woven cloth (bedding / garments)
def cloth():
    s = 512
    img = Image.new("RGB", (s, s), (176, 74, 52))
    d = ImageDraw.Draw(img)
    bands = [(0.00, 0.30, (176, 74, 52)), (0.30, 0.42, (232, 200, 140)), (0.42, 0.55, (150, 52, 74)),
             (0.55, 0.62, (232, 200, 140)), (0.62, 0.90, (176, 74, 52)), (0.90, 1.00, (120, 90, 160))]
    for a, b, col in bands:
        d.rectangle([0, a * s, s, b * s], fill=col)
    arr = np.asarray(img).astype(np.float32) / 255.0
    weave = (np.sin(np.arange(s)[:, None] * 2.2) * 0.5 + 0.5) * 0.06 + \
            (np.sin(np.arange(s)[None, :] * 2.2) * 0.5 + 0.5) * 0.06
    arr *= (0.94 + weave[..., None])
    n = fbm_tiled(s, beta=3.0)
    arr *= (0.9 + 0.2 * n[..., None])
    save("cloth", None, n, to_img(arr))


def cloth_sari():
    s = 512
    img = Image.new("RGB", (s, s), (28, 96, 110))
    d = ImageDraw.Draw(img)
    for y in range(0, s, 16):
        tone = rng.uniform(0.85, 1.15)
        d.rectangle([0, y, s, y + 16], fill=(int(28 * tone), int(96 * tone), int(110 * tone)))
    # gold border band + motifs
    d.rectangle([0, s * 0.78, s, s * 0.86], fill=(196, 150, 62))
    d.rectangle([0, s * 0.88, s, s * 0.93], fill=(196, 150, 62))
    for i in range(14):
        x, y = 30 + i * 34, s * 0.30 + (i % 2) * 46
        d.polygon([(x, y - 10), (x + 10, y), (x, y + 10), (x - 10, y)], fill=(210, 170, 80))
    n = fbm_tiled(s, beta=3.0)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.9 + 0.2 * n[..., None])
    save("cloth_sari", None, n, to_img(arr))


# ---------------------------------------------------------------- leaves
def leaf_shapes(d, w, h, count, rmin, rmax, palette, yjitter=0.0):
    for _ in range(count):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        ln = rng.uniform(rmin, rmax)
        wd = ln * rng.uniform(0.32, 0.5)
        ang = rng.uniform(0, math.pi)
        col = palette[rng.integers(len(palette))]
        tone = rng.uniform(0.7, 1.3)
        col = tuple(min(255, int(c * tone)) for c in col)
        dx, dy = math.cos(ang) * ln / 2, math.sin(ang) * ln / 2
        px, py = -math.sin(ang) * wd / 2, math.cos(ang) * wd / 2
        pts = [(x - dx, y - dy), (x + px, y + py), (x + dx, y + dy), (x - px, y - py)]
        d.polygon(pts, fill=col)


def canopy():
    s = 1024
    n = fbm_tiled(s, beta=2.6)
    base = np.array([38, 56, 24], dtype=np.float32)
    arr = base[None, None, :] * (0.7 + 0.6 * n[..., None])
    img = img255(arr)
    d = ImageDraw.Draw(img)
    leaf_shapes(d, s, s, 5200, 12, 30,
                [(70, 110, 40), (92, 138, 52), (54, 92, 34), (118, 160, 70), (80, 120, 44)])
    img = img.filter(ImageFilter.GaussianBlur(0.5))
    arr2 = np.asarray(img).astype(np.float32) / 255.0
    save("canopy", None, n, to_img(arr2))


def leaf_card():
    """Alpha leaf-cluster card for near foliage."""
    s = 512
    ov = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    leaf_shapes(d, s, s, 900, 14, 34,
                [(70, 110, 40, 255), (92, 138, 52, 255), (54, 92, 34, 255), (118, 160, 70, 255)])
    # stem hints
    for _ in range(60):
        x, y = rng.uniform(0, s), rng.uniform(0, s)
        d.line([x, y, x + rng.uniform(-30, 30), y + rng.uniform(-30, 30)], fill=(80, 66, 40, 255), width=2)
    ov.save(os.path.join(OUT, "leaf_card.png"))
    print("wrote leaf_card (RGBA)")


# ---------------------------------------------------------------- wall calendar art
def calendar():
    w, h = 512, 640
    img = Image.new("RGB", (w, h), (246, 236, 210))
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, w - 10, h - 10], outline=(176, 60, 36), width=6)
    d.rectangle([26, 26, w - 26, h * 0.52], fill=(248, 196, 96))   # sky panel
    # sun
    cx, cy, r = w // 2, h * 0.30, 62
    for a in range(0, 360, 15):
        x2 = cx + int(math.cos(math.radians(a)) * (r + 26))
        y2 = cy + int(math.sin(math.radians(a)) * (r + 26))
        d.line([cx + int(math.cos(math.radians(a)) * r), cy + int(math.sin(math.radians(a)) * r), x2, y2],
               fill=(232, 128, 32), width=7)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(246, 158, 44), outline=(196, 84, 24), width=5)
    # temple silhouette skyline
    base_y = h * 0.52
    d.rectangle([40, base_y - 46, w - 40, base_y], fill=(140, 52, 36))
    d.rectangle([w * 0.42, base_y - 120, w * 0.58, base_y], fill=(140, 52, 36))
    d.polygon([(w * 0.40, base_y - 120), (w * 0.50, base_y - 185), (w * 0.60, base_y - 120)], fill=(140, 52, 36))
    d.rectangle([w * 0.485, base_y - 215, w * 0.515, base_y - 185], fill=(140, 52, 36))
    for tx in (90, 150, w - 150, w - 90):
        d.rectangle([tx - 16, base_y - 84, tx + 16, base_y], fill=(140, 52, 36))
        d.polygon([(tx - 22, base_y - 84), (tx, base_y - 122), (tx + 22, base_y - 84)], fill=(140, 52, 36))
    # text-like rows (abstract, reads as print at video resolution)
    y = h * 0.60
    for row in range(7):
        x = 60
        while x < w - 90:
            ln = int(rng.uniform(24, 70))
            d.rounded_rectangle([x, y + row * 30, x + ln, y + row * 30 + 11], radius=5, fill=(84, 64, 48))
            x += ln + 14
    d.rounded_rectangle([w * 0.3, h * 0.88, w * 0.7, h * 0.94], radius=8, fill=(176, 60, 36))
    img.save(os.path.join(OUT, "calendar.png"))
    print("wrote calendar")


if __name__ == "__main__":
    plaster(); terracotta(); wood(); brick(); ground(); thatch(); concrete()
    cloth(); cloth_sari(); canopy(); leaf_card(); calendar()
    print("ALL TEXTURES DONE ->", OUT)
