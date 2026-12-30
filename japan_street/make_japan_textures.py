#!/usr/bin/env python3
"""Procedural textures for the Japan street scene (Pillow + numpy).
Japanese text is set in the real IPAex Gothic font (bundled with the
japanize-matplotlib PyPI wheel) — all signage words are genuine Japanese.
Outputs assets/textures/<name>.png (+ <name>_bump.png where applicable).
"""
import glob
import math
import os
import sys
import sysconfig

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SEED = 1729
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "assets", "textures")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)


def find_jp_font():
    purelib = sysconfig.get_paths()["purelib"]
    for pat in ("japanize_matplotlib/fonts/*.ttf", "japanize_matplotlib/fonts/*.otf"):
        hits = sorted(glob.glob(os.path.join(purelib, pat)))
        if hits:
            return hits[0]
    return None


JP_FONT = find_jp_font()
print("JP font:", JP_FONT)


def font(size):
    if JP_FONT:
        return ImageFont.truetype(JP_FONT, size)
    return ImageFont.load_default()


def fbm_tiled(size, beta=2.2):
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
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def save(name, color_img, bump_arr=None):
    color_img.save(os.path.join(OUT, name + ".png"))
    if bump_arr is not None:
        to_img(0.5 + (bump_arr - bump_arr.mean()) * 0.9).save(os.path.join(OUT, name + "_bump.png"))
    print("wrote", name, color_img.size)


def save_rough(name, rough_arr):
    to_img(rough_arr).save(os.path.join(OUT, name + "_rough.png"))
    print("wrote", name + "_rough")


def speckle(img, count, colors, rmin=1, rmax=3, alpha=110):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    w, h = img.size
    for _ in range(count):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(rmin, rmax)
        c = colors[rng.integers(len(colors))]
        d.ellipse([x - r, y - r, x + r, y + r], fill=c + (int(rng.uniform(30, alpha)),))
    base = img.convert("RGBA")
    base.alpha_composite(ov)
    return base.convert("RGB")


def ctext(draw, center, text, fnt, fill, bold=True):
    x, y = center
    if bold:
        for dx, dy in ((1, 0), (0, 1), (1, 1)):
            draw.text((x + dx, y + dy), text, font=fnt, fill=fill, anchor="mm")
    draw.text((x, y), text, font=fnt, fill=fill, anchor="mm")


# ------------------------------------------------------------------ ground
def asphalt():
    s = 2048
    n1 = fbm_tiled(s, beta=2.6)
    n2 = fbm_tiled(s, beta=3.6)
    n3 = fbm_tiled(s, beta=4.2)
    base = np.array([74, 74, 72], dtype=np.float32)
    arr = base[None, None, :] * (0.80 + 0.40 * n1[..., None]) * (0.90 + 0.20 * n2[..., None])
    arr *= (0.94 + 0.12 * n3[..., None])
    img = img255(arr)
    d = ImageDraw.Draw(img)
    # oil stains: soft dark blobs
    ov = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for _ in range(9):
        x, y = rng.uniform(0, s), rng.uniform(0, s)
        r = rng.uniform(90, 320)
        od.ellipse([x - r, y - r * 0.6, x + r, y + r * 0.6], fill=(18, 18, 20, int(rng.uniform(40, 95))))
    ov = ov.filter(ImageFilter.GaussianBlur(30))
    img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    d = ImageDraw.Draw(img)
    # repair patches with tar seams
    for _ in range(6):
        x, y = rng.uniform(0, s), rng.uniform(0, s)
        w, h = rng.uniform(180, 520), rng.uniform(140, 380)
        tone = int(rng.uniform(56, 68))
        d.rectangle([x, y, x + w, y + h], fill=(tone, tone, tone - 2))
        d.rectangle([x - 6, y - 6, x + w + 6, y + h + 6], outline=(30, 30, 32), width=7)
    # tar crack sealing (wavy dark lines)
    for _ in range(8):
        x, y = rng.uniform(0, s), rng.uniform(0, s)
        pts = [(x, y)]
        a = rng.uniform(0, 6.28)
        for _i in range(22):
            a += rng.uniform(-0.45, 0.45)
            x += math.cos(a) * rng.uniform(20, 48); y += math.sin(a) * rng.uniform(20, 48)
            pts.append((x, y))
        d.line(pts, fill=(34, 34, 36), width=6)
    img = img.filter(ImageFilter.GaussianBlur(1.0))
    img = speckle(img, 90000, [(160, 160, 156), (46, 46, 44), (116, 114, 104), (196, 194, 186), (88, 84, 76)], 1, 3, alpha=170)
    save("asphalt", img, n3)
    # roughness: base 0.93, polished wheel bands (two horizontal lanes) smoother
    rough = 0.90 + 0.10 * n2
    yy = np.linspace(0, 1, s)[:, None]
    for c in (0.30, 0.70):
        rough -= 0.20 * np.exp(-((yy - c) ** 2) / (2 * 0.055 ** 2))
    save_rough("asphalt", np.clip(rough, 0.55, 1.0))


def sidewalk():
    s = 1024
    n1 = fbm_tiled(s, beta=2.4)
    n2 = fbm_tiled(s, beta=3.6)
    n3 = fbm_tiled(s, beta=4.4)
    base = np.array([172, 170, 162], dtype=np.float32)
    arr = base[None, None, :] * (0.84 + 0.32 * n1[..., None]) * (0.92 + 0.16 * n2[..., None])
    arr *= (0.95 + 0.10 * n3[..., None])
    img = img255(arr)
    d = ImageDraw.Draw(img)
    # slab joints 2x2 with dark grime line + light chamfer highlight
    for gx in (0, s // 2):
        d.rectangle([gx - 4, 0, gx + 4, s], fill=(92, 90, 84))
        d.rectangle([gx + 4, 0, gx + 6, s], fill=(198, 196, 188))
    for gy in (0, s // 2):
        d.rectangle([0, gy - 4, s, gy + 4], fill=(92, 90, 84))
        d.rectangle([0, gy + 4, s, gy + 6], fill=(198, 196, 188))
    # dark gum spots + faint stains
    for _ in range(260):
        x, y = rng.uniform(0, s), rng.uniform(0, s)
        r = rng.uniform(2, 6)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(70, 68, 62))
    img = speckle(img, 16000, [(116, 114, 106), (206, 204, 198), (78, 76, 70), (150, 146, 132)], 1, 2, alpha=140)
    save("sidewalk", img, n3)
    rough = 0.88 + 0.12 * n2
    save_rough("sidewalk", np.clip(rough, 0.7, 1.0))


# ------------------------------------------------------------------ walls
def stucco(name, rgb, beta=2.6, contrast=0.24, streaks=10):
    s = 1024
    n1 = fbm_tiled(s, beta=beta)
    n2 = fbm_tiled(s, beta=3.4)
    base = np.array(rgb, dtype=np.float32)
    arr = base[None, None, :] * ((1 - contrast / 2) + contrast * n1[..., None]) * (0.94 + 0.12 * n2[..., None])
    streak = np.zeros((s, s), np.float32)
    for _ in range(streaks):
        x = int(rng.uniform(0, s)); ln = int(rng.uniform(s * 0.08, s * 0.4)); wd = int(rng.uniform(2, 7))
        streak[:ln, x:x + wd] += rng.uniform(0.02, 0.07)
    arr *= (1 - streak[..., None])
    img = speckle(img255(arr), 14000, [(90, 86, 76), (225, 220, 205), (120, 112, 96)], 1, 2, alpha=100)
    # peeling patches: irregular substrate-coloured blobs with dark edge
    d = ImageDraw.Draw(img)
    sub = tuple(max(0, int(c * 0.62)) for c in rgb)
    for _ in range(4):
        cx, cy = rng.uniform(0, s), rng.uniform(0, s)
        pts = []
        for k in range(9):
            ang = k * math.pi * 2 / 9
            rr = rng.uniform(28, 95)
            pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr * 0.7))
        d.polygon(pts, fill=sub)
        d.line(pts + [pts[0]], fill=tuple(max(0, int(c * 0.45)) for c in rgb), width=3)
    save(name, img, n2)


def tile_facade():
    s = 1024
    tw = 64  # ~100mm tiles at 1.6m repeat
    img = Image.new("RGB", (s, s), (148, 144, 136))
    d = ImageDraw.Draw(img)
    palette = [(196, 190, 172), (182, 178, 162), (204, 198, 182), (172, 168, 152), (188, 182, 166)]
    for r in range(s // tw):
        for c in range(s // tw):
            col = palette[rng.integers(len(palette))]
            jitter = int(rng.uniform(-10, 10))
            col = tuple(max(0, min(255, v + jitter)) for v in col)
            d.rectangle([c * tw + 2, r * tw + 2, (c + 1) * tw - 2, (r + 1) * tw - 2], fill=col)
    n = fbm_tiled(s, beta=3.0)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.88 + 0.24 * n[..., None])
    img2 = speckle(to_img(arr), 5000, [(100, 96, 86), (220, 214, 196)], 1, 2, alpha=90)
    save("tile_facade", img2, n)


def kawara():
    """Dark grey Japanese roof tiles: channel profile across, courses down."""
    s = 1024
    cols, rows = 10, 6
    tw, th = s / cols, s / rows
    xs = (np.arange(s) % tw) / tw
    ys = (np.arange(s) % th) / th
    profile = 0.42 + 0.66 * np.sin(np.pi * xs) ** 0.85
    lip = np.ones(s, np.float32)
    lip = np.where(ys > 0.88, 0.45, lip)
    lip = np.where((ys > 0.80) & (ys <= 0.88), 1.10, lip)
    jitter = rng.uniform(0.84, 1.14, (rows, cols)).astype(np.float32)
    ridx = np.minimum((np.arange(s) / th).astype(int), rows - 1)
    cidx = np.minimum((np.arange(s) / tw).astype(int), cols - 1)
    tone = jitter[ridx[:, None], cidx[None, :]]
    base = np.array([88, 94, 104], dtype=np.float32)
    shade = profile[None, :] * lip[:, None] * tone
    arr = base[None, None, :] * shade[..., None]
    n = fbm_tiled(s, beta=2.8)
    arr *= (0.86 + 0.28 * n[..., None])
    groove = ((np.arange(s) % tw) < 3).astype(np.float32)
    arr *= (1 - 0.4 * groove[None, :, None])
    moss = fbm_tiled(s, beta=3.0)
    mimg = img255(arr)
    marr = np.asarray(mimg).astype(np.float32)
    mm = np.clip((moss - 0.62) * 2.2, 0, 0.55)[..., None]
    marr = marr * (1 - mm) + np.array([86, 102, 66], dtype=np.float32)[None, None, :] * mm
    img = speckle(img255(marr), 6000, [(52, 56, 64), (140, 148, 160), (70, 60, 48)], 1, 3, alpha=120)
    bump = (np.sin(np.pi * xs) ** 0.9)[None, :] * (0.7 + 0.3 * lip[:, None]) + 0.12 * n
    save("kawara", img, bump)


def shutter():
    s = 512
    img = Image.new("RGB", (s, s), (168, 172, 176))
    d = ImageDraw.Draw(img)
    slat = s // 12
    for i in range(12):
        y0 = i * slat
        for k in range(8):
            t = k / 7.0
            v = int(150 + 55 * math.sin(t * math.pi * 0.9))
            d.rectangle([0, y0 + k * slat // 8, s, y0 + (k + 1) * slat // 8], fill=(v, v + 3, v + 6))
        d.rectangle([0, y0 + slat - 3, s, y0 + slat], fill=(96, 100, 104))
    n = fbm_tiled(s, beta=3.0)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.88 + 0.24 * n[..., None])
    img2 = speckle(to_img(arr), 4000, [(110, 84, 60), (200, 204, 208)], 1, 3, alpha=100)
    save("shutter", img2, n)


def awning_stripes():
    s = 512
    img = Image.new("RGB", (s, s), (232, 224, 200))
    d = ImageDraw.Draw(img)
    for x in range(0, s, 64):
        d.rectangle([x, 0, x + 32, s], fill=(172, 84, 58))
    n = fbm_tiled(s, beta=3.4)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.9 + 0.2 * n[..., None])
    save("awning", to_img(arr), n)


# ------------------------------------------------------------------ signs & fronts
def vtext_sign(name, word, bg, fg, border=None, sub=None, icon=None, w=320, h=1024):
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    if border:
        d.rectangle([10, 10, w - 10, h - 10], outline=border, width=8)
    f_main = font(int(w * 0.52))
    if icon == "flower":
        cx, cy = w // 2, int(h * 0.14)
        for a in range(6):
            ang = a * math.pi / 3
            px, py = cx + int(math.cos(ang) * 34), cy + int(math.sin(ang) * 28)
            d.ellipse([px - 22, py - 22, px + 22, py + 22], fill=(232, 130, 160), outline=(200, 90, 120))
        d.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=(246, 200, 80))
        y0 = int(h * 0.24)
    elif icon == "cup":
        cx, cy = w // 2, int(h * 0.13)
        d.rectangle([cx - 42, cy - 8, cx + 42, cy + 30], outline=fg, width=7)
        d.arc([cx + 36, cy, cx + 66, cy + 26], -80, 80, fill=fg, width=6)
        for dx in (-18, 6):
            pts = [(cx + dx, cy - 14), (cx + dx - 8, cy - 30), (cx + dx + 6, cy - 44)]
            d.line(pts, fill=fg, width=5)
        y0 = int(h * 0.28)
    elif icon == "bike":
        cx, cy = w // 2, int(h * 0.14)
        d.ellipse([cx - 62, cy - 6, cx - 14, cy + 42], outline=fg, width=7)
        d.ellipse([cx + 16, cy - 6, cx + 64, cy + 42], outline=fg, width=7)
        d.line([(cx - 38, cy + 18), (cx - 8, cy - 22), (cx + 30, cy + 18), (cx - 38, cy + 18)], fill=fg, width=7)
        d.line([(cx - 8, cy - 22), (cx + 40, cy + 18)], fill=fg, width=7)
        d.line([(cx - 14, cy - 28), (cx + 2, cy - 28)], fill=fg, width=7)
        y0 = int(h * 0.28)
    elif icon == "wheat":
        cx, cy = w // 2, int(h * 0.16)
        d.line([(cx, cy - 52), (cx, cy + 52)], fill=fg, width=6)
        for sgn in (-1, 1):
            for k in range(4):
                yy = cy - 40 + k * 24
                d.ellipse([cx + sgn * 20 - 16, yy - 12, cx + sgn * 20 + 16, yy + 16], outline=fg, width=5)
        y0 = int(h * 0.30)
    else:
        y0 = int(h * 0.16)
    step = int(h * 0.21)
    if not sub and icon is None and len(word) <= 3:
        y0 = h // 2 - step * (len(word) - 1) // 2
    for i, ch in enumerate(word):
        ctext(d, (w // 2, y0 + i * step), ch, f_main, fg)
    if sub:
        ctext(d, (w // 2, h - int(h * 0.08)), sub, font(int(w * 0.20)), fg)
    save(name, img)


def hsign(name, main, sub, bg, fg, accent=None, w=1024, h=256, main_size=118, sub_size=44):
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    if accent:
        d.rectangle([0, 0, w, 26], fill=accent[0])
        d.rectangle([0, 26, w, 40], fill=accent[1] if len(accent) > 1 else accent[0])
    ctext(d, (w // 2, int(h * 0.44)), main, font(main_size), fg)
    if sub:
        ctext(d, (w // 2, int(h * 0.80)), sub, font(sub_size), fg, bold=False)
    save(name, img)


def vending_front(name, dark=False):
    w, h = 512, 912
    body = (30, 32, 38) if dark else (238, 240, 244)
    img = Image.new("RGB", (w, h), body)
    d = ImageDraw.Draw(img)
    band = (196, 148, 32) if dark else (20, 58, 128)
    d.rectangle([0, 0, w, 108], fill=band)
    ctext(d, (150, 56), "のみもの", font(64), (255, 255, 255) if not dark else (24, 24, 24))
    # generic red-disc emblem
    d.ellipse([w - 110, 22, w - 26, 92], fill=(214, 40, 40))
    d.rectangle([w - 110, 50, w - 26, 62], fill=band)
    # display window
    wx0, wy0, wx1, wy1 = 22, 126, 338, 648
    d.rounded_rectangle([wx0, wy0, wx1, wy1], radius=10, fill=(16, 18, 22), outline=(90, 92, 100), width=3)
    palette = [(214, 48, 40), (30, 90, 200), (40, 160, 70), (246, 140, 20), (240, 240, 238),
               (24, 24, 28), (120, 200, 90), (250, 210, 60), (180, 60, 160), (80, 180, 220)]
    if dark:
        palette = [(150, 190, 80), (90, 160, 70), (220, 200, 90), (170, 220, 140), (240, 240, 230),
                   (60, 130, 60), (200, 180, 90), (110, 170, 110)]
    rows, cols = 6, 4
    cw = (wx1 - wx0 - 16) // cols
    rh = (wy1 - wy0 - 16) // rows
    for r in range(rows):
        y = wy0 + 10 + r * rh
        d.rectangle([wx0 + 8, y + rh - 12, wx1 - 8, y + rh - 8], fill=(120, 124, 132))
        for c in range(cols):
            cx = wx0 + 12 + c * cw
            col = palette[rng.integers(len(palette))]
            bottle = rng.random() < 0.45
            if bottle:
                d.rounded_rectangle([cx + 6, y + 14, cx + cw - 14, y + rh - 20], radius=8, fill=col)
                d.rectangle([cx + cw // 2 - 6, y + 4, cx + cw // 2 + 6, y + 16], fill=col)
                d.rectangle([cx + cw // 2 - 7, y + 2, cx + cw // 2 + 7, y + 7], fill=(230, 230, 230))
            else:
                d.rounded_rectangle([cx + 8, y + 16, cx + cw - 16, y + rh - 20], radius=6, fill=col)
                d.ellipse([cx + 10, y + 14, cx + cw - 18, y + 24], fill=(205, 208, 212))
            d.rectangle([cx + 10, y + rh // 2, cx + cw - 18, y + rh // 2 + 10], fill=(245, 245, 242))
            # price tag
            d.rectangle([cx + 8, y + rh - 18, cx + cw - 16, y + rh - 6], fill=(248, 248, 244))
            d.rectangle([cx + 14, y + rh - 14, cx + cw - 26, y + rh - 10], fill=(60, 60, 66))
    # control column
    px0 = wx1 + 14
    d.rounded_rectangle([px0, wy0, w - 14, wy1], radius=8, fill=(44, 46, 54) if not dark else (18, 18, 22))
    d.rectangle([px0 + 24, wy0 + 26, px0 + 34, wy0 + 96], fill=(10, 10, 12))      # coin slot
    d.rectangle([px0 + 58, wy0 + 26, px0 + 104, wy0 + 52], fill=(12, 12, 14))     # bill slot
    d.rectangle([px0 + 24, wy0 + 118, px0 + 104, wy0 + 150], fill=(90, 200, 210)) # display
    for br in range(4):
        for bc in range(2):
            bx, by = px0 + 30 + bc * 52, wy0 + 180 + br * 52
            col = palette[rng.integers(len(palette))]
            d.ellipse([bx, by, bx + 34, by + 34], fill=col, outline=(200, 200, 204), width=2)
    ctext(d, (px0 + 64, wy0 + 430), "つめた〜い", font(24), (255, 255, 255), bold=False)
    # pickup flap
    d.rounded_rectangle([22, 664, 338, 800], radius=8, fill=(52, 54, 60), outline=(120, 122, 128), width=3)
    d.rectangle([22, 716, 338, 726], fill=(30, 30, 34))
    # hot / cold zones band
    d.rectangle([0, 824, w // 2, h], fill=(246, 200, 170))
    d.rectangle([w // 2, 824, w, h], fill=(150, 200, 240))
    ctext(d, (w // 4, (824 + h) // 2), "あたたかい", font(40), (120, 60, 30))
    ctext(d, (3 * w // 4, (824 + h) // 2), "つめたい", font(40), (20, 70, 130))
    n = fbm_tiled(1024, beta=3.2)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.94 + 0.12 * n[:h, :w][..., None])
    save(name, to_img(arr), n[:h, :w])


def konbini_interior():
    w, h = 1024, 512
    img = Image.new("RGB", (w, h), (214, 206, 190))
    d = ImageDraw.Draw(img)
    for lx in (90, 380, 670):
        d.rectangle([lx, 8, lx + 200, 26], fill=(252, 252, 248))
    palette = [(168, 84, 70), (84, 116, 160), (96, 140, 100), (196, 140, 84), (214, 210, 198),
               (124, 160, 112), (206, 178, 110), (112, 150, 170), (180, 122, 96), (142, 112, 152)]
    for block in range(3):
        x0 = 30 + block * 335
        d.rectangle([x0, 60, x0 + 300, 440], fill=(240, 238, 230), outline=(170, 166, 154), width=3)
        for shelf in range(4):
            y = 110 + shelf * 82
            d.rectangle([x0 + 8, y + 58, x0 + 292, y + 66], fill=(190, 186, 174))
            x = x0 + 16
            while x < x0 + 272:
                bw = int(rng.uniform(22, 40)); bh = int(rng.uniform(38, 56))
                col = palette[rng.integers(len(palette))]
                d.rounded_rectangle([x, y + 62 - bh, x + bw, y + 62], radius=3, fill=col)
                d.rectangle([x + 2, y + 62 - bh // 2, x + bw - 2, y + 62 - bh // 2 + 7], fill=(248, 248, 246))
                x += bw + int(rng.uniform(4, 12))
    for i, tx in enumerate((180, 500, 820)):
        d.rectangle([tx - 16, 30, tx + 16, 120], fill=(214, 48, 40) if i != 1 else (30, 90, 200))
        ctext(d, (tx, 78), "セール" if i == 1 else "新商品", font(26), (255, 255, 255))
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    save("konbini_interior", img)


def road_signs():
    # speed limit 30 (regulatory): white disc, red ring, black 30
    s = 256
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([8, 8, s - 8, s - 8], fill=(248, 248, 248, 255), outline=(210, 30, 30, 255), width=22)
    ctext(d, (s // 2, s // 2 + 4), "30", font(130), (20, 20, 22, 255))
    img.save(os.path.join(OUT, "sign_speed30.png")); print("wrote sign_speed30")
    # pedestrian crossing guidance sign: blue square, walking figure
    img = Image.new("RGB", (s, s), (24, 80, 190))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, s - 8, s - 8], outline=(255, 255, 255), width=6)
    cx, cy = s // 2 - 18, s // 2 - 26
    d.ellipse([cx - 13, cy - 34, cx + 13, cy - 8], fill=(255, 255, 255))          # head
    d.line([(cx, cy - 6), (cx - 10, cy + 44)], fill=(255, 255, 255), width=13)     # torso lean
    d.line([(cx - 8, cy + 42), (cx - 44, cy + 84)], fill=(255, 255, 255), width=12)  # back leg
    d.line([(cx - 8, cy + 42), (cx + 30, cy + 74)], fill=(255, 255, 255), width=12)  # front leg
    d.line([(cx - 4, cy + 8), (cx + 30, cy + 28)], fill=(255, 255, 255), width=11)   # arm fwd
    d.line([(cx - 4, cy + 8), (cx - 34, cy + 30)], fill=(255, 255, 255), width=11)   # arm back
    for i in range(4):
        d.rectangle([34 + i * 52, s - 52, 66 + i * 52, s - 34], fill=(255, 255, 255))
    save("sign_crosswalk", img)
    # painted 止まれ road text (transparent, worn)
    w, h = 512, 256
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    ctext(d, (w // 2, h // 2), "止まれ", font(150), (240, 240, 238, 235))
    arr = np.asarray(img).astype(np.float32)
    mask = (rng.random((h, w)) > 0.06).astype(np.float32)[..., None]
    arr *= mask
    Image.fromarray(arr.astype(np.uint8)).save(os.path.join(OUT, "road_stop.png"))
    print("wrote road_stop")


def manhole():
    s = 512
    img = Image.new("RGB", (s, s), (58, 58, 60))
    d = ImageDraw.Draw(img)
    cx = cy = s // 2
    for r in (238, 196, 128, 66):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(84, 84, 86), width=7)
    for a in range(12):
        ang = a * math.pi / 6
        d.line([(cx + int(math.cos(ang) * 70), cy + int(math.sin(ang) * 70)),
                (cx + int(math.cos(ang) * 190), cy + int(math.sin(ang) * 190))], fill=(78, 78, 80), width=9)
    d.rectangle([cx - 52, cy - 30, cx + 52, cy + 30], outline=(96, 96, 98), width=6)
    ctext(d, (cx, cy), "下水", font(36), (110, 110, 112, 255))
    img = speckle(img, 5000, [(96, 70, 48), (140, 140, 142), (40, 40, 42)], 1, 3, alpha=140)
    n = fbm_tiled(s, beta=3.0)
    save("manhole", img, n)


def noren():
    w, h = 256, 512
    img = Image.new("RGB", (w, h), (32, 44, 82))
    d = ImageDraw.Draw(img)
    cx, cy = w // 2, h // 2
    d.ellipse([cx - 52, cy - 52, cx + 52, cy + 52], outline=(240, 238, 230), width=8)
    ctext(d, (cx, cy), "食堂", font(44), (240, 238, 230))
    n = fbm_tiled(h, beta=3.2)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.92 + 0.16 * n[:h, :w][..., None])
    save("noren", to_img(arr), n[:h, :w])


def mailbox_front():
    s = 256
    img = Image.new("RGB", (s, s), (196, 36, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, s, 26], fill=(226, 226, 222))
    d.rectangle([28, 52, s - 28, 72], fill=(30, 28, 28))
    ctext(d, (s // 2, int(s * 0.62)), "郵便", font(92), (255, 255, 255))
    save("mailbox_front", img)


def posters():
    # sale poster
    w, h = 384, 512
    img = Image.new("RGB", (w, h), (250, 214, 60))
    d = ImageDraw.Draw(img)
    cx, cy = w // 2, int(h * 0.36)
    for a in range(0, 360, 18):
        x2 = cx + int(math.cos(math.radians(a)) * 210); y2 = cy + int(math.sin(math.radians(a)) * 210)
        d.line([(cx, cy), (x2, y2)], fill=(246, 170, 40), width=15)
    d.ellipse([cx - 105, cy - 105, cx + 105, cy + 105], fill=(250, 214, 60))
    ctext(d, (cx, cy), "セール", font(96), (214, 40, 40))
    ctext(d, (cx, int(h * 0.78)), "本日限り", font(54), (40, 40, 44))
    save("poster_sale", img)
    # notice poster
    img = Image.new("RGB", (w, h), (244, 242, 238))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 92], fill=(214, 40, 40))
    ctext(d, (w // 2, 48), "お願い", font(62), (255, 255, 255))
    ctext(d, (w // 2, 150), "駐輪場", font(66), (40, 40, 44))
    for i in range(6):
        d.rounded_rectangle([52, 230 + i * 38, 52 + int(rng.uniform(180, 280)), 248 + i * 38], radius=7, fill=(110, 106, 96))
    save("poster_notice", img)
    # supermarket fresh poster
    img = Image.new("RGB", (w, h), (226, 240, 214))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 110], fill=(40, 130, 70))
    ctext(d, (w // 2, 56), "鮮魚・野菜", font(64), (255, 255, 255))
    cx, cy = w // 2, int(h * 0.48)
    d.ellipse([cx - 110, cy - 42, cx + 80, cy + 42], fill=(240, 140, 60), outline=(200, 100, 40), width=5)
    d.polygon([(cx + 76, cy), (cx + 140, cy - 46), (cx + 140, cy + 46)], fill=(240, 140, 60), outline=(200, 100, 40))
    d.ellipse([cx - 74, cy - 14, cx - 46, cy + 14], fill=(250, 250, 248))
    d.ellipse([cx - 64, cy - 5, cx - 54, cy + 5], fill=(30, 30, 34))
    for dx in (-60, -20, 20, 60):
        d.arc([cx + dx - 16, cy - 34, cx + dx + 16, cy + 30], 300, 60, fill=(200, 100, 40), width=4)
    ctext(d, (cx, int(h * 0.80)), "本日のおすすめ", font(48), (40, 90, 50))
    save("poster_fish", img)


def tactile_pave():
    """One 300mm tactile-guidance tile: mustard base, 3x3 raised dots."""
    s_ = 256
    n = fbm_tiled(s_, beta=3.2)
    base = np.array([198, 158, 56], dtype=np.float32)
    arr = base[None, None, :] * (0.90 + 0.20 * n[..., None])
    img = img255(arr)
    d = ImageDraw.Draw(img)
    bump = Image.new("L", (s_, s_), 110)
    bd = ImageDraw.Draw(bump)
    for r in range(3):
        for c in range(3):
            cx = int(s_ * (c + 0.5) / 3); cy = int(s_ * (r + 0.5) / 3)
            rr = 19
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(234, 200, 94), outline=(146, 110, 32), width=4)
            d.ellipse([cx - rr + 4, cy - rr + 4, cx + rr - 4, cy + rr - 4], fill=(226, 190, 82))
            bd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=235)
    img = speckle(img, 1200, [(150, 118, 40), (230, 196, 96)], 1, 2, alpha=90)
    save("tactile_pave", img, np.asarray(bump).astype(np.float32) / 255.0)


def canopy_jp():
    s = 1024
    n = fbm_tiled(s, beta=2.6)
    base = np.array([34, 52, 22], dtype=np.float32)
    arr = base[None, None, :] * (0.7 + 0.6 * n[..., None])
    img = img255(arr)
    d = ImageDraw.Draw(img)
    palette = [(58, 96, 36), (76, 120, 44), (44, 78, 28), (96, 140, 60), (66, 104, 38)]
    for _ in range(5200):
        x, y = rng.uniform(0, s), rng.uniform(0, s)
        ln = rng.uniform(11, 28); wd = ln * rng.uniform(0.32, 0.5)
        ang = rng.uniform(0, math.pi)
        col = palette[rng.integers(len(palette))]
        tone = rng.uniform(0.7, 1.3)
        col = tuple(min(255, int(c * tone)) for c in col)
        dx, dy = math.cos(ang) * ln / 2, math.sin(ang) * ln / 2
        px, py = -math.sin(ang) * wd / 2, math.cos(ang) * wd / 2
        d.polygon([(x - dx, y - dy), (x + px, y + py), (x + dx, y + dy), (x - px, y - py)], fill=col)
    img = img.filter(ImageFilter.GaussianBlur(0.5))
    save("canopy_jp", img, n)


def leaf_card_jp():
    s = 512
    ov = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    palette = [(58, 96, 36, 255), (76, 120, 44, 255), (44, 78, 28, 255), (96, 140, 60, 255)]
    for _ in range(900):
        x, y = rng.uniform(0, s), rng.uniform(0, s)
        ln = rng.uniform(13, 32); wd = ln * rng.uniform(0.32, 0.5)
        ang = rng.uniform(0, math.pi)
        col = palette[rng.integers(len(palette))]
        tone = rng.uniform(0.75, 1.25)
        col = tuple(min(255, int(c * tone)) for c in col[:3]) + (255,)
        dx, dy = math.cos(ang) * ln / 2, math.sin(ang) * ln / 2
        px, py = -math.sin(ang) * wd / 2, math.cos(ang) * wd / 2
        d.polygon([(x - dx, y - dy), (x + px, y + py), (x + dx, y + dy), (x - px, y - py)], fill=col)
    ov.save(os.path.join(OUT, "leaf_card_jp.png"))
    print("wrote leaf_card_jp (RGBA)")




def canopy_leaves():
    """RGBA leaf-cluster texture for tree canopies (alpha holes break silhouette)."""
    s = 1024
    ov = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    # dark under-mass so gaps read as shadowed interior, not sky holes everywhere
    base = fbm_tiled(s, beta=3.0)
    barr = (np.array([30, 44, 20], dtype=np.float32)[None, None, :] * (0.7 + 0.6 * base[..., None]))
    base_img = img255(barr).convert("RGBA")
    alpha = np.where(base > 0.42, 235, 120).astype(np.uint8)
    base_img.putalpha(Image.fromarray(alpha))
    ov.alpha_composite(base_img)
    palette = [(52, 84, 32), (68, 106, 40), (40, 68, 26), (88, 124, 54), (60, 94, 36), (76, 112, 48)]
    for _ in range(9000):
        x, y = rng.uniform(0, s), rng.uniform(0, s)
        ln = rng.uniform(16, 42); wd = ln * rng.uniform(0.34, 0.52)
        ang = rng.uniform(0, math.pi)
        col = palette[rng.integers(len(palette))]
        tone = rng.uniform(0.65, 1.3)
        col = tuple(min(255, int(c * tone)) for c in col) + (255,)
        dx, dy = math.cos(ang) * ln / 2, math.sin(ang) * ln / 2
        px, py = -math.sin(ang) * wd / 2, math.cos(ang) * wd / 2
        mx, my = x + px * 0.3, y + py * 0.3
        d.polygon([(x - dx, y - dy), (mx, my), (x + dx, y + dy), (x - px, y - py)], fill=col)
        d.line([(x - dx, y - dy), (x + dx, y + dy)], fill=tuple(min(255, int(c * 0.7)) for c in col[:3]) + (160,), width=2)
    ov.save(os.path.join(OUT, "canopy_leaves.png"))
    print("wrote canopy_leaves (RGBA)")


def grunge_decal():
    """Alpha streak texture: dark weathering running down (v=1 top -> transparent)."""
    w, h = 512, 512
    alpha = np.zeros((h, w), np.float32)
    for _ in range(46):
        x = rng.uniform(0, w)
        ln = rng.uniform(h * 0.35, h)
        wd = rng.uniform(5, 26)
        inten = rng.uniform(0.25, 0.85)
        x0 = int(max(0, x - wd / 2)); x1 = int(min(w, x + wd / 2))
        grad = np.linspace(inten, 0, int(ln))[:, None] ** 1.4
        alpha[:int(ln), x0:x1] = np.maximum(alpha[:int(ln), x0:x1], grad * rng.uniform(0.6, 1.0))
    # bottom splash darkening
    splash = np.linspace(0, 0.55, h)[:, None] ** 2
    alpha = np.maximum(alpha, splash * (0.6 + 0.4 * fbm_tiled(512, beta=3.4)[:h, :w]))
    rgb_a = np.tile(np.array([52, 50, 46], dtype=np.float32)[None, None, :], (h, w, 1))
    out = np.dstack([rgb_a, alpha[..., None] * 255]).astype(np.uint8)
    Image.fromarray(out, "RGBA").save(os.path.join(OUT, "grunge_decal.png"))
    print("wrote grunge_decal (RGBA)")


def window_dressings():
    # sheer curtain: pale luminous fabric, vertical folds
    w, h = 256, 320
    folds = 0.5 + 0.5 * np.sin(np.linspace(0, 22, w)[None, :] + fbm_tiled(h, beta=3.0)[:h, :w] * 2.0)
    base = np.array([216, 214, 206], dtype=np.float32)
    arr = base[None, None, :] * (0.72 + 0.38 * folds[..., None])
    arr *= np.linspace(1.02, 0.82, h)[:, None, None]
    save("window_curtain", img255(arr))
    # venetian blinds: horizontal slats, half-open
    img = Image.new("RGB", (w, h), (196, 196, 192))
    d = ImageDraw.Draw(img)
    slat = 16
    for y0 in range(0, h, slat):
        t = 0.5 + 0.5 * math.sin(0.9)
        d.rectangle([0, y0, w, y0 + slat // 2], fill=(222, 222, 218))
        d.rectangle([0, y0 + slat // 2, w, y0 + slat], fill=(150, 150, 146))
        d.rectangle([0, y0 + slat - 2, w, y0 + slat], fill=(96, 96, 94))
    img = speckle(img, 800, [(120, 118, 112), (230, 230, 226)], 1, 2, alpha=70)
    save("window_blinds", img)


def plates_and_details():
    # kei (yellow) plate
    w, h = 256, 128
    img = Image.new("RGB", (w, h), (246, 206, 32))
    d = ImageDraw.Draw(img)
    d.rectangle([4, 4, w - 4, h - 4], outline=(20, 20, 20), width=4)
    ctext(d, (w // 2, 34), "品川580", font(44), (18, 18, 18))
    ctext(d, (w // 2, 92), "あ 12-34", font(52), (18, 18, 18))
    save("plate_kei", img)
    # standard white plate
    img = Image.new("RGB", (w, h), (242, 242, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([4, 4, w - 4, h - 4], outline=(30, 60, 140), width=4)
    ctext(d, (w // 2, 34), "品川300", font(44), (24, 40, 96))
    ctext(d, (w // 2, 92), "さ 12-34", font(52), (24, 40, 96))
    save("plate_white", img)
    # vending header band (lit top panel)
    w2, h2 = 512, 140
    img = Image.new("RGB", (w2, h2), (252, 252, 250))
    d = ImageDraw.Draw(img)
    ctext(d, (170, h2 // 2), "のみもの", font(76), (20, 58, 128))
    d.ellipse([w2 - 120, 24, w2 - 36, 108], fill=(214, 40, 40))
    d.rectangle([w2 - 120, 60, w2 - 36, 74], fill=(252, 252, 250))
    save("vending_header", img)
    # bicycle basket weave
    s = 256
    img = Image.new("RGB", (s, s), (52, 54, 58))
    d = ImageDraw.Draw(img)
    step = 16
    for yy in range(0, s, step):
        for xx in range(0, s, step):
            if ((xx // step) + (yy // step)) % 2 == 0:
                d.rectangle([xx, yy, xx + step - 3, yy + step - 3], fill=(96, 100, 106))
            else:
                d.rectangle([xx, yy, xx + step - 3, yy + step - 3], fill=(66, 70, 76))
    save("basket_weave", img, fbm_tiled(s, beta=3.4))
    # tire tread bump (diagonal grooves)
    s = 256
    bump = np.full((s, s), 0.45, np.float32)
    xs = (np.arange(s)[None, :] + np.arange(s)[:, None]) % 24
    bump = np.where(xs < 7, 0.12, bump).astype(np.float32)
    bump += 0.1 * rng.random((s, s)).astype(np.float32)
    to_img(bump).save(os.path.join(OUT, "tire_bump.png"))
    print("wrote tire_bump")
    # bark: vertical fissured streaks
    s = 512
    n = fbm_tiled(s, beta=3.2)
    arr = np.array([92, 74, 56], dtype=np.float32)[None, None, :] * (0.65 + 0.7 * n[..., None])
    img2 = img255(arr)
    d = ImageDraw.Draw(img2)
    for _ in range(90):
        x = rng.uniform(0, s)
        pts = [(x + rng.uniform(-6, 6), y) for y in range(0, s, 32)]
        d.line(pts, fill=(48, 38, 28), width=int(rng.uniform(2, 6)))
    save("bark", img2, n)


if __name__ == "__main__":
    asphalt(); sidewalk()
    stucco("stucco_light", (200, 196, 184))
    stucco("stucco_warm", (188, 172, 148), contrast=0.3)
    stucco("mortar_dark", (152, 146, 132), contrast=0.34, beta=2.2)
    tile_facade(); kawara(); shutter(); awning_stripes()
    vending_front("vending_front1", dark=False)
    vending_front("vending_front2", dark=True)
    konbini_interior()
    hsign("sign_konbini", "コンビニ", "24時間営業中", (248, 248, 246), (22, 52, 110),
          accent=[(22, 52, 110), (214, 40, 40)], main_size=128, sub_size=46)
    hsign("sign_super", "スーパー", "食品・日用品", (238, 244, 238), (30, 110, 60),
          accent=[(30, 110, 60)], main_size=118, sub_size=48)
    vtext_sign("sign_shokudo", "食堂", (250, 240, 214), (178, 44, 36), border=(178, 44, 36))
    vtext_sign("sign_panya", "パン屋", (250, 232, 180), (120, 74, 30), icon="wheat")
    vtext_sign("sign_hanaya", "花屋", (250, 252, 248), (44, 120, 70), icon="flower")
    vtext_sign("sign_kissaten", "喫茶店", (38, 36, 40), (232, 200, 120), icon="cup")
    vtext_sign("sign_kusuri", "くすり", (250, 250, 248), (206, 36, 36), border=(206, 36, 36))
    vtext_sign("sign_jitensha", "自転車", (52, 78, 110), (248, 248, 248), icon="bike")
    hsign("nameplate", "青山荘", "", (58, 52, 44), (232, 200, 120), w=512, h=128, main_size=72)
    road_signs(); manhole(); noren(); mailbox_front(); posters()
    tactile_pave()
    canopy_leaves(); grunge_decal(); window_dressings(); plates_and_details()
    canopy_jp(); leaf_card_jp()
    print("ALL JAPAN TEXTURES DONE ->", OUT)
