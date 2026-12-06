"""Pixel-level "repost" transforms: what happens to an image between the
generator and a Pinterest upload.

Every transform takes a decoded RGB image (plus a deterministic RNG and a pool
of other images for collages) and returns a new RGB image. Encoding to a file is
the caller's job, so the same transforms drive both the classifier study and the
label-memory study.
"""

from __future__ import annotations

import io
import random
from typing import Callable, Sequence

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

Transform = Callable[[Image.Image, random.Random, Sequence[Image.Image]], Image.Image]


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _webp(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "WEBP", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _resize(img: Image.Image, f: float) -> Image.Image:
    w, h = img.size
    return img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.Resampling.BICUBIC)


def _center_crop(img: Image.Image, keep: float) -> Image.Image:
    w, h = img.size
    cw, ch = round(w * keep), round(h * keep)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def identity(img, rng, pool):
    return img.copy()


def jpeg_q85(img, rng, pool):
    return _jpeg(img, 85)


def jpeg_q60(img, rng, pool):
    return _jpeg(img, 60)


def webp_q80(img, rng, pool):
    return _webp(img, 80)


def resize_50(img, rng, pool):
    return _resize(img, 0.5)


def resize_25(img, rng, pool):
    return _resize(img, 0.25)


def crop_80(img, rng, pool):
    return _center_crop(img, 0.8)


def crop_60(img, rng, pool):
    return _center_crop(img, 0.6)


def flip(img, rng, pool):
    return ImageOps.mirror(img)


def filter_warm(img, rng, pool):
    """A typical one-tap phone filter: warmer, punchier, slightly soft."""
    r, g, b = img.convert("RGB").split()
    r = r.point(lambda v: min(255, int(v * 1.08 + 6)))
    b = b.point(lambda v: int(v * 0.92))
    out = Image.merge("RGB", (r, g, b))
    out = ImageEnhance.Contrast(out).enhance(1.15)
    out = ImageEnhance.Color(out).enhance(1.2)
    return out.filter(ImageFilter.GaussianBlur(0.6))


def text_overlay(img, rng, pool):
    """A Pin-style title banner across the lower third."""
    out = img.convert("RGB").copy()
    w, h = out.size
    band_h = max(24, h // 6)
    top = int(h * 0.68)
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rectangle((0, top, w, top + band_h), fill=(255, 255, 255, 215))
    font = _font(max(12, band_h // 2))
    d.text((w // 20, top + band_h // 4), "10 cozy room ideas", fill=(30, 30, 30, 255), font=font)
    return Image.alpha_composite(out.convert("RGBA"), overlay).convert("RGB")


def screenshot_phone(img, rng, pool):
    """Someone screenshots the image on a phone and posts the screenshot.

    The image is letterboxed into a 1170x2532 portrait frame with a status bar,
    an app header and a bottom bar, then saved as PNG (as iOS does).
    """
    W, H = 1170, 2532
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    small, mid = _font(34), _font(40)
    d.text((60, 40), "9:41", fill=(0, 0, 0), font=small)
    d.text((W - 230, 40), "5G  87%", fill=(0, 0, 0), font=small)
    d.text((60, 150), "<   Saved ideas", fill=(20, 20, 20), font=mid)
    scale = W / img.width
    shown = img.convert("RGB").resize((W, max(1, round(img.height * scale))), Image.Resampling.BICUBIC)
    if shown.height > H - 600:
        shown = shown.crop((0, 0, W, H - 600))
    canvas.paste(shown, (0, 260))
    y = 260 + shown.height + 30
    d.text((60, y), "Saved to Living room  ·  2.1k saves", fill=(90, 90, 90), font=small)
    d.rectangle((0, H - 200, W, H), fill=(248, 248, 248))
    for i, label in enumerate(("Home", "Search", "+", "Inbox", "Saved")):
        d.text((60 + i * 230, H - 140), label, fill=(60, 60, 60), font=small)
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def collage_2x2(img, rng, pool):
    """A mood-board Pin: the image in one tile of a 2x2 grid with three others."""
    others = [p for p in pool if p is not img]
    picks = rng.sample(others, k=3) if len(others) >= 3 else (others * 3)[:3]
    tile = 512
    tiles = [ImageOps.fit(p.convert("RGB"), (tile, tile)) for p in picks]
    slot = rng.randrange(4)
    tiles.insert(slot, ImageOps.fit(img.convert("RGB"), (tile, tile)))
    gap = 12
    canvas = Image.new("RGB", (2 * tile + 3 * gap, 2 * tile + 3 * gap), (250, 248, 245))
    for i, t in enumerate(tiles):
        x = gap + (i % 2) * (tile + gap)
        y = gap + (i // 2) * (tile + gap)
        canvas.paste(t, (x, y))
    return _jpeg(canvas, 90)


def social_1080(img, rng, pool):
    """The usual social-network ingest: longest side 1080, JPEG q80."""
    w, h = img.size
    f = 1080 / max(w, h)
    out = _resize(img, f) if f < 1 else img.copy()
    return _jpeg(out, 80)


TRANSFORMS: dict[str, Transform] = {
    "original": identity,
    "jpeg_q85": jpeg_q85,
    "jpeg_q60": jpeg_q60,
    "webp_q80": webp_q80,
    "social_1080": social_1080,
    "resize_50": resize_50,
    "resize_25": resize_25,
    "crop_80": crop_80,
    "crop_60": crop_60,
    "flip": flip,
    "filter_warm": filter_warm,
    "text_overlay": text_overlay,
    "screenshot": screenshot_phone,
    "collage_2x2": collage_2x2,
}

DESCRIPTIONS = {
    "original": "Re-uploaded unchanged",
    "jpeg_q85": "Re-saved as JPEG, quality 85",
    "jpeg_q60": "Re-saved as JPEG, quality 60",
    "webp_q80": "Converted to WebP, quality 80",
    "social_1080": "Social-network ingest: 1080 px, JPEG 80",
    "resize_50": "Downscaled to 50%",
    "resize_25": "Downscaled to 25%",
    "crop_80": "Center crop keeping 80% per side",
    "crop_60": "Center crop keeping 60% per side",
    "flip": "Mirrored left-right",
    "filter_warm": "One-tap phone filter (warm, contrast, soft)",
    "text_overlay": "Pin title banner added",
    "screenshot": "Phone screenshot of the image in an app",
    "collage_2x2": "One tile of a 2x2 mood-board collage",
}

SHORT = {
    "original": "Unchanged",
    "jpeg_q85": "JPEG q85",
    "jpeg_q60": "JPEG q60",
    "webp_q80": "WebP q80",
    "social_1080": "Social ingest (1080, q80)",
    "resize_50": "Resize 50%",
    "resize_25": "Resize 25%",
    "crop_80": "Crop 80%",
    "crop_60": "Crop 60%",
    "flip": "Mirror",
    "filter_warm": "Phone filter",
    "text_overlay": "Title banner",
    "screenshot": "Phone screenshot",
    "collage_2x2": "2x2 collage tile",
}
