"""Metadata survival: run the same everyday edit through different real tools and
see which AI tags are still in the file afterwards.

Pixel-identical edits can keep or drop provenance depending on *which code*
does them, so each operation is run through every available backend:

* ``pillow``         - typical server code: open, edit, ``save()``.
* ``pillow_careful`` - the same code written by someone who copies XMP and PNG
  text chunks across on purpose.
* ``opencv``         - ``cv2.imdecode`` / ``cv2.imencode``.
* ``imagemagick``    - the ``magick`` / ``convert`` CLI (if installed).
* ``sips``           - macOS's built-in image tool (macOS only).

Screenshots and collages are not tool-dependent: they always produce a brand
new file from pixels, so they are reported separately with zero survival by
construction (and checked, not assumed, in :mod:`labeldrift.experiment`).
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from typing import Callable

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

OPERATIONS = ("reencode", "to_jpeg", "to_webp", "resize_50", "crop_80", "flip")

OP_DESCRIPTIONS = {
    "reencode": "Open and save again, same format",
    "to_jpeg": "Convert to JPEG",
    "to_webp": "Convert to WebP",
    "resize_50": "Resize to 50%",
    "crop_80": "Center crop to 80%",
    "flip": "Mirror left-right",
}

_EXT = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}


class Unsupported(Exception):
    pass


def _out_format(op: str, src_fmt: str) -> str:
    return {"to_jpeg": "JPEG", "to_webp": "WEBP"}.get(op, src_fmt)


def _pixel_op(img: Image.Image, op: str) -> Image.Image:
    if op == "resize_50":
        return img.resize((max(1, img.width // 2), max(1, img.height // 2)), Image.Resampling.BICUBIC)
    if op == "crop_80":
        w, h = img.size
        cw, ch = round(w * 0.8), round(h * 0.8)
        l, t = (w - cw) // 2, (h - ch) // 2
        return img.crop((l, t, l + cw, t + ch))
    if op == "flip":
        return ImageOps.mirror(img)
    return img


# --------------------------------------------------------------------------- backends


def _pillow(data: bytes, op: str, careful: bool) -> bytes:
    src = Image.open(io.BytesIO(data))
    src_fmt = src.format
    src.load()
    info = dict(src.info)
    img = _pixel_op(src.convert("RGB"), op)
    fmt = _out_format(op, src_fmt)
    buf = io.BytesIO()
    kwargs: dict = {}
    if fmt == "JPEG":
        kwargs["quality"] = 90
    if careful:
        xmp = info.get("xmp") or info.get("XML:com.adobe.xmp")
        if isinstance(xmp, str):
            xmp = xmp.encode("utf-8")
        if fmt == "PNG":
            png = PngImagePlugin.PngInfo()
            if xmp:
                png.add_itxt("XML:com.adobe.xmp", xmp.decode("utf-8", "ignore"))
            for k in ("parameters", "prompt", "workflow"):
                if k in info:
                    png.add_text(k, str(info[k]))
            kwargs["pnginfo"] = png
        elif xmp:
            kwargs["xmp"] = xmp
        if "exif" in info:
            kwargs["exif"] = info["exif"]
    img.save(buf, fmt, **kwargs)
    return buf.getvalue()


def pillow(data: bytes, op: str) -> bytes:
    return _pillow(data, op, careful=False)


def pillow_careful(data: bytes, op: str) -> bytes:
    return _pillow(data, op, careful=True)


def opencv(data: bytes, op: str) -> bytes:
    import cv2

    src_fmt = Image.open(io.BytesIO(data)).format
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if op == "resize_50":
        arr = cv2.resize(arr, (arr.shape[1] // 2, arr.shape[0] // 2), interpolation=cv2.INTER_AREA)
    elif op == "crop_80":
        h, w = arr.shape[:2]
        ch, cw = round(h * 0.8), round(w * 0.8)
        t, l = (h - ch) // 2, (w - cw) // 2
        arr = arr[t : t + ch, l : l + cw]
    elif op == "flip":
        arr = cv2.flip(arr, 1)
    fmt = _out_format(op, src_fmt)
    ok, enc = cv2.imencode(_EXT[fmt], arr)
    if not ok:
        raise Unsupported(f"opencv cannot encode {fmt}")
    return enc.tobytes()


def _magick_bin() -> list[str] | None:
    if shutil.which("magick"):
        return ["magick"]
    if shutil.which("convert") and _is_imagemagick("convert"):
        return ["convert"]
    return None


def _is_imagemagick(cmd: str) -> bool:
    try:
        out = subprocess.run([cmd, "-version"], capture_output=True, text=True, timeout=10)
    except Exception:
        return False
    return "ImageMagick" in (out.stdout + out.stderr)


def _run_file_tool(data: bytes, op: str, build: Callable[[str, str, str], list[str]]) -> bytes:
    src_fmt = Image.open(io.BytesIO(data)).format
    fmt = _out_format(op, src_fmt)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in" + _EXT[src_fmt])
        dst = os.path.join(tmp, "out" + _EXT[fmt])
        with open(src, "wb") as fh:
            fh.write(data)
        cmd = build(src, dst, fmt)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0 or not os.path.exists(dst):
            raise Unsupported((res.stderr or res.stdout).strip()[:200] or "tool failed")
        with open(dst, "rb") as fh:
            return fh.read()


def imagemagick(data: bytes, op: str) -> bytes:
    exe = _magick_bin()
    if not exe:
        raise Unsupported("ImageMagick not installed")

    def build(src: str, dst: str, fmt: str) -> list[str]:
        args = {
            "resize_50": ["-resize", "50%"],
            "crop_80": ["-gravity", "center", "-crop", "80%x80%+0+0", "+repage"],
            "flip": ["-flop"],
        }.get(op, [])
        q = ["-quality", "90"] if fmt in ("JPEG", "WEBP") else []
        return exe + [src] + args + q + [dst]

    return _run_file_tool(data, op, build)


def sips(data: bytes, op: str) -> bytes:
    if not shutil.which("sips"):
        raise Unsupported("sips is macOS-only")
    w, h = Image.open(io.BytesIO(data)).size

    def build(src: str, dst: str, fmt: str) -> list[str]:
        fmt_name = {"JPEG": "jpeg", "PNG": "png", "WEBP": "webp"}[fmt]
        args = ["-s", "format", fmt_name]
        if op == "resize_50":
            args += ["--resampleWidth", str(w // 2)]
        elif op == "crop_80":
            args += ["--cropToHeightWidth", str(round(h * 0.8)), str(round(w * 0.8))]
        elif op == "flip":
            args += ["--flip", "horizontal"]
        return ["sips", *args, src, "--out", dst]

    return _run_file_tool(data, op, build)


BACKENDS: dict[str, Callable[[bytes, str], bytes]] = {
    "pillow": pillow,
    "pillow_careful": pillow_careful,
    "opencv": opencv,
    "imagemagick": imagemagick,
    "sips": sips,
}


def available_backends() -> list[str]:
    out = ["pillow", "pillow_careful"]
    try:
        import cv2  # noqa: F401

        out.append("opencv")
    except Exception:
        pass
    if _magick_bin():
        out.append("imagemagick")
    if shutil.which("sips"):
        out.append("sips")
    return out
