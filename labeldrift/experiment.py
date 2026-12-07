"""Run the study and write raw results to results/.

Two parts:

1. **Metadata survival** (``metadata.csv``): AI-tagged originals (PNG and
   JPEG, each with IPTC XMP + C2PA, PNG also with generation text) pushed
   through every edit x every available tool.
2. **Repost study** (``pixel.csv``): every AI and real image through every
   repost transform, scored by each pixel detector and looked up in the label
   memory (pHash naive, pHash robust, keypoints). The metadata column for each
   row is *measured* by encoding the transformed image the way the chosen
   "typical tool" would.
"""

from __future__ import annotations

import csv
import json
import random
import time
import zlib
from pathlib import Path
from typing import Sequence

from PIL import Image

from . import backends as B
from .data import list_images, load_rgb, sample
from .detectors import Detector
from .memory import KeypointIndex, PHashIndex
from .provenance import c2pa_available, read_provenance, tag_as_ai
from .transforms import TRANSFORMS

# Which file-level operation each repost transform performs, for measuring
# whether metadata would still be in the file. None = a brand-new file is
# created from pixels (screenshot, collage, filters/overlays exported from an
# editor), so nothing is carried over.
TRANSFORM_TO_OP = {
    "original": "upload",
    "jpeg_q85": "to_jpeg",
    "jpeg_q60": "to_jpeg",
    "webp_q80": "to_webp",
    "social_1080": "to_jpeg",
    "resize_50": "resize_50",
    "resize_25": "resize_50",
    "crop_80": "crop_80",
    "crop_60": "crop_80",
    "flip": "flip",
    "filter_warm": None,
    "text_overlay": None,
    "screenshot": None,
    "collage_2x2": None,
}


def metadata_study(ai_imgs: Sequence[Image.Image], out: Path, tools: Sequence[str]) -> list[dict]:
    rows = []
    for i, im in enumerate(ai_imgs):
        for fmt in ("PNG", "JPEG"):
            data = tag_as_ai(im, fmt)
            base = read_provenance(data).as_dict()
            rows.append({"image": i, "source": fmt, "tool": "-", "op": "upload", "supported": True, **base})
            for tool in tools:
                for op in B.OPERATIONS:
                    try:
                        prov = read_provenance(B.BACKENDS[tool](data, op)).as_dict()
                        rows.append({"image": i, "source": fmt, "tool": tool, "op": op, "supported": True, **prov})
                    except B.Unsupported:
                        rows.append({"image": i, "source": fmt, "tool": tool, "op": op, "supported": False})
    _write_csv(out / "metadata.csv", rows)
    return rows


def _metadata_after(tagged: bytes, transform: str, tool: str) -> bool:
    op = TRANSFORM_TO_OP[transform]
    if op is None:
        return False
    if op == "upload":
        return read_provenance(tagged).any
    try:
        return read_provenance(B.BACKENDS[tool](tagged, op)).any
    except B.Unsupported:
        return False


def pixel_study(
    ai_imgs: Sequence[Image.Image],
    real_imgs: Sequence[Image.Image],
    detectors: Sequence[Detector],
    out: Path,
    transforms: Sequence[str] = tuple(TRANSFORMS),
    typical_tool: str = "pillow",
    chunk: int = 16,
    seed: int = 0,
) -> list[dict]:
    # The label memory holds every AI original, as if each was labelled when it
    # was first uploaded with intact metadata.
    ph = PHashIndex()
    kp = KeypointIndex()
    for i, im in enumerate(ai_imgs):
        ph.add(f"ai{i}", im)
        kp.add(f"ai{i}", im)
    tagged = [tag_as_ai(im, "PNG", c2pa=False) for im in ai_imgs]  # C2PA never changes the answer here
    pool = list(real_imgs)
    items = [("ai", i, im) for i, im in enumerate(ai_imgs)] + [("real", i, im) for i, im in enumerate(real_imgs)]

    rows: list[dict] = []
    t0 = time.time()
    for t_name in transforms:
        fn = TRANSFORMS[t_name]
        for start in range(0, len(items), chunk):
            batch = items[start : start + chunk]
            imgs = []
            for cls, i, im in batch:
                rng = random.Random(zlib.crc32(f"{seed}|{t_name}|{cls}|{i}".encode()))
                imgs.append(fn(im, rng, pool))
            scores = {d.name: d.predict(imgs) for d in detectors}
            for j, ((cls, i, _), timg) in enumerate(zip(batch, imgs)):
                key = f"ai{i}"
                naive_key, naive_d = ph.query(timg, robust=False)
                rob_key, rob_d = ph.query(timg, robust=True)
                kp_key, kp_n = kp.query(timg)
                row = {
                    "transform": t_name,
                    "cls": cls,
                    "image": i,
                    "width": timg.width,
                    "height": timg.height,
                    "metadata": _metadata_after(tagged[i], t_name, typical_tool) if cls == "ai" else False,
                    # A hit only counts if it points at the right original; for
                    # real images any hit is a false match.
                    "phash_naive": (naive_key == key) if cls == "ai" else naive_key is not None,
                    "phash_robust": (rob_key == key) if cls == "ai" else rob_key is not None,
                    "keypoints": (kp_key == key) if cls == "ai" else kp_key is not None,
                    "phash_dist": rob_d,
                    "kp_inliers": kp_n,
                }
                for dname, vals in scores.items():
                    row[f"p_ai::{dname}"] = round(float(vals[j]), 5)
                rows.append(row)
        print(f"  {t_name:<13} done ({time.time() - t0:5.0f}s)")
    _write_csv(out / "pixel.csv", rows)
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _load_all(paths, max_side: int) -> list[Image.Image]:
    out = []
    for p in paths:
        try:
            out.append(load_rgb(p, max_side))
        except Exception as exc:  # missing or half-written download
            print(f"  skipping {p.name}: {type(exc).__name__}")
    return out


def run(
    data_dir: str | Path,
    out_dir: str | Path,
    detectors: Sequence[Detector],
    n_per_class: int | None = 100,
    n_metadata: int = 20,
    max_side: int = 768,
    seed: int = 0,
    transforms: Sequence[str] | None = None,
) -> dict:
    data_dir, out = Path(data_dir), Path(out_dir)
    ai_paths = sample(list_images(data_dir / "ai"), n_per_class, seed)
    real_paths = sample(list_images(data_dir / "real"), n_per_class, seed)
    if not ai_paths or not real_paths:
        raise SystemExit(f"need images in {data_dir}/ai and {data_dir}/real (run `labeldrift fetch`)")
    ai = _load_all(ai_paths, max_side)
    real = _load_all(real_paths, max_side)
    tools = B.available_backends()
    print(f"{len(ai)} AI + {len(real)} real images; tools: {', '.join(tools)}; C2PA: {c2pa_available()}")

    print("metadata survival ...")
    metadata_study(ai[:n_metadata], out, tools)
    print("repost study ...")
    pixel_study(ai, real, detectors, out, transforms or tuple(TRANSFORMS), seed=seed)

    meta = {
        "n_ai": len(ai),
        "n_real": len(real),
        "n_metadata": min(n_metadata, len(ai)),
        "tools": tools,
        "c2pa": c2pa_available(),
        "detectors": [d.name for d in detectors],
        "max_side": max_side,
        "seed": seed,
        "data_dir": str(data_dir),
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    return meta

