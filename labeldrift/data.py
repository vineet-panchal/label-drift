"""Image sets.

The study needs two folders: ``data/ai`` (AI-generated images) and
``data/real`` (camera photos). ``fetch_hf`` fills them from a Hugging Face
dataset; any folder of your own images works too.
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image

from .detectors import classify_label

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Datasets tried in order by `labeldrift fetch` when --dataset is not given.
# Each entry: (dataset id, split, image column, label column).
PRESETS = [
    ("Hemg/AI-Generated-vs-Real-Images-Datasets", "train", "image", "label"),
    ("date3k2/raw_real_fake_images", "train", "image", "label"),
]


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


def load_rgb(path: str | Path, max_side: int = 1024) -> Image.Image:
    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.LANCZOS)
    return im


def sample(paths: list[Path], n: int | None, seed: int) -> list[Path]:
    if n is None or n >= len(paths):
        return paths
    return sorted(random.Random(seed).sample(paths, n))


def _label_namer(ds, label_col: str):
    feat = ds.features.get(label_col) if getattr(ds, "features", None) else None
    names = getattr(feat, "names", None)

    def name(v) -> str:
        if names is not None and isinstance(v, int):
            return names[v]
        return str(v)

    return name


def fetch_hf(
    out_dir: str | Path,
    per_class: int = 100,
    dataset: str | None = None,
    split: str = "train",
    image_col: str = "image",
    label_col: str = "label",
    min_side: int = 256,
    max_scan: int = 20000,
) -> str:
    """Stream a dataset and save ``per_class`` images into out_dir/{ai,real}.

    Returns the dataset id that worked. Small images (< min_side) are skipped
    because the transforms include 25% downscales.
    """
    from datasets import load_dataset

    candidates = [(dataset, split, image_col, label_col)] if dataset else PRESETS
    errors = []
    for ds_id, sp, icol, lcol in candidates:
        try:
            ds = load_dataset(ds_id, split=sp, streaming=True)
            ds = ds.shuffle(seed=7, buffer_size=2000)
        except Exception as exc:
            errors.append(f"{ds_id}: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        namer = _label_namer(ds, lcol)
        counts = {"ai": 0, "real": 0}
        out = Path(out_dir)
        for cls in counts:
            (out / cls).mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(ds):
            if i >= max_scan or all(c >= per_class for c in counts.values()):
                break
            cls = classify_label(namer(row[lcol]))
            if cls is None:
                # Numeric labels without class names: refuse to guess.
                raise ValueError(
                    f"{ds_id}: label {row[lcol]!r} is not obviously AI or real; "
                    "use --dataset/--label-col on a dataset with named classes"
                )
            if counts[cls] >= per_class:
                continue
            im = row[icol]
            if not isinstance(im, Image.Image):
                continue
            if min(im.size) < min_side:
                continue
            im.convert("RGB").save(out / cls / f"{cls}_{counts[cls]:04d}.png")
            counts[cls] += 1
        if all(c > 0 for c in counts.values()):
            print(f"fetched {counts} from {ds_id}")
            return ds_id
        errors.append(f"{ds_id}: too few usable images {counts}")
    raise RuntimeError("no dataset worked:\n  " + "\n  ".join(errors))


def demo_images(out_dir: str | Path) -> int:
    """Offline stand-in images from scikit-image (all camera photos).

    Used for tests and for the metadata/memory studies when no network is
    available. They are written to both classes because metadata survival and
    label memory do not depend on whether the pixels came from a model; the
    classifier study is skipped in demo mode.
    """
    import numpy as np
    import skimage.data as d

    sources = []
    for n in ["astronaut", "chelsea", "coffee", "rocket", "immunohistochemistry", "retina", "hubble_deep_field", "camera"]:
        try:
            sources.append(getattr(d, n)())
        except BaseException:  # some sample images need a download (pytest turns that into a skip)
            pass
    try:
        sources.append(d.stereo_motorcycle()[0])
    except Exception:
        pass
    out = Path(out_dir)
    for cls in ("ai", "real"):
        (out / cls).mkdir(parents=True, exist_ok=True)
    count = {"ai": 0, "real": 0}
    # Split every photo into four tiles; tiles of one photo stay in one class so
    # the two classes never share content.
    for k, a in enumerate(sources):
        a = np.asarray(a)
        if a.ndim == 2:
            a = np.stack([a] * 3, -1)
        im = Image.fromarray(a[..., :3].astype("uint8"))
        cls = "ai" if k % 2 == 0 else "real"
        w, h = im.size
        for x0, x1 in ((0, w // 2), (w // 2, w)):
            for y0, y1 in ((0, h // 2), (h // 2, h)):
                im.crop((x0, y0, x1, y1)).save(out / cls / f"{cls}_{count[cls]:04d}.png")
                count[cls] += 1
    return sum(count.values())
