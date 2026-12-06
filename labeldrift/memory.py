"""Label memory: remember what a labelled AI image looked like, so a repost
that has lost its metadata can inherit the label.

Two tiers, from cheap to robust:

* ``phash``     - 64-bit DCT perceptual hash, Hamming-distance lookup. Index side
  stores the full image, its centre square and their mirrors; query side tries
  the full image, a border-trimmed version (for screenshots) and the four
  quadrants (for collages) plus their mirrors.
* ``keypoints`` - ORB local features with an LSH index, per-image voting, then a
  RANSAC homography check on the best candidates. Crop- and collage-tolerant,
  more expensive.

Both are evaluated with real (never indexed) images as negatives, so the false
match rate is measured, not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

# ---------------------------------------------------------------- perceptual hash


def phash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    dct = cv2.dct(g)[:8, :8]
    flat = dct.flatten()
    med = np.median(flat[1:])
    bits = flat > med
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def center_square(img: Image.Image) -> Image.Image:
    s = min(img.size)
    return ImageOps.fit(img, (s, s))


def trim_to_content(img: Image.Image, std_thresh: float = 10.0) -> Image.Image:
    """Cut away app chrome around a photo: keep the longest run of 'busy' rows,
    then the longest run of busy columns inside it. Text rows are busy too, but
    they are short runs, so the photo band wins."""
    g = np.asarray(img.convert("L"), dtype=np.float32)

    def longest_run(mask: np.ndarray) -> tuple[int, int]:
        best, cur_start, best_rng = 0, None, (0, len(mask))
        for i, m in enumerate(list(mask) + [False]):
            if m and cur_start is None:
                cur_start = i
            elif not m and cur_start is not None:
                if i - cur_start > best:
                    best, best_rng = i - cur_start, (cur_start, i)
                cur_start = None
        return best_rng

    r0, r1 = longest_run(g.std(axis=1) > std_thresh)
    band = g[r0:r1]
    if band.size == 0:
        return img
    c0, c1 = longest_run(band.std(axis=0) > std_thresh)
    if (r1 - r0) < 16 or (c1 - c0) < 16:
        return img
    return img.crop((c0, r0, c1, r1))


def quadrants(img: Image.Image) -> list[Image.Image]:
    w, h = img.size
    return [img.crop((x, y, x + w // 2, y + h // 2)) for y in (0, h // 2) for x in (0, w // 2)]


def index_views(img: Image.Image) -> list[Image.Image]:
    base = [img, center_square(img)]
    return base + [ImageOps.mirror(v) for v in base]


def query_views(img: Image.Image) -> list[Image.Image]:
    trimmed = trim_to_content(img)
    views = [img, trimmed]
    for q in quadrants(img):
        views.append(trim_to_content(q))
    return views


@dataclass
class PHashIndex:
    threshold: int = 10
    hashes: list[tuple[int, str]] = field(default_factory=list)

    def add(self, key: str, img: Image.Image) -> None:
        for v in index_views(img):
            self.hashes.append((phash(v), key))

    def query(self, img: Image.Image, robust: bool = True) -> tuple[str | None, int]:
        views = query_views(img) if robust else [img]
        best_key, best_d = None, 65
        for v in views:
            h = phash(v)
            for ih, key in self.hashes:
                d = hamming(h, ih)
                if d < best_d:
                    best_key, best_d = key, d
        if best_d <= self.threshold:
            return best_key, best_d
        return None, best_d


# ---------------------------------------------------------------- keypoints


def _gray(img: Image.Image, max_side: int = 640) -> np.ndarray:
    g = img.convert("L")
    s = max_side / max(g.size)
    if s < 1:
        g = g.resize((max(1, round(g.width * s)), max(1, round(g.height * s))), Image.Resampling.BILINEAR)
    return np.asarray(g)


class KeypointIndex:
    """ORB + LSH voting + RANSAC verification."""

    def __init__(self, min_inliers: int = 20, n_features: int = 1500, shortlist: int = 3):
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.min_inliers = min_inliers
        self.shortlist = shortlist
        self.keys: list[str] = []
        self.kps: list[np.ndarray] = []
        self.descs: list[np.ndarray] = []
        self._matcher = None

    def add(self, key: str, img: Image.Image) -> None:
        kp, des = self.orb.detectAndCompute(_gray(img), None)
        if des is None or len(kp) < 8:
            return
        self.keys.append(key)
        self.kps.append(np.float32([k.pt for k in kp]))
        self.descs.append(des)
        self._matcher = None

    def _build(self) -> None:
        params = dict(algorithm=6, table_number=8, key_size=16, multi_probe_level=1)
        self._matcher = cv2.FlannBasedMatcher(params, dict(checks=64))
        self._matcher.add(self.descs)
        self._matcher.train()

    def _verify(self, qpts: np.ndarray, ipts: np.ndarray) -> int:
        if len(qpts) < 8:
            return 0
        _, mask = cv2.findHomography(qpts, ipts, cv2.RANSAC, 6.0)
        return int(mask.sum()) if mask is not None else 0

    def _query_one(self, img: Image.Image) -> tuple[str | None, int]:
        kp, des = self.orb.detectAndCompute(_gray(img), None)
        if des is None or len(kp) < 8 or not self.descs:
            return None, 0
        if self._matcher is None:
            self._build()
        qpts_all = np.float32([k.pt for k in kp])
        matches = self._matcher.knnMatch(des, k=2)
        per_img: dict[int, list[tuple[int, int]]] = {}
        for m in matches:
            if len(m) < 2:
                continue
            a, b = m
            if a.distance < 0.75 * b.distance:
                per_img.setdefault(a.imgIdx, []).append((a.queryIdx, a.trainIdx))
        ranked = sorted(per_img.items(), key=lambda kv: -len(kv[1]))[: self.shortlist]
        best_key, best_in = None, 0
        for idx, pairs in ranked:
            q = qpts_all[[p[0] for p in pairs]]
            t = self.kps[idx][[p[1] for p in pairs]]
            inl = self._verify(q, t)
            if inl > best_in:
                best_key, best_in = self.keys[idx], inl
        return best_key, best_in

    def query(self, img: Image.Image) -> tuple[str | None, int]:
        best_key, best_in = None, 0
        for view in (img, ImageOps.mirror(img)):
            k, n = self._query_one(view)
            if n > best_in:
                best_key, best_in = k, n
        if best_in >= self.min_inliers:
            return best_key, best_in
        return None, best_in
