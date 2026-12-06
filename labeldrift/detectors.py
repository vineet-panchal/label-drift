"""Pixel classifiers: open-source AI-image detectors from Hugging Face.

Each detector is wrapped so it returns one number per image, ``p_ai`` in
[0, 1]. Models label their classes differently ("artificial", "FAKE", "ai",
"human", "REAL", ...), so labels are mapped with a small vocabulary and the
mapping is printed once per model so it can be checked.
"""

from __future__ import annotations

import re
from typing import Protocol, Sequence

from PIL import Image

DEFAULT_MODELS = [
    "umm-maybe/AI-image-detector",
    "Organika/sdxl-detector",
    "dima806/ai_vs_real_image_detection",
]

_AI_WORDS = re.compile(r"(artificial|\bai\b|fake|generated|synthetic|machine|dall|midjourney|diffusion|\bsd\b)", re.I)
_REAL_WORDS = re.compile(r"(real|human|\bhum\b|natural|authentic|photo|nature)", re.I)


class Detector(Protocol):
    name: str

    def predict(self, images: Sequence[Image.Image]) -> list[float]: ...


def classify_label(label: str) -> str | None:
    """Return 'ai', 'real' or None for an unrecognised class name."""
    if _AI_WORDS.search(label):
        return "ai"
    if _REAL_WORDS.search(label):
        return "real"
    return None


def p_ai_from_scores(scores: list[dict]) -> float:
    ai = sum(s["score"] for s in scores if classify_label(s["label"]) == "ai")
    real = sum(s["score"] for s in scores if classify_label(s["label"]) == "real")
    if ai == 0 and real == 0:
        raise ValueError(f"cannot map labels {[s['label'] for s in scores]}")
    return ai / (ai + real)


class HFDetector:
    def __init__(self, model_id: str, batch_size: int = 8, device: str | None = None):
        from transformers import pipeline

        self.name = model_id
        self.batch_size = batch_size
        kwargs = {}
        if device:
            kwargs["device"] = device
        self.pipe = pipeline("image-classification", model=model_id, **kwargs)
        labels = list(self.pipe.model.config.id2label.values())
        mapping = {l: classify_label(l) for l in labels}
        if "ai" not in mapping.values() and "real" not in mapping.values():
            raise ValueError(f"{model_id}: cannot tell which class means AI: {labels}")
        print(f"  {model_id}: label mapping {mapping}")

    def predict(self, images: Sequence[Image.Image]) -> list[float]:
        rgb = [im.convert("RGB") for im in images]
        out = self.pipe(rgb, batch_size=self.batch_size, top_k=None)
        return [p_ai_from_scores(o) for o in out]


class ConstantDetector:
    """Test double: returns a fixed score (or a per-image function of it)."""

    def __init__(self, name: str = "constant", fn=None):
        self.name = name
        self.fn = fn or (lambda im: 0.5)

    def predict(self, images: Sequence[Image.Image]) -> list[float]:
        return [float(self.fn(im)) for im in images]


def load_detectors(model_ids: Sequence[str], device: str | None = None) -> list[Detector]:
    out: list[Detector] = []
    for mid in model_ids:
        try:
            out.append(HFDetector(mid, device=device))
        except Exception as exc:  # model missing, gated, wrong head, no torch ...
            print(f"  skipping {mid}: {type(exc).__name__}: {str(exc)[:160]}")
    return out
