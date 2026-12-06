import io
import random

import numpy as np
import pytest
import skimage.data as d
from PIL import Image

from labeldrift import backends as B
from labeldrift.detectors import ConstantDetector, classify_label, p_ai_from_scores
from labeldrift.memory import KeypointIndex, PHashIndex, hamming, phash, trim_to_content
from labeldrift.provenance import c2pa_available, read_provenance, tag_as_ai
from labeldrift.transforms import TRANSFORMS


@pytest.fixture(scope="module")
def photos():
    return [Image.fromarray(d.astronaut()), Image.fromarray(d.coffee()), Image.fromarray(d.chelsea()),
            Image.fromarray(d.rocket())]


def test_tags_roundtrip(photos):
    for fmt in ("PNG", "JPEG"):
        p = read_provenance(tag_as_ai(photos[0], fmt))
        assert p.iptc and p.any
        assert p.gentext == (fmt == "PNG")
        if c2pa_available():
            assert p.c2pa and p.c2pa_valid


def test_clean_image_has_no_tags(photos):
    buf = io.BytesIO()
    photos[0].save(buf, "PNG")
    assert not read_provenance(buf.getvalue()).any


def test_plain_pillow_drops_tags_and_careful_keeps_iptc(photos):
    data = tag_as_ai(photos[0], "JPEG")
    assert not read_provenance(B.pillow(data, "resize_50")).any
    kept = read_provenance(B.pillow_careful(data, "resize_50"))
    assert kept.iptc and not kept.c2pa_valid


def test_edit_never_keeps_valid_c2pa(photos):
    if not c2pa_available():
        pytest.skip("c2pa-python not installed")
    data = tag_as_ai(photos[0], "JPEG")
    for tool in B.available_backends():
        for op in B.OPERATIONS:
            try:
                assert not read_provenance(B.BACKENDS[tool](data, op)).c2pa_valid
            except B.Unsupported:
                pass


def test_all_transforms_return_rgb(photos):
    rng = random.Random(0)
    for name, fn in TRANSFORMS.items():
        out = fn(photos[0], rng, photos[1:])
        assert out.mode == "RGB" and min(out.size) > 10, name


def test_phash_stable_under_jpeg_not_across_photos(photos):
    a = phash(photos[0])
    assert hamming(a, phash(TRANSFORMS["jpeg_q60"](photos[0], None, []))) <= 4
    assert hamming(a, phash(photos[1])) > 10


def test_trim_recovers_screenshot_content(photos):
    shot = TRANSFORMS["screenshot"](photos[0], random.Random(0), [])
    trimmed = trim_to_content(shot)
    assert trimmed.height < shot.height * 0.6
    assert hamming(phash(trimmed), phash(photos[0])) <= 10


def test_memory_matches_reposts_and_rejects_others(photos):
    ph, kp = PHashIndex(), KeypointIndex()
    for i, im in enumerate(photos[:2]):
        ph.add(f"ai{i}", im)
        kp.add(f"ai{i}", im)
    rng = random.Random(1)
    assert ph.query(TRANSFORMS["flip"](photos[0], rng, []))[0] == "ai0"
    assert kp.query(TRANSFORMS["crop_60"](photos[1], rng, []))[0] == "ai1"
    collage = TRANSFORMS["collage_2x2"](photos[0], rng, photos[2:] * 2)
    assert kp.query(collage)[0] == "ai0"
    assert ph.query(photos[3])[0] is None
    assert kp.query(photos[3])[0] is None


def test_label_mapping():
    assert classify_label("artificial") == "ai"
    assert classify_label("FAKE") == "ai"
    assert classify_label("hum") == "real"
    assert classify_label("REAL") == "real"
    assert classify_label("cat") is None
    assert p_ai_from_scores([{"label": "human", "score": 0.2}, {"label": "artificial", "score": 0.8}]) == pytest.approx(0.8)
    assert p_ai_from_scores([{"label": "REAL", "score": 0.9}, {"label": "FAKE", "score": 0.1}]) == pytest.approx(0.1)


def test_end_to_end_with_fake_detector(tmp_path):
    from labeldrift.data import demo_images
    from labeldrift.experiment import run
    from labeldrift.report import build_site, summarize, write_markdown

    demo_images(tmp_path / "data")
    # Fake detector that "sees" the warm filter as AI: checks the plumbing.
    det = ConstantDetector("fake/det", fn=lambda im: float(np.asarray(im)[..., 0].mean() > 140))
    run(tmp_path / "data", tmp_path / "res", [det], n_per_class=4, n_metadata=2,
        transforms=["original", "jpeg_q85", "screenshot"])
    s = summarize(tmp_path / "res")
    assert s["stacks"]["original"]["meta"]["ai_labelled"] == 1.0
    assert s["stacks"]["screenshot"]["meta"]["ai_labelled"] == 0.0
    assert s["best_classifier"] == "fake/det"
    write_markdown(s, tmp_path / "res" / "REPORT.md")
    page = build_site(s, tmp_path / "site")
    assert "LabelDrift" in page.read_text()
