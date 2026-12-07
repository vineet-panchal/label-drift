# LabelDrift

**Do AI-image labels survive the way images actually move around?**

Pinterest labels Pins that may be AI-generated or AI-modified. It does this two
ways: it reads the image's metadata (the IPTC Photo Metadata Standard), and it
runs classifiers that look for AI content even when there are no markers. Both
signals are attached to a *file*. On Pinterest, though, images rarely arrive as
the file the generator produced. They arrive as screenshots, crops, re-saves,
filtered copies and tiles in mood-board collages.

LabelDrift measures how much of the label each repost destroys, and whether
remembering labelled images by their pixels ("label memory") wins it back.

## What it measures

1. **Metadata survival.** Each AI image is saved the way a well-behaved
   generator would save it:
   - an IPTC `DigitalSourceType = trainedAlgorithmicMedia` XMP packet
   - a signed C2PA (Content Credentials) manifest
   - Stable-Diffusion-style generation text (PNG only)

   The same everyday edit (re-save, convert, resize, crop, mirror) then runs
   through different real tools: plain Pillow server code, Pillow written
   carefully, OpenCV, ImageMagick and macOS `sips`. Each output is checked for
   any AI tag that is still present.
2. **Classifier robustness.** Open-source AI-image detectors from Hugging Face
   score AI and real photos after 14 repost transforms. Each detector's
   threshold is fixed at a 5% false-positive rate on *unedited* real photos, so
   any drop in the catch rate comes from the repost alone.
3. **Label memory.** A fingerprint of every AI image is stored when it first
   arrives with intact metadata. Reposts are then looked up three ways:
   - a perceptual hash
   - the same hash plus screenshot trimming, quadrant and mirror lookups
   - ORB keypoints with RANSAC verification

   Real photos that were never stored are looked up too, so false matches are
   measured.
4. **Stacked system.** Each signal is added on top of the last: metadata, then
   the classifier, then hash memory, then keypoint memory. For each transform
   the study reports the share of AI images that end up labelled and the share
   of real photos wrongly labelled. Metadata here is *measured* by re-encoding
   each repost, not assumed.

### Repost transforms

Unchanged, JPEG q85, JPEG q60, WebP q80, social ingest (1080 px, JPEG q80),
resize to 50% and 25%, centre crop to 80% and 60%, mirror, one-tap phone
filter, Pin title banner, phone screenshot (1170×2532 with app chrome), and one
tile of a 2×2 mood-board collage.

## Results

100 AI-generated and 100 real images from
[`Hemg/AI-Generated-vs-Real-Images-Datasets`](https://huggingface.co/datasets/Hemg/AI-Generated-vs-Real-Images-Datasets),
14 repost transforms, 3 open-source detectors, run on a laptop CPU. Full tables
are in [`results/REPORT.md`](results/REPORT.md), raw per-image rows in
`results/*.csv`, and the results page is [`site/index.html`](site/index.html).

**1. Whether metadata survives depends on the code, not the edit.** The same
resize, crop or format change kept the IPTC AI tag 100% of the time through
macOS `sips` and carefully written Pillow code, and 0% of the time through
plain Pillow or OpenCV, which is what most upload pipelines look like.
Screenshots and collages always start a new file, so they carry nothing.

**2. Content Credentials never survived an edit.** A *valid* C2PA manifest
survived 0% of edits in every tool. C2PA proves a file is untouched. It
cannot follow an image once anyone outside a C2PA-aware tool changes it.

**3. Classifier thresholds break under reposts even when ranking holds up.**
The strongest detector (`Organika/sdxl-detector`) caught 45% of unedited AI
images at a 5% false-positive rate. On phone screenshots it caught **0%**,
even though its AUROC barely moved (0.81 to 0.80). The screenshot didn't hide
the AI signal. It shifted every score, so a threshold tuned on clean uploads
stopped firing. On collage tiles it caught 1%. Compression did the reverse:
JPEG and WebP re-saves *raised* its catch rate to 56-60%, but also raised
false positives on real photos from 5% to 8-12%. Of the other two detectors,
one was close to chance on this data (AUROC 0.55), and the other reached 0.72.

**4. Label memory brings the label back, and keypoints are what make it
robust.** If every AI image is fingerprinted when it first arrives with intact
metadata:

| Repost | Metadata (plain Pillow) | + best classifier | + pHash memory | + keypoint memory |
|---|---|---|---|---|
| JPEG q85 | 0% | 56% | 100% | 100% |
| Crop to 60% | 0% | 37% | 37% | 99% |
| Title banner | 0% | 26% | 77% | 100% |
| Phone screenshot | 0% | 0% | 54% | 100% |
| 2x2 collage tile | 0% | 1% | 92% | 99% |

Neither memory tier matched a single never-seen real photo by mistake on any
transform, except one pHash lookup at 25% scale (1%). Every false label in the
full stack came from the classifier layer (at most 12%, on heavy JPEG and
WebP).

**What this suggests for a platform.** Treat the IPTC tag and C2PA as a way to
*seed* a label, then attach that label to the image's content (a fingerprint
index) rather than to the file. Recalibrate classifier thresholds on reposted
content (screenshots, collages, compressed copies), not only on clean uploads.

**Limits of this run.** It used 100 images per class from a single dataset.
The memory results assume every AI original was labelled once, which is the
best case. The detectors are small public models, not Pinterest's
classifiers.

## Run it

Needs Python 3.10, 3.11 or 3.12. Intel Macs can only use PyTorch 2.2.2, which doesn't
support newer Python.

```bash
./scripts/setup.sh                 # makes .venv and installs everything
source .venv/bin/activate
python -m pytest -q                # 10 tests, no downloads
python -m labeldrift demo          # offline end-to-end check on bundled photos

python -m labeldrift fetch --per-class 120   # AI + real images from Hugging Face
python -m labeldrift run --n 100             # ~30-60 min on a laptop CPU
python -m labeldrift report                  # results/REPORT.md + site/index.html
```

Options:

- `--models a/b c/d` picks which detectors to run.
- `--no-detectors` runs the metadata and memory studies only.
- `--transforms crop_60 screenshot` runs a subset of transforms.
- `fetch --dataset <id> --label-col <col>` uses any Hugging Face dataset whose
  labels are named classes such as "real" or "fake".

## Layout

| File | What it does |
|---|---|
| `labeldrift/provenance.py` | Writes IPTC XMP, C2PA and generation-text tags, and reads them back from raw bytes |
| `labeldrift/backends.py` | The same edit run through Pillow, careful Pillow, OpenCV, ImageMagick and `sips` |
| `labeldrift/transforms.py` | The 14 repost transforms |
| `labeldrift/detectors.py` | Hugging Face detector wrapper; maps class names such as "artificial", "FAKE" or "human" to a probability of AI |
| `labeldrift/memory.py` | Perceptual-hash and keypoint label memory |
| `labeldrift/experiment.py` | Runs both studies and writes `results/*.csv` |
| `labeldrift/report.py` | Metrics, `summary.json`, `REPORT.md` and the static results site |

## Caveats

- The AI tags are written by this project, imitating a generator that tags
  correctly. Many real generators tag less, so these results are a *best case*
  for metadata.
- The C2PA manifests are signed with throwaway test certificates. The study
  checks whether a manifest survives and still validates against the image,
  not whether the signer is trusted.
- Detectors may have seen images like the evaluation set in training. Absolute
  catch rates are optimistic, but the *drop* caused by each repost is the
  measurement that matters.
- Label memory can only help with images that were labelled once, which means
  an original that reached the platform with intact metadata or was caught by a
  classifier. It does nothing for an AI image whose first appearance is
  already a screenshot.

Independent student project. Not affiliated with Pinterest.
