# LabelDrift results

- Metadata label kept after a typical repost (avg over 13 reposts): **0%**
- With classifier + hash + keypoint memory: **100%**
- Best classifier (Organika/sdxl-detector): 45% caught on originals, 0% after *Phone screenshot of the image in an app*
- Worst false-label rate on real photos (full stack): 12%

## Metadata survival (any AI tag)

**JPEG originals**

| tool | reencode | to_jpeg | to_webp | resize_50 | crop_80 | flip |
|---|---|---|---|---|---|---|
| pillow | 0% | 0% | 0% | 0% | 0% | 0% |
| pillow_careful | 100% | 100% | 100% | 100% | 100% | 100% |
| opencv | 0% | 0% | 0% | 0% | 0% | 0% |
| sips | 100% | 100% | n/a | 100% | 100% | 100% |

**PNG originals**

| tool | reencode | to_jpeg | to_webp | resize_50 | crop_80 | flip |
|---|---|---|---|---|---|---|
| pillow | 0% | 0% | 0% | 0% | 0% | 0% |
| pillow_careful | 100% | 100% | 100% | 100% | 100% | 100% |
| opencv | 0% | 0% | 0% | 0% | 0% | 0% |
| sips | 100% | 100% | n/a | 100% | 100% | 100% |

## Stacked labelling (AI labelled / real mislabelled)

| transform | Metadata only | + pixel classifier | + hash memory | + keypoint memory |
|---|---|---|---|---|
| Re-uploaded unchanged | 100% / 0% | 100% / 5% | 100% / 5% | 100% / 5% |
| Re-saved as JPEG, quality 85 | 0% / 0% | 56% / 8% | 100% / 8% | 100% / 8% |
| Re-saved as JPEG, quality 60 | 0% / 0% | 57% / 12% | 100% / 12% | 100% / 12% |
| Converted to WebP, quality 80 | 0% / 0% | 60% / 12% | 100% / 12% | 100% / 12% |
| Social-network ingest: 1080 px, JPEG 80 | 0% / 0% | 58% / 11% | 100% / 11% | 100% / 11% |
| Downscaled to 50% | 0% / 0% | 41% / 3% | 100% / 3% | 100% / 3% |
| Downscaled to 25% | 0% / 0% | 37% / 2% | 100% / 3% | 100% / 3% |
| Center crop keeping 80% per side | 0% / 0% | 42% / 7% | 44% / 7% | 100% / 7% |
| Center crop keeping 60% per side | 0% / 0% | 37% / 6% | 37% / 6% | 99% / 6% |
| Mirrored left-right | 0% / 0% | 44% / 6% | 100% / 6% | 100% / 6% |
| One-tap phone filter (warm, contrast, soft) | 0% / 0% | 33% / 2% | 100% / 2% | 100% / 2% |
| Pin title banner added | 0% / 0% | 26% / 1% | 77% / 1% | 100% / 1% |
| Phone screenshot of the image in an app | 0% / 0% | 0% / 0% | 54% / 0% | 100% / 0% |
| One tile of a 2x2 mood-board collage | 0% / 0% | 1% / 0% | 92% / 0% | 99% / 0% |

## Classifiers (AI caught at 5% FPR on originals)

| transform | AI-image-detector | sdxl-detector | ai_vs_real_image_detection | ensemble (mean) |
|---|---|---|---|---|
| Re-uploaded unchanged | 5% | 45% | 31% | 19% |
| Re-saved as JPEG, quality 85 | 2% | 56% | 30% | 16% |
| Re-saved as JPEG, quality 60 | 0% | 57% | 29% | 14% |
| Converted to WebP, quality 80 | 3% | 60% | 30% | 29% |
| Social-network ingest: 1080 px, JPEG 80 | 1% | 58% | 29% | 15% |
| Downscaled to 50% | 5% | 41% | 32% | 20% |
| Downscaled to 25% | 4% | 37% | 35% | 26% |
| Center crop keeping 80% per side | 4% | 42% | 23% | 16% |
| Center crop keeping 60% per side | 3% | 37% | 12% | 11% |
| Mirrored left-right | 4% | 44% | 29% | 20% |
| One-tap phone filter (warm, contrast, soft) | 11% | 33% | 31% | 32% |
| Pin title banner added | 2% | 26% | 40% | 22% |
| Phone screenshot of the image in an app | 7% | 0% | 10% | 0% |
| One tile of a 2x2 mood-board collage | 3% | 1% | 11% | 14% |

## Label memory recall (false matches on real in brackets)

| transform | pHash | pHash + crops/mirror | keypoints |
|---|---|---|---|
| Re-uploaded unchanged | 100% (0%) | 100% (0%) | 100% (0%) |
| Re-saved as JPEG, quality 85 | 100% (0%) | 100% (0%) | 100% (0%) |
| Re-saved as JPEG, quality 60 | 100% (0%) | 100% (0%) | 100% (0%) |
| Converted to WebP, quality 80 | 100% (0%) | 100% (0%) | 100% (0%) |
| Social-network ingest: 1080 px, JPEG 80 | 100% (0%) | 100% (0%) | 100% (0%) |
| Downscaled to 50% | 100% (0%) | 100% (0%) | 100% (0%) |
| Downscaled to 25% | 100% (0%) | 100% (1%) | 90% (0%) |
| Center crop keeping 80% per side | 3% (0%) | 3% (0%) | 100% (0%) |
| Center crop keeping 60% per side | 0% (0%) | 0% (0%) | 99% (0%) |
| Mirrored left-right | 100% (0%) | 100% (0%) | 100% (0%) |
| One-tap phone filter (warm, contrast, soft) | 100% (0%) | 100% (0%) | 100% (0%) |
| Pin title banner added | 73% (0%) | 73% (0%) | 100% (0%) |
| Phone screenshot of the image in an app | 0% (0%) | 54% (0%) | 100% (0%) |
| One tile of a 2x2 mood-board collage | 0% (0%) | 92% (0%) | 90% (0%) |
