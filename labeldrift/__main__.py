"""LabelDrift command line.

    python -m labeldrift fetch            # download AI + real images into data/
    python -m labeldrift run              # run the study, write results/
    python -m labeldrift report           # summary.json, REPORT.md, site/index.html
    python -m labeldrift demo             # offline end-to-end check (no downloads)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="labeldrift")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download images from a Hugging Face dataset")
    f.add_argument("--per-class", type=int, default=120)
    f.add_argument("--dataset", help="HF dataset id (default: try built-in presets)")
    f.add_argument("--split", default="train")
    f.add_argument("--image-col", default="image")
    f.add_argument("--label-col", default="label")
    f.add_argument("--data", default=str(ROOT / "data"))

    r = sub.add_parser("run", help="run the study")
    r.add_argument("--data", default=str(ROOT / "data"))
    r.add_argument("--out", default=str(ROOT / "results"))
    r.add_argument("--n", type=int, default=100, help="images per class")
    r.add_argument("--n-metadata", type=int, default=20)
    r.add_argument("--models", nargs="*", help="HF detector ids (default: built-in list)")
    r.add_argument("--no-detectors", action="store_true")
    r.add_argument("--transforms", nargs="*")
    r.add_argument("--device", default=None, help="e.g. cpu, mps, cuda")
    r.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("report", help="build summary, REPORT.md and site/")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--site", default=str(ROOT / "site"))

    d = sub.add_parser("demo", help="offline end-to-end run on bundled sample photos")
    d.add_argument("--out", default=str(ROOT / "results_demo"))

    a = ap.parse_args(argv)

    if a.cmd == "fetch":
        from .data import fetch_hf

        used = fetch_hf(a.data, a.per_class, a.dataset, a.split, a.image_col, a.label_col)
        (Path(a.data) / "SOURCE.txt").write_text(used + "\n")
        return 0

    if a.cmd == "run":
        from .detectors import DEFAULT_MODELS, load_detectors
        from .experiment import run

        dets = []
        if not a.no_detectors:
            print("loading detectors ...")
            dets = load_detectors(a.models or DEFAULT_MODELS, device=a.device)
            if not dets:
                print("no detector loaded; continuing with metadata + memory only")
        meta = run(a.data, a.out, dets, n_per_class=a.n, n_metadata=a.n_metadata, seed=a.seed, transforms=a.transforms)
        src = Path(a.data) / "SOURCE.txt"
        if src.exists():
            meta["dataset"] = src.read_text().strip()
            (Path(a.out) / "run.json").write_text(json.dumps(meta, indent=2))
        print(f"results in {a.out}; next: python -m labeldrift report")
        return 0

    if a.cmd == "report":
        from .report import build_site, summarize, write_markdown

        s = summarize(Path(a.out))
        write_markdown(s, Path(a.out) / "REPORT.md")
        page = build_site(s, Path(a.site))
        print(json.dumps(s["headline"], indent=2))
        print(f"wrote {Path(a.out) / 'REPORT.md'} and {page}")
        return 0

    if a.cmd == "demo":
        from .data import demo_images
        from .experiment import run
        from .report import build_site, summarize, write_markdown

        out = Path(a.out)
        data = out / "data"
        shutil.rmtree(out, ignore_errors=True)
        n = demo_images(data)
        print(f"{n} sample photos (classifier study skipped: no AI pixels offline)")
        meta = run(data, out, [], n_per_class=None, n_metadata=6)
        meta["demo"] = True
        (out / "run.json").write_text(json.dumps(meta, indent=2))
        s = summarize(out)
        write_markdown(s, out / "REPORT.md")
        build_site(s, out / "site")
        print(json.dumps(s["headline"], indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
