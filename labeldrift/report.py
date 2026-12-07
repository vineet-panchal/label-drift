"""Turn results/*.csv into summary.json, REPORT.md and a static results site."""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backends import OP_DESCRIPTIONS, OPERATIONS
from .transforms import DESCRIPTIONS, SHORT

FPR_TARGET = 0.05
ENSEMBLE = "ensemble (mean)"

STACKS = [
    ("meta", "Metadata only"),
    ("meta_clf", "+ pixel classifier"),
    ("meta_clf_phash", "+ hash memory"),
    ("all", "+ keypoint memory"),
]


# ------------------------------------------------------------------ metrics


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney U, ties count half.
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def summarize(results: Path) -> dict:
    run = json.loads((results / "run.json").read_text())
    md = pd.read_csv(results / "metadata.csv")
    px = pd.read_csv(results / "pixel.csv")

    # ---- metadata survival matrix
    meta: dict = {"sources": {}}
    sup = md[(md["supported"] == True) & (md["op"] != "upload")]  # noqa: E712
    for src, g in sup.groupby("source"):
        table = {}
        for tool, gt in g.groupby("tool", sort=False):
            table[tool] = {}
            for op in OPERATIONS:
                go = gt[gt["op"] == op]
                if len(go) == 0:
                    continue
                table[tool][op] = {
                    sig: float(go[sig].astype(bool).mean())
                    for sig in ("any", "iptc", "c2pa", "c2pa_valid", "gentext")
                }
        meta["sources"][src] = table
    unsupported = md[md["supported"] == False]  # noqa: E712
    meta["unsupported"] = sorted({f"{r.tool}:{r.op}" for r in unsupported.itertuples()})

    # ---- pixel classifiers
    det_cols = [c for c in px.columns if c.startswith("p_ai::")]
    detectors = [c.split("::", 1)[1] for c in det_cols]
    if len(det_cols) > 1:
        px[f"p_ai::{ENSEMBLE}"] = px[det_cols].mean(axis=1)
        detectors.append(ENSEMBLE)
    transforms = list(dict.fromkeys(px["transform"]))
    clf: dict = {}
    thresholds = {}
    for d in detectors:
        col = f"p_ai::{d}"
        base_real = px[(px["transform"] == "original") & (px["cls"] == "real")][col].to_numpy()
        thr = float(np.quantile(base_real, 1 - FPR_TARGET)) if len(base_real) else 0.5
        thr = min(max(thr, 1e-6), 1.0)
        thresholds[d] = thr
        per_t = {}
        for t in transforms:
            ai = px[(px["transform"] == t) & (px["cls"] == "ai")][col].to_numpy()
            real = px[(px["transform"] == t) & (px["cls"] == "real")][col].to_numpy()
            per_t[t] = {
                "tpr": float((ai >= thr).mean()) if len(ai) else None,
                "fpr": float((real >= thr).mean()) if len(real) else None,
                "tpr_at_0.5": float((ai >= 0.5).mean()) if len(ai) else None,
                "fpr_at_0.5": float((real >= 0.5).mean()) if len(real) else None,
                "auroc": _auroc(ai, real),
                "mean_p_ai": float(ai.mean()) if len(ai) else None,
            }
        clf[d] = {"threshold": thr, "per_transform": per_t}
    best = None
    if detectors:
        best = max(detectors, key=lambda d: clf[d]["per_transform"].get("original", {}).get("auroc") or 0)

    # ---- memory
    mem: dict = {}
    for t in transforms:
        ai = px[(px["transform"] == t) & (px["cls"] == "ai")]
        real = px[(px["transform"] == t) & (px["cls"] == "real")]
        mem[t] = {
            tier: {"recall": float(ai[tier].astype(bool).mean()), "false_match": float(real[tier].astype(bool).mean())}
            for tier in ("phash_naive", "phash_robust", "keypoints")
        }

    # ---- stacked labelling system
    clf_hit = (px[f"p_ai::{best}"] >= thresholds[best]) if best else pd.Series(False, index=px.index)
    m = px["metadata"].astype(bool)
    s = {
        "meta": m,
        "meta_clf": m | clf_hit,
        "meta_clf_phash": m | clf_hit | px["phash_robust"].astype(bool),
        "all": m | clf_hit | px["phash_robust"].astype(bool) | px["keypoints"].astype(bool),
    }
    stacks: dict = {}
    for t in transforms:
        is_t = px["transform"] == t
        stacks[t] = {}
        for key, _ in STACKS:
            kept = s[key][is_t & (px["cls"] == "ai")]
            false = s[key][is_t & (px["cls"] == "real")]
            stacks[t][key] = {"ai_labelled": float(kept.mean()), "real_mislabelled": float(false.mean())}

    summary = {
        "run": run,
        "fpr_target": FPR_TARGET,
        "metadata": meta,
        "classifiers": clf,
        "best_classifier": best,
        "memory": mem,
        "stacks": stacks,
        "transforms": transforms,
        "headline": _headline(stacks, clf, best, mem, transforms),
    }
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _headline(stacks, clf, best, mem, transforms) -> dict:
    reposts = [t for t in transforms if t != "original"]
    meta_kept = np.mean([stacks[t]["meta"]["ai_labelled"] for t in reposts]) if reposts else None
    all_kept = np.mean([stacks[t]["all"]["ai_labelled"] for t in reposts]) if reposts else None
    worst = min(reposts, key=lambda t: stacks[t]["all"]["ai_labelled"]) if reposts else None
    out = {
        "metadata_kept_avg_repost": None if meta_kept is None else float(meta_kept),
        "full_stack_kept_avg_repost": None if all_kept is None else float(all_kept),
        "worst_transform_full_stack": worst,
        "worst_transform_kept": None if worst is None else stacks[worst]["all"]["ai_labelled"],
        "max_false_label_rate": float(max(stacks[t]["all"]["real_mislabelled"] for t in transforms)),
    }
    if best:
        pt = clf[best]["per_transform"]
        drop = min(reposts, key=lambda t: pt[t]["tpr"] if pt[t]["tpr"] is not None else 1)
        out.update(
            {
                "best_classifier_tpr_original": pt["original"]["tpr"],
                "best_classifier_worst_transform": drop,
                "best_classifier_tpr_worst": pt[drop]["tpr"],
            }
        )
    return out


# ------------------------------------------------------------------ charts (SVG)

SERIES = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)"]


def _pct(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.0f}%"


def bar_chart(rows: list[str], row_labels: dict, series: list[tuple[str, list]], title: str, note: str = "", tips: dict | None = None) -> str:
    """Horizontal grouped bars, values in [0, 1]. series: (name, values per row)."""
    n_s = len(series)
    bar_h, gap_s, gap_r = 9, 2, 14
    group_h = n_s * bar_h + (n_s - 1) * gap_s
    tips = tips or row_labels
    left, right, top = 190, 52, 34
    width = 760
    plot_w = width - left - right
    height = top + len(rows) * (group_h + gap_r) + 26
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}" class="chart">']
    # legend
    lx, ly = left, 8
    for i, (name, _) in enumerate(series):
        w_item = 24 + 7.2 * len(name)
        if lx + w_item > width and lx > left:
            lx, ly = left, ly + 18
        out.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" rx="2" fill="{SERIES[i]}"/>')
        out.append(f'<text x="{lx + 15}" y="{ly + 9}" class="legend">{html.escape(name)}</text>')
        lx += w_item
    legend_extra = ly - 8
    top += legend_extra
    height += legend_extra
    out[0] = f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}" class="chart">'
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + tick * plot_w
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{height - 22}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{height - 6}" class="tick" text-anchor="middle">{int(tick * 100)}%</text>')
    for r, row in enumerate(rows):
        y0 = top + r * (group_h + gap_r)
        out.append(
            f'<text x="{left - 10}" y="{y0 + group_h / 2 + 4:.1f}" class="rowlabel" text-anchor="end">'
            f"{html.escape(row_labels.get(row, row))}</text>"
        )
        for i, (name, vals) in enumerate(series):
            v = vals[r]
            y = y0 + i * (bar_h + gap_s)
            w = 0 if v is None else max(0.0, v) * plot_w
            tip = html.escape(f"{tips.get(row, row)} · {name}: {_pct(v)}")
            out.append(
                f'<g class="mark" data-tip="{tip}"><rect x="{left}" y="{y - 1}" width="{plot_w}" height="{bar_h + 2}" class="hit"/>'
                f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="2" fill="{SERIES[i]}"/></g>'
            )
        last = series[-1][1][r]
        out.append(
            f'<text x="{left + (last or 0) * plot_w + 6:.1f}" y="{y0 + (n_s - 1) * (bar_h + gap_s) + bar_h - 1}" class="val">{_pct(last)}</text>'
        )
    out.append("</svg>")
    head = f'<figure><figcaption><strong>{html.escape(title)}</strong>'
    if note:
        head += f"<span>{html.escape(note)}</span>"
    head += "</figcaption>"
    return head + "".join(out) + "</figure>"


def heatmap(tools: list[str], ops: list[str], values: dict, title: str, note: str = "") -> str:
    cell_w, cell_h, left, top = 92, 34, 130, 46
    width = left + cell_w * len(ops) + 10
    height = top + cell_h * len(tools) + 10
    ramp = ["#efefef", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart heat" role="img" aria-label="{html.escape(title)}">']
    for j, op in enumerate(ops):
        out.append(f'<text x="{left + j * cell_w + cell_w / 2}" y="{top - 10}" class="tick" text-anchor="middle">{op}</text>')
    for i, tool in enumerate(tools):
        out.append(f'<text x="{left - 10}" y="{top + i * cell_h + cell_h / 2 + 4}" class="rowlabel" text-anchor="end">{tool}</text>')
        for j, op in enumerate(ops):
            v = values.get(tool, {}).get(op)
            x, y = left + j * cell_w, top + i * cell_h
            if v is None:
                fill, txt, ink = "transparent", "n/a", "var(--t2)"
            else:
                fill = ramp[min(len(ramp) - 1, int(round(v * (len(ramp) - 1))))]
                txt, ink = _pct(v), ("#ffffff" if v >= 0.6 else "#191919")
            tip = html.escape(f"{tool} · {OP_DESCRIPTIONS.get(op, op)}: {txt} keep an AI tag")
            out.append(
                f'<g class="mark" data-tip="{tip}"><rect x="{x + 1}" y="{y + 1}" width="{cell_w - 2}" height="{cell_h - 2}" rx="3" fill="{fill}" class="cell"/>'
                f'<text x="{x + cell_w / 2}" y="{y + cell_h / 2 + 4}" text-anchor="middle" class="cellval" fill="{ink}">{txt}</text></g>'
            )
    out.append("</svg>")
    head = f'<figure><figcaption><strong>{html.escape(title)}</strong>'
    if note:
        head += f"<span>{html.escape(note)}</span>"
    return head + "</figcaption>" + "".join(out) + "</figure>"


def table(headers: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{html.escape(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tablewrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


# ------------------------------------------------------------------ site

CSS = """
.viz-root{color-scheme:light;--bg:#fbfaf8;--surface:#ffffff;--t1:#191919;--t2:#666666;--line:#e4e2de;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--accent:#e60023}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--bg:#121212;--surface:#191919;--t1:#efefef;--t2:#9c9c9c;--line:#333;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05}}
*{box-sizing:border-box}body{margin:0}
.viz-root{background:var(--bg);color:var(--t1);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Helvetica,Arial,sans-serif;min-height:100vh}
main{max-width:860px;margin:0 auto;padding:40px 20px 80px}
h1{font-size:34px;line-height:1.15;margin:0 0 6px;letter-spacing:-.02em}h1 span{color:var(--accent)}
h2{font-size:21px;margin:44px 0 8px;letter-spacing:-.01em}p{margin:8px 0}
.sub{color:var(--t2);font-size:16px;margin-bottom:26px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:22px 0}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.tile b{display:block;font-size:30px;letter-spacing:-.02em}.tile span{color:var(--t2);font-size:13px}
figure{margin:18px 0;background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:16px}
figcaption{margin-bottom:6px}figcaption span{display:block;color:var(--t2);font-size:13px}
.chart{width:100%;height:auto;display:block}.chart text{fill:var(--t1);font-size:12px}
.chart .tick,.chart .val{fill:var(--t2);font-size:11px}.chart .legend{font-size:12px}
.chart .grid{stroke:var(--line);stroke-width:1}.chart .hit{fill:transparent}
.chart .mark:hover rect:not(.hit):not(.cell){opacity:.8}.chart .heat .cellval,.chart .cellval{font-size:12px;font-weight:600}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;white-space:nowrap}th{color:var(--t2);font-weight:600}
details{margin:10px 0}summary{cursor:pointer;color:var(--t2)}
code{background:var(--surface);border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:13px}
#tip{position:fixed;pointer-events:none;background:var(--t1);color:var(--bg);padding:6px 9px;border-radius:7px;font-size:12px;opacity:0;transition:opacity .08s;z-index:9}
.callout{border-left:3px solid var(--accent);padding:4px 14px;margin:16px 0;color:var(--t1)}
footer{color:var(--t2);font-size:13px;margin-top:50px}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('.mark').forEach(m=>{
 m.addEventListener('mousemove',e=>{tip.textContent=m.dataset.tip;tip.style.opacity=1;
  tip.style.left=Math.min(e.clientX+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(e.clientY+14)+'px'});
 m.addEventListener('mouseleave',()=>tip.style.opacity=0);});
"""


def build_site(summary: dict, site_dir: Path, repo_url: str = "https://github.com/vineet-panchal/labeldrift") -> Path:
    run, hl = summary["run"], summary["headline"]
    T = summary["transforms"]
    reposts = [t for t in T if t != "original"]
    labels = {t: DESCRIPTIONS.get(t, t) for t in T}
    parts: list[str] = []

    demo = run.get("demo", False)
    tiles = [
        (_pct(hl["metadata_kept_avg_repost"]), "of AI images keep a metadata label when reposts go through plain server code (Pillow)"),
        (_pct(hl["full_stack_kept_avg_repost"]), "keep a label with classifier + label memory stacked on top"),
    ]
    if hl.get("best_classifier_worst_transform"):
        tiles.append(
            (
                _pct(hl["best_classifier_tpr_worst"]),
                f"best classifier's catch rate after {labels[hl['best_classifier_worst_transform']].lower()} "
                f"(vs {_pct(hl['best_classifier_tpr_original'])} on originals)",
            )
        )
    tiles.append((_pct(hl["max_false_label_rate"]), "worst-case real photos wrongly labelled by the full stack"))
    parts.append('<div class="tiles">' + "".join(f'<div class="tile"><b>{v}</b><span>{html.escape(s)}</span></div>' for v, s in tiles) + "</div>")

    # --- section 1: metadata
    parts.append("<h2>1. Does the metadata label survive an edit?</h2>")
    parts.append(
        "<p>Each AI image was saved the way a well-behaved generator would: an IPTC "
        "<code>DigitalSourceType = trainedAlgorithmicMedia</code> XMP packet, a signed C2PA manifest, and "
        "(for PNG) Stable-Diffusion-style generation text. Then the same everyday edit was run through "
        "different real tools and the file was checked for any surviving AI tag.</p>"
    )
    for src, tbl in summary["metadata"]["sources"].items():
        tools = list(tbl.keys())
        vals = {tool: {op: tbl[tool][op]["any"] for op in tbl[tool]} for tool in tools}
        parts.append(heatmap(tools, list(OPERATIONS), vals, f"Share of {src} originals that still carry any AI tag", "Rows: tool that did the edit. n/a: tool can't write that format."))
    c2 = [
        tbl[tool][op]["c2pa_valid"]
        for tbl in summary["metadata"]["sources"].values()
        for tool in tbl
        for op in tbl[tool]
    ]
    parts.append(
        f'<p class="callout">A <em>valid</em> C2PA manifest survived {_pct(float(np.mean(c2)) if c2 else 0)} of edits. '
        "Content Credentials prove an untouched file; any edit outside a C2PA-aware tool removes or breaks them. "
        "Screenshots and collages create a new file, so nothing is carried over in any tool.</p>"
    )

    # --- section 2: classifiers
    clf = summary["classifiers"]
    if clf:
        parts.append("<h2>2. Do pixel classifiers still catch AI images after a repost?</h2>")
        parts.append(
            f"<p>Open-source AI-image detectors, each with its threshold set so that {int(summary['fpr_target'] * 100)}% of "
            "<em>original</em> real photos are flagged. The bars show the share of AI images still caught after each repost.</p>"
        )
        dets = list(clf.keys())[:4]
        series = [(d.split("/")[-1], [clf[d]["per_transform"][t]["tpr"] for t in T]) for d in dets]
        parts.append(bar_chart(T, SHORT, series, "AI images caught (true-positive rate)", "Threshold fixed at 5% false positives on unedited real photos.", tips=labels))
        rows = []
        for d in clf:
            for t in T:
                p = clf[d]["per_transform"][t]
                rows.append([d.split("/")[-1], labels[t], _pct(p["tpr"]), _pct(p["fpr"]), "–" if p["auroc"] is None else f"{p['auroc']:.3f}"])
        parts.append("<details><summary>Table: every detector × transform</summary>" + table(["Detector", "Transform", "AI caught", "Real flagged", "AUROC"], rows) + "</details>")
    else:
        parts.append("<h2>2. Pixel classifiers</h2><p>Not run (no detectors loaded in this run).</p>")

    # --- section 3: memory
    mem = summary["memory"]
    parts.append("<h2>3. Label memory: remember the image, not the file</h2>")
    parts.append(
        "<p>When an image arrives with intact AI metadata, store a fingerprint of its pixels. Later reposts that match inherit "
        "the label even if the metadata is gone. Three lookups were tested: a plain perceptual hash, the same hash with "
        "screenshot-trimming, quadrant and mirror lookups, and ORB keypoint matching with geometric verification.</p>"
    )
    series = [
        ("pHash", [mem[t]["phash_naive"]["recall"] for t in T]),
        ("pHash + crops/mirror", [mem[t]["phash_robust"]["recall"] for t in T]),
        ("Keypoints", [mem[t]["keypoints"]["recall"] for t in T]),
    ]
    parts.append(bar_chart(T, SHORT, series, "AI reposts matched back to their labelled original", tips=labels))
    rows = [[labels[t]] + [_pct(mem[t][k]["false_match"]) for k in ("phash_naive", "phash_robust", "keypoints")] for t in T]
    parts.append("<details><summary>Table: false matches on real photos (never in the index)</summary>" + table(["Transform", "pHash", "pHash + crops/mirror", "Keypoints"], rows) + "</details>")

    # --- section 4: stacked
    st = summary["stacks"]
    parts.append("<h2>4. Stacking the signals</h2>")
    best = summary.get("best_classifier") or "none"
    parts.append(
        f"<p>Each layer is added on top of the previous one. Metadata is measured by actually re-encoding each repost the way "
        f"typical server code would (Pillow). The classifier layer uses <code>{html.escape(best.split('/')[-1])}</code>.</p>"
    )
    series = [(name, [st[t][key]["ai_labelled"] for t in T]) for key, name in STACKS]
    parts.append(bar_chart(T, SHORT, series, "AI images that end up labelled", tips=labels))
    rows = [[labels[t]] + [f"{_pct(st[t][k]['ai_labelled'])} / {_pct(st[t][k]['real_mislabelled'])}" for k, _ in STACKS] for t in T]
    parts.append("<details><summary>Table: AI labelled / real mislabelled</summary>" + table(["Transform"] + [n for _, n in STACKS], rows) + "</details>")

    # --- method
    parts.append("<h2>Setup</h2>")
    parts.append(
        f"<p>{run['n_ai']} AI-generated and {run['n_real']} real images "
        f"({'offline stand-in photos: classifier section skipped' if demo else html.escape(run.get('dataset') or run['data_dir'])}); "
        f"metadata study on {run['n_metadata']} images × 2 formats × {len(run['tools'])} tools × {len(OPERATIONS)} edits; "
        f"{len(T)} repost transforms; detectors: {html.escape(', '.join(run['detectors']) or 'none')}. "
        f"Tools: {html.escape(', '.join(run['tools']))}. Run {html.escape(run['created'])}, seed {run['seed']}.</p>"
    )
    parts.append(f'<p>Code, raw CSVs and how to reproduce: <a href="{repo_url}">{repo_url}</a>.</p>')

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LabelDrift: do AI-image labels survive reposting?</title>
<style>{CSS}</style></head><body class="viz-root"><main>
<h1>Label<span>Drift</span></h1>
<p class="sub">Do AI-image labels survive the way images actually move around: screenshots, crops, re-saves and collages? A measurement of metadata, classifiers and label memory, with Pinterest's Gen AI labels in mind.</p>
{''.join(parts)}
<footer>Independent student project by Vineet Panchal. Not affiliated with Pinterest. All images are from public datasets; C2PA manifests are signed with throwaway test certificates.</footer>
</main><div id="tip"></div><script>{JS}</script></body></html>"""
    site_dir.mkdir(parents=True, exist_ok=True)
    path = site_dir / "index.html"
    path.write_text(page)
    return path


def write_markdown(summary: dict, path: Path) -> None:
    T = summary["transforms"]
    labels = {t: DESCRIPTIONS.get(t, t) for t in T}
    hl = summary["headline"]
    lines = ["# LabelDrift results", ""]
    lines.append(f"- Metadata label kept after a typical repost (avg over {len(T) - 1} reposts): **{_pct(hl['metadata_kept_avg_repost'])}**")
    lines.append(f"- With classifier + hash + keypoint memory: **{_pct(hl['full_stack_kept_avg_repost'])}**")
    if hl.get("best_classifier_worst_transform"):
        lines.append(
            f"- Best classifier ({summary['best_classifier']}): {_pct(hl['best_classifier_tpr_original'])} caught on originals, "
            f"{_pct(hl['best_classifier_tpr_worst'])} after *{labels[hl['best_classifier_worst_transform']]}*"
        )
    lines.append(f"- Worst false-label rate on real photos (full stack): {_pct(hl['max_false_label_rate'])}")
    lines += ["", "## Metadata survival (any AI tag)", ""]
    for src, tbl in summary["metadata"]["sources"].items():
        lines.append(f"**{src} originals**\n")
        lines.append("| tool | " + " | ".join(OPERATIONS) + " |")
        lines.append("|---|" + "---|" * len(OPERATIONS))
        for tool, ops in tbl.items():
            lines.append(f"| {tool} | " + " | ".join(_pct(ops[o]["any"]) if o in ops else "n/a" for o in OPERATIONS) + " |")
        lines.append("")
    lines += ["## Stacked labelling (AI labelled / real mislabelled)", ""]
    lines.append("| transform | " + " | ".join(n for _, n in STACKS) + " |")
    lines.append("|---|" + "---|" * len(STACKS))
    st = summary["stacks"]
    for t in T:
        lines.append(f"| {labels[t]} | " + " | ".join(f"{_pct(st[t][k]['ai_labelled'])} / {_pct(st[t][k]['real_mislabelled'])}" for k, _ in STACKS) + " |")
    if summary["classifiers"]:
        lines += ["", "## Classifiers (AI caught at 5% FPR on originals)", ""]
        dets = list(summary["classifiers"])
        lines.append("| transform | " + " | ".join(d.split("/")[-1] for d in dets) + " |")
        lines.append("|---|" + "---|" * len(dets))
        for t in T:
            lines.append(f"| {labels[t]} | " + " | ".join(_pct(summary["classifiers"][d]["per_transform"][t]["tpr"]) for d in dets) + " |")
    lines += ["", "## Label memory recall (false matches on real in brackets)", ""]
    lines.append("| transform | pHash | pHash + crops/mirror | keypoints |")
    lines.append("|---|---|---|---|")
    for t in T:
        m = summary["memory"][t]
        lines.append(f"| {labels[t]} | " + " | ".join(f"{_pct(m[k]['recall'])} ({_pct(m[k]['false_match'])})" for k in ("phash_naive", "phash_robust", "keypoints")) + " |")
    path.write_text("\n".join(lines) + "\n")
