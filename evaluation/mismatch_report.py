"""Calibrate a single warning rule and produce a local, inspectable error report."""

import base64
import csv
import html
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.mismatch import KINDS, LOCAL, SPLITS, load_cases, validation_photos


FEATURES = ("top", "top5", "margin", "z")


def read_results(path):
    with path.open(encoding="utf8", newline="") as source:
        rows = list(csv.DictReader(source))
    for row, case in zip(rows, load_cases(), strict=True):
        if any(row[k] != str(v) for k, v in case.items()):
            raise ValueError("Results do not match the current prompts. Rerun evaluation.mismatch.")
        if int(row["first"]) not in SPLITS[row["split"]]:
            raise ValueError("Result outside candidate gallery")
        for name in (*FEATURES, "weakest"):
            row[name] = float(row[name])
            if not math.isfinite(row[name]):
                raise ValueError("Nonfinite feature")
    return rows


def calibrate(rows, features=FEATURES):
    """Maximize negative warnings with at most one false warning among 25 positives."""
    if not rows or any(r["split"] != "calibration" for r in rows):
        raise ValueError("Calibration rows only")
    positives = [r for r in rows if r["kind"] == "present"]
    negatives = [r for r in rows if r["kind"] != "present"]
    if not positives or not negatives:
        raise ValueError("Need positive and negative calibration queries")
    best = None
    for name in features:
        for threshold in sorted({r[name] for r in rows}):
            missed = sum(r[name] < threshold for r in positives)
            if missed > 1:
                break
            caught = sum(r[name] < threshold for r in negatives)
            quality = (caught, -missed)
            if best is None or quality > best[0]:
                best = quality, name, threshold
    return best[1:]


def metrics(rows, warn):
    warnings = {k: sum(bool(warn(r)) for r in rows if r["kind"] == k) for k in KINDS}
    positives = sum(r["kind"] == "present" for r in rows)
    negatives = len(rows) - positives
    false_rejects = warnings["present"]
    true_accepts = positives - false_rejects
    false_accepts = negatives - sum(warnings.values()) + false_rejects
    return dict(warnings=warnings, far=false_accepts / negatives, frr=false_rejects / positives,
                precision=true_accepts / (true_accepts + false_accepts)
                if true_accepts + false_accepts else None, recall=true_accepts / positives)


def render(rows, feature, threshold, part_cutoff, path):
    with TemporaryDirectory() as tmp:
        photos = [base64.b64encode(p.read_bytes()).decode("ascii")
                  for p in validation_photos(Path(tmp))]
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vantage Vision · Description checks</title>
<style>body{margin:auto;max-width:1080px;background:#f6f3e9;color:#25331e;
font:16px/1.5 system-ui;padding:4vw}h1,h2{font-family:Georgia}
article{display:grid;grid-template-columns:minmax(130px,25%) 1fr;gap:20px;
margin:18px 0;padding:16px;background:#fffdf6;border-radius:14px}
img{width:100%;height:170px;object-fit:contain;background:#efece2}
section{border-top:1px solid #aba}p{margin:6px 0}strong{color:#953914}
summary{cursor:pointer}figure{margin:0}small{color:#526044}</style>
<h1>Can the search spot a missing detail?</h1>
<p>Each card shows the first result. Only the first description in each group should match.
The other three are deliberately wrong. Highlighted decisions disagree with the labels.</p>''']
    page.append(f"<p>Experimental warning when {feature} &lt; {threshold:.5f}. "
                "Scores measure similarity. Labels are provisional.</p>")
    for split, gallery in SPLITS.items():
        page.append(f"<section><h2>{split.title()} · {len(gallery)} photos</h2>")
        for i in gallery:
            family = [r for r in rows if int(r["family"]) == i]
            page.append(f"<h3>Photo {i}</h3>")
            for row in family:
                first = int(row["first"])
                warning = row[feature] < threshold
                decision = "Warning" if warning else "No warning"
                if warning == (row["kind"] == "present"):
                    decision = f"<strong>{decision} · error</strong>"
                parts = "Warning" if row["weakest"] < part_cutoff else "No warning"
                if (row["weakest"] < part_cutoff) == (row["kind"] == "present"):
                    parts = f"<strong>{parts} · error</strong>"
                page.append(f'<article><figure><img loading="lazy" alt="First result {first}" '
                            f'data-photo="{first}">'
                            f'<figcaption>First result · {first}</figcaption></figure><div>'
                            f'<small>{row["kind"].title()} · Best cosine {row["top"]:.3f}</small>'
                            f'<p>{html.escape(row["query"])}</p><p>Score rule · {decision}</p>'
                            f'<p>Clause rule · {parts}</p>'
                            f'<small>App · {html.escape(row["notice"] or "No warning")}</small>'
                            '</div></article>')
        page.append("</section>")
    page.append("<script>const photos=" + repr(photos) + ";"
                "for(const img of document.images) img.src='data:image/jpeg;base64,'+photos[img.dataset.photo];"
                "</script></html>")
    path.write_text("".join(page), encoding="utf8")


def main():
    rows = read_results(LOCAL / "mismatch-results.csv")
    calibration = [r for r in rows if r["split"] == "calibration"]
    name, cutoff = calibrate(calibration)
    _, part_cutoff = calibrate(calibration, ("weakest",))
    print("Warn below", name, cutoff)
    print("Clause check below", part_cutoff)
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        print(split, "app", metrics(subset, lambda r: r["notice"]))
        print(split, "score", metrics(subset, lambda r: r[name] < cutoff))
        print(split, "clauses", metrics(subset, lambda r: r["weakest"] < part_cutoff))
    render(rows, name, cutoff, part_cutoff, LOCAL / "mismatch-report.html")


if __name__ == "__main__":
    main()
