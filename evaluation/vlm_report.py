"""Build a self-contained gallery comparing the three experimental warning rules."""

import base64
import csv
import html
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.mismatch import GALLERIES, LOCAL, validation_photos
from evaluation.vlm_benchmark import shortlist


METHODS = {"clip": "CLIP", "single": "VLM first", "triple": "VLM best of three"}


def warned(row, method):
    return {"True": True, "False": False}[row[method + "_warning"]]


def decision(row, method):
    warning = warned(row, method)
    error = warning == (row["kind"] == "present")
    label = "Warning" if warning else "No warning"
    return f"<b>{label} · error</b>" if error else label


def main():
    with (LOCAL / "vlm-results.csv").open(encoding="utf8", newline="") as source:
        rows = list(csv.DictReader(source))
    with TemporaryDirectory() as tmp:
        photos = [base64.b64encode(p.read_bytes()).decode("ascii")
                  for p in validation_photos(Path(tmp), GALLERIES)]
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vantage Vision · Local verification</title>
<style>body{margin:auto;max-width:1000px;padding:3vw;color:#243122;background:#f7f4e9;
font:16px/1.5 system-ui}h1,h2,h3{font-family:Georgia}a{color:#345a32}
article{background:#fffef8;border-radius:16px;padding:18px;margin:20px 0}
div{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
figure{margin:0}img{background:#eeebdc;object-fit:contain;width:100%;height:min(24vw,220px)}
small,figcaption{font-size:.85rem;color:#525c47}b{color:#9f361c}h3{margin:.4em 0}
table{width:100%;text-align:left}td,th{padding:6px;border-bottom:1px solid #ccc}
@media(max-width:600px){div.decisions{display:block}table{font-size:.8rem}}</style>
<h1>Can a second model catch a mismatch?</h1>
<p>Inspect the three candidates in search order. The values below them measure
the model's preference for Yes over No in the batch. Higher means stronger support.
These are not probabilities. Only queries marked present have a labeled match.</p>
<label>Show <select id="filter"><option value="all">All prompts</option>
<option value="errors">Any error</option><option value="different">Disagreements</option>
<option value="hard">Hard mismatches</option></select></label>''']
    splits = ("confirmation", "evaluation", "calibration")
    page.append(" · ".join(f'<a href="#{s}">{s.title()}</a>' for s in splits))
    for split in splits:
        group = [r for r in rows if r["split"] == split]
        if len(group) != 100:
            raise ValueError("Incomplete benchmark")
        page.append(f'<h2 id="{split}">{split.title()}</h2><table><tr><th>Method</th>'
                    '<th>Detected mismatches / 75</th><th>False alarms / 25</th></tr>')
        for key, label in METHODS.items():
            flagged = [r for r in group if warned(r, key)]
            false = sum(r["kind"] == "present" for r in flagged)
            page.append(f"<tr><td>{label}</td><td>{len(flagged)-false}</td><td>{false}</td></tr>")
        page.append("</table>")
        for row in group:
            votes = {warned(row, key) for key in METHODS}
            classes = [row["kind"]]
            if (row["kind"] == "present") in votes:
                classes.append("errors")
            if len(votes) > 1:
                classes.append("different")
            page.append(f'<article class="{html.escape(" ".join(classes))}">'
                        f'<small>{html.escape(row["kind"].title())}</small>'
                        f'<h3>{html.escape(row["query"])}</h3><div>')
            for i, value in zip(shortlist(row), row["three_scores"].split(), strict=True):
                page.append(f'<figure><img loading="lazy" data-photo="{i}" alt="Photo {i}">'
                            f'<figcaption>Photo {i} · {float(value):+.2f}</figcaption></figure>')
            page.append('</div><div class="decisions">')
            for key, label in METHODS.items():
                page.append(f'<p>{label}<br>{decision(row, key)}</p>')
            page.append('</div></article>')
    page.append("<script>const photos=" + json.dumps(photos) + ";" + '''
for (const img of document.images) img.src="data:image/jpeg;base64,"+photos[img.dataset.photo];
document.getElementById("filter").onchange = e => {
  const group = e.target.value;
  for (const card of document.querySelectorAll("article"))
    card.hidden = group !== "all" && !card.classList.contains(group);
};
</script></html>''')
    (LOCAL / "vlm-report.html").write_text("".join(page), encoding="utf8")


if __name__ == "__main__":
    main()
