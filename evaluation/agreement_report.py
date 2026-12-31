"""Offline comparison of original, missing-source and edited descriptions."""

import base64
import csv
import html
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.agreement import GALLERY, KINDS
from evaluation.mismatch import LOCAL, validation_photos
from src.verification import agreement


def main():
    with (LOCAL / "agreement.csv").open(encoding="utf8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 90:
        raise ValueError("Expected 90 cases")
    with TemporaryDirectory() as tmp:
        paths = validation_photos(Path(tmp), {"prefix": range(GALLERY.stop)})
        images = {i: base64.b64encode(paths[i].read_bytes()).decode("ascii") for i in GALLERY}

    names = {"present": "Original caption", "removed": "Source removed", "edited": "One detail changed"}
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vantage Vision · First-result review</title>
<style>body{background:#f6f3e9;color:#25331e;font:16px/1.5 system-ui;margin:auto;padding:3vw;max-width:1100px}
h1,h2{font-family:Georgia}section{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}
article{background:#fffdf6;border-radius:14px;padding:14px}
img{width:100%;height:215px;object-fit:contain;background:#edeadf;margin:.6em 0}
small{display:block;color:#626350}.error{box-shadow:inset 0 0 0 2px #a3401b}
table{width:100%;text-align:left}td,th{border-bottom:1px solid #c2c7bb;padding:6px}
@media(max-width:720px){section{grid-template-columns:1fr}table{font-size:.85rem}}</style>
<h1>How well do the models agree?</h1>
<p>Each card shows the first result. The original caption should match. The next search removes
its source from the library. The last restores the photo and changes the caption.
Outlines mark incorrect strong or unclear calls. Labels are provisional.</p>
<table><tr><th>Search</th><th>Strong</th><th>Possible</th><th>No clear match</th></tr>''']
    for kind in KINDS:
        counts = Counter(r["decision"] for r in rows if r["kind"] == kind)
        page.append(f'<tr><th>{names[kind]}</th><td>{counts["strong"]}</td>'
                    f'<td>{counts["possible"]}</td><td>{counts["unclear"]}</td></tr>')
    page.append('</table><p><label><input type="checkbox" id="errors"> Only groups with an outlined result</label></p>')
    for offset in range(0, len(rows), 3):
        group = rows[offset:offset + 3]
        source_id = int(group[0]["source"])
        if [r["kind"] for r in group] != list(KINDS) or any(int(r["source"]) != source_id for r in group):
            raise ValueError("Expected one complete caption family")
        page.append(f"<div><h2>Source photo {source_id}</h2><section>")
        for row in group:
            i = int(row["first"])
            clip, vlm = float(row["similarity"]), float(row["support"])
            state = agreement(clip, vlm)
            if state != row["decision"]:
                raise ValueError("Decisions changed. Repeat the experiment.")
            error = state == ("unclear" if row["kind"] == "present" else "strong")
            label = "No clear match" if state == "unclear" else state.title()
            page.append(f'<article class="{"error" if error else "normal"}"><b>{names[row["kind"]]}</b>'
                        f'<img loading="lazy" alt="Photo {i}" src="data:image/jpeg;base64,{images[i]}">'
                        f'<small>Photo {i} · CLIP {clip:.3f} · VLM {vlm:+.3f}</small>'
                        f'<p>{html.escape(row["query"])}</p><b>{label}</b></article>')
        page.append("</section></div>")
    page.append('''<script>document.getElementById("errors").onchange = event => {
for (const group of document.querySelectorAll("div"))
  group.hidden = event.target.checked && !group.querySelector(".error");
};</script></html>''')
    (LOCAL / "agreement-report.html").write_text("".join(page), encoding="utf8")


if __name__ == "__main__":
    main()
