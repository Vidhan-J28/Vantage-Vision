"""Score the pooled count queries against visual annotations and render a local gallery."""

import csv
import html
from collections import defaultdict
from pathlib import Path

from src.hybrid import parse_rules, prioritize_counts


def replay_counts(groups, labels):
    """Strict top five plus ordinary top five contain every possible preferred top five."""
    hits = 0
    for query, modes in groups.items():
        ordinary, strict = modes["ordinary"], modes["strict"]
        label = ordinary[0]["label"]
        rules = parse_rules(query, [label])[2]
        pool = {r["row"]: dict(r, class_counts={label: int(r["detected"])})
                for r in ordinary + strict}
        ordered, _ = prioritize_counts(pool.values(), rules)
        first = ordered[:5]
        if [r["row"] for r in first[:len(strict)]] != [r["row"] for r in strict]:
            raise ValueError(f"Count preference differs from strict order for {query}")
        hits += sum(labels[label, r["row"]] == r["target"] for r in first)
    return hits


def summarize(groups, labels):
    totals = [0, 0, 0, 0]
    for query, modes in groups.items():
        ordinary, strict = modes["ordinary"], modes["strict"]
        if len(ordinary) != 5 or not 1 <= len(strict) <= 5:
            raise ValueError(f"Incomplete results for {query}")
        hits = []
        for results in (ordinary, strict):
            if len({r["row"] for r in results}) != len(results):
                raise ValueError(f"Duplicate result for {query}")
            hits.append({r["row"] for r in results
                         if labels[r["label"], r["row"]] == r["target"]})
        removed = {r["row"] for r in ordinary} - {r["row"] for r in strict}
        lost = len(removed & hits[0])
        values = [len(hits[0]), len(hits[1]), lost, len(removed) - lost]
        print(query, *values)
        totals = [a + b for a, b in zip(totals, values)]
    return totals


def main():
    with Path(__file__).with_name("count_labels.csv").open(encoding="utf8") as source:
        labels = {(r["label"], r["row"]): r["visible"] for r in csv.DictReader(source)}
    groups = defaultdict(lambda: defaultdict(list))
    with Path(".venv/count-results.csv").open() as source:
        for row in csv.DictReader(source):
            groups[row["query"]][row["mode"]].append(row)
    if len(groups) != 6:
        raise ValueError("Expected six prompts")
    print("Prompt | ordinary hits | strict hits | correct removed | incorrect removed")
    print("Total", *summarize(groups, labels))
    print("Count-first top-five matches", replay_counts(groups, labels), "of", 5 * len(groups))
    for mode in ("ordinary", "strict"):
        first = [modes[mode][0] for modes in groups.values()]
        hits = sum(labels[r["label"], r["row"]] == r["target"] for r in first)
        print(mode, "first-place matches", hits, "returned", sum(len(m[mode]) for m in groups.values()))
    page = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Vantage Vision · Count checks</title><style>
body{margin:auto;max-width:1240px;padding:3vw;background:#faf8ef;color:#26351b;font:16px/1.5 system-ui}
h1,h2{font-family:Georgia}h2{margin-top:2em;border-top:1px solid #bbb;padding-top:1em}
section{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}
figure{margin:0}img{width:100%;height:16vw;max-height:205px;object-fit:contain;background:#ede9db}
figcaption{font-size:14px}b{color:#32653e}.miss{color:#983824}
@media(max-width:700px){section{grid-template-columns:repeat(2,1fr)}img{height:35vw}}
</style><h1>Does the count match?</h1>
<p>Top five photos from each search. Visible counts are an AI assistant’s visual judgments.
YOLO counts come from the app. Click a photo to inspect it at its original size.</p>"""
    for query, modes in groups.items():
        page += f"<h2>{html.escape(query.capitalize())}</h2>"
        for mode, results in modes.items():
            page += f"<h3>{html.escape(mode.capitalize())}</h3><section>"
            for r in results:
                visible = labels[r["label"], r["row"]]
                match = visible == r["target"]
                file = f"count-{int(r['row'])}.jpg"
                page += (f'<figure><a href="{file}"><img alt="Photo {int(r["row"])}" src="{file}"></a>'
                         f'<figcaption><b class="{"" if match else "miss"}">'
                         f'{"Match" if match else "Miss"}</b> · Visible {visible} · '
                         f'YOLO {int(r["detected"])}</figcaption></figure>')
            if len(results) < 5:
                page += "<p>No further eligible photos.</p>"
            page += "</section>"
    Path(".venv/count-comparison.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    main()
