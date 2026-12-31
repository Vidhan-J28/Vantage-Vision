"""English object rules, count preferences and detection evidence."""

import re
from dataclasses import dataclass, field
from functools import lru_cache


WORDS = {word: n for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
)}
NUMBER = r"(?:[0-9]{1,6}|" + "|".join(WORDS) + ")"
IRREGULAR = {
    "person": ("people", "persons"), "mouse": ("mice",), "sheep": (),
    "skis": ("ski",), "scissors": (), "broccoli": (),
    "knife": ("knives",), "frisbee": ("frisbees",),
}


@dataclass(frozen=True)
class Rule:
    label: str
    operator: str
    amount: int
    explicit_count: bool = field(default=True, compare=False, repr=False)

    def matches(self, counts):
        value = counts.get(self.label, 0)
        if self.operator == "≥":
            return value >= self.amount
        if self.operator == "≤":
            return value <= self.amount
        return value == self.amount

    def __str__(self):
        return f"{self.label} {self.operator} {self.amount}"


@lru_cache(maxsize=8)
def _patterns(labels):
    aliases = {}
    for label in labels:
        suffix = "es" if label.endswith(("s", "ch", "sh", "x")) else "s"
        for name in (label, *IRREGULAR.get(label, (label + suffix,))):
            aliases[name.casefold()] = label
    names = "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
    # Match multiword labels before their components (hot dog, teddy bear).
    pattern = re.compile(
        rf"\b(?:(?P<exclude>no|without|excluding|exclude|not)\s+(?:(?:any|a|an|the)\s+)?"
        rf"|(?:(?P<op>exactly|at least|at most|up to|more than|over|less than|"
        rf"fewer than|under|no more than|no fewer than|no less than)\s+)?(?P<num>{NUMBER})\s+"
        rf"|(?P<require>with|and|including)\s+(?:(?:a|an|the)\s+)?)?"
        rf"(?P<name>{names})\b", re.I,
    )
    return aliases, pattern


def _orange_modifier(match):
    """Avoid requiring the fruit in 'orange ball' even when ball has no COCO label."""
    if match["name"].casefold() != "orange":
        return False
    after = re.match(r"\s+([a-z]+)\b", match.string[match.end():], re.I)
    return bool(after and after[1].casefold() not in {
        "and", "or", "but", "with", "without", "on", "in", "by", "at", "under",
        "beside", "near", "next", "behind", "above", "from", "is", "that", "which",
    })


def parse_rules(query, labels):
    """Keep positive wording for CLIP and separate exclusions and detection rules."""
    if not labels:
        return query.strip(), [], []
    aliases, pattern = _patterns(tuple(sorted(labels)))
    excluded, rules = [], []
    ambiguous = re.search(r"\b(?:or|between|either)\b", query, re.I)

    def extract(match):
        label = aliases[match["name"].casefold()]
        if _orange_modifier(match):
            return match[0]
        if match["exclude"]:
            if label not in excluded:
                excluded.append(label)
            return " "
        if ambiguous:
            return match[0]
        if match["num"]:
            prefix = query[:match.start()].rstrip()
            if re.search(r"(?:\b(?:to|than|about|around|approximately|not|without|over|under|"
                         r"nearly|roughly|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
                         r"|\d[.,]|[-–/])$", prefix, re.I):
                return match[0]
            num = match["num"].casefold()
            value = WORDS[num] if num in WORDS else int(num)
            phrase = (match["op"] or "").casefold()
            if phrase in ("more than", "over"):
                op, value = "≥", value + 1
            elif phrase in ("less than", "fewer than", "under"):
                op, value = "≤", value - 1
            elif phrase in ("at least", "no fewer than", "no less than"):
                op = "≥"
            elif phrase in ("at most", "up to", "no more than"):
                op = "≤"
            else:
                op = "="
            rules.append(Rule(label, op, value))
        elif match["require"]:
            rules.append(Rule(label, "≥", 1, explicit_count=False))
        return match[0]

    text = pattern.sub(extract, " ".join(query.split()))
    if excluded:
        text = re.sub(r"(?:\b(?:and|with|but)\b[\s,.;!?]*)+$", "", text, flags=re.I)
        # "Images with no people" has no visual subject left to rank.
        if re.fullmatch(r"(?:(?:show|find)(?: me)? )?(?:all )?(?:images?|photos?|pictures?)",
                        " ".join(text.split()).strip(" ,.!?"), re.I):
            text = ""
    # Keep the explicit count when an equivalent presence rule comes first.
    unique = {rule: rule for rule in rules}
    unique.update((r, r) for r in rules if r.explicit_count)
    return " ".join(text.split()).strip(" ,"), excluded, list(unique.values())


def prioritize_counts(results, rules):
    """Stable partition of already ranked rows. Retain every fallback and score."""
    matching, others = [], []
    for row in results:
        meets = all(r.matches(row["class_counts"]) for r in rules)
        (matching if meets else others).append(row)
    return matching + others, len(matching)


def requested_objects(text, labels, rules):
    """Find positive object mentions, including 'a blue bus', for notices only."""
    if not labels or re.search(r"\b(?:or|either|between|not|without|no|excluding)\b", text, re.I):
        return {}
    aliases, pattern = _patterns(tuple(sorted(labels)))
    optional = {r.label for r in rules if r.matches({})}
    objects = {}
    for match in pattern.finditer(text):
        label = aliases[match["name"].casefold()]
        if label in optional or _orange_modifier(match):
            continue
        color = re.search(r"\b(red|orange|yellow|green|blue|purple|pink)\s+$",
                          text[:match.start("name")], re.I)
        objects[label] = color[1].lower() if color else None
    return objects
