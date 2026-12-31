import unittest

from src.hybrid import Rule, parse_rules, prioritize_counts, requested_objects
from src.inference import coco_labels
from src.utils import matches_classes


class TestHybrid(unittest.TestCase):
    def parse(self, text):
        return parse_rules(text, coco_labels())

    def test_beach_prompt_keeps_positive_text(self):
        text, excluded, rules = self.parse("a beach at sunset with two people and no cars")
        self.assertEqual(text, "a beach at sunset with two people")
        self.assertEqual(excluded, ["car"])
        self.assertEqual(rules, [Rule("person", "=", 2)])
        for people, cars, expected in [(1, 0, False), (2, 0, True), (3, 0, False), (2, 1, False)]:
            counts = {"person": people, "car": cars}
            ok = matches_classes(counts, {"selected_ones": []}, excluded)
            self.assertEqual(ok and rules[0].matches(counts), expected)

    def test_combined_bounds_and_required_object(self):
        _, _, rules = self.parse("with a bus, at least 3 people and at most two cars")
        self.assertEqual(rules, [Rule("bus", "≥", 1), Rule("person", "≥", 3), Rule("car", "≤", 2)])
        self.assertTrue(all(r.matches({"person": 4, "bus": 1}) for r in rules))
        self.assertFalse(all(r.matches({"person": 4}) for r in rules))
        self.assertFalse(all(r.matches({"person": 4, "bus": 1, "car": 3}) for r in rules))

    def test_multiword_names_and_plurals(self):
        _, excluded, rules = self.parse("Exactly TWO hot dogs and 3 buses without a person")
        self.assertEqual(rules, [Rule("hot dog", "=", 2), Rule("bus", "=", 3)])
        self.assertEqual(excluded, ["person"])

    def test_no_detection_and_zero_counts(self):
        self.assertFalse(self.parse("2 elephants")[2][0].matches({}))
        self.assertTrue(self.parse("zero elephants")[2][0].matches({}))
        self.assertEqual(self.parse("no people"), ("", ["person"], []))

    def test_exclusion_only_skips_generic_photo_wording(self):
        for query in ("images with no people", "Show me all photos without people",
                      "Pictures with no people.", "find images with no people and no cars"):
            with self.subTest(query=query):
                text, excluded, rules = self.parse(query)
                self.assertEqual((text, rules), ("", []))
                self.assertEqual(excluded, ["person", "car"] if "cars" in query else ["person"])
                self.assertFalse(matches_classes({"person": 2}, {"selected_ones": []}, excluded))
                self.assertTrue(matches_classes({}, {"selected_ones": []}, excluded))
        self.assertEqual(self.parse("beach images with no people"), ("beach images", ["person"], []))

    def test_ambiguous_counts_and_unrelated_numbers(self):
        for text in ("two or three people", "a 2 year old dog", "not more than 2 people",
                     "between 2 and 4 cars", "around 3 dogs", "2-4 people",
                     "beach at sunset", "two brides", "buildings behind a bus"):
            with self.subTest(text=text):
                self.assertEqual(self.parse(text), (text, [], []))

    def test_bounds_and_stable_preference(self):
        for phrase in ("more than 5", "OVER five", "no fewer than six"):
            rule, = self.parse(phrase + " people")[2]
            self.assertTrue(rule.matches({"person": 6}))
            self.assertFalse(rule.matches({"person": 5}))
        for phrase in ("fewer than six", "under 6", "less than 6", "no more than 5"):
            self.assertEqual(self.parse(phrase + " people")[2], [Rule("person", "≤", 5)])
        rules = self.parse("more than five people with a bus")[2]
        counts = [r for r in rules if r.explicit_count]
        rows = [{"class_counts": {"person": n}, "_clip_score": 1-i/10}
                for i, n in enumerate([3, 8, 5, 6, 8])]
        result, n = prioritize_counts(rows, counts)
        self.assertEqual(n, 3)
        self.assertEqual(result, [rows[i] for i in (1, 3, 4, 0, 2)])
        self.assertEqual(prioritize_counts(rows[:1], counts), (rows[:1], 0))

    def test_orange_modifier_is_not_a_fruit_requirement(self):
        for text in ("with an orange ball", "beside an orange agility tunnel"):
            self.assertEqual(self.parse(text), (text, [], []))
            self.assertEqual(requested_objects(text, coco_labels(), []), {})
        self.assertEqual(self.parse("with an orange on a plate")[2], [Rule("orange", "≥", 1)])
        self.assertEqual(self.parse("two oranges")[2], [Rule("orange", "=", 2)])

    def test_evidence_ignores_exclusions_and_optional_objects(self):
        for query, expected in [("a blue bus without people", {"bus": "blue"}),
                                ("an orange bus", {"bus": "orange"}),
                                ("at most 2 dogs", {}), ("a bus or car", {}),
                                ("a hot dog", {"hot dog": None}), ("a sunset", {})]:
            text, _, rules = self.parse(query)
            self.assertEqual(requested_objects(text, coco_labels(), rules), expected)
