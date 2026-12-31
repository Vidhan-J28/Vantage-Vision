import unittest
from unittest.mock import Mock

import torch

from evaluation.benchmark import LegacySixViews, combine_views, evaluate, metrics, rank, view_scores
from PIL import Image


class TestRetrievalMetrics(unittest.TestCase):
    def test_scene_and_best_corner_weights(self):
        scores = torch.tensor([[0.2, 0.7, 0.1, 0.8, 0.3, 0.2],
                               [0.8, 0.3, 0.2, 0.1, 0.0, 0.4]])
        variants = dict(view_scores(scores))
        torch.testing.assert_close(variants["Full padded"], scores[:, 0])
        torch.testing.assert_close(variants["Scene"], torch.tensor([0.4, 0.6]))
        for weight in (10, 20, 30, 50):
            expected = torch.tensor([0.4 + 0.004 * weight, 0.6 - 0.002 * weight])
            torch.testing.assert_close(variants[f"Corner {weight}%"], expected)
            center_mix = torch.tensor([0.7, 0.3]) + weight / 1000
            torch.testing.assert_close(variants[f"Center + corner {weight}%"], center_mix)
        torch.testing.assert_close(variants["Corner 30%"], combine_views(scores, "dog"))
        torch.testing.assert_close(variants["Corner 50%"], combine_views(scores, "behind"))

    def test_prompt_comparison_uses_only_center_and_same_caption(self):
        embedder = Mock()
        embedder.encode_query.return_value = torch.eye(2).unbind()
        index = torch.zeros(2, 6, 2)
        index[:, 1] = torch.eye(2)
        # Other views favor the opposite photo for each prompt.
        index[0, [0, 2, 3, 4, 5], 1] = 1
        index[1, [0, 2, 3, 4, 5], 0] = 1
        ranks = evaluate(embedder, index, [(0, "a dog")])
        embedder.encode_query.assert_called_once_with("a dog")
        self.assertEqual(ranks["Single view"], [1])
        self.assertEqual(ranks["Center blended"], [2])
        self.assertEqual(ranks["After fix"], [1])

    def test_descending_ranks_keep_dataset_order_for_ties(self):
        scores = torch.tensor([0.3, 0.8, 0.3, 0.1])
        self.assertEqual([rank(scores, i) for i in range(4)], [2, 1, 3, 4])

    def test_top_five_includes_fifth_place(self):
        r1, r5, mrr = metrics([1, 2, 5, 6])
        self.assertEqual(r1, 0.25)
        self.assertEqual(r5, 0.75)
        self.assertAlmostEqual(mrr, (1 + 0.5 + 0.2 + 1 / 6) / 4)


class TestLegacyViewWeighting(unittest.TestCase):
    def test_padded_view_precedes_center_and_corners(self):
        image = Image.new("RGB", (200, 100))
        views = LegacySixViews.views(image)
        self.assertEqual(len(views), 6)
        self.assertEqual(views[0].size, (200, 200))
        self.assertIs(views[1], image)

    def test_background_words_increase_detail_weight(self):
        # Both scene views score 0.2 and the best corner scores 0.6.
        scores = torch.tensor([[0.2, 0.2, 0.6, 0.1, 0.1, 0.1]])
        for query in ("in the BACKGROUND.", "a backdrop", "in the distance", "behind a bus"):
            with self.subTest(query=query):
                self.assertAlmostEqual(combine_views(scores, query).item(), 0.4)

    def test_nonmatching_queries_keep_standard_weight(self):
        scores = torch.tensor([[0.2, 0.2, 0.6, 0.1, 0.1, 0.1]])
        for query in ("buildings", "backgrounds", "distances"):
            with self.subTest(query=query):
                self.assertAlmostEqual(combine_views(scores, query).item(), 0.32)
