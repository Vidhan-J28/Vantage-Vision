import unittest
from importlib.util import find_spec

import torch

from src.clip_search import CLIPEmbedder


@unittest.skipUnless(find_spec("faiss"), "Optional FAISS benchmark dependency")
class TestFlatViews(unittest.TestCase):
    def setUp(self):
        from evaluation.faiss_benchmark import FlatViews

        self.images = torch.tensor([
            [[0., 1.], [1., 0.], [1., 0.], [1., 0.], [1., 0.]],
            [[1., 0.], [0., 1.], [0., 1.], [0., 1.], [0., 1.]],
            [[1., 0.], [0., 1.], [0., 1.], [0., 1.], [0., 1.]],
        ])
        self.flat = FlatViews(self.images)

    def test_center_outweighs_corner_and_ties_keep_row_order(self):
        from evaluation.faiss_benchmark import ranked

        query = torch.tensor([1., 0.])
        expected = CLIPEmbedder.score(self.images, query)
        for method in (self.flat.score, self.flat.sorted_score):
            values, order = ranked(method, query)
            torch.testing.assert_close(values, expected)
            self.assertEqual(order.tolist(), [1, 2, 0])

    def test_wrong_query_size_rejected_before_native_call(self):
        with self.assertRaises(ValueError):
            self.flat.score(torch.ones(1))
