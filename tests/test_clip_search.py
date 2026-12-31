import unittest
from unittest.mock import Mock

import torch
from PIL import Image

from src.clip_search import CLIPEmbedder


class TestClipSearch(unittest.TestCase):
    def test_reference_matches_index_center_with_rgb_conversion(self):
        model = CLIPEmbedder.__new__(CLIPEmbedder)
        model.device = "cpu"
        model.preprocess = lambda image: torch.tensor(image.getpixel((0, 0)), dtype=torch.float)
        model.model = Mock()
        model.model.encode_image.side_effect = lambda batch: batch
        source = Image.new("RGBA", (15, 12), (3, 4, 0, 255))
        vector = model.encode_reference(source)
        torch.testing.assert_close(vector, torch.tensor([0.6, 0.8, 0.]))
        self.assertEqual(model.model.encode_image.call_args.args[0].shape, (1, 3))

    def test_index_reuse_requires_five_views_and_same_photo_count(self):
        self.assertTrue(CLIPEmbedder.compatible_index(torch.empty(3, 5, 512), 3))
        for index in (None, torch.empty(3, 6, 512), torch.empty(2, 5, 512), torch.empty(3, 5)):
            self.assertFalse(CLIPEmbedder.compatible_index(index, 3))

    def test_five_view_search_skips_padding_and_uses_blend(self):
        model = CLIPEmbedder.__new__(CLIPEmbedder)
        image = Image.new("RGB", (200, 100))
        views = model.views(image)
        self.assertIs(views[0], image)
        self.assertEqual([v.size for v in views[1:]], [(72, 72)] * 4)
        model.encode_query = Mock(return_value=torch.eye(2).unbind())
        index = torch.zeros(2, 5, 2)
        index[0, 0, 1] = 1
        index[1, 4, 1] = 1
        for text in ("dog", "dog behind a bus"):
            torch.testing.assert_close(torch.tensor(model.search(index, text)),
                                       torch.tensor([0.7, 0.3]))
        with self.assertRaises(ValueError):
            model.search(torch.zeros(2, 6, 2), "dog")
