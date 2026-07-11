import unittest
from app.validator import CaptionValidator
from app.styles import get_style_by_key


class CaptionValidatorTests(unittest.TestCase):
    def setUp(self):
        self.validator = CaptionValidator(backend="none")
        self.style = get_style_by_key("formal")
        self.assertIsNotNone(self.style)

    def test_local_sanity_length_bounds(self):
        # 20 characters is too short (limit: > 20)
        too_short_caption = "a" * 20
        res = self.validator.judge({}, self.style, too_short_caption)
        self.assertFalse(res.passes(self.validator.min_score))
        self.assertEqual(res.issue, "caption is too short")

        # 21 characters is okay
        valid_short_caption = "a" * 21
        res = self.validator.judge({}, self.style, valid_short_caption)
        self.assertTrue(res.passes(self.validator.min_score))
        self.assertEqual(res.issue, "")

        # 400 characters is okay
        valid_long_caption = "a" * 400
        res = self.validator.judge({}, self.style, valid_long_caption)
        self.assertTrue(res.passes(self.validator.min_score))
        self.assertEqual(res.issue, "")

        # 401 characters is too long
        too_long_caption = "a" * 401
        res = self.validator.judge({}, self.style, too_long_caption)
        self.assertFalse(res.passes(self.validator.min_score))
        self.assertEqual(res.issue, "caption is too long")


if __name__ == "__main__":
    unittest.main()
