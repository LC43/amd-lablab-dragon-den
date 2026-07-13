import unittest
from app.validator import (
    JUDGE_USER_TEMPLATE,
    STYLE_CHECKLIST,
    WEIGHTED_RUBRIC,
    CaptionValidator,
    ValidationResult,
)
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

    def test_weighted_score_participates_in_pass_fail(self):
        weak_weighted = ValidationResult(
            5,
            5,
            5,
            hallucination_control=5,
            completeness=5,
            weighted_score=3.9,
        )
        strong_weighted = ValidationResult(
            4,
            4,
            4,
            hallucination_control=4,
            completeness=4,
            weighted_score=4.0,
        )

        self.assertFalse(weak_weighted.passes(4))
        self.assertTrue(strong_weighted.passes(4))

    def test_local_sanity_rejects_evidence_format_leaks(self):
        bad_captions = [
            "The dataset comprises twelve identical instances of a kitten beside a tree.",
            "Twelve frames of a motionless kitten beneath a tree.",
            "The canonical JSON shows a kitten in a forest.",
        ]

        for caption in bad_captions:
            with self.subTest(caption=caption):
                res = self.validator.judge({}, self.style, caption)
                self.assertFalse(res.passes(self.validator.min_score))
                self.assertEqual(res.issue, "caption leaked prompt/evidence-format text")

    def test_local_sanity_rejects_sampled_repetition_as_content(self):
        caption = "This forest scene has 12 identical kittens, 12 trees, and 12 leaves all perfectly stationary."

        res = self.validator.judge({}, self.style, caption)

        self.assertFalse(res.passes(self.validator.min_score))
        self.assertEqual(res.issue, "caption treated sampled-frame repetition as video content")

    def test_judge_prompt_includes_weighted_rubric_and_style_checklist(self):
        prompt = JUDGE_USER_TEMPLATE.format(
            style_key="humorous_non_tech",
            style_description="Light-hearted, universally funny.",
            style_checklist=STYLE_CHECKLIST["humorous_non_tech"],
            covered_topics="- traffic light",
            duplicate_topics="- traffic light",
            canonical="{}",
            caption="A caption.",
            accuracy_weight=WEIGHTED_RUBRIC["accuracy"],
            style_fit_weight=WEIGHTED_RUBRIC["style_fit"],
            specificity_weight=WEIGHTED_RUBRIC["specificity"],
            hallucination_weight=WEIGHTED_RUBRIC["hallucination_control"],
            completeness_weight=WEIGHTED_RUBRIC["completeness"],
        )

        self.assertIn("accuracy: 35%", prompt)
        self.assertIn("style_fit: 25%", prompt)
        self.assertIn("specificity: 20%", prompt)
        self.assertIn("hallucination_control: 15%", prompt)
        self.assertIn("completeness: 5%", prompt)
        self.assertIn("Funny everyday humour with no technical jargon.", prompt)


if __name__ == "__main__":
    unittest.main()
