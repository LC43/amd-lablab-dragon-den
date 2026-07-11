from __future__ import annotations

import unittest

from app.caption import DragonBCaptionGenerator, EmptyCaptionError
from app.styles import get_style_by_key
from app.validator import ValidationResult


class FakeValidator:
    min_score = 4

    def __init__(self, results: list[ValidationResult]):
        self.results = results
        self.calls: list[str] = []

    def judge(self, canonical, style, caption):
        self.calls.append(caption)
        if self.results:
            return self.results.pop(0)
        return ValidationResult(4, 4, 4)


class FakeCaptionGenerator(DragonBCaptionGenerator):
    def __init__(self, validator=None, revision_attempts=0):
        super().__init__(
            backend="fireworks",
            api_key="test",
            validator=validator,
            revision_attempts=revision_attempts,
        )
        self.revision_calls = 0

    def _generate(self, canonical, style):
        return "A cat sits in the garden."

    def _revise(self, canonical, style, caption, issue):
        self.revision_calls += 1
        return "A cat sits in the garden like a tiny server monitor."


class EmptyThenRetryCaptionGenerator(DragonBCaptionGenerator):
    def __init__(self):
        super().__init__(backend="fireworks", api_key="test", validator=None)
        self.retry_calls = 0

    def _generate(self, canonical, style):
        raise EmptyCaptionError("empty")

    def _generate_retry(self, canonical, style):
        self.retry_calls += 1
        return "A retry caption."


class EmptyThenFallbackCaptionGenerator(DragonBCaptionGenerator):
    def __init__(self):
        super().__init__(backend="fireworks", api_key="test", validator=None)

    def _generate(self, canonical, style):
        raise EmptyCaptionError("empty")

    def _generate_retry(self, canonical, style):
        raise EmptyCaptionError("empty again")


class IncompleteThenRetryCaptionGenerator(DragonBCaptionGenerator):
    def __init__(self):
        super().__init__(backend="fireworks", api_key="test", validator=None)

    def _generate(self, canonical, style):
        return "A city street lined with"

    def _generate_retry(self, canonical, style):
        return "A complete caption."


class ValidationLoopTests(unittest.TestCase):
    def test_accepts_caption_when_validation_passes(self):
        validator = FakeValidator([ValidationResult(4, 4, 4)])
        generator = FakeCaptionGenerator(validator=validator, revision_attempts=1)

        caption = generator._generate_with_validation({}, get_style_by_key("formal"))

        self.assertEqual(caption, "A cat sits in the garden.")
        self.assertEqual(generator.revision_calls, 0)
        self.assertEqual(validator.calls, ["A cat sits in the garden."])

    def test_revises_once_when_validation_fails_then_passes(self):
        validator = FakeValidator([
            ValidationResult(2, 4, 4, "missing tech reference"),
            ValidationResult(4, 4, 4),
        ])
        generator = FakeCaptionGenerator(validator=validator, revision_attempts=1)

        caption = generator._generate_with_validation({}, get_style_by_key("humorous_tech"))

        self.assertEqual(caption, "A cat sits in the garden like a tiny server monitor.")
        self.assertEqual(generator.revision_calls, 1)
        self.assertEqual(
            validator.calls,
            [
                "A cat sits in the garden.",
                "A cat sits in the garden like a tiny server monitor.",
            ],
        )

    def test_returns_latest_revision_when_validation_never_passes(self):
        validator = FakeValidator([
            ValidationResult(2, 4, 4, "missing tech reference"),
            ValidationResult(3, 4, 4, "still weak"),
        ])
        generator = FakeCaptionGenerator(validator=validator, revision_attempts=1)

        caption = generator._generate_with_validation({}, get_style_by_key("humorous_tech"))

        self.assertEqual(caption, "A cat sits in the garden like a tiny server monitor.")
        self.assertEqual(generator.revision_calls, 1)

    def test_generates_only_requested_styles(self):
        generator = FakeCaptionGenerator(validator=None, revision_attempts=0)

        captions = generator.generate_all({}, requested_styles=["formal", "sarcastic"])

        self.assertEqual(set(captions), {"formal", "sarcastic"})

    def test_retries_empty_caption_response(self):
        generator = EmptyThenRetryCaptionGenerator()

        caption = generator._generate_with_validation({}, get_style_by_key("formal"))

        self.assertEqual(caption, "A retry caption.")
        self.assertEqual(generator.retry_calls, 1)

    def test_retries_incomplete_caption_response(self):
        generator = IncompleteThenRetryCaptionGenerator()

        caption = generator._generate_with_validation({}, get_style_by_key("formal"))

        self.assertEqual(caption, "A complete caption.")

    def test_uses_local_fallback_when_caption_retry_is_empty(self):
        generator = EmptyThenFallbackCaptionGenerator()
        canonical = {
            "subjects": [{"name": "cars"}],
            "actions": [{"action": "move along the road"}],
            "environment": {"setting": "an autumn boulevard"},
        }

        caption = generator._generate_with_validation(canonical, get_style_by_key("formal"))

        self.assertEqual(caption, "Cars move along the road in an autumn boulevard.")

    def test_local_fallback_ignores_video_as_subject(self):
        generator = EmptyThenFallbackCaptionGenerator()
        canonical = {
            "subjects": [{"name": "video"}],
            "actions": [{"action": "shows traffic moving"}],
            "objects": [{"name": "cars"}],
            "environment": {"setting": "a city street"},
        }

        caption = generator._generate_with_validation(
            canonical,
            get_style_by_key("humorous_non_tech"),
        )

        self.assertEqual(
            caption,
            "The clip shows traffic moving in a city street, making an ordinary moment look ready for its close-up.",
        )

    def test_local_fallback_handles_object_driving_action(self):
        generator = EmptyThenFallbackCaptionGenerator()
        canonical = {
            "subjects": [{"name": "video"}],
            "actions": [{"action": "driving on a multi-lane road"}],
            "objects": [{"name": "cars"}, {"name": "buses"}],
            "environment": {"setting": "an urban street"},
        }

        caption = generator._generate_with_validation(
            canonical,
            get_style_by_key("humorous_non_tech"),
        )

        self.assertEqual(
            caption,
            "The clip shows cars and buses driving on a multi-lane road in an urban street, making an ordinary moment look ready for its close-up.",
        )

    def test_dragon_styles_parsing(self):
        formal = get_style_by_key("formal")
        self.assertIsNotNone(formal)
        self.assertEqual(formal.character_name, "Trí Long")
        self.assertIn("Analytical and methodical", formal.traits)
        self.assertTrue(len(formal.canned_responses) > 0)
        self.assertIn("Processing. Initial observations indicate a significant amount of human activity.", formal.canned_responses)
        self.assertEqual(formal.key_quote, "The data suggests a high probability of continued waiting.")

        sarcastic = get_style_by_key("sarcastic")
        self.assertIsNotNone(sarcastic)
        self.assertEqual(sarcastic.character_name, "Lão Quân")
        self.assertIn("Ancient dragon.", sarcastic.traits)
        self.assertIn("I left my cave for this.", sarcastic.canned_responses)

        tech = get_style_by_key("humorous_tech")
        self.assertIsNotNone(tech)
        self.assertEqual(tech.character_name, "Gemma Trí Tech")
        self.assertIn("Loves programming jokes and tech references", tech.traits)
        self.assertIn("I shall wait with dragon patience. Preferably near a power outlet.", tech.canned_responses)

        non_tech = get_style_by_key("humorous_non_tech")
        self.assertIsNotNone(non_tech)
        self.assertEqual(non_tech.character_name, "Du Rong")
        self.assertIn("Curious about humans and their strange inventions", non_tech.traits)
        self.assertIn("Ah, technology. Tiny humans created magic and then made it wait in a queue.", non_tech.canned_responses)


if __name__ == "__main__":
    unittest.main()
