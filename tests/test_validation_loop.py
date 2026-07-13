from __future__ import annotations

import unittest
import threading
import time

from app.caption import (
    DragonBCaptionGenerator,
    EmptyCaptionError,
    caption_mentions_topics,
    extract_object_ocr_topics,
)
from app.styles import get_style_by_key, ALL_STYLES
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


class SlowParallelCaptionGenerator(FakeCaptionGenerator):
    def __init__(self):
        super().__init__(validator=None, revision_attempts=0)
        self.started = threading.Barrier(2)
        self.thread_ids: set[int] = set()

    def _generate(self, canonical, style):
        self.thread_ids.add(threading.get_ident())
        if style.key in {"formal", "sarcastic"}:
            self.started.wait(timeout=2)
        time.sleep(0.02)
        return f"{style.key} caption."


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
        self.retry_calls = 0

    def _generate(self, canonical, style):
        raise EmptyCaptionError("empty")

    def _generate_retry(self, canonical, style):
        self.retry_calls += 1
        if self.retry_calls < 3:
            raise EmptyCaptionError("empty again")
        return "A complete caption."


class IncompleteThenRetryCaptionGenerator(DragonBCaptionGenerator):
    def __init__(self):
        super().__init__(backend="fireworks", api_key="test", validator=None)

    def _generate(self, canonical, style):
        return "A city street lined with"

    def _generate_retry(self, canonical, style):
        return "A complete caption."


class EvidenceLeakThenRetryCaptionGenerator(DragonBCaptionGenerator):
    def __init__(self):
        super().__init__(backend="fireworks", api_key="test", validator=None)

    def _generate(self, canonical, style):
        return "The dataset comprises twelve identical instances of a kitten beside a tree."

    def _generate_retry(self, canonical, style):
        return "A kitten rests beside a tree in a sunlit forest."


class SymbolOnlyThenRetryCaptionGenerator(DragonBCaptionGenerator):
    def __init__(self):
        super().__init__(backend="fireworks", api_key="test", validator=None)

    def _generate(self, canonical, style):
        return "-."

    def _generate_retry(self, canonical, style):
        return "A complete caption."


class SymbolOnlyThenSecondRetryCaptionGenerator(DragonBCaptionGenerator):
    def __init__(self):
        super().__init__(backend="fireworks", api_key="test", validator=None)
        self.retry_calls = 0

    def _generate(self, canonical, style):
        return "-."

    def _generate_retry(self, canonical, style):
        self.retry_calls += 1
        if self.retry_calls == 1:
            return "-."
        return "A complete caption."


class InvalidRevisionThenReplacementCaptionGenerator(FakeCaptionGenerator):
    def _revise(self, canonical, style, caption, issue):
        self.revision_calls += 1
        return "-."

    def _generate_retry(self, canonical, style):
        return "A replacement caption in the requested style."


class AlwaysFailingRevisionCaptionGenerator(FakeCaptionGenerator):
    def _revise(self, canonical, style, caption, issue):
        self.revision_calls += 1
        return "A revised caption that still misses the requested style."


class DeadlineRecordingCaptionGenerator(SlowParallelCaptionGenerator):
    def __init__(self):
        super().__init__()
        self.deadlines: list[float | None] = []

    def _generate_with_validation(self, canonical, style, **kwargs):
        self.deadlines.append(kwargs.get("phase_b_deadline"))
        return super()._generate_with_validation(canonical, style, **kwargs)


class CommentingFakeCaptionGenerator(FakeCaptionGenerator):
    def __init__(self, validator=None, comment_response=""):
        super().__init__(validator=validator, revision_attempts=1)
        self.comment_response = comment_response
        self.comment_calls = 0

    def _call_openai_compatible(self, system, user, temperature=1.0, max_tokens=None, model=None):
        self.comment_calls += 1
        if self.comment_response:
            return self.comment_response
        raise Exception("Simulated LLM error")


class TopicDuplicateCaptionGenerator(DragonBCaptionGenerator):
    def __init__(self, validator=None):
        super().__init__(
            backend="fireworks",
            api_key="test",
            validator=validator,
            revision_attempts=1,
            unrepeated_topic=True,
        )
        self.revision_calls = 0
        self.last_issue = ""

    def _generate(self, canonical, style):
        if style.key == "sarcastic":
            return "The car waits by the road, because clearly traffic needed a hobby."
        if style.key == "humorous_tech":
            return "The car has entered a compile loop with excellent dramatic timing."
        return "A caption observes the scene."

    def _revise(self, canonical, style, caption, issue):
        self.revision_calls += 1
        self.last_issue = issue
        return "The bus gets patched into the scene with suspiciously good uptime."


class ValidationLoopTests(unittest.TestCase):
    def test_accepts_caption_when_validation_passes(self):
        progress_updates = []
        def progress_cb(msg, updates=None):
            if updates:
                progress_updates.append(updates)

        validator = FakeValidator([ValidationResult(4, 4, 4)])
        generator = FakeCaptionGenerator(validator=validator, revision_attempts=1)

        caption = generator._generate_with_validation(
            {},
            get_style_by_key("formal"),
            progress=progress_cb,
        )

        self.assertEqual(caption, "A cat sits in the garden.")
        self.assertEqual(generator.revision_calls, 0)
        self.assertEqual(validator.calls, ["A cat sits in the garden."])
        events = [
            event
            for update in progress_updates
            for event in update.get("validation_events", [])
        ]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "validation_result")
        self.assertEqual(events[0]["status"], "passed")
        self.assertEqual(events[0]["caption"], "A cat sits in the garden.")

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

    def test_keeps_revising_when_validation_fails(self):
        validator = FakeValidator([
            ValidationResult(2, 4, 4, "missing tech reference"),
            ValidationResult(3, 4, 4, "still weak"),
        ])
        generator = FakeCaptionGenerator(validator=validator, revision_attempts=1)

        generator.revision_attempts = 2
        caption = generator._generate_with_validation(
            {
                "subjects": [{"name": "cat"}],
                "actions": [{"action": "sits near a server rack"}],
                "environment": {"setting": "a lab"},
            },
            get_style_by_key("humorous_tech"),
        )

        self.assertEqual(caption, "A cat sits in the garden like a tiny server monitor.")
        self.assertEqual(generator.revision_calls, 2)

    def test_generates_only_requested_styles(self):
        generator = FakeCaptionGenerator(validator=None, revision_attempts=0)

        captions = generator.generate_all({}, requested_styles=["formal", "sarcastic"])

        self.assertEqual(set(captions), {"formal", "sarcastic"})

    def test_generates_caption_styles_in_parallel_without_topic_deduping(self):
        generator = SlowParallelCaptionGenerator()

        captions = generator.generate_all(
            {},
            requested_styles=["formal", "sarcastic", "humorous_tech"],
        )

        self.assertEqual(
            set(captions),
            {"formal", "sarcastic", "humorous_tech"},
        )
        self.assertGreaterEqual(len(generator.thread_ids), 2)

    def test_parallel_caption_styles_share_same_phase_b_deadline(self):
        generator = DeadlineRecordingCaptionGenerator()
        deadline = time.monotonic() + 60

        captions = generator.generate_all(
            {},
            requested_styles=["formal", "sarcastic", "humorous_tech"],
            phase_b_deadline=deadline,
        )

        self.assertEqual(
            set(captions),
            {"formal", "sarcastic", "humorous_tech"},
        )
        self.assertEqual(generator.deadlines, [deadline, deadline, deadline])

    def test_extracts_object_and_ocr_topics(self):
        canonical = {
            "objects": [{"name": "car"}, {"name": "traffic light"}, {"name": "car"}],
            "ocr_text": ["KOREA ELECTRIC", "KOREA ELECTRIC"],
        }

        topics = extract_object_ocr_topics(canonical)

        self.assertEqual(topics, ["car", "traffic light", "KOREA ELECTRIC"])
        self.assertEqual(caption_mentions_topics("A car passes the traffic light.", topics), ["car", "traffic light"])

    def test_non_formal_duplicate_topic_triggers_revision(self):
        validator = FakeValidator([
            ValidationResult(4, 4, 4),
            ValidationResult(4, 4, 4),
        ])
        generator = TopicDuplicateCaptionGenerator(validator=validator)
        canonical = {
            "objects": [{"name": "car"}, {"name": "bus"}],
            "ocr_text": ["ROAD"],
        }

        captions = generator.generate_all(
            canonical,
            requested_styles=["sarcastic", "humorous_tech"],
        )

        self.assertEqual(generator.revision_calls, 1)
        self.assertIn("duplicate covered object/OCR topic(s): car", generator.last_issue)
        self.assertEqual(
            captions["humorous_tech"],
            "The bus gets patched into the scene with suspiciously good uptime.",
        )

    def test_retries_empty_caption_response(self):
        generator = EmptyThenRetryCaptionGenerator()

        caption = generator._generate_with_validation({}, get_style_by_key("formal"))

        self.assertEqual(caption, "A retry caption.")
        self.assertEqual(generator.retry_calls, 1)

    def test_retries_incomplete_caption_response(self):
        generator = IncompleteThenRetryCaptionGenerator()

        caption = generator._generate_with_validation({}, get_style_by_key("formal"))

        self.assertEqual(caption, "A complete caption.")

    def test_retries_caption_that_mentions_evidence_format(self):
        generator = EvidenceLeakThenRetryCaptionGenerator()

        caption = generator._generate_with_validation({}, get_style_by_key("formal"))

        self.assertEqual(caption, "A kitten rests beside a tree in a sunlit forest.")

    def test_retries_symbol_only_caption_response(self):
        generator = SymbolOnlyThenRetryCaptionGenerator()

        caption = generator._generate_with_validation({}, get_style_by_key("formal"))

        self.assertEqual(caption, "A complete caption.")

    def test_retries_symbol_only_caption_response_more_than_once(self):
        generator = SymbolOnlyThenSecondRetryCaptionGenerator()

        caption = generator._generate_with_validation({}, get_style_by_key("formal"))

        self.assertEqual(caption, "A complete caption.")
        self.assertEqual(generator.retry_calls, 2)

    def test_invalid_revision_requests_fresh_reaction_for_same_style(self):
        validator = FakeValidator([
            ValidationResult(2, 4, 4, "wrong tone"),
            ValidationResult(4, 4, 4),
        ])
        generator = InvalidRevisionThenReplacementCaptionGenerator(
            validator=validator,
            revision_attempts=1,
        )

        caption = generator._generate_with_validation({}, get_style_by_key("sarcastic"))

        self.assertEqual(caption, "A replacement caption in the requested style.")
        self.assertEqual(generator.revision_calls, 1)
        self.assertEqual(
            validator.calls,
            [
                "A cat sits in the garden.",
                "A replacement caption in the requested style.",
            ],
        )

    def test_phase_b_budget_exhaustion_returns_last_failed_commentary(self):
        validator = FakeValidator([
            ValidationResult(2, 4, 4, "wrong tone"),
        ])
        generator = AlwaysFailingRevisionCaptionGenerator(
            validator=validator,
            revision_attempts=2,
        )

        caption = generator._generate_with_validation(
            {},
            get_style_by_key("sarcastic"),
            phase_b_deadline=time.monotonic() - 1,
        )

        self.assertEqual(caption, "A cat sits in the garden.")
        self.assertEqual(generator.revision_calls, 0)
        self.assertEqual(generator._last_caption_validation_status, "failed_budget_exhausted")

    def test_phase_b_budget_allows_revision_when_time_remains(self):
        validator = FakeValidator([
            ValidationResult(2, 4, 4, "wrong tone"),
            ValidationResult(4, 4, 4),
        ])
        generator = FakeCaptionGenerator(validator=validator, revision_attempts=1)

        caption = generator._generate_with_validation(
            {},
            get_style_by_key("sarcastic"),
            phase_b_deadline=time.monotonic() + 60,
        )

        self.assertEqual(caption, "A cat sits in the garden like a tiny server monitor.")
        self.assertEqual(generator.revision_calls, 1)

    def test_phase_b_budget_exhaustion_still_falls_back_without_usable_commentary(self):
        generator = EmptyThenFallbackCaptionGenerator()
        canonical = {
            "subjects": [{"name": "cars"}],
            "actions": [{"action": "move along the road"}],
            "environment": {"setting": "an autumn boulevard"},
        }

        caption = generator._generate_with_validation(
            canonical,
            get_style_by_key("formal"),
            phase_b_deadline=time.monotonic() - 1,
        )

        self.assertEqual(caption, "Cars move along the road in an autumn boulevard.")
        self.assertEqual(generator.retry_calls, 0)

    def test_keeps_retrying_when_caption_retry_is_empty(self):
        generator = EmptyThenFallbackCaptionGenerator()
        canonical = {
            "subjects": [{"name": "cars"}],
            "actions": [{"action": "move along the road"}],
            "environment": {"setting": "an autumn boulevard"},
        }

        caption = generator._generate_with_validation(canonical, get_style_by_key("formal"))

        self.assertEqual(caption, "A complete caption.")
        self.assertEqual(generator.retry_calls, 3)

    def test_local_fallback_ignores_video_as_subject(self):
        generator = EmptyThenFallbackCaptionGenerator()
        canonical = {
            "subjects": [{"name": "video"}],
            "actions": [{"action": "shows traffic moving"}],
            "objects": [{"name": "cars"}],
            "environment": {"setting": "a city street"},
        }

        caption = generator._fallback_caption(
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

        caption = generator._fallback_caption(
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
        self.assertIn("Ancient dragoness.", sarcastic.traits)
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

    def test_dragon_comments_on_validation_failure(self):
        progress_messages = []
        progress_updates = []
        def progress_cb(msg, updates=None):
            progress_messages.append(msg)
            if updates:
                progress_updates.append(updates)

        validator = FakeValidator([
            ValidationResult(2, 4, 4, "wrong tone"),
            ValidationResult(4, 4, 4),
        ])
        generator = CommentingFakeCaptionGenerator(
            validator=validator,
            comment_response="Oh, come on! That caption is not sarcastic enough.",
        )

        caption = generator._generate_with_validation(
            {},
            get_style_by_key("sarcastic"),
            progress=progress_cb,
        )

        failed_msg_idx = -1
        comment_msg_idx = -1
        for idx, msg in enumerate(progress_messages):
            if "Validation failed: wrong tone" in msg:
                failed_msg_idx = idx
            elif "Oh, come on! That caption is not sarcastic enough." in msg:
                comment_msg_idx = idx

        self.assertNotEqual(failed_msg_idx, -1)
        self.assertNotEqual(comment_msg_idx, -1)
        self.assertTrue(comment_msg_idx > failed_msg_idx)
        comment_msg = progress_messages[comment_msg_idx]
        self.assertTrue(comment_msg.startswith("["))
        self.assertIn("]", comment_msg)
        events = [
            event
            for update in progress_updates
            for event in update.get("validation_events", [])
        ]
        self.assertEqual(events[0]["type"], "validation_result")
        self.assertEqual(events[0]["status"], "failed")
        self.assertEqual(events[0]["issue"], "wrong tone")
        self.assertEqual(events[1]["type"], "validation_reply")
        self.assertEqual(events[1]["text"], "Oh, come on! That caption is not sarcastic enough.")
        self.assertEqual(events[1]["reply_to_caption"], "A cat sits in the garden.")
        self.assertEqual(events[2]["type"], "validation_result")
        self.assertEqual(events[2]["status"], "passed")

    def test_dragon_comments_on_validation_failure_fallback(self):
        progress_messages = []
        def progress_cb(msg, updates=None):
            progress_messages.append(msg)

        validator = FakeValidator([
            ValidationResult(2, 4, 4, "wrong tone"),
            ValidationResult(4, 4, 4),
        ])
        generator = CommentingFakeCaptionGenerator(
            validator=validator,
            comment_response="",  # will trigger exception / fallback
        )

        caption = generator._generate_with_validation(
            {},
            get_style_by_key("sarcastic"),
            progress=progress_cb,
        )

        failed_msg_idx = -1
        comment_msg_idx = -1
        for idx, msg in enumerate(progress_messages):
            if "Validation failed: wrong tone" in msg:
                failed_msg_idx = idx
            elif failed_msg_idx != -1 and comment_msg_idx == -1:
                # Find if any style's canned responses match the message content
                for style in ALL_STYLES:
                    name = style.character_name or style.name
                    for canned in style.canned_responses:
                        clean_canned = canned.strip().strip('"\'')
                        if f"[{name}] {clean_canned}" == msg:
                            comment_msg_idx = idx
                            break

        self.assertNotEqual(failed_msg_idx, -1)
        self.assertNotEqual(comment_msg_idx, -1)
        self.assertTrue(comment_msg_idx > failed_msg_idx)


if __name__ == "__main__":
    unittest.main()
