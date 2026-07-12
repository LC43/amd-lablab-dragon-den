from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.cache import DiskCache
from app.vision import DragonAVision


class TestDragonBoundary(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.temp_dir.name) / "cache"
        self.cache = DiskCache(self.cache_dir, enabled=True)
        self.vision = DragonAVision(
            backend="openai",
            api_key="test-key",
            base_url="https://api.example.com",
            model="gpt-4o",
            cache=self.cache,
        )
        self.vision._encode_image = MagicMock(return_value="dummy_base64")
        self.frames = [Path("frame_0.jpg"), Path("frame_1.jpg")]

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("openai.OpenAI")
    def test_analyze_frames_both_phases_saves_to_cache(self, mock_openai):
        # Setup mock OpenAI client
        client_instance = mock_openai.return_value
        completions_mock = client_instance.chat.completions

        # Mock the two calls (first for candidate, second for review)
        mock_response_1 = MagicMock()
        mock_response_1.choices = [MagicMock()]
        mock_response_1.choices[0].message.content = json.dumps({
            "subjects": [{"name": "cat"}],
            "ocr_text": ["hello"],
        })

        mock_response_2 = MagicMock()
        mock_response_2.choices = [MagicMock()]
        mock_response_2.choices[0].message.content = json.dumps({
            "subjects": [{"name": "cat"}],
            "ocr_text": ["hello", "world"],
        })

        completions_mock.create.side_effect = [mock_response_1, mock_response_2]

        result = self.vision.analyze_frames(self.frames)

        # Assert correct output
        self.assertEqual(result["ocr_text"], ["hello", "world"])
        self.assertEqual(completions_mock.create.call_count, 2)

        # Assert first call parameters (detail: "low")
        call_1_kwargs = completions_mock.create.call_args_list[0][1]
        self.assertEqual(call_1_kwargs["model"], self.vision.model)
        self.assertEqual(call_1_kwargs["messages"][0]["role"], "system")
        
        # Checking image detail
        images_1 = [c for c in call_1_kwargs["messages"][1]["content"] if isinstance(c, dict) and c.get("type") == "image_url"]
        self.assertTrue(all(img["image_url"]["detail"] == "low" for img in images_1))

        # Assert second call parameters (detail: "high")
        call_2_kwargs = completions_mock.create.call_args_list[1][1]
        self.assertEqual(call_2_kwargs["messages"][0]["role"], "system")
        self.assertIn("review agent", call_2_kwargs["messages"][0]["content"])
        
        images_2 = [c for c in call_2_kwargs["messages"][1]["content"] if isinstance(c, dict) and c.get("type") == "image_url"]
        self.assertTrue(all(img["image_url"]["detail"] == "high" for img in images_2))

        # Check cache storage format
        cache_key = self.vision._cache_key(self.frames)
        cached_data = self.cache.get_json(cache_key)
        self.assertIsNotNone(cached_data)
        self.assertTrue(cached_data.get("reviewed"))
        self.assertEqual(cached_data.get("result")["ocr_text"], ["hello", "world"])

    @patch("openai.OpenAI")
    def test_analyze_frames_review_phase_respects_detail(self, mock_openai):
        self.vision.detail = "low"
        client_instance = mock_openai.return_value
        completions_mock = client_instance.chat.completions

        mock_response_1 = MagicMock()
        mock_response_1.choices = [MagicMock()]
        mock_response_1.choices[0].message.content = json.dumps({"subjects": []})

        mock_response_2 = MagicMock()
        mock_response_2.choices = [MagicMock()]
        mock_response_2.choices[0].message.content = json.dumps({"subjects": []})

        completions_mock.create.side_effect = [mock_response_1, mock_response_2]

        self.vision.analyze_frames(self.frames)

        call_2_kwargs = completions_mock.create.call_args_list[1][1]
        images_2 = [c for c in call_2_kwargs["messages"][1]["content"] if isinstance(c, dict) and c.get("type") == "image_url"]
        self.assertTrue(all(img["image_url"]["detail"] == "low" for img in images_2))

    @patch("openai.OpenAI")
    def test_analyze_frames_uses_new_reviewed_cache(self, mock_openai):
        # Seed cache with reviewed data
        cache_key = self.vision._cache_key(self.frames)
        self.cache.set_json(cache_key, {
            "reviewed": True,
            "result": {
                "subjects": [{"name": "dog"}],
                "ocr_text": ["cached-text"],
            }
        })

        client_instance = mock_openai.return_value
        completions_mock = client_instance.chat.completions

        result = self.vision.analyze_frames(self.frames)

        # Assert cached result is returned directly
        self.assertEqual(result["ocr_text"], ["cached-text"])
        completions_mock.create.assert_not_called()

    @patch("openai.OpenAI")
    def test_analyze_frames_handles_old_raw_cache(self, mock_openai):
        # Seed cache with old format (no "reviewed" wrapping)
        cache_key = self.vision._cache_key(self.frames)
        old_data = {
            "subjects": [{"name": "bird"}],
            "ocr_text": ["old-raw-text"],
        }
        self.cache.set_json(cache_key, old_data)

        # Mock the review call (which should be the only API call made)
        client_instance = mock_openai.return_value
        completions_mock = client_instance.chat.completions
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({
            "subjects": [{"name": "bird"}],
            "ocr_text": ["old-raw-text", "reviewed-text"],
        })
        completions_mock.create.return_value = mock_response

        result = self.vision.analyze_frames(self.frames)

        # Assert results
        self.assertEqual(result["ocr_text"], ["old-raw-text", "reviewed-text"])
        
        # Check that ONLY one call was made (the review phase)
        self.assertEqual(completions_mock.create.call_count, 1)
        call_kwargs = completions_mock.create.call_args[1]
        self.assertIn("review agent", call_kwargs["messages"][0]["content"])
        msg_content = call_kwargs["messages"][1]["content"]
        if isinstance(msg_content, list):
            text_part = next(c["text"] for c in msg_content if c.get("type") == "text")
            self.assertIn("old-raw-text", text_part)
        else:
            self.assertIn("old-raw-text", msg_content)

        # Check cache is updated to new reviewed format
        cached_data = self.cache.get_json(cache_key)
        self.assertIsNotNone(cached_data)
        self.assertTrue(cached_data.get("reviewed"))
        self.assertEqual(cached_data.get("result")["ocr_text"], ["old-raw-text", "reviewed-text"])

    def test_cross_batch_ocr_check_multiple_batches(self):
        # Setup multi-batch inputs
        batch1 = {
            "subjects": [],
            "ocr_text": ["hello", "hallucination1", "CaseMatch"],
        }
        batch2 = {
            "subjects": [],
            "ocr_text": ["hello", "hallucination2", "casematch"],
        }
        batch3 = {
            "subjects": [],
            "ocr_text": ["hello", "world", "hallucination3"],
        }
        batch4 = {
            "subjects": [],
            "ocr_text": ["world", "hallucination4"],
        }

        results = [batch1, batch2, batch3, batch4]
        filtered = self.vision._apply_cross_batch_ocr_check(results)

        # Verification:
        # "hello" appears in batch1, batch2, batch3 (count = 3 >= 2) -> Kept
        # "world" appears in batch3, batch4 (count = 2 >= 2) -> Kept
        # "CaseMatch" / "casematch" normalized count = 2 >= 2 -> Kept
        # "hallucination1-4" appear in 1 batch each -> Discarded
        
        self.assertEqual(filtered[0]["ocr_text"], ["hello", "CaseMatch"])
        self.assertEqual(filtered[1]["ocr_text"], ["hello", "casematch"])
        self.assertEqual(filtered[2]["ocr_text"], ["hello", "world"])
        self.assertEqual(filtered[3]["ocr_text"], ["world"])

    def test_cross_batch_ocr_check_single_batch(self):
        # Single batch shouldn't filter anything
        batch = {
            "subjects": [],
            "ocr_text": ["single-ocr"],
        }
        filtered = self.vision._apply_cross_batch_ocr_check([batch])
        self.assertEqual(filtered[0]["ocr_text"], ["single-ocr"])


    def test_extract_json_object_with_malformed_json(self):
        from app.utils import extract_json_object
        
        # Test missing commas and trailing commas
        malformed = """
        {
            "subjects": [],
            "actions": [
                {
                    "subject": "vehicles"
                    "action": "driving"
                }
            ],
        }
        """
        parsed = extract_json_object(malformed)
        self.assertEqual(parsed["actions"][0]["subject"], "vehicles")
        self.assertEqual(parsed["actions"][0]["action"], "driving")

    def test_extract_json_object_with_conversational_and_cutoff_text(self):
        from app.utils import extract_json_object

        # Test case where LLM outputs thoughts and gets cut off mid-generation
        raw_text = """
        The schema says "ocr_text": [str], so empty array if none.
        Here is the JSON:
        {
            "subjects": [{"name": "woman", "count": 1}],
            "actions": [{"subject": "woman", "action": "sitting", "target": "desk"}],
            "environment": {"setting": "office", "indoor":
        """
        parsed = extract_json_object(raw_text)
        self.assertEqual(parsed["subjects"][0]["name"], "woman")
        self.assertEqual(parsed["actions"][0]["action"], "sitting")
        self.assertEqual(parsed["environment"]["setting"], "office")
        self.assertIn("indoor", parsed["environment"])



    @patch("app.extractor.Extractor._run")
    @patch("app.extractor.Extractor.get_duration", return_value=10.0)
    def test_extract_frames_custom_resolution_and_native(self, mock_get_duration, mock_run):
        from app.extractor import Extractor
        extractor = Extractor(work_dir=Path("/tmp/work"))
        
        # Test custom resolution scale: "1280:-2" and custom qscale=5
        extractor.extract_frames(
            video_path=Path("video.mp4"),
            output_dir=Path("out"),
            fps=2.0,
            scale="1280:-2",
            qscale=5,
        )
        
        # Verify first call args
        args_1 = mock_run.call_args_list[0][0][0]
        self.assertIn("-vf", args_1)
        vf_index_1 = args_1.index("-vf")
        self.assertEqual(args_1[vf_index_1 + 1], "fps=2.0,scale=1280:-2")
        self.assertIn("-qscale:v", args_1)
        qscale_index_1 = args_1.index("-qscale:v")
        self.assertEqual(args_1[qscale_index_1 + 1], "5")
        
        # Test native resolution (scale=None)
        extractor.extract_frames(
            video_path=Path("video.mp4"),
            output_dir=Path("out"),
            fps=2.0,
            scale=None,
        )
        
        # Verify second call args
        args_2 = mock_run.call_args_list[1][0][0]
        self.assertIn("-vf", args_2)
        vf_index_2 = args_2.index("-vf")
        self.assertEqual(args_2[vf_index_2 + 1], "fps=2.0")


if __name__ == "__main__":
    unittest.main()
