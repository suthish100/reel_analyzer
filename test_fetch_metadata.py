#!/usr/bin/env python3
"""
Unit tests for fetch_metadata.py
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from fetch_metadata import (
    canonicalize_instagram_url,
    evaluate_meaningful_text,
    extract_meaningful_words,
    load_existing_metadata,
    parse_saved_posts,
    save_metadata_atomically,
)


class TestMeaningfulText(unittest.TestCase):
    def test_empty_and_noise(self):
        # Empty string
        self.assertEqual(extract_meaningful_words(""), [])
        # Only hashtags
        self.assertEqual(extract_meaningful_words("#viral #reels #fyp #trending"), [])
        # Only emojis
        self.assertEqual(extract_meaningful_words("🔥 😂 🚀 💯"), [])
        # Only mentions
        self.assertEqual(extract_meaningful_words("@user1 @cool_page"), [])
        # Only URLs
        self.assertEqual(extract_meaningful_words("https://instagram.com/reel/123/ www.google.com"), [])

    def test_sparse_caption_flagged(self):
        # 3 meaningful words + hashtags + emojis
        caption = "Wait for it 😂 #reels #explore"
        eval_res = evaluate_meaningful_text(caption=caption, min_words=5)
        self.assertTrue(eval_res["flagged_multimodal"])
        self.assertEqual(eval_res["meaningful_word_count"], 3)
        self.assertIn("Wait", eval_res["meaningful_sample"])

    def test_sufficient_caption_not_flagged(self):
        caption = "Here is an amazing quick sourdough recipe that you can bake this weekend! #baking"
        eval_res = evaluate_meaningful_text(caption=caption, min_words=5)
        self.assertFalse(eval_res["flagged_multimodal"])
        self.assertGreaterEqual(eval_res["meaningful_word_count"], 5)

    def test_combined_text_with_accessibility(self):
        # Sparse caption, but accessibility text has rich context
        caption = "New reel!"  # 2 words
        alt = "Person demonstrating ceramic pottery wheel shaping clay vase" # 8 words
        eval_res = evaluate_meaningful_text(caption=caption, accessibility_text=alt, min_words=5)
        self.assertFalse(eval_res["flagged_multimodal"])
        self.assertGreaterEqual(eval_res["meaningful_word_count"], 5)


class TestURLCanonicalization(unittest.TestCase):
    def test_reel_url_with_query_params(self):
        raw = "https://www.instagram.com/reel/C89abcdef12/?igsh=MWQ1ZGUxMzBkMA==&utm_source=copy"
        canonical, shortcode, is_reel = canonicalize_instagram_url(raw)
        self.assertEqual(canonical, "https://www.instagram.com/reel/C89abcdef12/")
        self.assertEqual(shortcode, "C89abcdef12")
        self.assertTrue(is_reel)

    def test_reels_plural_url(self):
        raw = "https://instagram.com/reels/XYZ12345/"
        canonical, shortcode, is_reel = canonicalize_instagram_url(raw)
        self.assertEqual(canonical, "https://www.instagram.com/reel/XYZ12345/")
        self.assertEqual(shortcode, "XYZ12345")
        self.assertTrue(is_reel)

    def test_post_url(self):
        raw = "https://www.instagram.com/p/ABC12345/?taken-by=someone"
        canonical, shortcode, is_reel = canonicalize_instagram_url(raw)
        self.assertEqual(canonical, "https://www.instagram.com/p/ABC12345/")
        self.assertFalse(is_reel)


class TestParseSavedPosts(unittest.TestCase):
    def test_meta_export_parsing(self):
        sample_meta = {
            "saved_saved_media": [
                {
                    "title": "travel_channel",
                    "string_map_data": {
                        "Saved on": {
                            "href": "https://www.instagram.com/reel/C12345678/?igsh=123",
                            "timestamp": 1700000000
                        }
                    }
                },
                {
                    "title": "photo_poster",
                    "string_map_data": {
                        "Saved on": {
                            "href": "https://www.instagram.com/p/Photo12345/",
                            "timestamp": 1700001000
                        }
                    }
                },
                {
                    "title": "duplicate_reel",
                    "string_map_data": {
                        "Saved on": {
                            "href": "https://www.instagram.com/reel/C12345678/",
                            "timestamp": 1700002000
                        }
                    }
                }
            ]
        }
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as f:
            json.dump(sample_meta, f)
            temp_path = Path(f.name)

        try:
            # By default, only reels are extracted and deduplicated
            entries = parse_saved_posts(temp_path, include_posts=False)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["shortcode"], "C12345678")
            self.assertEqual(entries[0]["original_creator"], "travel_channel")

            # With include_posts=True, both reel and post are returned
            all_entries = parse_saved_posts(temp_path, include_posts=True)
            self.assertEqual(len(all_entries), 2)
        finally:
            temp_path.unlink()


class TestIncrementalSaving(unittest.TestCase):
    def test_atomic_save_and_load(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as f:
            temp_path = Path(f.name)

        try:
            initial = {
                "https://www.instagram.com/reel/abc/": {
                    "url": "https://www.instagram.com/reel/abc/",
                    "status": "success",
                    "caption": "Cool video",
                    "meaningful_word_count": 2,
                    "flagged_multimodal": True
                }
            }
            save_metadata_atomically(temp_path, initial)
            loaded = load_existing_metadata(temp_path)
            self.assertEqual(len(loaded), 1)
            self.assertIn("https://www.instagram.com/reel/abc/", loaded)

            # Append another entry
            loaded["https://www.instagram.com/reel/def/"] = {
                "url": "https://www.instagram.com/reel/def/",
                "status": "success",
                "caption": "Another video with lots of words describing things",
                "meaningful_word_count": 8,
                "flagged_multimodal": False
            }
            save_metadata_atomically(temp_path, loaded)

            reloaded = load_existing_metadata(temp_path)
            self.assertEqual(len(reloaded), 2)
            self.assertFalse(reloaded["https://www.instagram.com/reel/def/"]["flagged_multimodal"])
            self.assertTrue(reloaded["https://www.instagram.com/reel/abc/"]["flagged_multimodal"])
        finally:
            if temp_path.exists():
                temp_path.unlink()


if __name__ == "__main__":
    unittest.main()
