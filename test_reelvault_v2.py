#!/usr/bin/env python3
"""
test_reelvault_v2.py - Acceptance Test Suite for ReelVault V2 (Online-Only Streaming)

Tests:
  TEST 1 - First batch (10 Reels -> all completed via in-memory streaming)
  TEST 2 - Second run (all 10 skipped, 0 API calls)
  TEST 3 - Partial processing (20 additional Reels, process 5, restart, resume remaining 15)
  TEST 4 - API quota exhaustion (queue pauses, completed unchanged, unfinished not completed)
  TEST 5 - Provider replacement (configure new valid provider, test connection, resume remaining)
  TEST 6 - Incremental import (5 existing + 5 new -> existing analysis/libraries unchanged, only 5 new pending)
  TEST 7 - Analysis quality (long & short captions both undergo actual video analysis with visual & audio)
  TEST 8 - Error recovery & clear failure statuses:
           source_access_failed, unsupported_video_source, analysis_failed -> retried cleanly,
           never silently falling back to caption-only analysis, completed never duplicated.
"""

import asyncio
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import app as reelvault_app
import queue_manager as qm_module
import storage
from ai_providers import BaseVideoAIProvider, ProviderError, ProviderErrorKind
from video_acquisition import (
    CookieExpiredError,
    RateLimitedError,
    ReelUnavailableError,
    SourceAccessError,
    UnsupportedVideoSourceError,
    VideoStreamPayload,
)


def _make_sample_analysis(subject: str, has_audio: bool = True) -> dict:
    return {
        "video_overview": {
            "main_subject": subject,
            "creator_objective": "Demonstrate workflow visually",
            "core_concept": f"Practical tutorial on {subject}",
            "detailed_summary": f"Full-video walkthrough of {subject} with screen capture and voiceover.",
        },
        "visual_analysis": {
            "scenes_and_timestamps": [{"timestamp": "00:00-00:10", "description": "IDE and terminal demo"}],
            "screen_demonstrations": ["VS Code editor and terminal output"],
            "applications_and_interfaces": ["Terminal", "Browser"],
            "on_screen_text_and_code": ["python main.py"],
            "important_visual_actions": ["Running automation script"],
        },
        "audio_analysis": {
            "spoken_explanations": "Creator explains each step in English/Tanglish." if has_audio else "Background music only.",
            "important_terminology": ["API", "workflow"],
            "technical_explanations": ["Step-by-step setup"],
            "detected_languages": ["English", "Tanglish"],
        },
        "tools_and_technologies": {
            "tool_names": ["Python", "Claude"],
            "frameworks": ["FastAPI"],
            "platforms": ["Instagram"],
            "programming_languages": ["Python"],
            "services_and_dependencies": ["yt-dlp"],
        },
        "practical_knowledge": {
            "key_takeaways": [f"Key takeaway for {subject}"],
            "problem_being_solved": "Automating repetitive tasks",
            "practical_applications": ["Productivity automation"],
            "implementation_possibilities": ["Self-hosted script"],
        },
        "implementation_guide": {
            "step_by_step_workflow": ["1. Install deps", "2. Configure key", "3. Run script"],
            "code_examples": ["print('hello')"],
            "prerequisites": ["Python 3.11+"],
            "limitations": ["Rate limits"],
            "production_considerations": ["Use retries"],
        },
        "classification": {
            "main_category": "AI Tools & Intelligent Software",
            "subcategory": "AI Coding & Agentic Workflows",
            "keywords": ["automation", "python"],
            "related_topics": ["Agents"],
            "difficulty_level": "Intermediate",
        },
        "observed_vs_inferred": {
            "directly_observed_in_video": ["Terminal commands shown on screen"],
            "inferred_or_recommended": ["Add exponential backoff in production"],
        },
    }


class MockVideoProvider(BaseVideoAIProvider):
    """Deterministic mock online-streaming video provider."""

    def __init__(self, provider_id="gemini", model="gemini-3.8-flash", api_key="valid-key"):
        super().__init__(provider_id, model, api_key)
        self.call_count = 0
        self.fail_on_call = None

    def test_connection(self):
        if self._api_key == "invalid":
            raise ProviderError("Invalid API key", ProviderErrorKind.INVALID_API_KEY, provider_id=self.provider_id)
        return {"ok": True, "provider": self.provider_id, "model": self.model, "message": "Mock OK"}

    def analyze_video(self, video_stream: VideoStreamPayload, prompt: str) -> str:
        self.call_count += 1
        assert isinstance(video_stream, VideoStreamPayload)
        assert isinstance(video_stream.buffer, io.BytesIO)
        if self.fail_on_call:
            self.fail_on_call(self.call_count, video_stream)
        return json.dumps(_make_sample_analysis(f"Video-{self.call_count}"))

    def generate_text(self, prompt: str) -> str:
        return "Mock text response"


class TestReelVaultV2Online(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)

        self.orig_paths = (
            storage.METADATA_PATH,
            storage.LIBRARIES_PATH,
            storage.PROVIDERS_PATH,
            storage.SECRETS_PATH,
            storage.QUEUE_STATE_PATH,
        )
        storage.METADATA_PATH = self.base / "metadata.json"
        storage.LIBRARIES_PATH = self.base / "libraries.json"
        storage.PROVIDERS_PATH = self.base / "providers_config.json"
        storage.SECRETS_PATH = self.base / ".secrets.json"
        storage.QUEUE_STATE_PATH = self.base / "queue_state.json"

        storage.save_metadata({})
        storage.save_libraries({"My Favorites": []})
        storage.save_providers_config({
            "active_provider": "gemini",
            "providers": {
                "gemini": {
                    "id": "gemini",
                    "name": "Google Gemini",
                    "type": "gemini",
                    "model": "gemini-3.8-flash",
                    "enabled": True,
                    "supports_video": True,
                    "base_url": None,
                    "connection_status": "untested",
                }
            },
        })
        storage.set_provider_api_key("gemini", "mock-key-123")
        self.qm = qm_module.AnalysisQueueManager(
            request_delay=0.0,
            delay_range=(0.0, 0.0),
            batch_pause_range=(0.0, 0.0),
        )

    def tearDown(self):
        if self.qm.is_running():
            self.qm.pause()
            if self.qm._worker_thread:
                self.qm._worker_thread.join(timeout=3)
        (
            storage.METADATA_PATH,
            storage.LIBRARIES_PATH,
            storage.PROVIDERS_PATH,
            storage.SECRETS_PATH,
            storage.QUEUE_STATE_PATH,
        ) = self.orig_paths
        self.tmpdir.cleanup()

    def _seed_reels(self, count: int, start_idx: int = 1, caption_fn=None):
        db = storage.load_metadata()
        for i in range(start_idx, start_idx + count):
            url = f"https://www.instagram.com/reel/CODE{i:04d}/"
            cap = caption_fn(i) if caption_fn else f"Caption for reel {i}"
            db[url] = storage.ensure_analysis_defaults({
                "url": url,
                "shortcode": f"CODE{i:04d}",
                "uploader": f"creator_{i}",
                "original_creator": f"creator_{i}",
                "caption": cap,
                "tags": ["ai"],
                "saved_date": "2026-12-01 10:00:00",
                "analysis_status": "pending",
            })
        storage.save_metadata(db)

    def _fake_stream(self, url, max_bytes=100 * 1024 * 1024, timeout=30):
        raw = b"FAKE_IN_MEMORY_MP4_STREAM"
        return VideoStreamPayload(
            reel_url=url,
            stream_url="https://cdn.example.com/reel.mp4",
            buffer=io.BytesIO(raw),
            mime_type="video/mp4",
            size_bytes=len(raw),
        )

    def _wait_for_worker(self, timeout=10.0):
        deadline = time.time() + timeout
        while self.qm.is_running() and time.time() < deadline:
            time.sleep(0.05)

    def test_01_and_02_first_batch_and_second_run_skip(self):
        """TEST 1 & TEST 2: Stream 10 Reels -> all completed (0 disk files); Second run skips all 10."""
        self._seed_reels(10)
        provider = MockVideoProvider()

        with patch("queue_manager.acquire_online_video_stream", side_effect=self._fake_stream), \
             patch("queue_manager.get_provider_instance", return_value=provider):
            res1 = self.qm.start()
            self.assertTrue(res1["started"])
            self._wait_for_worker()

            self.assertEqual(provider.call_count, 10)
            # Confirm zero .mp4 files created in workspace
            self.assertEqual(list(self.base.glob("*.mp4")), [])

            db = storage.load_metadata()
            for rec in db.values():
                self.assertEqual(rec["analysis_status"], "completed")
                self.assertIsNotNone(rec["video_analysis"])

            provider.call_count = 0
            res2 = self.qm.start()
            self.assertFalse(res2["started"])
            self.assertEqual(provider.call_count, 0)

    def test_03_partial_processing_and_restart_resume(self):
        """TEST 3: 20 Reels, process 5, simulate stop/restart, resume remaining 15."""
        self._seed_reels(20)
        provider = MockVideoProvider()

        def pause_after_5(call_num, _):
            if call_num == 5:
                self.qm.pause()

        provider.fail_on_call = pause_after_5

        with patch("queue_manager.acquire_online_video_stream", side_effect=self._fake_stream), \
             patch("queue_manager.get_provider_instance", return_value=provider):
            self.qm.start()
            self._wait_for_worker()

            status_mid = self.qm.get_status_summary()
            self.assertEqual(status_mid["completed_reels"], 5)
            self.assertEqual(status_mid["pending_reels"], 15)

            provider.fail_on_call = None
            provider.call_count = 0
            restarted_qm = qm_module.AnalysisQueueManager(request_delay=0.0)
            res = restarted_qm.start()
            self.assertTrue(res["started"])
            self.assertEqual(res["queued_count"], 15)
            while restarted_qm.is_running():
                time.sleep(0.05)

            self.assertEqual(provider.call_count, 15)
            self.assertEqual(restarted_qm.get_status_summary()["completed_reels"], 20)

    def test_04_and_05_quota_exhaustion_and_provider_replacement(self):
        """TEST 4 & TEST 5: Quota exhausted pauses queue; replacing provider resumes remaining."""
        self._seed_reels(6)
        provider1 = MockVideoProvider(provider_id="gemini", model="gemini-3.8-flash")

        def quota_on_3rd(call_num, _):
            if call_num == 3:
                raise ProviderError(
                    "Daily quota exceeded (RESOURCE_EXHAUSTED)",
                    ProviderErrorKind.QUOTA_EXHAUSTED,
                    provider_id="gemini",
                )

        provider1.fail_on_call = quota_on_3rd

        with patch("queue_manager.acquire_online_video_stream", side_effect=self._fake_stream), \
             patch("queue_manager.get_provider_instance", return_value=provider1):
            self.qm.start()
            self._wait_for_worker()

            summary = self.qm.get_status_summary()
            self.assertEqual(summary["processing_status"], "paused")
            self.assertEqual(summary["completed_reels"], 2)
            self.assertIn("Provider quota exhausted", summary["pause_reason"])
            rec3 = storage.get_reel("https://www.instagram.com/reel/CODE0003/")
            self.assertNotEqual(rec3["analysis_status"], "completed")

        cfg = storage.load_providers_config()
        cfg["providers"]["gemini_backup"] = {
            "id": "gemini_backup",
            "name": "Backup Gemini",
            "type": "gemini",
            "model": "gemini-3.8-flash",
            "enabled": True,
            "supports_video": True,
        }
        cfg["active_provider"] = "gemini_backup"
        storage.save_providers_config(cfg)
        storage.set_provider_api_key("gemini_backup", "valid-backup-key")

        provider2 = MockVideoProvider(provider_id="gemini_backup", model="gemini-3.8-flash")
        self.assertTrue(provider2.test_connection()["ok"])

        with patch("queue_manager.acquire_online_video_stream", side_effect=self._fake_stream), \
             patch("queue_manager.get_provider_instance", return_value=provider2):
            res = self.qm.resume()
            self.assertTrue(res["started"])
            self._wait_for_worker()

            self.assertEqual(provider2.call_count, 4)
            self.assertEqual(self.qm.get_status_summary()["completed_reels"], 6)

    def test_06_incremental_instagram_import(self):
        """TEST 6: Upload JSON with 5 existing + 5 new -> existing analysis & libraries preserved."""
        self._seed_reels(5, start_idx=1)
        for i in range(1, 6):
            storage.upsert_reel(f"https://www.instagram.com/reel/CODE{i:04d}/", {
                "analysis_status": "completed",
                "takeaway": f"Preserved Takeaway {i}",
                "video_analysis": _make_sample_analysis(f"Existing {i}"),
            })
        storage.toggle_reel_in_library("My Favorites", "https://www.instagram.com/reel/CODE0001/")

        export_items = []
        for i in range(1, 11):
            export_items.append({
                "timestamp": 1795284277 + i,
                "label_values": [
                    {"label": "URL", "value": f"https://www.instagram.com/reel/CODE{i:04d}/?igsh=xyz"},
                    {"label": "Caption", "value": f"Updated caption {i}"},
                    {"title": "Owner", "dict": [{"dict": [{"label": "Username", "value": f"creator_{i}"}]}]},
                ],
            })

        class FakeUploadFile:
            filename = "saved_posts.json"
            async def read(self):
                return json.dumps(export_items).encode("utf-8")

        result = asyncio.run(reelvault_app.upload_saved_posts(FakeUploadFile()))
        self.assertEqual(result["newly_added"], 5)
        self.assertEqual(result["already_existing"], 5)
        self.assertEqual(result["total_reels_now"], 10)

        rec1 = storage.get_reel("https://www.instagram.com/reel/CODE0001/")
        self.assertEqual(rec1["analysis_status"], "completed")
        self.assertEqual(rec1["takeaway"], "Preserved Takeaway 1")
        self.assertEqual(len(self.qm.get_eligible_urls()), 5)

    def test_07_analysis_quality_long_and_short_captions(self):
        """TEST 7: Both long and short captions undergo actual online video streaming analysis."""
        self._seed_reels(
            2,
            caption_fn=lambda i: "Hi" if i == 1 else "Long caption about AI workflows and coding.",
        )
        provider = MockVideoProvider()

        with patch("queue_manager.acquire_online_video_stream", side_effect=self._fake_stream), \
             patch("queue_manager.get_provider_instance", return_value=provider):
            self.qm.start()
            self._wait_for_worker()

            self.assertEqual(provider.call_count, 2)
            for i in (1, 2):
                rec = storage.get_reel(f"https://www.instagram.com/reel/CODE{i:04d}/")
                self.assertEqual(rec["analysis_status"], "completed")
                va = rec["video_analysis"]
                self.assertTrue(len(va["visual_analysis"]["scenes_and_timestamps"]) > 0)
                self.assertTrue(len(va["audio_analysis"]["spoken_explanations"]) > 0)

    def test_08_failure_statuses_and_error_recovery(self):
        """
        TEST 8: Verifies 4-way failure statuses:
          - CODE0001 -> UNAVAILABLE (deleted/private, blocked from retry)
          - CODE0002 -> unsupported_video_source (retryable)
          - CODE0003 -> analysis_failed after transient retries exhausted (retryable)
          - CODE0004 -> completed
        Then retry_failed() retries only retryable failures without duplicating CODE0004.
        """
        self._seed_reels(4)
        provider = MockVideoProvider()
        mode = {"retry": False}

        def flaky_stream(url, max_bytes=100 * 1024 * 1024, timeout=30):
            if not mode["retry"]:
                if "CODE0001" in url:
                    raise ReelUnavailableError("ERROR: [Instagram] CODE0001: This post has been deleted or is private.")
                if "CODE0002" in url:
                    raise UnsupportedVideoSourceError("Image-only post, no video stream")
            return self._fake_stream(url)

        def flaky_ai(call_num, stream):
            if not mode["retry"] and "CODE0003" in stream.reel_url:
                raise ProviderError("503 Service Unavailable", ProviderErrorKind.TRANSIENT_FAILURE, provider_id="gemini")

        provider.fail_on_call = flaky_ai

        with patch("queue_manager.acquire_online_video_stream", side_effect=flaky_stream), \
             patch("queue_manager.get_provider_instance", return_value=provider), \
             patch("time.sleep", return_value=None):
            self.qm.start()
            self._wait_for_worker()

            r1 = storage.get_reel("https://www.instagram.com/reel/CODE0001/")
            r2 = storage.get_reel("https://www.instagram.com/reel/CODE0002/")
            r3 = storage.get_reel("https://www.instagram.com/reel/CODE0003/")
            r4 = storage.get_reel("https://www.instagram.com/reel/CODE0004/")

            self.assertEqual(r1["analysis_status"], "UNAVAILABLE")
            self.assertIsNone(r1["video_analysis"])
            self.assertIn("deleted", r1["analysis_error"])

            self.assertEqual(r2["analysis_status"], "unsupported_video_source")
            self.assertIsNone(r2["video_analysis"])

            self.assertEqual(r3["analysis_status"], "analysis_failed")
            self.assertIsNone(r3["video_analysis"])

            self.assertEqual(r4["analysis_status"], "completed")

            # Direct reanalyze_reel on UNAVAILABLE must be blocked
            blocked = self.qm.reanalyze_reel("https://www.instagram.com/reel/CODE0001/")
            self.assertFalse(blocked["ok"])

            # Retry failed reels -> only CODE0002 & CODE0003 retry; CODE0001 (UNAVAILABLE) & CODE0004 (completed) are skipped!
            mode["retry"] = True
            provider.call_count = 0
            self.qm.retry_failed()
            self._wait_for_worker()

            self.assertEqual(provider.call_count, 2)
            self.assertEqual(len(storage.load_metadata()), 4)
            self.assertEqual(self.qm.get_status_summary()["completed_reels"], 3)
            self.assertEqual(storage.get_reel("https://www.instagram.com/reel/CODE0001/")["analysis_status"], "UNAVAILABLE")

    def test_09_cookie_conversion_backoff_and_circuit_breaker(self):
        """
        TEST 9: Verifies JSON -> Netscape cookie conversion, exponential backoff
        on RATE_LIMITED/SOURCE_ACCESS_FAILED, and circuit breaker after 5 consecutive
        COOKIE_EXPIRED/RATE_LIMITED failures.
        """
        import os
        import cookies_helper

        cookie_json_path = self.base / "test_cookies.json"
        cookie_json_path.write_text(json.dumps([
            {"domain": ".instagram.com", "path": "/", "secure": True, "expirationDate": 1828076381.5, "name": "sessionid", "value": "test_val"},
            {"domain": ".instagram.com", "path": "/", "secure": True, "session": True, "name": "rur", "value": "test_rur"},
        ]), encoding="utf-8")

        with patch.dict(os.environ, {"IG_COOKIES_PATH": str(cookie_json_path)}):
            txt_path = cookies_helper.resolve_netscape_cookiefile()
            self.assertIsNotNone(txt_path)
            content = Path(txt_path).read_text(encoding="utf-8")
            self.assertTrue(content.startswith("# Netscape HTTP Cookie File"))
            self.assertIn(".instagram.com\tTRUE\t/\tTRUE\t1828076381\tsessionid\ttest_val", content)
            self.assertIn(".instagram.com\tTRUE\t/\tTRUE\t0\trur\ttest_rur", content)

        self._seed_reels(6)
        provider = MockVideoProvider()

        def always_expired(url, max_bytes=100 * 1024 * 1024, timeout=30):
            if "CODE0001" in url:
                raise RateLimitedError("HTTP 429: Please wait a few minutes")
            raise CookieExpiredError("HTTP 403: Login required")

        with patch("queue_manager.acquire_online_video_stream", side_effect=always_expired), \
             patch("queue_manager.get_provider_instance", return_value=provider):
            self.qm.start()
            self._wait_for_worker()

        r1 = storage.get_reel("https://www.instagram.com/reel/CODE0001/")
        self.assertEqual(r1["analysis_status"], "RATE_LIMITED")
        self.assertEqual(r1["fetch_retry_attempts"], 1)
        self.assertIsNotNone(r1["next_retry_at"])

        r5 = storage.get_reel("https://www.instagram.com/reel/CODE0005/")
        self.assertEqual(r5["analysis_status"], "COOKIE_EXPIRED")

        # 6th reel should NOT be touched because circuit breaker tripped after 5 consecutive failures
        r6 = storage.get_reel("https://www.instagram.com/reel/CODE0006/")
        self.assertEqual(r6["analysis_status"], "pending")

        qstate = storage.load_queue_state()
        self.assertEqual(qstate["status"], "paused")
        self.assertIn("Session expired, refresh cookies", qstate["pause_reason"])


class TestErrorClassifierAndRAG(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.orig_paths = (
            storage.METADATA_PATH,
            storage.LIBRARIES_PATH,
            storage.PROVIDERS_PATH,
            storage.SECRETS_PATH,
            storage.QUEUE_STATE_PATH,
        )
        storage.METADATA_PATH = self.base / "metadata.json"
        storage.LIBRARIES_PATH = self.base / "libraries.json"
        storage.PROVIDERS_PATH = self.base / "providers_config.json"
        storage.SECRETS_PATH = self.base / ".secrets.json"
        storage.QUEUE_STATE_PATH = self.base / "queue_state.json"

        import rag_engine
        self.orig_rag_path = rag_engine.RAG_INDEX_PATH
        self.orig_kb_path = rag_engine.KNOWLEDGE_BASE_PATH
        rag_engine.RAG_INDEX_PATH = self.base / "rag_index.json"
        rag_engine.KNOWLEDGE_BASE_PATH = self.base / "knowledge_base.json"

    def tearDown(self):
        import rag_engine
        rag_engine.RAG_INDEX_PATH = self.orig_rag_path
        rag_engine.KNOWLEDGE_BASE_PATH = self.orig_kb_path
        (
            storage.METADATA_PATH,
            storage.LIBRARIES_PATH,
            storage.PROVIDERS_PATH,
            storage.SECRETS_PATH,
            storage.QUEUE_STATE_PATH,
        ) = self.orig_paths
        self.tmpdir.cleanup()

    def test_error_classification_and_breakdown(self):
        import error_classifier

        db = {
            "https://www.instagram.com/reel/A1/": {
                "url": "https://www.instagram.com/reel/A1/",
                "shortcode": "A1",
                "analysis_status": "source_access_failed",
                "analysis_error": "Could not access online Reel source: Failed to resolve 'www.instagram.com' ([Errno 11001] getaddrinfo failed)",
            },
            "https://www.instagram.com/reel/A2/": {
                "url": "https://www.instagram.com/reel/A2/",
                "shortcode": "A2",
                "analysis_status": "source_access_failed",
                "analysis_error": "Could not access online Reel source: Instagram sent an empty media response.",
            },
            "https://www.instagram.com/reel/A3/": {
                "url": "https://www.instagram.com/reel/A3/",
                "shortcode": "A3",
                "analysis_status": "source_access_failed",
                "analysis_error": "This content isn't available to everyone: It can't be seen by certain audiences.",
            },
            "https://www.instagram.com/reel/A4/": {
                "url": "https://www.instagram.com/reel/A4/",
                "shortcode": "A4",
                "analysis_status": "COOKIE_EXPIRED",
                "analysis_error": "HTTP 403: Login required",
            },
            "https://www.instagram.com/reel/A5/": {
                "url": "https://www.instagram.com/reel/A5/",
                "shortcode": "A5",
                "analysis_status": "RATE_LIMITED",
                "analysis_error": "HTTP 429: Please wait a few minutes",
            },
            "https://www.instagram.com/reel/A6/": {
                "url": "https://www.instagram.com/reel/A6/",
                "shortcode": "A6",
                "analysis_status": "completed",
                "analysis_error": None,
            },
        }
        summary = error_classifier.summarize_error_breakdown(db)
        self.assertEqual(summary["total_failed"], 5)
        self.assertEqual(summary["retryable_count"], 3)
        self.assertEqual(summary["non_retryable_count"], 2)
        self.assertEqual(summary["by_error_type"]["SOURCE_ACCESS_FAILED"], 2)
        self.assertEqual(summary["by_error_type"]["UNAVAILABLE"], 1)
        self.assertEqual(summary["by_error_type"]["COOKIE_EXPIRED"], 1)
        self.assertEqual(summary["by_error_type"]["RATE_LIMITED"], 1)
        cats = {c["category"]: c for c in summary["categories"]}
        self.assertIn("network_dns_failure", cats)
        self.assertIn("login_wall_empty_response", cats)
        self.assertIn("unavailable", cats)
        self.assertIn("cookie_expired", cats)
        self.assertIn("rate_limited", cats)

    def test_rag_retrieval_and_cited_synthesis(self):
        import rag_engine

        storage.save_metadata({
            "https://www.instagram.com/reel/R1/": {
                "url": "https://www.instagram.com/reel/R1/",
                "shortcode": "R1",
                "uploader": "ai_builder",
                "category": "AI & Automation",
                "subcategory": "AI Agents",
                "takeaway": "Use LangGraph and MCP servers to orchestrate multi-step AI agents.",
                "tags": ["langgraph", "mcp", "agents"],
                "analysis_status": "completed",
                "video_analysis": {
                    "video_overview": {
                        "main_subject": "Building AI agents with LangGraph",
                        "detailed_summary": "Demonstrates creating a tool-using agent with LangGraph and MCP.",
                    },
                    "tools_and_technologies": ["LangGraph", "MCP", "Python"],
                },
            },
            "https://www.instagram.com/reel/R2/": {
                "url": "https://www.instagram.com/reel/R2/",
                "shortcode": "R2",
                "uploader": "food_chef",
                "category": "Food & Cooking",
                "subcategory": "Biryani",
                "takeaway": "Slow cook marinated chicken on dum for 25 minutes.",
                "tags": ["biryani", "cooking"],
                "analysis_status": "completed",
                "video_analysis": {
                    "video_overview": {
                        "main_subject": "Madurai style biryani",
                        "detailed_summary": "Traditional dum cooking steps.",
                    }
                },
            },
        })

        class FakeRagProvider:
            provider_id = "gemini"
            model = "gemini-test"

            def generate_text(self, prompt: str) -> str:
                self.last_prompt = prompt
                return "To build AI agents, use **LangGraph** and **MCP** servers [1]."

        fake = FakeRagProvider()
        with patch("rag_engine._get_gemini_client", return_value=None), \
             patch("rag_engine.get_provider_instance", return_value=fake):
            res = rag_engine.ask_knowledge_base("How do I build AI agents with LangGraph?")

        self.assertEqual(res["status"], "success")
        self.assertEqual(res["total_indexed_reels"], 2)
        self.assertGreaterEqual(len(res["sources"]), 1)
        self.assertEqual(res["sources"][0]["shortcode"], "R1")
        self.assertEqual(res["sources"][0]["citation_index"], 1)
        self.assertIn("[1]", res["answer"])
        self.assertIn("LangGraph", fake.last_prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
