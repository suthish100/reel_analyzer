"""
queue_manager.py - Persistent, Crash-Safe Online-Only Full-Video Analysis Queue

Manages sequential processing of all Reels without a completed full-video analysis.
- Uses online-only in-memory video streaming (no permanent disk storage, no Chrome cookie dependency).
- Never silently falls back to caption-only analysis when video access fails.
- Records clear failure statuses:
  - source_access_failed
  - unsupported_video_source
  - analysis_failed
- Never re-analyzes completed Reels unless explicitly requested.
"""

import logging
import random
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import notifications
import storage
from error_classifier import (
    FAILURE_STATUSES,
    classify_reel_error,
    summarize_error_breakdown,
)
from ai_providers import (
    ProviderError,
    ProviderErrorKind,
    get_provider_instance,
)
from video_acquisition import (
    CookieExpiredError,
    RateLimitedError,
    ReelUnavailableError,
    SourceAccessError,
    UnsupportedVideoSourceError,
    acquire_online_video_stream,
)
from video_analyzer import analyze_video_with_provider

logger = logging.getLogger("reelvault.queue")

_log_handler = logging.FileHandler(storage.BASE_DIR / "reelvault_analysis.log", encoding="utf-8")
_log_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
if not any(isinstance(h, logging.FileHandler) for h in logging.getLogger("reelvault").handlers):
    logging.getLogger("reelvault").addHandler(_log_handler)
logging.getLogger("reelvault").setLevel(logging.INFO)

BACKOFF_SCHEDULE_SECONDS = (300, 900, 2700)  # 5 min, 15 min, 45 min
MAX_FETCH_RETRY_ATTEMPTS = 3
CIRCUIT_BREAKER_THRESHOLD = 5
DEFAULT_BATCH_SIZE = 20

RETRYABLE_ERROR_TYPES = {"RATE_LIMITED", "SOURCE_ACCESS_FAILED"}
RETRYABLE_FAILURE_STATUSES = {
    "failed",
    "source_access_failed",
    "SOURCE_ACCESS_FAILED",
    "rate_limited",
    "RATE_LIMITED",
    "unsupported_video_source",
    "analysis_failed",
    "retry_required",
}


def is_permanent_source_failure(rec: Dict[str, Any]) -> bool:
    """Returns True if the Reel failed due to UNAVAILABLE or COOKIE_EXPIRED (not auto-retried)."""
    info = classify_reel_error(rec)
    return bool(info and not info["retryable"])


class AnalysisQueueManager:
    """Singleton-style manager controlling background online-only video AI analysis."""

    def __init__(
        self,
        request_delay: float = 2.0,
        batch_size: int = DEFAULT_BATCH_SIZE,
        delay_range: Tuple[float, float] = (5.0, 15.0),
        batch_pause_range: Tuple[float, float] = (120.0, 300.0),
    ):
        self._lock = threading.RLock()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_requested = threading.Event()
        self._pause_requested = threading.Event()
        self.request_delay = request_delay
        self.batch_size = max(1, batch_size)
        self.delay_range = delay_range
        self.batch_pause_range = batch_pause_range
        self.max_transient_retries = 3
        self._consecutive_auth_or_rate_failures = 0

        recovered = storage.recover_stale_records()
        if recovered > 0:
            logger.info("Recovered %d stale in-progress record(s) back to pending.", recovered)
            notifications.add_notification(
                "Checkpoint Recovery",
                f"Recovered {recovered} interrupted Reel(s) back to pending queue.",
                level="info",
            )

        qstate = storage.load_queue_state()
        if qstate.get("status") == "running":
            storage.save_queue_state({"status": "paused", "current_reel_url": None})

    def is_running(self) -> bool:
        with self._lock:
            return self._worker_thread is not None and self._worker_thread.is_alive()

    def get_eligible_urls(self, include_failed: bool = False) -> List[str]:
        """
        Reconstructs the eligible queue from persistent metadata.json.
        Idempotent: always skips completed Reels, UNAVAILABLE, COOKIE_EXPIRED,
        items that exceeded MAX_FETCH_RETRY_ATTEMPTS, and items waiting for backoff.
        """
        db = storage.load_metadata()
        eligible_statuses = {"pending", "retry_required", "paused", None, ""}
        if include_failed:
            eligible_statuses.update(RETRYABLE_FAILURE_STATUSES)

        now = datetime.now(timezone.utc)
        eligible = []
        for url, rec in db.items():
            status = rec.get("analysis_status")
            if status == "completed":
                continue
            if status in ("UNAVAILABLE", "unavailable", "COOKIE_EXPIRED", "cookie_expired"):
                continue
            if include_failed and is_permanent_source_failure(rec):
                continue
            if status in eligible_statuses:
                retries_used = int(rec.get("fetch_retry_attempts") or 0)
                if status in FAILURE_STATUSES and retries_used >= MAX_FETCH_RETRY_ATTEMPTS:
                    continue
                next_retry = rec.get("next_retry_at")
                if next_retry and status in FAILURE_STATUSES:
                    try:
                        if datetime.fromisoformat(next_retry) > now:
                            continue
                    except Exception:
                        pass
                eligible.append(url)
        return eligible

    def get_status_summary(self) -> Dict[str, Any]:
        """Returns live metrics for the AI Analysis Control Center."""
        db = storage.load_metadata()
        total = len(db)
        completed = 0
        pending = 0
        failed = 0
        retryable_failed = 0
        permanent_source_failed = 0
        in_progress = 0
        failure_breakdown = {s: 0 for s in FAILURE_STATUSES}

        for rec in db.values():
            st = rec.get("analysis_status") or "pending"
            if st == "completed":
                completed += 1
            elif st in FAILURE_STATUSES:
                failed += 1
                failure_breakdown[st] = failure_breakdown.get(st, 0) + 1
                if is_permanent_source_failure(rec):
                    permanent_source_failed += 1
                else:
                    retryable_failed += 1
            elif st in ("streaming", "downloading", "downloaded", "analyzing"):
                in_progress += 1
            elif st == "retry_required":
                pending += 1
                retryable_failed += 1
            else:
                pending += 1

        qstate = storage.load_queue_state()
        providers_cfg = storage.load_providers_config()
        active_pid = providers_cfg.get("active_provider") or "gemini"
        active_pdata = providers_cfg.get("providers", {}).get(active_pid, {})

        progress_pct = round((completed / total) * 100, 1) if total > 0 else 0.0

        return {
            "total_reels": total,
            "completed_reels": completed,
            "pending_reels": pending,
            "failed_reels": failed,
            "retryable_failed_reels": retryable_failed,
            "permanently_unanalyzable_reels": permanent_source_failed,
            "failure_breakdown": failure_breakdown,
            "error_breakdown": summarize_error_breakdown(db),
            "in_progress_reels": in_progress,
            "currently_processing_reel": qstate.get("current_reel_url"),
            "current_provider": active_pdata.get("name") or active_pid,
            "current_provider_id": active_pid,
            "current_model": active_pdata.get("model") or "gemini-3.8-flash",
            "processing_status": "running" if self.is_running() else qstate.get("status", "idle"),
            "pause_reason": qstate.get("pause_reason"),
            "progress_percentage": progress_pct,
            "last_successful_analysis": qstate.get("last_successful_at"),
            "most_recent_error": qstate.get("most_recent_error"),
            "notifications": notifications.get_notifications(limit=15),
        }

    def start(self, include_failed: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self.is_running():
                return {"started": False, "message": "Analysis queue is already running."}

            try:
                provider = get_provider_instance()
            except ProviderError as exc:
                storage.save_queue_state({
                    "status": "paused",
                    "pause_reason": str(exc),
                    "most_recent_error": str(exc),
                })
                notifications.add_notification(
                    "Provider Configuration Required",
                    str(exc),
                    level="error",
                    desktop=True,
                )
                return {"started": False, "message": str(exc)}

            eligible = self.get_eligible_urls(include_failed=include_failed)
            if not eligible:
                storage.save_queue_state({"status": "completed", "pause_reason": None, "current_reel_url": None})
                return {"started": False, "message": "All Reels have already completed full-video analysis."}

            self._stop_requested.clear()
            self._pause_requested.clear()

            storage.save_queue_state({
                "status": "running",
                "pause_reason": None,
                "most_recent_error": None,
            })
            notifications.add_notification(
                "Online Analysis Started",
                f"Starting online full-video analysis for {len(eligible)} pending Reel(s) using {provider.model}.",
                level="info",
                desktop=True,
            )

            self._worker_thread = threading.Thread(
                target=self._run_worker,
                args=(include_failed,),
                daemon=True,
                name="ReelVaultAnalysisWorker",
            )
            self._worker_thread.start()
            return {"started": True, "queued_count": len(eligible), "message": f"Queued {len(eligible)} Reel(s)."}

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if not self.is_running():
                storage.save_queue_state({"status": "paused", "pause_reason": "Paused by user."})
                return {"paused": True, "message": "Queue is paused."}

            self._pause_requested.set()
            storage.save_queue_state({"status": "paused", "pause_reason": "Paused by user."})
            notifications.add_notification(
                "Analysis Paused",
                "Queue paused by user. Current reel will checkpoint safely.",
                level="warning",
            )
            return {"paused": True, "message": "Pause requested. Stopping cleanly after current step."}

    def resume(self) -> Dict[str, Any]:
        return self.start(include_failed=False)

    def retry_failed(self) -> Dict[str, Any]:
        """
        Retries only RATE_LIMITED and SOURCE_ACCESS_FAILED (plus analysis_failed/unsupported_video_source)
        items that have not exceeded MAX_FETCH_RETRY_ATTEMPTS. Skips UNAVAILABLE and COOKIE_EXPIRED.
        """
        db = storage.load_metadata()
        retried = 0
        skipped_permanent = 0
        skipped_exhausted = 0
        for url, rec in db.items():
            if rec.get("analysis_status") == "completed":
                continue
            if is_permanent_source_failure(rec):
                skipped_permanent += 1
                continue
            status = rec.get("analysis_status")
            if status in RETRYABLE_FAILURE_STATUSES:
                if int(rec.get("fetch_retry_attempts") or 0) >= MAX_FETCH_RETRY_ATTEMPTS:
                    skipped_exhausted += 1
                    continue
                storage.upsert_reel(url, {
                    "analysis_status": "pending",
                    "analysis_error": None,
                    "next_retry_at": None,
                })
                retried += 1
        if retried == 0:
            msg = "No retryable failed Reels."
            if skipped_permanent > 0:
                msg += f" ({skipped_permanent} unavailable/expired-cookie Reel(s) skipped.)"
            if skipped_exhausted > 0:
                msg += f" ({skipped_exhausted} max-retry Reel(s) skipped.)"
            return {"started": False, "retried": 0, "message": msg}
        return self.start(include_failed=False)

    def reanalyze_reel(self, url: str) -> Dict[str, Any]:
        rec = storage.get_reel(url)
        if not rec:
            return {"ok": False, "message": "Reel not found."}
        if is_permanent_source_failure(rec):
            return {
                "ok": False,
                "message": "Re-analysis is disabled for this Reel because Instagram returned an empty/inaccessible media response.",
            }
        storage.upsert_reel(url, {
            "analysis_status": "pending",
            "analysis_error": None,
            "last_processed_stage": "queued_for_reanalysis",
        })
        if not self.is_running():
            self.start(include_failed=False)
        return {"ok": True, "message": f"Queued {url} for fresh online full-video analysis."}

    def reanalyze_all(self) -> Dict[str, Any]:
        if self.is_running():
            self.pause()
            if self._worker_thread:
                self._worker_thread.join(timeout=5)

        db = storage.load_metadata()
        queued = 0
        for url, rec in db.items():
            if is_permanent_source_failure(rec):
                continue
            db[url]["analysis_status"] = "pending"
            db[url]["analysis_error"] = None
            db[url]["last_processed_stage"] = "queued_for_reanalysis"
            queued += 1
        storage.save_metadata(db)

        notifications.add_notification(
            "Re-analyze All Queued",
            f"Reset {queued} Reel(s) to pending for online full-video re-analysis (inaccessible Reels skipped).",
            level="info",
        )
        return self.start(include_failed=False)

    def _interruptible_sleep(self, seconds: float) -> bool:
        """Sleeps for `seconds`, returning False early if pause/stop is requested."""
        if seconds <= 0:
            return True
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._pause_requested.is_set() or self._stop_requested.is_set():
                return False
            time.sleep(min(1.0, max(0.05, deadline - time.monotonic())))
        return True

    def _run_worker(self, include_failed: bool = False) -> None:
        logger.info("Online analysis worker thread started (batch_size=%d).", self.batch_size)
        self._consecutive_auth_or_rate_failures = 0
        processed_in_batch = 0
        try:
            while not self._stop_requested.is_set() and not self._pause_requested.is_set():
                eligible = self.get_eligible_urls(include_failed=include_failed)
                if not eligible:
                    storage.save_queue_state({
                        "status": "completed",
                        "current_reel_url": None,
                        "pause_reason": None,
                    })
                    notifications.add_notification(
                        "Analysis Complete",
                        "All eligible Reels have completed online full-video AI analysis!",
                        level="success",
                        desktop=True,
                    )
                    logger.info("All eligible Reels completed.")
                    break

                url = eligible[0]
                should_continue = self._process_single_reel(url)
                if not should_continue:
                    break

                if self._pause_requested.is_set() or self._stop_requested.is_set():
                    break

                processed_in_batch += 1
                if processed_in_batch >= self.batch_size:
                    processed_in_batch = 0
                    pause_min, pause_max = self.batch_pause_range
                    batch_pause = random.uniform(pause_min, pause_max) if pause_max > 0 else 0.0
                    if batch_pause > 0:
                        logger.info("Completed batch of %d reels. Pausing %.1fs before next batch.", self.batch_size, batch_pause)
                        if not self._interruptible_sleep(batch_pause):
                            break
                else:
                    d_min, d_max = self.delay_range
                    delay = random.uniform(d_min, d_max) if d_max > 0 else 0.0
                    if delay > 0 and not self._interruptible_sleep(delay):
                        break

        except Exception as exc:
            logger.exception("Unexpected worker error: %s", exc)
            storage.save_queue_state({
                "status": "paused",
                "current_reel_url": None,
                "most_recent_error": str(exc),
                "pause_reason": f"Worker error: {exc}",
            })
        finally:
            qstate = storage.load_queue_state()
            if qstate.get("status") == "running" and (self._pause_requested.is_set() or self._stop_requested.is_set()):
                storage.save_queue_state({"status": "paused", "current_reel_url": None})
            logger.info("Worker thread exiting.")

    def _process_single_reel(self, url: str) -> bool:
        """
        Processes one Reel via online-only streaming:
        pending -> streaming -> analyzing -> completed
        Never silently falls back to caption-only analysis if video access fails.
        """
        rec = storage.get_reel(url)
        if not rec or rec.get("analysis_status") == "completed":
            return True

        try:
            provider = get_provider_instance()
        except ProviderError as exc:
            self._handle_queue_pause_error(url, exc)
            return False

        now_iso = datetime.now(timezone.utc).isoformat()
        attempts = int(rec.get("analysis_attempts") or 0) + 1

        storage.save_queue_state({"current_reel_url": url})
        storage.upsert_reel(url, {
            "analysis_status": "streaming",
            "analysis_provider": provider.provider_id,
            "analysis_model": provider.model,
            "analysis_started_at": rec.get("analysis_started_at") or now_iso,
            "analysis_attempts": attempts,
            "analysis_error": None,
            "last_processed_stage": "streaming",
        })

        video_stream = None
        try:
            # Stage 1: Acquire online video stream in-memory (no local disk files, no Chrome cookies)
            video_stream = acquire_online_video_stream(url)

            if self._pause_requested.is_set():
                storage.upsert_reel(url, {
                    "analysis_status": "pending",
                    "last_processed_stage": "paused_after_stream",
                })
                return False

            # Stage 2: Full-video AI analysis via streaming upload
            storage.upsert_reel(url, {
                "analysis_status": "analyzing",
                "last_processed_stage": "analyzing",
            })

            analysis_result = self._analyze_with_retries(video_stream, rec, provider)

            # Stage 3: Save structured analysis atomically BEFORE marking completed
            completed_at = datetime.now(timezone.utc).isoformat()
            overview = analysis_result.get("video_overview", {})
            practical = analysis_result.get("practical_knowledge", {})
            classification = analysis_result.get("classification", {})
            tools = analysis_result.get("tools_and_technologies", {})

            takeaways = practical.get("key_takeaways") or []
            best_takeaway = takeaways[0] if takeaways else overview.get("core_concept") or rec.get("takeaway") or ""

            merged_tags = list(dict.fromkeys(
                (rec.get("tags") or [])
                + (classification.get("keywords") or [])
                + (tools.get("tool_names") or [])
            ))

            updates = {
                "video_analysis": analysis_result,
                "multimodal_summary": overview.get("detailed_summary") or rec.get("multimodal_summary") or "",
                "takeaway": best_takeaway or rec.get("takeaway") or "",
                "category": classification.get("main_category") or rec.get("category") or "Uncategorized",
                "subcategory": classification.get("subcategory") or rec.get("subcategory") or "General",
                "tags": merged_tags,
                "analysis_status": "completed",
                "analysis_provider": provider.provider_id,
                "analysis_model": provider.model,
                "analysis_completed_at": completed_at,
                "analysis_error": None,
                "error_type": None,
                "next_retry_at": None,
                "last_processed_stage": "completed",
            }
            storage.upsert_reel(url, updates)
            self._consecutive_auth_or_rate_failures = 0
            storage.save_queue_state({
                "last_successful_at": completed_at,
                "current_reel_url": None,
            })
            logger.info("Completed online full-video analysis for %s", url)
            return True

        except CookieExpiredError as exc:
            err_msg = str(exc)
            logger.warning("Cookie/session expired for %s: %s", url, err_msg)
            storage.upsert_reel(url, {
                "analysis_status": "COOKIE_EXPIRED",
                "error_type": "COOKIE_EXPIRED",
                "analysis_error": err_msg,
                "last_processed_stage": "COOKIE_EXPIRED",
            })
            storage.save_queue_state({"most_recent_error": err_msg, "current_reel_url": None})
            return self._record_circuit_breaker_failure("COOKIE_EXPIRED", url, err_msg)

        except RateLimitedError as exc:
            err_msg = str(exc)
            logger.warning("Rate limited for %s: %s", url, err_msg)
            self._record_retryable_fetch_failure(url, "RATE_LIMITED", err_msg, rec)
            storage.save_queue_state({"most_recent_error": err_msg, "current_reel_url": None})
            return self._record_circuit_breaker_failure("RATE_LIMITED", url, err_msg)

        except ReelUnavailableError as exc:
            err_msg = str(exc)
            self._consecutive_auth_or_rate_failures = 0
            logger.warning("Reel unavailable for %s: %s", url, err_msg)
            storage.upsert_reel(url, {
                "analysis_status": "UNAVAILABLE",
                "error_type": "UNAVAILABLE",
                "analysis_error": err_msg,
                "last_processed_stage": "UNAVAILABLE",
            })
            storage.save_queue_state({"most_recent_error": err_msg, "current_reel_url": None})
            notifications.add_notification("Reel Unavailable", f"{url}: {err_msg[:120]}", level="warning")
            return True

        except SourceAccessError as exc:
            err_msg = str(exc)
            self._consecutive_auth_or_rate_failures = 0
            logger.warning("Source access failed for %s: %s", url, err_msg)
            self._record_retryable_fetch_failure(url, "source_access_failed", err_msg, rec, error_type="SOURCE_ACCESS_FAILED")
            storage.save_queue_state({"most_recent_error": err_msg, "current_reel_url": None})
            notifications.add_notification("Source Access Failed", f"{url}: {err_msg[:120]}", level="warning")
            return True

        except UnsupportedVideoSourceError as exc:
            err_msg = str(exc)
            logger.warning("Unsupported video source for %s: %s", url, err_msg)
            storage.upsert_reel(url, {
                "analysis_status": "unsupported_video_source",
                "analysis_error": err_msg,
                "last_processed_stage": "unsupported_video_source",
            })
            storage.save_queue_state({"most_recent_error": err_msg, "current_reel_url": None})
            notifications.add_notification("Unsupported Video Source", f"{url}: {err_msg[:120]}", level="warning")
            return True

        except ProviderError as exc:
            if exc.kind in (
                ProviderErrorKind.QUOTA_EXHAUSTED,
                ProviderErrorKind.INVALID_API_KEY,
                ProviderErrorKind.BILLING_OR_ACCESS,
            ):
                self._handle_queue_pause_error(url, exc)
                return False
            elif exc.kind == ProviderErrorKind.UNSUPPORTED_CAPABILITY:
                err_msg = str(exc)
                storage.upsert_reel(url, {
                    "analysis_status": "unsupported_video_source",
                    "analysis_error": err_msg,
                    "last_processed_stage": "unsupported_video_source",
                })
                storage.save_queue_state({"most_recent_error": err_msg, "current_reel_url": None})
                notifications.add_notification("Unsupported Video Source", f"{url}: {err_msg[:120]}", level="error")
                return True
            else:
                err_msg = str(exc)
                storage.upsert_reel(url, {
                    "analysis_status": "analysis_failed",
                    "analysis_error": err_msg,
                    "last_processed_stage": "analysis_failed",
                })
                storage.save_queue_state({"most_recent_error": err_msg, "current_reel_url": None})
                notifications.add_notification("Analysis Failed", f"{url}: {err_msg[:120]}", level="error")
                return True

        except Exception as exc:
            err_msg = f"Unexpected analysis error: {exc}"
            logger.exception("Error processing %s", url)
            storage.upsert_reel(url, {
                "analysis_status": "analysis_failed",
                "analysis_error": err_msg,
                "last_processed_stage": "analysis_failed",
            })
            storage.save_queue_state({"most_recent_error": err_msg, "current_reel_url": None})
            return True

        finally:
            if video_stream is not None and getattr(video_stream, "buffer", None) is not None:
                try:
                    video_stream.buffer.close()
                except Exception:
                    pass

    def _analyze_with_retries(self, video_stream: Any, rec: Dict[str, Any], provider) -> Dict[str, Any]:
        """Retries temporary rate limits (exponential backoff) and transient errors."""
        transient_tries = 0
        rate_limit_tries = 0
        max_rate_limit_tries = 4

        while True:
            try:
                return analyze_video_with_provider(video_stream, rec, provider)
            except ProviderError as exc:
                if exc.kind == ProviderErrorKind.TEMPORARY_RATE_LIMIT:
                    rate_limit_tries += 1
                    if rate_limit_tries > max_rate_limit_tries:
                        raise
                    wait_sec = min(60.0, (exc.retry_after_seconds or 5.0) * (2 ** (rate_limit_tries - 1)))
                    logger.warning("Temporary rate limit for %s. Waiting %.1fs (attempt %d/%d)", rec["url"], wait_sec, rate_limit_tries, max_rate_limit_tries)
                    time.sleep(wait_sec)
                    continue

                if exc.kind == ProviderErrorKind.TRANSIENT_FAILURE:
                    transient_tries += 1
                    if transient_tries >= self.max_transient_retries:
                        raise
                    wait_sec = 3.0 * transient_tries
                    logger.warning("Transient provider error for %s. Retrying in %.1fs (%d/%d)", rec["url"], wait_sec, transient_tries, self.max_transient_retries)
                    time.sleep(wait_sec)
                    continue

                raise

    def _record_retryable_fetch_failure(
        self,
        url: str,
        status: str,
        err_msg: str,
        rec: Dict[str, Any],
        error_type: Optional[str] = None,
    ) -> None:
        """Records retry count and exponential backoff (5 min, 15 min, 45 min; max 3 attempts)."""
        fetch_attempts = int(rec.get("fetch_retry_attempts") or 0) + 1
        next_retry_iso = None
        if fetch_attempts < MAX_FETCH_RETRY_ATTEMPTS:
            idx = min(fetch_attempts - 1, len(BACKOFF_SCHEDULE_SECONDS) - 1)
            backoff_sec = BACKOFF_SCHEDULE_SECONDS[idx]
            next_retry_iso = (datetime.now(timezone.utc) + timedelta(seconds=backoff_sec)).isoformat()

        storage.upsert_reel(url, {
            "analysis_status": status,
            "error_type": error_type or status,
            "analysis_error": err_msg,
            "fetch_retry_attempts": fetch_attempts,
            "next_retry_at": next_retry_iso,
            "last_processed_stage": status,
        })

    def _record_circuit_breaker_failure(self, err_type: str, url: str, err_msg: str) -> bool:
        """
        Trips the circuit breaker after CIRCUIT_BREAKER_THRESHOLD (5) consecutive
        COOKIE_EXPIRED or RATE_LIMITED failures, pausing the job cleanly.
        """
        self._consecutive_auth_or_rate_failures += 1
        if self._consecutive_auth_or_rate_failures >= CIRCUIT_BREAKER_THRESHOLD:
            pause_msg = (
                f"Session expired, refresh cookies "
                f"({self._consecutive_auth_or_rate_failures} consecutive {err_type} failures)."
            )
            storage.save_queue_state({
                "status": "paused",
                "pause_reason": pause_msg,
                "current_reel_url": None,
                "most_recent_error": err_msg,
            })
            notifications.add_notification(
                "Session Expired — Refresh Cookies",
                pause_msg,
                level="error",
                desktop=True,
            )
            logger.error("Circuit breaker tripped at %s: %s", url, pause_msg)
            return False

        notifications.add_notification(err_type, f"{url}: {err_msg[:120]}", level="warning")
        return True

    def _handle_queue_pause_error(self, url: str, exc: ProviderError) -> None:
        """Marks unfinished reel as retry_required and pauses the entire queue."""
        err_msg = str(exc)
        storage.upsert_reel(url, {
            "analysis_status": "retry_required",
            "analysis_error": err_msg,
            "last_processed_stage": "paused_on_provider_error",
        })

        remaining = len(self.get_eligible_urls(include_failed=False))

        if exc.kind == ProviderErrorKind.QUOTA_EXHAUSTED:
            pause_msg = (
                "AI analysis paused – Provider quota exhausted.\n\n"
                "All completed Reel analyses have been saved.\n\n"
                f"You have {remaining} Reels remaining.\n\n"
                "Configure another valid provider or wait for quota availability, then resume processing."
            )
            notif_title = "Provider Quota Exhausted"
            notif_level = "quota_exhausted"
        elif exc.kind == ProviderErrorKind.INVALID_API_KEY:
            pause_msg = (
                "AI analysis paused – Invalid or missing API key.\n\n"
                f"You have {remaining} Reels remaining.\n\n"
                "Open Provider Settings to enter a valid API key, then resume processing."
            )
            notif_title = "Invalid Provider Credentials"
            notif_level = "error"
        else:
            pause_msg = (
                f"AI analysis paused – {err_msg}\n\n"
                f"You have {remaining} Reels remaining."
            )
            notif_title = "Provider Access Restricted"
            notif_level = "error"

        storage.save_queue_state({
            "status": "paused",
            "pause_reason": pause_msg,
            "current_reel_url": None,
            "most_recent_error": err_msg,
        })
        notifications.add_notification(notif_title, pause_msg, level=notif_level, desktop=True)
        logger.error("Queue paused: %s", err_msg)


queue_manager = AnalysisQueueManager()
