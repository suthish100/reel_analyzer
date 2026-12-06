"""
video_acquisition.py - Authenticated & Throttled Online Instagram Reel Acquisition

Resolves the direct online video stream URL via yt-dlp using Netscape cookies
converted from browser-export JSON (loaded via IG_COOKIES_PATH, never logged),
with matching browser User-Agent and built-in retry/sleep throttling.
Streams video bytes into an in-memory BytesIO buffer for AI analysis.
"""

import io
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

import yt_dlp

import cookies_helper

logger = logging.getLogger("reelvault.acquisition")

DEFAULT_MAX_STREAM_BYTES = 100 * 1024 * 1024  # 100 MB safety cap


class SourceAccessError(Exception):
    """Raised when the online Instagram Reel source cannot be accessed."""


class CookieExpiredError(SourceAccessError):
    """Raised when Instagram indicates cookies/session expired (login required / 401 / 403)."""


class RateLimitedError(SourceAccessError):
    """Raised when Instagram rate-limits requests (429 / wait a few minutes)."""


class ReelUnavailableError(SourceAccessError):
    """Raised when a Reel is deleted, private, or permanently unavailable."""


class UnsupportedVideoSourceError(Exception):
    """Raised when the resolved media is not a supported online video stream."""


@dataclass
class VideoStreamPayload:
    reel_url: str
    stream_url: str
    buffer: io.BytesIO
    mime_type: str = "video/mp4"
    size_bytes: int = 0


class _QuietLogger:
    def debug(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        pass

    def error(self, msg: str) -> None:
        pass


def classify_fetch_error_type(err_msg: str) -> str:
    """
    Classifies a fetch/download error message into one of four canonical types:
    - COOKIE_EXPIRED: login required / redirected to login / 401 / 403
    - RATE_LIMITED: 429 or "wait a few minutes"
    - UNAVAILABLE: reel deleted, private, or removed (do not retry)
    - SOURCE_ACCESS_FAILED: anything else (retry)
    """
    err = (err_msg or "").lower()

    if any(
        marker in err
        for marker in (
            "login required",
            "redirected to login",
            "login_required",
            "checkpoint_required",
            "challenge_required",
            "http error 401",
            "http 401",
            "http error 403",
            "http 403",
            "401:",
            "403:",
            "cookies are needed",
            "not granting access",
        )
    ):
        return "COOKIE_EXPIRED"

    if any(
        marker in err
        for marker in (
            "429",
            "wait a few minutes",
            "rate limit",
            "rate-limit",
            "too many requests",
        )
    ):
        return "RATE_LIMITED"

    if any(
        marker in err
        for marker in (
            "deleted",
            "private",
            "removed",
            "404",
            "not found",
            "isn't available to everyone",
            "can't be seen by certain audiences",
            "content isn't available",
            "post is unavailable",
        )
    ):
        return "UNAVAILABLE"

    return "SOURCE_ACCESS_FAILED"


def _raise_classified_source_error(message: str, exc: Optional[Exception] = None) -> None:
    err_type = classify_fetch_error_type(message)
    if err_type == "COOKIE_EXPIRED":
        raise CookieExpiredError(message) from exc
    if err_type == "RATE_LIMITED":
        raise RateLimitedError(message) from exc
    if err_type == "UNAVAILABLE":
        raise ReelUnavailableError(message) from exc
    raise SourceAccessError(message) from exc


def acquire_online_video_stream(
    url: str,
    max_bytes: int = DEFAULT_MAX_STREAM_BYTES,
    timeout: int = 30,
) -> VideoStreamPayload:
    """
    Resolves an Instagram Reel URL using yt-dlp (with Netscape cookiefile if configured
    and matching browser User-Agent) and streams video bytes into an in-memory BytesIO buffer.
    """
    user_agent = cookies_helper.get_browser_user_agent()
    ydl_opts = {
        "format": "mp4/best",
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "logger": _QuietLogger(),
        "socket_timeout": timeout,
        "retries": 3,
        "extractor_retries": 3,
        "sleep_interval": 5,
        "max_sleep_interval": 15,
        "http_headers": {
            "User-Agent": user_agent,
            "Accept-Language": "en-US,en;q=0.9",
        },
    }

    cookiefile = cookies_helper.resolve_netscape_cookiefile()
    if cookiefile:
        ydl_opts["cookiefile"] = cookiefile

    try:
        logger.info("Resolving online stream URL for %s (cookies=%s)", url, "enabled" if cookiefile else "none")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        _raise_classified_source_error(f"Could not access online Reel source: {exc}", exc)

    if not info:
        _raise_classified_source_error("Empty metadata response from Instagram Reel source.")

    stream_url = info.get("url")
    if not stream_url:
        req_formats = info.get("requested_formats") or []
        for fmt in req_formats:
            if fmt.get("url") and fmt.get("vcodec", "none") != "none":
                stream_url = fmt["url"]
                break

    if not stream_url:
        raise UnsupportedVideoSourceError(
            "No streamable video URL found for this Reel (may be image-only or unsupported format)."
        )

    ext = (info.get("ext") or "mp4").lower()
    if ext not in ("mp4", "mov", "webm", "m4v"):
        raise UnsupportedVideoSourceError(f"Unsupported online video format: .{ext}")

    mime_type = "video/mp4" if ext in ("mp4", "m4v") else f"video/{ext}"
    headers = dict(info.get("http_headers") or {})
    headers.setdefault("User-Agent", user_agent)

    req = urllib.request.Request(stream_url, headers=headers)
    buf = io.BytesIO()
    total_read = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > max_bytes:
                    raise UnsupportedVideoSourceError(
                        f"Online video stream exceeds maximum in-memory limit ({max_bytes // (1024 * 1024)} MB)."
                    )
                buf.write(chunk)
    except UnsupportedVideoSourceError:
        raise
    except urllib.error.HTTPError as exc:
        _raise_classified_source_error(f"HTTP {exc.code} while streaming online video: {exc.reason}", exc)
    except Exception as exc:
        _raise_classified_source_error(f"Failed while streaming online video: {exc}", exc)

    if total_read == 0:
        _raise_classified_source_error("Online video stream returned 0 bytes.")

    buf.seek(0)
    logger.info("Streamed %d bytes in memory for %s", total_read, url)
    return VideoStreamPayload(
        reel_url=url,
        stream_url=stream_url,
        buffer=buf,
        mime_type=mime_type,
        size_bytes=total_read,
    )
