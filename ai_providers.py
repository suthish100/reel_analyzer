"""
ai_providers.py - Provider-Independent Online Video AI Integration & Quota Handling

Supports Google Gemini multimodal video understanding via in-memory streaming
upload (io.BytesIO, zero disk files) and extensible provider adapters.
Verifies URL/streaming capabilities explicitly and centralizes quota/error handling.
"""

import base64
import json
import logging
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, Optional

import storage
from video_acquisition import VideoStreamPayload

logger = logging.getLogger("reelvault.providers")


class ProviderErrorKind(str, Enum):
    TEMPORARY_RATE_LIMIT = "temporary_rate_limit"
    QUOTA_EXHAUSTED = "quota_exhausted"
    INVALID_API_KEY = "invalid_api_key"
    BILLING_OR_ACCESS = "billing_or_access"
    TRANSIENT_FAILURE = "transient_failure"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"


class ProviderError(Exception):
    """Structured exception for all AI provider failures."""
    def __init__(
        self,
        message: str,
        kind: ProviderErrorKind,
        retry_after_seconds: Optional[float] = None,
        provider_id: Optional[str] = None,
    ):
        super().__init__(message)
        self.kind = kind
        self.retry_after_seconds = retry_after_seconds
        self.provider_id = provider_id


class ProviderErrorClassifier:
    """
    Centralized classifier for provider errors.
    Distinguishes temporary rate limits (HTTP 429 with short retry) from
    daily/project quota exhaustion, invalid credentials, and billing blocks.
    """

    @staticmethod
    def classify(exc: Exception, provider_id: str = "") -> ProviderError:
        msg = str(exc)
        lower = msg.lower()

        retry_after = None
        m = re.search(r"retry[-_\s]*(?:in|after)[:\s]*(\d+(?:\.\d+)?)\s*s", lower)
        if m:
            retry_after = float(m.group(1))

        if any(k in lower for k in (
            "api_key_invalid", "invalid api key", "invalid_api_key",
            "unauthorized", "401", "authentication failed", "incorrect api key"
        )):
            return ProviderError(
                "Invalid or expired API key. Please update your provider credentials.",
                ProviderErrorKind.INVALID_API_KEY,
                provider_id=provider_id,
            )

        if any(k in lower for k in (
            "billing", "payment required", "402", "permission_denied",
            "403", "forbidden", "account suspended", "not enabled for billing",
            "region", "country", "access restricted"
        )):
            return ProviderError(
                f"Provider billing or access restriction: {msg[:200]}",
                ProviderErrorKind.BILLING_OR_ACCESS,
                provider_id=provider_id,
            )

        is_429 = "429" in lower or "resource_exhausted" in lower or "too many requests" in lower
        is_daily_quota = any(k in lower for k in (
            "quota exceeded", "daily limit", "exceeded your current quota",
            "insufficient_quota", "quota_exhausted", "free_tier", "limit: 0",
            "per day", "rpd", "monthly limit"
        ))

        if is_daily_quota:
            return ProviderError(
                f"Provider daily/project quota exhausted: {msg[:200]}",
                ProviderErrorKind.QUOTA_EXHAUSTED,
                provider_id=provider_id,
            )

        if is_429 or "rate limit" in lower or "rate_limit" in lower or "rpm" in lower or "tpm" in lower:
            return ProviderError(
                f"Temporary rate limit hit: {msg[:200]}",
                ProviderErrorKind.TEMPORARY_RATE_LIMIT,
                retry_after_seconds=retry_after or 10.0,
                provider_id=provider_id,
            )

        return ProviderError(
            f"Temporary provider error: {msg[:200]}",
            ProviderErrorKind.TRANSIENT_FAILURE,
            retry_after_seconds=5.0,
            provider_id=provider_id,
        )


class BaseVideoAIProvider(ABC):
    """Abstract adapter interface for online video-capable AI providers."""

    supports_direct_instagram_url: bool = False

    def __init__(self, provider_id: str, model: str, api_key: Optional[str]):
        self.provider_id = provider_id
        self.model = model
        self._api_key = api_key

    @abstractmethod
    def test_connection(self) -> Dict[str, Any]:
        """Tests provider connectivity and credentials."""

    @abstractmethod
    def analyze_video(self, video_stream: VideoStreamPayload, prompt: str) -> str:
        """Uploads/streams the in-memory video payload and returns raw JSON analysis."""

    @abstractmethod
    def generate_text(self, prompt: str) -> str:
        """Generates a text response for chat/research queries."""


class GeminiVideoProvider(BaseVideoAIProvider):
    """
    Google Gemini multimodal video analysis adapter.
    Note: Gemini Part.from_uri only supports YouTube/GCS/Gemini File API URIs,
    NOT direct Instagram Reel URLs (supports_direct_instagram_url = False).
    Therefore, it streams the online video via io.BytesIO directly to Gemini Files API
    without saving video files to disk.
    """

    supports_direct_instagram_url: bool = False

    def _get_client(self):
        if not self._api_key:
            raise ProviderError(
                "Missing API key for Google Gemini.",
                ProviderErrorKind.INVALID_API_KEY,
                provider_id=self.provider_id,
            )
        from google import genai
        return genai.Client(api_key=self._api_key)

    def test_connection(self) -> Dict[str, Any]:
        try:
            client = self._get_client()
            resp = client.models.generate_content(
                model=self.model,
                contents="Reply with OK.",
            )
            return {
                "ok": True,
                "provider": self.provider_id,
                "model": self.model,
                "message": f"Connected successfully ({resp.text.strip()[:30]})",
            }
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderErrorClassifier.classify(exc, self.provider_id) from exc

    def analyze_video(self, video_stream: VideoStreamPayload, prompt: str) -> str:
        client = self._get_client()
        uploaded = None
        try:
            from google.genai import types
            video_stream.buffer.seek(0)
            logger.info(
                "Streaming %d bytes in-memory to Gemini Files API (%s)",
                video_stream.size_bytes,
                self.model,
            )
            uploaded = client.files.upload(
                file=video_stream.buffer,
                config=types.UploadFileConfig(mime_type=video_stream.mime_type),
            )

            max_wait_seconds = 180
            waited = 0
            while getattr(uploaded.state, "name", "") == "PROCESSING":
                if waited >= max_wait_seconds:
                    raise ProviderError(
                        "Timed out waiting for Gemini video stream processing.",
                        ProviderErrorKind.TRANSIENT_FAILURE,
                        provider_id=self.provider_id,
                    )
                time.sleep(2)
                waited += 2
                uploaded = client.files.get(name=uploaded.name)

            if getattr(uploaded.state, "name", "") == "FAILED":
                raise ProviderError(
                    "Gemini video stream processing failed on server.",
                    ProviderErrorKind.TRANSIENT_FAILURE,
                    provider_id=self.provider_id,
                )

            response = client.models.generate_content(
                model=self.model,
                contents=[uploaded, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            return (response.text or "").strip()

        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderErrorClassifier.classify(exc, self.provider_id) from exc
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass

    def generate_text(self, prompt: str) -> str:
        try:
            client = self._get_client()
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
            return (response.text or "").strip()
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderErrorClassifier.classify(exc, self.provider_id) from exc


class OpenAICompatibleVideoProvider(BaseVideoAIProvider):
    """
    Adapter for OpenAI-compatible endpoints that explicitly support video input.
    Validates supports_video capability rather than assuming all endpoints support video.
    """

    supports_direct_instagram_url: bool = False

    def __init__(
        self,
        provider_id: str,
        model: str,
        api_key: Optional[str],
        base_url: Optional[str] = None,
        supports_video: bool = False,
    ):
        super().__init__(provider_id, model, api_key)
        self.base_url = base_url or "https://api.openai.com/v1"
        self.supports_video = supports_video

    def test_connection(self) -> Dict[str, Any]:
        if not self._api_key:
            raise ProviderError(
                f"Missing API key for {self.provider_id}.",
                ProviderErrorKind.INVALID_API_KEY,
                provider_id=self.provider_id,
            )
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {self._api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return {
                    "ok": resp.status == 200,
                    "provider": self.provider_id,
                    "model": self.model,
                    "message": "Endpoint reachable and key accepted.",
                }
        except urllib.error.HTTPError as exc:
            raise ProviderErrorClassifier.classify(
                Exception(f"HTTP {exc.code}: {exc.reason}"), self.provider_id
            ) from exc
        except Exception as exc:
            raise ProviderErrorClassifier.classify(exc, self.provider_id) from exc

    def analyze_video(self, video_stream: VideoStreamPayload, prompt: str) -> str:
        if not self.supports_video:
            raise ProviderError(
                f"Provider '{self.provider_id}' does not support video stream input.",
                ProviderErrorKind.UNSUPPORTED_CAPABILITY,
                provider_id=self.provider_id,
            )
        if not self._api_key:
            raise ProviderError(
                f"Missing API key for {self.provider_id}.",
                ProviderErrorKind.INVALID_API_KEY,
                provider_id=self.provider_id,
            )

        video_stream.buffer.seek(0)
        b64_video = base64.b64encode(video_stream.buffer.read()).decode("ascii")

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "video_url", "video_url": {"url": f"data:{video_stream.mime_type};base64,{b64_video}"}},
                    ],
                }
            ],
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise ProviderErrorClassifier.classify(
                Exception(f"HTTP {exc.code}: {err_body}"), self.provider_id
            ) from exc
        except Exception as exc:
            raise ProviderErrorClassifier.classify(exc, self.provider_id) from exc

    def generate_text(self, prompt: str) -> str:
        if not self._api_key:
            raise ProviderError(
                f"Missing API key for {self.provider_id}.",
                ProviderErrorKind.INVALID_API_KEY,
                provider_id=self.provider_id,
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise ProviderErrorClassifier.classify(
                Exception(f"HTTP {exc.code}: {err_body}"), self.provider_id
            ) from exc
        except Exception as exc:
            raise ProviderErrorClassifier.classify(exc, self.provider_id) from exc


def get_provider_instance(provider_id: Optional[str] = None) -> BaseVideoAIProvider:
    """Factory that constructs the configured active (or specified) provider adapter."""
    cfg = storage.load_providers_config()
    pid = provider_id or cfg.get("active_provider") or "gemini"
    providers = cfg.get("providers", {})

    if pid not in providers:
        raise ProviderError(
            f"Provider '{pid}' is not configured.",
            ProviderErrorKind.INVALID_API_KEY,
            provider_id=pid,
        )

    pdata = providers[pid]
    if not pdata.get("enabled", True):
        raise ProviderError(
            f"Provider '{pid}' is disabled.",
            ProviderErrorKind.BILLING_OR_ACCESS,
            provider_id=pid,
        )

    api_key = storage.get_provider_api_key(pid)
    ptype = pdata.get("type", "gemini").lower()
    model = pdata.get("model") or "gemini-3.8-flash"

    if ptype == "gemini":
        return GeminiVideoProvider(pid, model, api_key)
    elif ptype == "openai_compatible":
        return OpenAICompatibleVideoProvider(
            pid,
            model,
            api_key,
            base_url=pdata.get("base_url"),
            supports_video=bool(pdata.get("supports_video", False)),
        )
    else:
        raise ProviderError(
            f"Unknown provider type '{ptype}'.",
            ProviderErrorKind.UNSUPPORTED_CAPABILITY,
            provider_id=pid,
        )
