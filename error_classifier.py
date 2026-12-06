"""
error_classifier.py - Structured Error Categorization for Failed Reel Analyses

Classifies failed Reel records into the four canonical fetch statuses:
  - COOKIE_EXPIRED: login required / redirected to login / 401 / 403 (do not auto-retry)
  - RATE_LIMITED: 429 or "wait a few minutes" (retry with backoff)
  - UNAVAILABLE: reel deleted, private, or removed (do not retry)
  - SOURCE_ACCESS_FAILED: anything else (retry with backoff)

Also retains granular sub-categories for diagnostics in the UI.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional

FAILURE_STATUSES = {
    "failed",
    "source_access_failed",
    "SOURCE_ACCESS_FAILED",
    "cookie_expired",
    "COOKIE_EXPIRED",
    "rate_limited",
    "RATE_LIMITED",
    "unavailable",
    "UNAVAILABLE",
    "unsupported_video_source",
    "analysis_failed",
}

ERROR_CATEGORIES: Dict[str, Dict[str, Any]] = {
    "cookie_expired": {
        "error_type": "COOKIE_EXPIRED",
        "label": "Cookie / Session Expired",
        "description": "Instagram requested login or returned 401/403. Refresh cookies.",
        "retryable": False,
    },
    "rate_limited": {
        "error_type": "RATE_LIMITED",
        "label": "Instagram Rate Limit",
        "description": "Instagram rate-limited requests (HTTP 429 / wait a few minutes).",
        "retryable": True,
    },
    "unavailable": {
        "error_type": "UNAVAILABLE",
        "label": "Unavailable / Private / Deleted",
        "description": "Reel was deleted, private, removed, or audience-restricted.",
        "retryable": False,
    },
    "network_dns_failure": {
        "error_type": "SOURCE_ACCESS_FAILED",
        "label": "Network / DNS Resolution Failure",
        "description": "Could not resolve www.instagram.com (offline or DNS drop).",
        "retryable": True,
    },
    "network_timeout": {
        "error_type": "SOURCE_ACCESS_FAILED",
        "label": "Network Timeout",
        "description": "HTTP connection or video stream read timed out.",
        "retryable": True,
    },
    "connection_reset": {
        "error_type": "SOURCE_ACCESS_FAILED",
        "label": "Connection Reset / Aborted",
        "description": "Remote host forcibly closed or aborted the connection.",
        "retryable": True,
    },
    "login_wall_empty_response": {
        "error_type": "SOURCE_ACCESS_FAILED",
        "label": "Empty Media Response",
        "description": "Instagram returned an empty media response (retry with cookies).",
        "retryable": True,
    },
    "unsupported_video": {
        "error_type": "SOURCE_ACCESS_FAILED",
        "label": "Unsupported Video Format",
        "description": "Source is not a supported direct video stream.",
        "retryable": True,
    },
    "ai_provider_error": {
        "error_type": "SOURCE_ACCESS_FAILED",
        "label": "AI Provider / Analysis Error",
        "description": "AI model, quota, or JSON parsing failed after video download.",
        "retryable": True,
    },
    "other_error": {
        "error_type": "SOURCE_ACCESS_FAILED",
        "label": "Source Access Failed",
        "description": "Transient source acquisition error (retryable).",
        "retryable": True,
    },
}


def classify_error_category(status: Optional[str], error_msg: Optional[str]) -> str:
    """Maps an analysis_status and analysis_error string to a granular category ID."""
    st = (status or "").strip().lower()
    err = (error_msg or "").strip().lower()

    if st == "cookie_expired" or any(
        m in err
        for m in (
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
        return "cookie_expired"

    if st == "rate_limited" or any(
        m in err for m in ("429", "rate-limit", "rate limit", "wait a few minutes", "too many requests")
    ):
        return "rate_limited"

    if st == "unavailable" or any(
        m in err
        for m in (
            "deleted",
            "private",
            "removed",
            "404",
            "not found",
            "can't be seen by certain audiences",
            "isn't available to everyone",
            "content isn't available",
            "post is unavailable",
        )
    ):
        return "unavailable"

    if st == "unsupported_video_source" or "requested format is not available" in err:
        return "unsupported_video"

    if "failed to resolve" in err or "getaddrinfo failed" in err or "nameresolutionerror" in err:
        return "network_dns_failure"

    if "timed out" in err or "readtimeout" in err or "connecttimeout" in err:
        return "network_timeout"

    if "connectionreseterror" in err or "connection aborted" in err or "remotedisconnected" in err or "10054" in err:
        return "connection_reset"

    if "empty media response" in err:
        return "login_wall_empty_response"

    if st == "analysis_failed":
        return "ai_provider_error"

    return "other_error"


def classify_reel_error(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Returns structured error metadata for a failed reel record, or None if not failed."""
    st = rec.get("analysis_status") or "pending"
    if st not in FAILURE_STATUSES:
        return None
    cat_id = classify_error_category(st, rec.get("analysis_error"))
    meta = ERROR_CATEGORIES[cat_id]
    return {
        "category": cat_id,
        "error_type": meta["error_type"],
        "label": meta["label"],
        "description": meta["description"],
        "retryable": meta["retryable"],
    }


def summarize_error_breakdown(db: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregates all failed reels in metadata.json by error category and canonical error_type.
    """
    counts: Dict[str, int] = defaultdict(int)
    type_counts: Dict[str, int] = defaultdict(int)
    samples: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    total_failed = 0
    retryable_count = 0
    non_retryable_count = 0

    for url, rec in db.items():
        info = classify_reel_error(rec)
        if not info:
            continue
        total_failed += 1
        cat_id = info["category"]
        err_type = info["error_type"]
        counts[cat_id] += 1
        type_counts[err_type] += 1
        if info["retryable"]:
            retryable_count += 1
        else:
            non_retryable_count += 1
        if len(samples[cat_id]) < 5:
            samples[cat_id].append({
                "url": url,
                "shortcode": rec.get("shortcode") or "",
                "uploader": rec.get("uploader") or "Unknown",
                "error": (rec.get("analysis_error") or "")[:220],
            })

    categories = []
    for cat_id, count in sorted(counts.items(), key=lambda x: -x[1]):
        meta = ERROR_CATEGORIES[cat_id]
        categories.append({
            "category": cat_id,
            "error_type": meta["error_type"],
            "label": meta["label"],
            "description": meta["description"],
            "retryable": meta["retryable"],
            "count": count,
            "percentage": round((count / total_failed) * 100, 1) if total_failed else 0.0,
            "samples": samples[cat_id],
        })

    return {
        "total_failed": total_failed,
        "retryable_count": retryable_count,
        "non_retryable_count": non_retryable_count,
        "by_error_type": dict(type_counts),
        "categories": categories,
    }
