#!/usr/bin/env python3
"""
fetch_metadata.py - Instagram Reel Metadata Extractor

Parses Reel URLs from Meta's exported `saved_posts.json`, fetches only their JSON
metadata (caption, uploader, description/accessibility text) via yt-dlp without
downloading videos, enforces a 4-second random delay between requests, saves progress
incrementally to `metadata.json` (resuming seamlessly if interrupted), and flags
any entry with fewer than 5 words of meaningful text for subsequent multimodal analysis.
"""

import argparse
import json
import logging
import os
import random
import re
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import yt_dlp
except ImportError:
    print("Error: yt-dlp is not installed. Run: pip install yt-dlp", file=sys.stderr)
    sys.exit(1)


# --- CONFIGURATION DEFAULTS ---
DEFAULT_INPUT_FILE = "saved_posts.json"
DEFAULT_OUTPUT_FILE = "metadata.json"
DEFAULT_DELAY = 4.0        # 4-second base delay between requests
DEFAULT_JITTER = 0.8       # +/- 0.8s random variance (3.2s to 4.8s)
DEFAULT_MIN_WORDS = 5      # Fewer than 5 meaningful words triggers multimodal flag
DEFAULT_BROWSER = "chrome" # Browser session for cookies to prevent Instagram rate-limiting/login walls


# --- SILENT LOGGER FOR YT-DLP ---
class YtDlpQuietLogger:
    """Custom logger to keep yt-dlp silent while capturing errors cleanly."""
    def debug(self, msg: str) -> None:
        pass

    def info(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        pass

    def error(self, msg: str) -> None:
        pass


# --- MEANINGFUL TEXT ANALYZER ---
def extract_meaningful_words(text: Optional[str]) -> List[str]:
    """
    Cleans raw text and extracts meaningful, substantive words.
    Filters out:
      - URLs (http://, https://, www.)
      - User mentions (@username)
      - Hashtags (#hashtag)
      - Email addresses
      - Standalone symbols, emojis, and pure numeric tokens
    Returns a list of substantive words containing alphabetic/unicode letters (len >= 2).
    """
    if not text or not isinstance(text, str):
        return []

    # 1. Strip URLs
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # 2. Strip user mentions (@username)
    cleaned = re.sub(r"@[\w.-]+", " ", cleaned)
    # 3. Strip hashtags (#tag)
    cleaned = re.sub(r"#[\w.-]+", " ", cleaned)
    # 4. Strip email addresses
    cleaned = re.sub(r"\S+@\S+", " ", cleaned)

    # 5. Extract words containing at least one unicode letter and minimum length 2
    raw_tokens = re.findall(r"\b[\w'-]+\b", cleaned, re.UNICODE)
    meaningful = [
        tok.strip("'-")
        for tok in raw_tokens
        if any(char.isalpha() for char in tok) and len(tok.strip("'-")) >= 2
    ]
    return meaningful


def evaluate_meaningful_text(
    caption: str = "",
    title: str = "",
    accessibility_text: str = "",
    description: str = "",
    min_words: int = DEFAULT_MIN_WORDS,
) -> Dict[str, Any]:
    """
    Evaluates combined text sources (caption, accessibility text, description, title)
    to determine whether there is sufficient descriptive text or if a multimodal
    video pass is required.
    """
    text_parts = []
    for part in (caption, accessibility_text, description, title):
        if part and part.strip() and part not in text_parts:
            text_parts.append(part.strip())

    combined_text = "\n".join(text_parts).strip()
    words = extract_meaningful_words(combined_text)
    word_count = len(words)

    flagged = word_count < min_words
    if word_count == 0:
        reason = "Empty or noise-only text (0 meaningful words)"
    elif flagged:
        reason = f"Sparse text: only {word_count} meaningful word(s) (threshold is {min_words})"
    else:
        reason = f"Sufficient text: {word_count} meaningful word(s)"

    return {
        "combined_text": combined_text,
        "meaningful_word_count": word_count,
        "meaningful_sample": words[:15],
        "flagged_multimodal": flagged,
        "multimodal_reason": reason,
    }


# --- URL PARSING AND CANONICALIZATION ---
def canonicalize_instagram_url(url: str) -> Tuple[str, Optional[str], bool]:
    """
    Normalizes an Instagram URL:
    - Strips query parameters (?igsh=..., etc.) and hash fragments
    - Formats standard URL: https://www.instagram.com/reel/<shortcode>/
    - Detects whether the item is a Reel (/reel/ or /reels/)
    Returns: (canonical_url, shortcode, is_reel)
    """
    if not url:
        return "", None, False

    parsed = urllib.parse.urlparse(url.strip())
    path = parsed.path.rstrip("/")

    # Match /reel/<shortcode>, /reels/<shortcode>, or /p/<shortcode>
    reel_match = re.search(r"/(?:reel|reels)/([A-Za-z0-9_-]+)", path, re.IGNORECASE)
    post_match = re.search(r"/p/([A-Za-z0-9_-]+)", path, re.IGNORECASE)

    if reel_match:
        shortcode = reel_match.group(1)
        canonical = f"https://www.instagram.com/reel/{shortcode}/"
        return canonical, shortcode, True
    elif post_match:
        shortcode = post_match.group(1)
        canonical = f"https://www.instagram.com/p/{shortcode}/"
        return canonical, shortcode, False
    else:
        cleaned_path = path if path else "/"
        canonical = f"https://www.instagram.com{cleaned_path}/"
        is_reel = "/reel" in cleaned_path.lower()
        return canonical, None, is_reel


def parse_saved_posts(
    json_path: Path, include_posts: bool = False
) -> List[Dict[str, Any]]:
    """
    Parses Reel URLs from Meta's exported `saved_posts.json`.
    Supports both Meta's 2026 export format (label_values schema)
    and legacy export formats (string_map_data schema).
    """
    if not json_path.exists():
        raise FileNotFoundError(f"Input file not found: {json_path}")

    content = json_path.read_text(encoding="utf-8")
    data = json.loads(content)

    raw_items = []
    if isinstance(data, dict):
        if "saved_saved_media" in data and isinstance(data["saved_saved_media"], list):
            raw_items = data["saved_saved_media"]
        elif "saved_media" in data and isinstance(data["saved_media"], list):
            raw_items = data["saved_media"]
        elif "saved_posts" in data and isinstance(data["saved_posts"], list):
            raw_items = data["saved_posts"]
        elif "items" in data and isinstance(data["items"], list):
            raw_items = data["items"]
        else:
            for val in data.values():
                if isinstance(val, list) and val and isinstance(val[0], dict):
                    raw_items = val
                    break
    elif isinstance(data, list):
        raw_items = data

    seen_urls: Set[str] = set()
    parsed_entries: List[Dict[str, Any]] = []

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue

        href = ""
        timestamp = entry.get("timestamp") or 0
        caption = ""
        creator = entry.get("title", "")
        hashtags = []

        # --- Check 2026 Meta Export Format (label_values) ---
        label_values = entry.get("label_values")
        if isinstance(label_values, list):
            for lv in label_values:
                if not isinstance(lv, dict):
                    continue
                label = lv.get("label", "")
                title = lv.get("title", "")
                if label == "URL":
                    href = lv.get("value") or lv.get("href") or ""
                elif label == "Caption":
                    caption = lv.get("value") or ""
                elif title == "Owner":
                    # Extract Username
                    for d1 in lv.get("dict", []):
                        if isinstance(d1, dict):
                            for d2 in d1.get("dict", []):
                                if isinstance(d2, dict) and d2.get("label") == "Username":
                                    creator = d2.get("value", "")
                elif title == "Hashtags":
                    for d1 in lv.get("dict", []):
                        if isinstance(d1, dict):
                            for d2 in d1.get("dict", []):
                                if isinstance(d2, dict) and d2.get("label") == "Name":
                                    val = d2.get("value", "")
                                    if val:
                                        hashtags.append(val)

        # --- Fallback to Legacy string_map_data Format ---
        if not href:
            smap = entry.get("string_map_data", {})
            if isinstance(smap, dict):
                if "Saved on" in smap and isinstance(smap["Saved on"], dict):
                    href = smap["Saved on"].get("href", "")
                    timestamp = smap["Saved on"].get("timestamp", timestamp)
                else:
                    for val in smap.values():
                        if isinstance(val, dict) and "href" in val:
                            href = val.get("href", "")
                            timestamp = val.get("timestamp", timestamp)
                            break

        # Fallback direct fields
        if not href:
            href = entry.get("href") or entry.get("url") or ""

        if not href:
            continue

        # Clean title / creator name (fixing Latin-1 mojibake if present)
        if isinstance(creator, str) and creator:
            try:
                creator = creator.encode("latin1").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass

        if isinstance(caption, str) and caption:
            try:
                caption = caption.encode("latin1").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass

        canonical_url, shortcode, is_reel = canonicalize_instagram_url(href)

        # Filter for Reel URLs unless include_posts is set
        if not is_reel and not include_posts:
            continue

        if canonical_url in seen_urls:
            continue
        seen_urls.add(canonical_url)

        saved_date = ""
        if timestamp:
            try:
                saved_date = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                saved_date = str(timestamp)

        parsed_entries.append({
            "url": canonical_url,
            "shortcode": shortcode,
            "original_creator": creator or "unknown",
            "saved_date": saved_date,
            "timestamp": timestamp,
            "initial_caption": caption,
            "initial_hashtags": hashtags,
        })

    return parsed_entries


# --- INCREMENTAL METADATA STORAGE ---
def load_existing_metadata(path: Path) -> Dict[str, Dict[str, Any]]:
    """Loads existing metadata.json if present; supports dict or list formats."""
    if not path.exists():
        return {}

    try:
        content = path.read_text(encoding="utf-8")
        if not content.strip():
            return {}
        data = json.loads(content)
        if isinstance(data, dict):
            return data
        elif isinstance(data, list):
            return {item["url"]: item for item in data if isinstance(item, dict) and "url" in item}
    except Exception as e:
        print(f"Warning: Could not read existing {path} ({e}). Starting fresh.", file=sys.stderr)
        return {}
    return {}


def save_metadata_atomically(path: Path, data: Dict[str, Dict[str, Any]]) -> None:
    """Writes metadata atomically via a temporary file to prevent corruption on interruption."""
    temp_path = path.with_suffix(".tmp")
    serialized = json.dumps(data, indent=2, ensure_ascii=False)
    temp_path.write_text(serialized, encoding="utf-8")
    temp_path.replace(path)


# --- YT-DLP METADATA EXTRACTION ---
def create_ydl_options(
    browser: Optional[str] = None,
    cookie_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Configures yt-dlp options strictly for JSON metadata fetching (no video download)."""
    opts: Dict[str, Any] = {
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "extract_flat": False,
        "logger": YtDlpQuietLogger(),
        "socket_timeout": 20,
    }

    if cookie_file and Path(cookie_file).exists():
        opts["cookiefile"] = str(cookie_file)
    elif browser:
        opts["cookiesfrombrowser"] = (browser,)

    return opts


def fetch_reel_metadata(
    url: str,
    ydl_opts: Dict[str, Any],
    min_words: int = DEFAULT_MIN_WORDS,
) -> Dict[str, Any]:
    """
    Fetches only JSON metadata for an Instagram Reel via yt-dlp.
    Extracts caption, uploader, description, and accessibility text.
    Flags entries with fewer than min_words of meaningful text.
    """
    fetched_at = datetime.now(timezone.utc).isoformat()

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        if not info:
            return {
                "status": "error",
                "error": "No metadata returned by yt-dlp",
                "fetched_at": fetched_at,
            }

        # 1. Caption & description extraction
        # In yt-dlp's Instagram extractor:
        # - 'description' is the full caption
        # - 'title' is often the first line or same as description
        caption = info.get("description") or ""
        title = info.get("title") or ""
        description = info.get("description") or ""

        # 2. Uploader information
        uploader = (
            info.get("uploader")
            or info.get("channel")
            or info.get("uploader_id")
            or ""
        )
        uploader_id = info.get("uploader_id") or ""
        uploader_url = info.get("uploader_url") or ""

        # 3. Accessibility / Alt text
        # Instagram's automated image/video description or alt text
        accessibility_text = (
            info.get("accessibility_caption")
            or info.get("alt_title")
            or info.get("accessibility_text")
            or ""
        )

        # 4. Supplemental metadata
        duration = info.get("duration") or 0
        upload_date = info.get("upload_date") or ""
        timestamp = info.get("timestamp") or 0
        view_count = info.get("view_count")
        like_count = info.get("like_count")
        comment_count = info.get("comment_count")
        tags = info.get("tags") or []
        thumbnail = info.get("thumbnail") or ""

        # 5. Meaningful text analysis (< 5 words triggers multimodal flag)
        text_eval = evaluate_meaningful_text(
            caption=caption,
            title=title,
            accessibility_text=accessibility_text,
            description=description,
            min_words=min_words,
        )

        return {
            "status": "success",
            "uploader": uploader,
            "uploader_id": uploader_id,
            "uploader_url": uploader_url,
            "caption": caption,
            "description": description,
            "title": title,
            "accessibility_text": accessibility_text,
            "duration": duration,
            "upload_date": upload_date,
            "post_timestamp": timestamp,
            "view_count": view_count,
            "like_count": like_count,
            "comment_count": comment_count,
            "tags": tags,
            "thumbnail": thumbnail,
            "meaningful_word_count": text_eval["meaningful_word_count"],
            "meaningful_sample": text_eval["meaningful_sample"],
            "flagged_multimodal": text_eval["flagged_multimodal"],
            "multimodal_reason": text_eval["multimodal_reason"],
            "fetched_at": fetched_at,
        }

    except Exception as e:
        error_msg = str(e)
        return {
            "status": "error",
            "error": error_msg,
            "flagged_multimodal": True,  # Flag errors so downstream can decide to retry or inspect
            "multimodal_reason": f"Metadata fetch failed: {error_msg[:120]}",
            "fetched_at": fetched_at,
        }


# --- DISPLAY / SUMMARY HELPERS ---
def print_summary(metadata_file: Path) -> None:
    """Displays a summary of the current metadata.json database."""
    if not metadata_file.exists():
        print(f"Database {metadata_file} does not exist.")
        return

    data = load_existing_metadata(metadata_file)
    total = len(data)
    successes = sum(1 for v in data.values() if v.get("status") == "success")
    errors = sum(1 for v in data.values() if v.get("status") == "error")
    flagged = sum(1 for v in data.values() if v.get("flagged_multimodal") and v.get("status") == "success")
    sufficient = successes - flagged

    print("=" * 65)
    print(f"Summary for: {metadata_file}")
    print("=" * 65)
    print(f"Total entries recorded      : {total}")
    print(f"Successfully fetched        : {successes}")
    print(f"Errors / Unavailable        : {errors}")
    print(f"Sufficient text (>= 5 words): {sufficient}")
    print(f"Flagged for multimodal pass : {flagged}")
    print("=" * 65)


# --- MAIN PIPELINE ---
def run_pipeline(
    input_file: Path,
    output_file: Path,
    delay: float = DEFAULT_DELAY,
    jitter: float = DEFAULT_JITTER,
    min_words: int = DEFAULT_MIN_WORDS,
    browser: Optional[str] = DEFAULT_BROWSER,
    cookie_file: Optional[str] = None,
    limit: Optional[int] = None,
    include_posts: bool = False,
    retry_errors: bool = False,
) -> None:
    """Executes the extraction pipeline with incremental saving and resuming."""

    print("=" * 65)
    print("      Instagram Reel Metadata Extractor (yt-dlp)")
    print("=" * 65)
    print(f"Input file      : {input_file}")
    print(f"Output file     : {output_file}")
    print(f"Delay between   : ~{delay:.1f}s (+/- {jitter:.1f}s random jitter)")
    print(f"Multimodal rule : Flag if meaningful text < {min_words} words")
    print(f"Browser cookies : {browser or 'None'}")
    if cookie_file:
        print(f"Cookie file     : {cookie_file}")
    print("-" * 65)

    if not input_file.exists():
        print(f"\n[!] Input file '{input_file}' not found.")
        print(f"    Please place your Meta exported 'saved_posts.json' in this folder:")
        print(f"    {Path.cwd() / input_file.name}")
        print("    Or run with --create-sample to generate a test file.")
        sys.exit(1)

    print(f"[*] Parsing Reel URLs from {input_file}...")
    try:
        entries = parse_saved_posts(input_file, include_posts=include_posts)
    except Exception as e:
        print(f"[!] Error parsing {input_file}: {e}")
        sys.exit(1)

    if not entries:
        print("[!] No Reel URLs found in input file.")
        if not include_posts:
            print("    Tip: Try running with --include-posts to also inspect /p/ post links.")
        return

    print(f"[*] Found {len(entries)} unique Reel URLs.")

    # Load existing progress to resume seamlessly
    metadata_db = load_existing_metadata(output_file)
    processed_urls: Set[str] = set()
    for url, data in metadata_db.items():
        if retry_errors and data.get("status") == "error":
            continue
        if data.get("status") in ("success", "error"):
            processed_urls.add(url)

    pending_entries = [e for e in entries if e["url"] not in processed_urls]

    print(f"[*] Already saved in {output_file}: {len(processed_urls)} entries.")
    print(f"[*] Remaining to fetch: {len(pending_entries)} entries.")

    if limit and limit > 0:
        pending_entries = pending_entries[:limit]
        print(f"[*] Limit applied: fetching next {len(pending_entries)} entries.")

    if not pending_entries:
        print("\n[+] All items have already been processed! Nothing to do.")
        print(f"    Check {output_file} or use --retry-errors to re-attempt failed entries.")
        print_summary(output_file)
        return

    # Setup yt-dlp options (with cookie fallback check)
    ydl_opts = create_ydl_options(browser=browser, cookie_file=cookie_file)
    if browser:
        print(f"[*] Checking browser cookie access ({browser})...")
        try:
            with yt_dlp.YoutubeDL(ydl_opts):
                pass
        except Exception as e:
            print(f"[!] Warning: Cookie extraction from '{browser}' failed: {e}")
            print("    Falling back to anonymous extraction (no cookies).")
            ydl_opts = create_ydl_options(browser=None, cookie_file=cookie_file)

    print("-" * 65)
    print("[*] Starting extraction (Press Ctrl+C anytime; progress is saved)...")
    print("-" * 65)

    success_count = 0
    error_count = 0
    flagged_count = 0

    try:
        for idx, entry in enumerate(pending_entries, 1):
            url = entry["url"]
            shortcode = entry.get("shortcode") or "reel"
            progress_str = f"[{idx}/{len(pending_entries)}]"

            print(f"\n{progress_str} Fetching: {url}")

            meta = fetch_reel_metadata(url, ydl_opts, min_words=min_words)

            # Merge export metadata with fetched metadata
            record = {
                "url": url,
                "shortcode": shortcode,
                "original_creator": entry.get("original_creator", "unknown"),
                "saved_date": entry.get("saved_date", ""),
                **meta,
            }

            # If uploader wasn't extracted from the page, fallback to export creator
            if not record.get("uploader"):
                record["uploader"] = entry.get("original_creator", "unknown")

            # Update database and save incrementally (atomic replacement)
            metadata_db[url] = record
            save_metadata_atomically(output_file, metadata_db)

            if record["status"] == "success":
                success_count += 1
                uploader = record.get("uploader", "unknown")
                word_cnt = record.get("meaningful_word_count", 0)
                is_flagged = record.get("flagged_multimodal", False)

                print(f"    ✓ Uploader: @{uploader}")
                print(f"    ✓ Meaningful words: {word_cnt}")
                if is_flagged:
                    flagged_count += 1
                    print(f"    → [FLAGGED FOR MULTIMODAL]: {record.get('multimodal_reason')}")
                else:
                    print("    → Multimodal pass: Not needed (sufficient text)")
            else:
                error_count += 1
                err_preview = record.get("error", "Unknown error")
                first_line = err_preview.strip().split("\n")[-1][:95]
                print(f"    ✗ Error: {first_line}")

            # Enforce 4-second random delay between requests (only if more items remain)
            if idx < len(pending_entries):
                sleep_duration = max(1.0, random.uniform(delay - jitter, delay + jitter))
                print(f"    ⏳ Waiting {sleep_duration:.2f}s before next request...")
                time.sleep(sleep_duration)

    except KeyboardInterrupt:
        print("\n\n[!] Interrupted by user (Ctrl+C).")
        print(f"[*] Progress saved up to last completed item in {output_file}.")
        print("[*] Rerun this script anytime to resume exactly where you left off.")
        sys.exit(0)

    print("\n" + "=" * 65)
    print("                     BATCH COMPLETE")
    print("=" * 65)
    print(f"Total processed in this run : {len(pending_entries)}")
    print(f"Successfully fetched        : {success_count}")
    print(f"Failed / Unavailable        : {error_count}")
    print(f"Flagged for multimodal pass : {flagged_count}")
    print(f"Total entries in {output_file} : {len(metadata_db)}")
    print("=" * 65)


# --- SAMPLE DATA GENERATOR FOR IMMEDIATE TESTING ---
def create_sample_saved_posts(target_path: Path) -> None:
    """Creates a sample saved_posts.json for verification."""
    sample_data = {
        "saved_saved_media": [
            {
                "title": "natgeo",
                "string_map_data": {
                    "Saved on": {
                        "href": "https://www.instagram.com/reel/C7X3xZupX2z/?utm_source=ig_web_copy_link",
                        "timestamp": 1716500000
                    }
                }
            },
            {
                "title": "sparse_caption_account",
                "string_map_data": {
                    "Saved on": {
                        "href": "https://www.instagram.com/reel/C50m0p1qL9r/",
                        "timestamp": 1715000000
                    }
                }
            }
        ]
    }
    target_path.write_text(json.dumps(sample_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[+] Created sample {target_path} for testing.")


# --- CLI ENTRYPOINT ---
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Instagram Reel metadata via yt-dlp with random 4s delay and incremental saving."
    )
    parser.add_argument(
        "-i", "--input",
        type=Path,
        default=Path(DEFAULT_INPUT_FILE),
        help=f"Path to saved_posts.json (default: {DEFAULT_INPUT_FILE})",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT_FILE),
        help=f"Path to output metadata.json (default: {DEFAULT_OUTPUT_FILE})",
    )
    parser.add_argument(
        "-d", "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help=f"Base delay in seconds between requests (default: {DEFAULT_DELAY})",
    )
    parser.add_argument(
        "-j", "--jitter",
        type=float,
        default=DEFAULT_JITTER,
        help=f"Random jitter variance in seconds (default: {DEFAULT_JITTER})",
    )
    parser.add_argument(
        "-m", "--min-words",
        type=int,
        default=DEFAULT_MIN_WORDS,
        help=f"Minimum meaningful words required before flagging for multimodal pass (default: {DEFAULT_MIN_WORDS})",
    )
    parser.add_argument(
        "-b", "--browser",
        type=str,
        default=DEFAULT_BROWSER,
        help=f"Browser name for cookies (e.g. chrome, edge, firefox; default: {DEFAULT_BROWSER}). Use 'none' to disable.",
    )
    parser.add_argument(
        "-c", "--cookies",
        type=str,
        default=None,
        help="Path to cookies.txt file for authentication (optional).",
    )
    parser.add_argument(
        "-n", "--limit",
        type=int,
        default=None,
        help="Limit number of new items to fetch in this run (optional).",
    )
    parser.add_argument(
        "--include-posts",
        action="store_true",
        help="Also process /p/ post links in addition to /reel/ links.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-attempt items that previously resulted in an error.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Display statistics summary of existing metadata.json and exit.",
    )
    parser.add_argument(
        "--create-sample",
        action="store_true",
        help="Create a sample saved_posts.json file in this directory.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    if args.summary:
        print_summary(args.output)
        sys.exit(0)

    if args.create_sample:
        create_sample_saved_posts(args.input)
        sys.exit(0)

    browser_val = None if (args.browser and args.browser.lower() in ("none", "null", "false")) else args.browser

    run_pipeline(
        input_file=args.input,
        output_file=args.output,
        delay=args.delay,
        jitter=args.jitter,
        min_words=args.min_words,
        browser=browser_val,
        cookie_file=args.cookies,
        limit=args.limit,
        include_posts=args.include_posts,
        retry_errors=args.retry_errors,
    )
