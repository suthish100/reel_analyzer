import json
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import yt_dlp
from google import genai

# --- CONFIGURATION ---
SAVED_JSON_PATH = Path("saved_posts.json")
DB_PATH = Path("reels_db.json")
BROWSER_FOR_COOKIES = "chrome"  # Log into a BURNER IG account in Chrome first!
MIN_WORDS_FOR_TEXT_ONLY = 6     # Anything shorter triggers Gemini video fallback
GEMINI_MODEL = "gemini-3.8-flash"


def load_db() -> dict:
    if DB_PATH.exists():
        return json.loads(DB_PATH.read_text(encoding="utf-8"))
    return {}


def save_db(db: dict) -> None:
    DB_PATH.write_text(json.dumps(db, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_saved_posts(path: Path) -> list[dict]:
    """Extracts Reel/Post URLs, creator handles, and timestamps from Meta's saved_posts.json."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("saved_saved_media", [])
    parsed = []

    for entry in items:
        smap = entry.get("string_map_data", {}).get("Saved on", {})
        href = smap.get("href", "")
        if not href:
            continue

        # Fix Meta's UTF-8 latin1 mojibake if present
        creator = entry.get("title", "unknown")
        try:
            creator = creator.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass

        ts = smap.get("timestamp", 0)
        saved_date = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d") if ts else ""

        parsed.append({
            "url": href,
            "creator": creator,
            "saved_date": saved_date,
        })
    return parsed


def fetch_metadata_tier1(url: str) -> dict:
    """Fetches lightweight text metadata without downloading the video."""
    ydl_opts = {
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "cookiesfrombrowser": (BROWSER_FOR_COOKIES,),
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                "status": "ok",
                "title": info.get("title") or "",
                "description": info.get("description") or "",
                "uploader": info.get("uploader") or info.get("channel") or "",
                "duration": info.get("duration") or 0,
            }
    except Exception as e:
        return {"status": "error", "error": str(e)}


def analyze_video_tier2(url: str, client: genai.Client) -> str:
    """Downloads video to a temp file, analyzes visuals + audio via Gemini, and deletes temp files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_tmpl = os.path.join(tmpdir, "%(id)s.%(ext)s")
        ydl_opts = {
            "format": "mp4/best",
            "outtmpl": out_tmpl,
            "quiet": True,
            "no_warnings": True,
            "cookiesfrombrowser": (BROWSER_FOR_COOKIES,),
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_path = ydl.prepare_filename(info)

        uploaded = client.files.upload(file=video_path)
        try:
            # Wait briefly for video processing if needed
            while uploaded.state.name == "PROCESSING":
                time.sleep(2)
                uploaded = client.files.get(name=uploaded.name)

            prompt = (
                "Analyze this Instagram Reel. Summarize the core topic, key takeaways, "
                "and any on-screen text in 2-3 concise sentences so it can be accurately categorized."
            )
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[uploaded, prompt],
            )
            return response.text.strip()
        finally:
            # Always clean up cloud storage immediately
            client.files.delete(name=uploaded.name)


def run_pipeline(limit: int | None = None):
    if not SAVED_JSON_PATH.exists():
        print(f"Missing {SAVED_JSON_PATH}. Place your exported JSON file here first.")
        return

    posts = parse_saved_posts(SAVED_JSON_PATH)
    if limit:
        posts = posts[:limit]

    db = load_db()
    client = genai.Client() if os.getenv("GEMINI_API_KEY") else None

    print(f"Loaded {len(posts)} saved links. Already processed: {len(db)}")

    for idx, post in enumerate(posts, 1):
        url = post["url"]
        if url in db and db[url].get("tier_completed"):
            continue

        print(f"[{idx}/{len(posts)}] Fetching metadata: {url}")
        meta = fetch_metadata_tier1(url)

        if meta["status"] == "error":
            print(f"  -> Skipped/Unavailable: {meta['error'][:80]}")
            db[url] = {**post, "status": "unavailable", "tier_completed": True}
            save_db(db)
            time.sleep(random.uniform(2.0, 4.0))
            continue

        combined_text = f"{meta['title']} {meta['description']}".strip()
        word_count = len(combined_text.split())

        record = {
            **post,
            "creator": meta["uploader"] or post["creator"],
            "caption": meta["description"],
            "duration": meta["duration"],
            "visual_summary": "",
            "analysis_tier": "tier1_text",
            "tier_completed": True,
        }

        # Trigger Tier 2 Multimodal only if caption is sparse/empty
        if word_count < MIN_WORDS_FOR_TEXT_ONLY and client:
            print(f"  -> Sparse caption ({word_count} words). Running Gemini multimodal fallback...")
            try:
                record["visual_summary"] = analyze_video_tier2(url, client)
                record["analysis_tier"] = "tier2_multimodal"
            except Exception as e:
                print(f"  -> Tier 2 fallback failed: {e}")

        db[url] = record
        save_db(db)

        # Jitter delay to avoid Instagram rate limits
        time.sleep(random.uniform(3.0, 5.5))

    print(f"\nDone! All records saved to {DB_PATH}.")


if __name__ == "__main__":
    # Test on first 15 videos first; remove limit=15 to process your entire archive
    run_pipeline(limit=15)